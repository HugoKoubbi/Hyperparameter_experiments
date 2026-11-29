"""Single-process training: build, (re)start, step loop, evaluation and checkpointing.

One optimizer step = set scheduled LRs -> accumulate microbatch gradients -> measure
(and optionally clip) the global gradient norm -> AdamW step. Checkpoints are written
only at optimizer-step boundaries; a resume restores every piece of mutable state.
"""

from __future__ import annotations

import contextlib
import json
import signal
import time
import uuid
from pathlib import Path

import torch

from . import checkpoint as ckpt
from .init_state import load_init
from .config import RunConfig, config_hash, from_dict, to_dict, validate
from .data import TokenStream, fixed_windows, load_manifest
from .model import build_model, lm_loss, z_loss_term
from .optim import build_optimizer, check_groups, lr_scale, set_lr
from .parameterization import format_report, init_parameters, parameterization_report, scaling_for
from .monitor import ModuleMonitor, group_of
from .probe import attention_sinks


def build(cfg: RunConfig, device: str):
    """Model and optimizer from the config. Consumes torch RNG only through the seeded init."""
    torch.manual_seed(cfg.train.seed)
    scaling = scaling_for(cfg)
    model = build_model(cfg.model, scaling)
    init_parameters(model, scaling)
    model.to(device)
    return model, scaling, build_optimizer(model, scaling, cfg, device)


def precision_context(cfg: RunConfig):
    if cfg.train.precision == "bf16_autocast":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    if cfg.train.precision == "fp16_autocast":
        return torch.autocast("cuda", dtype=torch.float16)
    return contextlib.nullcontext()


# fp16 loss scaling: a step whose unscaled gradients overflow is skipped and the scale halved (torch.amp.GradScaler).
# Isolated skips are normal; this many in a row means the run itself is non-finite.
MAX_CONSECUTIVE_SKIPS = 25


def device_record(device: str) -> dict:
    """Where this session runs: the GPU model changes the arithmetic, and with it the trajectory (replicates of one
    configuration on different GPU models never agree bitwise; on the same model they mostly do)."""
    import socket

    rec = {"host": socket.gethostname(), "device": device, "torch": torch.__version__}
    if device == "cuda" and torch.cuda.is_available():
        rec.update(gpu=torch.cuda.get_device_name(), capability=".".join(map(str, torch.cuda.get_device_capability())))
    return rec


@torch.no_grad()
def evaluate(model: torch.nn.Module, cfg: RunConfig) -> dict:
    """Token-averaged cross-entropy on the fixed validation windows, plus attention sinks on the
    fixed probe windows; uses no RNG and no cursor."""
    device = cfg.train.device
    x, y, _ = fixed_windows(cfg.data.manifest, "val", cfg.data.val_sequences, cfg.model.context_length)
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    lse_sum, lse_sq, out_max = 0.0, 0.0, 0.0  # output (LM-head) logits: their log-sum-exp is what z-loss penalises
    for i in range(0, len(x), cfg.data.microbatch_sequences):
        xb, yb = x[i : i + cfg.data.microbatch_sequences].to(device), y[i : i + cfg.data.microbatch_sequences].to(device)
        with precision_context(cfg):
            logits = model(xb)
            total += lm_loss(logits, yb, reduction="sum").item()
        lse = torch.logsumexp(logits.float(), dim=-1)
        lse_sum += lse.sum().item()
        lse_sq += lse.pow(2).sum().item()
        out_max = max(out_max, logits.float().abs().max().item())
        count += yb.numel()
    with precision_context(cfg):
        sinks = attention_sinks(model, cfg)
    model.train(was_training)
    return {"val_loss": total / count, "val_tokens": count, "out_logit_max": out_max,
            "out_logsumexp": lse_sum / count, "out_logsumexp_sq": lse_sq / count, **sinks}


class _StopRequest:
    """SIGTERM/SIGUSR1 set a flag; the loop checkpoints at the next step boundary."""

    def __init__(self):
        self.signal = None
        self._previous = {s: signal.signal(s, self._handle) for s in (signal.SIGTERM, signal.SIGUSR1)}

    def _handle(self, signum, frame):
        self.signal = signal.Signals(signum).name

    def restore(self):
        for s, handler in self._previous.items():
            signal.signal(s, handler)


def _append(path: Path, record: dict) -> None:
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def _set_status(run_dir: Path, status: str, **extra) -> None:
    ckpt._write_json_atomic(run_dir / "status.json", {"status": status, "time": time.time(), **extra})


def _wandb_run(cfg: RunConfig, run_id: str, run_dir: Path, manifest_sha: str, report: dict):
    if not cfg.logging.wandb or cfg.logging.mode == "disabled":
        return None
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError("W&B logging is enabled but the 'wandb' package is not installed") from exc
    return wandb.init(
        project=cfg.logging.project,
        entity=cfg.logging.entity,
        name=cfg.logging.name or run_dir.name,
        id=run_id,
        resume="allow",
        mode=cfg.logging.mode,
        config={"run_id": run_id, "dataset_manifest_sha256": manifest_sha, "param_report": report, **to_dict(cfg)},
    )


def _wandb_log(run, record: dict) -> None:
    if run is not None:
        run.log({key: value for key, value in record.items() if key != "event"}, step=record.get("step"))


def _wandb_checkpoint(run, checkpoint: Path, step: int) -> None:
    if run is not None and run.config.get("logging", {}).get("save_checkpoints", False):
        import wandb

        artifact = wandb.Artifact(f"checkpoint-{step:08d}", type="model")
        artifact.add_dir(str(checkpoint))
        run.log_artifact(artifact)


def train(cfg: RunConfig | None, run_dir: Path, resume: bool = False, overrides: list[str] = (),
          stop_at_step: int | None = None) -> dict:
    """Start a new run in an empty `run_dir`, or resume the latest full checkpoint there.

    `stop_at_step` is session control (like a wall-clock limit): it checkpoints and exits
    early without changing the run's configuration or schedule.
    """
    run_dir = Path(run_dir)
    payload = None
    if resume:
        payload = ckpt.load(ckpt.latest_full(run_dir), "full")
        if payload.get("optimizer_state_removed"):
            raise ValueError(f"{run_dir}: the Adam state was removed from this checkpoint "
                             "(cluster/strip_optimizer_state.py); it cannot be resumed exactly")
        cfg = from_dict(payload["config"])
        validate(cfg)
        if config_hash(cfg) != payload["config_hash"]:
            raise ValueError("saved config does not reproduce its hash; refusing to resume")

    device = cfg.train.device
    manifest, manifest_sha = load_manifest(cfg.data.manifest)
    if manifest["tokenizer"]["vocab_size"] > cfg.model.vocab_size:
        raise ValueError(f"tokenizer vocab {manifest['tokenizer']['vocab_size']} exceeds model vocab {cfg.model.vocab_size}")
    model, scaling, optimizer = build(cfg, device)
    report = parameterization_report(model, cfg)
    stream = TokenStream(cfg.data.manifest, cfg.model.context_length, cfg.data.data_seed)
    metrics = run_dir / "metrics.jsonl"

    if resume:
        if payload["param_report"] != report:
            raise ValueError("parameterization report differs from the checkpoint; this would be a fork, not a resume")
        if payload["dataset_manifest_sha256"] != manifest_sha:
            raise ValueError("dataset manifest changed since the checkpoint")
        expected_groups = [dict(g) for g in optimizer.param_groups]
        model.load_state_dict(payload["model"], strict=True)
        optimizer.load_state_dict(payload["optimizer"])
        check_groups(optimizer, expected_groups)
        scaler_state = payload.get("grad_scaler")
        run_id, step, tokens, cursor = payload["run_id"], payload["step"], payload["tokens"], payload["data_cursor"]
        ckpt.restore_rng(payload["rng"])  # after every object that consumes randomness is built
        kept = [l for l in metrics.read_text().splitlines() if json.loads(l).get("step", 0) <= step]
        metrics.write_text("".join(l + "\n" for l in kept))
        _append(metrics, {"event": "resume", "step": step, "tokens": tokens, "from": str(ckpt.latest_full(run_dir))})
    else:
        run_dir.mkdir(parents=True, exist_ok=False)
        run_id, step, tokens, cursor = uuid.uuid4().hex[:12], 0, 0, 0
        resolved = {"run_id": run_id, "config_hash": config_hash(cfg), "overrides": list(overrides), "config": to_dict(cfg)}
        (run_dir / "config.json").write_text(json.dumps(resolved, indent=2))
        (run_dir / "param_report.json").write_text(json.dumps(report, indent=2))
        (run_dir / "param_report.txt").write_text(format_report(report) + "\n")
        ckpt.save_weights(run_dir, "init", model, {"run_id": run_id, "step": 0, "config_hash": config_hash(cfg)})
        scaler_state = None
    _append(metrics, {"event": "session", "step": step, **device_record(device)})
    fp16 = cfg.train.precision == "fp16_autocast"
    scaler = torch.amp.GradScaler("cuda", enabled=fp16)
    if fp16 and scaler_state is not None:
        scaler.load_state_dict(scaler_state)
    skips = {"run": 0, "total": 0, "since_log": 0}

    wandb_run = _wandb_run(cfg, run_id, run_dir, manifest_sha, report)
    monitor = None
    if cfg.train.log_module_stats:
        init_state = load_init(run_dir)["model"] if resume else None
        monitor = ModuleMonitor(model, cfg.train.log_module_stats, init_state)

    def save(final: bool = False):
        optimizer_state = optimizer.state_dict()
        extra = {}
        if final and not cfg.train.final_optimizer_state:
            # same layout as cluster/strip_optimizer_state.py: param_groups kept, per-tensor moments dropped
            extra["optimizer_state_removed"] = {"reason": "train.final_optimizer_state = false", "time": time.time()}
            optimizer_state = {"state": {}, "param_groups": optimizer_state["param_groups"]}
        if fp16:
            extra["grad_scaler"] = scaler.state_dict()
        checkpoint = ckpt.save_full(
            run_dir,
            {
                "run_id": run_id, "parent": None, "step": step, "tokens": tokens,
                "data_cursor": cursor, "data_passes": stream.passes_completed(cursor), **extra,
                "model": model.state_dict(), "optimizer": optimizer_state, "rng": ckpt.capture_rng(),
                "config": to_dict(cfg), "config_hash": config_hash(cfg), "param_report": report,
                "dataset_manifest_path": cfg.data.manifest, "dataset_manifest_sha256": manifest_sha,
                "code": ckpt.code_identity(), "env": ckpt.environment(),
            },
            keep=cfg.train.keep_full_checkpoints,
        )
        if cfg.logging.save_checkpoints:
            _wandb_checkpoint(wandb_run, checkpoint, step)
        return checkpoint

    t, total_steps, gbt = cfg.train, cfg.total_steps, cfg.global_batch_tokens
    mb, accum = cfg.data.microbatch_sequences, cfg.data.accumulation_steps
    params = [p for p in model.parameters() if p.requires_grad]
    forward = torch.compile(model) if t.compile else model
    stop = _StopRequest()
    _set_status(run_dir, "running", step=step)
    model.train()
    start = time.perf_counter()
    # Gradient-noise sums since the last logged step, per module group (depthlab.monitor.group_of). "micro": squared
    # norm of each microbatch's own gradient, averaged over every microbatch of the step (g_k = difference of the
    # accumulated gradient before and after microbatch k, kept in noise_prev: one fp32 copy of the parameters);
    # "full": squared norm of the step's full-batch gradient, before clipping. E|g_b|^2 = |G|^2 + tr(Sigma)/b.
    noise_named = ([(group_of(n)[0], p) for n, p in model.named_parameters() if p.requires_grad]
                   if t.log_grad_noise else [])
    noise_groups = sorted({g for g, _ in noise_named})
    noise_index = [noise_groups.index(g) for g, _ in noise_named]
    noise_prev = [torch.zeros_like(p, dtype=torch.float32) for _, p in noise_named]
    noise = {"micro": torch.zeros(len(noise_groups), dtype=torch.float64, device=device),
             "full": torch.zeros(len(noise_groups), dtype=torch.float64, device=device), "n": 0}
    try:
        while step < total_steps:
            scale = lr_scale(tokens, cfg)
            set_lr(optimizer, cfg.optim.lr, scale)

            loss_sum = torch.zeros((), device=device)
            if t.log_grad_noise:
                step_micro = torch.zeros(len(noise_groups), dtype=torch.float64, device=device)
                for prev in noise_prev:
                    prev.zero_()
            for _ in range(accum):
                x, y = stream.batch(cursor, mb)
                cursor += mb
                with precision_context(cfg):
                    logits = forward(x.to(device))
                    loss = lm_loss(logits, y.to(device))  # logged: plain cross-entropy
                    objective = loss + cfg.optim.z_loss * z_loss_term(logits) if cfg.optim.z_loss else loss
                # Drop the Python reference before backward: autograd keeps what it needs, and holding the
                # (microbatch x T x V) logits adds 256 MiB at the Stage A shape, which made depth 16 OOM on 8 GB P4s.
                del logits
                scaler.scale(objective / accum).backward()
                loss_sum += loss.detach()
                if t.log_grad_noise:
                    # the accumulated gradient grew by g_k * scale / accum: squared norm of this microbatch's gradient
                    unit = (accum / scaler.get_scale()) ** 2
                    for i, (_, p), prev in zip(noise_index, noise_named, noise_prev):
                        if p.grad is not None:
                            step_micro[i] += (p.grad.float() - prev).pow(2).sum().double() * unit
                            prev.copy_(p.grad)

            clip = cfg.optim.grad_clip
            scaler.unscale_(optimizer)  # no-op unless fp16
            if t.log_grad_noise:
                step_full = torch.zeros(len(noise_groups), dtype=torch.float64, device=device)
                for i, (_, p) in zip(noise_index, noise_named):
                    if p.grad is not None:
                        step_full[i] += p.grad.float().pow(2).sum().double()
            grad_norm = torch.nn.utils.clip_grad_norm_(params, clip if clip is not None else float("inf"))
            skipped = fp16 and not torch.isfinite(grad_norm).item()
            if t.log_grad_noise and not skipped:
                noise["micro"] += step_micro / accum
                noise["full"] += step_full
                noise["n"] += 1
            watch = monitor is not None and not skipped and monitor.due(step + 1)
            if watch:
                monitor.before_step()
            scaler.step(optimizer)  # skips the update if fp16 gradients overflowed
            scaler.update()
            if watch:
                mon_record = monitor.after_step(step + 1)
                _append(metrics, mon_record)
                _wandb_log(wandb_run, mon_record)
            optimizer.zero_grad(set_to_none=True)
            if skipped:
                skips["run"] += 1
                skips["total"] += 1
                skips["since_log"] += 1
                if skips["run"] >= MAX_CONSECUTIVE_SKIPS:
                    _set_status(run_dir, "diverged", step=step + 1, reason=f"{skips['run']} consecutive fp16 overflows")
                    raise FloatingPointError(f"{skips['run']} consecutive overflowing steps at step {step + 1}")
            else:
                skips["run"] = 0
            step += 1
            tokens += gbt

            if step % t.log_interval_steps == 0 or step in (1, total_steps):
                loss_value, norm = (loss_sum / accum).item(), grad_norm.item()
                record = {
                    "event": "train", "step": step, "tokens": tokens, "loss": loss_value, "lr_scale": scale,
                    "grad_norm": norm, "grad_clip": clip,
                    "clip_multiplier": min(1.0, clip / (norm + 1e-6)) if clip is not None else 1.0,
                    "data_passes": stream.passes_completed(cursor), "elapsed_s": time.perf_counter() - start,
                }
                if t.log_grad_noise and noise["n"]:
                    # B_small = microbatch tokens, B_big = global batch tokens; |G|^2 and tr(Sigma) follow from
                    # E|g_B|^2 = |G|^2 + tr(Sigma)/B (McCandlish et al. 2018, App. A)
                    # per group: grad_sq_micro/<group>, grad_sq_full/<group>; the totals are their sums. Since 28 Nov.
                    # 2026 grad_sq_micro averages every microbatch (before: the first one only; same expectation).
                    micro, full = (noise["micro"] / noise["n"]).tolist(), (noise["full"] / noise["n"]).tolist()
                    record.update(grad_sq_micro=sum(micro), grad_sq_full=sum(full),
                                  grad_noise_steps=noise["n"], micro_tokens=mb * cfg.model.context_length,
                                  batch_tokens=gbt)
                    record.update({f"grad_sq_micro/{g}": v for g, v in zip(noise_groups, micro)})
                    record.update({f"grad_sq_full/{g}": v for g, v in zip(noise_groups, full)})
                    noise["micro"].zero_()
                    noise["full"].zero_()
                    noise["n"] = 0
                if fp16:
                    record.update(loss_scale=scaler.get_scale(), skipped_steps=skips["since_log"],
                                  skipped_total=skips["total"])
                    skips["since_log"] = 0
                _append(metrics, record)
                _wandb_log(wandb_run, record)
                finite_norm = torch.isfinite(torch.tensor(norm)) or skipped  # an fp16 overflow is a skipped step
                if not (torch.isfinite(torch.tensor(loss_value)) and finite_norm):
                    _set_status(run_dir, "diverged", step=step, loss=loss_value, grad_norm=norm)
                    raise FloatingPointError(f"non-finite loss/grad norm at step {step}")
            if step % t.eval_interval_steps == 0 or step == total_steps:
                eval_record = {"event": "eval", "step": step, "tokens": tokens, **evaluate(model, cfg)}
                _append(metrics, eval_record)
                _wandb_log(wandb_run, eval_record)
                print(f"step {step}/{total_steps}  tokens {tokens:,}  val_loss {eval_record['val_loss']:.4f}  "
                      f"attn_sink {eval_record['attn_sink']:.3f}", flush=True)  # one line per eval in the job log

            stopping = stop.signal is not None or step == stop_at_step
            if step % t.checkpoint_interval_steps == 0 or step == total_steps or stopping:
                save(final=step == total_steps)
            if stopping:
                _set_status(run_dir, "stopped", step=step, reason=stop.signal or f"stop_at_step={stop_at_step}")
                break
        else:
            _set_status(run_dir, "completed", step=step)
    except FloatingPointError:
        raise
    except BaseException as exc:
        _set_status(run_dir, "failed", step=step, error=repr(exc))
        raise
    finally:
        stop.restore()
        if wandb_run is not None:
            wandb_run.finish()
    return {"run_id": run_id, "step": step, "tokens": tokens, "cursor": cursor, "total_steps": total_steps}
