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
from .config import RunConfig, config_hash, from_dict, to_dict, validate
from .data import TokenStream, fixed_windows, load_manifest
from .model import build_model, lm_loss, z_loss_term
from .optim import build_optimizer, check_groups, lr_scale, set_lr
from .parameterization import format_report, init_parameters, parameterization_report, scaling_for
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
    return contextlib.nullcontext()


@torch.no_grad()
def evaluate(model: torch.nn.Module, cfg: RunConfig) -> dict:
    """Token-averaged cross-entropy on the fixed validation windows, plus attention sinks on the
    fixed probe windows; uses no RNG and no cursor."""
    device = cfg.train.device
    x, y, _ = fixed_windows(cfg.data.manifest, "val", cfg.data.val_sequences, cfg.model.context_length)
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    for i in range(0, len(x), cfg.data.microbatch_sequences):
        xb, yb = x[i : i + cfg.data.microbatch_sequences].to(device), y[i : i + cfg.data.microbatch_sequences].to(device)
        with precision_context(cfg):
            total += lm_loss(model(xb), yb, reduction="sum").item()
        count += yb.numel()
    with precision_context(cfg):
        sinks = attention_sinks(model, cfg)
    model.train(was_training)
    return {"val_loss": total / count, "val_tokens": count, **sinks}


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

    wandb_run = _wandb_run(cfg, run_id, run_dir, manifest_sha, report)

    def save():
        checkpoint = ckpt.save_full(
            run_dir,
            {
                "run_id": run_id, "parent": None, "step": step, "tokens": tokens,
                "data_cursor": cursor, "data_passes": stream.passes_completed(cursor),
                "model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": ckpt.capture_rng(),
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
    noise = {"micro": 0.0, "full": 0.0, "n": 0}  # gradient-noise sums since the last logged step
    try:
        while step < total_steps:
            scale = lr_scale(tokens, cfg)
            set_lr(optimizer, cfg.optim.lr, scale)

            loss_sum = torch.zeros((), device=device)
            noise_first = True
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
                (objective / accum).backward()
                loss_sum += loss.detach()
                if t.log_grad_noise and noise_first:
                    # the accumulated gradient is g_1 / accum here: squared norm of one microbatch's gradient
                    noise["micro"] += float(sum(p.grad.float().pow(2).sum() for p in params if p.grad is not None)) * accum**2
                    noise_first = False

            clip = cfg.optim.grad_clip
            grad_norm = torch.nn.utils.clip_grad_norm_(params, clip if clip is not None else float("inf"))
            if t.log_grad_noise:
                noise["full"] += float(grad_norm) ** 2
                noise["n"] += 1
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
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
                    record.update(grad_sq_micro=noise["micro"] / noise["n"], grad_sq_full=noise["full"] / noise["n"],
                                  grad_noise_steps=noise["n"], micro_tokens=mb * cfg.model.context_length,
                                  batch_tokens=gbt)
                    noise.update(micro=0.0, full=0.0, n=0)
                _append(metrics, record)
                _wandb_log(wandb_run, record)
                if not (torch.isfinite(torch.tensor(loss_value)) and torch.isfinite(torch.tensor(norm))):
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
                save()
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
