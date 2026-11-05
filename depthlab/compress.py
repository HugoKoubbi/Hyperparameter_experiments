"""Depth compression of a trained run with learned residual factors, the trained network frozen.

Question: after removing blocks of a trained (CompleteP) model, does restoring the residual step size, and then
learning it, recover the full model?

Intervention. A retained block computes
    u = h + s * g_attention * attention(norm_attention(h)),   out = u + s * g_mlp * mlp(norm_mlp(u)),
where s is the model's own branch multiplier (m_L^-alpha for CompleteP; Block.branch_multiplier), left unchanged:
g multiplies it (Transformer.forward(branch_factors=...)). Skipped blocks are not computed.

Plan. Blocks [0, cutoff) run unchanged (g = 1, no gate). The suffix [cutoff, L) is cut into consecutive groups of
`group_size` blocks; one representative per group runs (its first or its last block: two distinct selections) and
the others are skipped. A group of q blocks gets the fixed correction g = q: q residual steps of size s become one
step of size q s, as when coarsening an ODE discretization. A shorter last group of one block keeps g = 1, no gate.

Arms, all on the same plan and windows:
    teacher  all blocks, as trained;
    naive    retained blocks, g = 1;
    fixed    retained blocks, g = q;
    learned  retained blocks, g = q exp(delta), delta fitted with every parameter of the network frozen.
The learned arm has two scalars per gated block (attention, MLP), constant over tokens and examples, initialized at
delta = 0 (the fixed arm). They are fitted by the forward KL from the teacher at temperature 1 on calibration
windows of the training split, selected on validation windows, and compared on test windows; validation and test are
disjoint ranges of the validation split, which the teacher never trained on.

Units: nats per token. KL(p_teacher || p_student) = sum_v p_teacher (log p_teacher - log p_student) per target
position, in float32, averaged over the valid positions (here every position: windows have no padding or mask).

Entry point: python -m depthlab.compress --help (docs/depth_compression.md has the commands).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from . import checkpoint as ckpt
from .config import from_dict, validate
from .data import TokenStream, fixed_windows, load_manifest
from .model import Transformer
from .parameterization import scaling_for
from .probe import _model

ARMS = ("teacher", "naive", "fixed", "learned")


# ----------------------------------------------------------------------------
# The plan: which blocks run, and their fixed corrections
# ----------------------------------------------------------------------------

@dataclass(frozen=True)
class Group:
    """Original blocks [start, end); only `retained` runs."""

    start: int
    end: int
    retained: int

    @property
    def length(self) -> int:
        return self.end - self.start

    @property
    def omitted(self) -> list[int]:
        return [i for i in range(self.start, self.end) if i != self.retained]

    @property
    def gated(self) -> bool:
        """Only a compressed group (q >= 2) gets a correction and a trainable gate."""
        return self.length > 1

    @property
    def correction(self) -> float:
        return float(self.length) if self.gated else 1.0


@dataclass(frozen=True)
class Plan:
    """Zero-based positions of the applied stack (Transformer.applied_blocks), as everywhere in this module."""

    applied: int  # depth of the full network (applied blocks)
    cutoff: int  # blocks [0, cutoff) are kept unchanged
    group_size: int
    pattern: str  # "first" or "last": which block of each group runs
    groups: tuple[Group, ...]

    @property
    def layers(self) -> list[int]:
        """Original indices of the blocks the student runs, in order."""
        return list(range(self.cutoff)) + [g.retained for g in self.groups]

    def corrections(self) -> list[float]:
        """Fixed correction q for each retained block (1 in the prefix and for a singleton group)."""
        return [1.0] * self.cutoff + [g.correction for g in self.groups]

    def gated(self) -> list[bool]:
        return [False] * self.cutoff + [g.gated for g in self.groups]

    def to_dict(self) -> dict:
        return {"applied": self.applied, "cutoff": self.cutoff, "group_size": self.group_size,
                "pattern": self.pattern, "retained": self.layers,
                "groups": [{"start": g.start, "end": g.end, "retained": g.retained, "omitted": g.omitted,
                            "length": g.length, "correction": g.correction, "gated": g.gated} for g in self.groups]}

    @staticmethod
    def from_dict(d: dict) -> "Plan":
        plan = Plan(d["applied"], d["cutoff"], d["group_size"], d["pattern"],
                    tuple(Group(g["start"], g["end"], g["retained"]) for g in d["groups"]))
        validate_plan(plan)
        return plan


def make_plan(applied: int, cutoff: int = 0, group_size: int = 2, pattern: str = "first") -> Plan:
    """Prefix [0, cutoff) intact; the suffix in consecutive groups of `group_size`; the last group may be shorter."""
    groups = []
    for start in range(cutoff, applied, group_size):
        end = min(start + group_size, applied)
        groups.append(Group(start, end, start if pattern == "first" else end - 1))
    plan = Plan(applied, cutoff, group_size, pattern, tuple(groups))
    validate_plan(plan)
    return plan


def validate_plan(plan: Plan) -> None:
    if not 0 <= plan.cutoff <= plan.applied:
        raise ValueError(f"cutoff {plan.cutoff} outside [0, {plan.applied}]")
    if plan.group_size < 2:
        raise ValueError("group_size must be at least 2 (1 would compress nothing)")
    if plan.pattern not in ("first", "last"):
        raise ValueError(f"pattern must be 'first' or 'last', not {plan.pattern!r}")
    expected_start = plan.cutoff
    for g in plan.groups:
        if g.start != expected_start or not g.start < g.end <= plan.applied or g.length > plan.group_size:
            raise ValueError(f"groups must tile [{plan.cutoff}, {plan.applied}) consecutively: bad group {g}")
        if not g.start <= g.retained < g.end:
            raise ValueError(f"representative {g.retained} outside its group [{g.start}, {g.end})")
        expected_start = g.end
    if expected_start != plan.applied:
        raise ValueError(f"groups cover [{plan.cutoff}, {expected_start}), not [{plan.cutoff}, {plan.applied})")
    layers = plan.layers
    if layers != sorted(set(layers)):
        raise ValueError(f"retained blocks must be unique and in order: {layers}")


# ----------------------------------------------------------------------------
# Learned factors
# ----------------------------------------------------------------------------

class ResidualGates(nn.Module):
    """g = q exp(delta) for each gated retained block: one scalar for its attention branch, one for its MLP branch.

    exp keeps g positive and lets it exceed q (a sigmoid would cap it); delta = 0 is the fixed correction.
    The deltas stay float32 whatever the model precision. Prefix blocks and singleton groups get the constant 1.
    """

    def __init__(self, plan: Plan):
        super().__init__()
        gated = plan.gated()
        self.n_retained = len(gated)
        self.slots = [j for j, g in enumerate(gated) if g]  # positions in plan.layers that carry a gate
        self.blocks = [plan.layers[j] for j in self.slots]  # their original block indices
        corrections = plan.corrections()
        self.register_buffer("correction", torch.tensor([corrections[j] for j in self.slots], dtype=torch.float32))
        self.delta_attn = nn.Parameter(torch.zeros(len(self.slots), dtype=torch.float32))
        self.delta_mlp = nn.Parameter(torch.zeros(len(self.slots), dtype=torch.float32))

    def factors(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(g_attention, g_mlp), each of shape (number of gated blocks,)."""
        return self.correction * self.delta_attn.exp(), self.correction * self.delta_mlp.exp()

    def branch_factors(self) -> list[tuple]:
        """One (g_attention, g_mlp) pair per retained block, for Transformer.forward(branch_factors=...)."""
        attn, mlp = self.factors()
        pairs: list[tuple] = [(1.0, 1.0)] * self.n_retained
        for k, j in enumerate(self.slots):
            pairs[j] = (attn[k], mlp[k])
        return pairs

    def summary(self) -> dict:
        attn, mlp = (t.detach().cpu() for t in self.factors())
        stats = lambda t: {"mean": float(t.mean()), "min": float(t.min()), "max": float(t.max())} if len(t) else {}
        return {"blocks": self.blocks, "correction": self.correction.tolist(), "attention": attn.tolist(),
                "mlp": mlp.tolist(), "attention_stats": stats(attn), "mlp_stats": stats(mlp),
                "delta_attention": self.delta_attn.detach().cpu().tolist(),
                "delta_mlp": self.delta_mlp.detach().cpu().tolist()}


def arm_logits(model: Transformer, idx: torch.Tensor, plan: Plan, arm: str, gates: ResidualGates | None = None):
    """Logits of one arm. The teacher path passes no layers and no factors: the network exactly as trained."""
    if arm == "teacher":
        return model(idx)
    if arm == "naive":
        return model(idx, layers=plan.layers)
    if arm == "fixed":
        return model(idx, layers=plan.layers, branch_factors=[(q, q) for q in plan.corrections()])
    if arm == "learned":
        return model(idx, layers=plan.layers, branch_factors=gates.branch_factors())
    raise ValueError(f"unknown arm {arm!r}")


def executed_blocks(plan: Plan, arm: str) -> int:
    return plan.applied if arm == "teacher" else len(plan.layers)


def freeze(model: nn.Module) -> None:
    """No parameter of the trained network is trainable; eval mode (this model has no dropout either way)."""
    for p in model.parameters():
        p.requires_grad_(False)
    model.eval()


# ----------------------------------------------------------------------------
# Losses (at least float32, summed over valid positions; divide by the number of valid positions)
# ----------------------------------------------------------------------------

def _at_least_float32(x: torch.Tensor) -> torch.Tensor:
    """bf16/fp16/fp32 logits are reduced in float32; float64 logits (tests) stay float64."""
    return x.to(torch.promote_types(x.dtype, torch.float32))


def kl_sum(teacher_logits: torch.Tensor, student_logits: torch.Tensor, mask: torch.Tensor | None = None):
    """Sum over valid positions of KL(p_teacher || p_student) = sum_v p_t (log p_t - log p_s); logits (B, T, V)."""
    log_t = F.log_softmax(_at_least_float32(teacher_logits), dim=-1)
    log_s = F.log_softmax(_at_least_float32(student_logits), dim=-1)
    per_position = (log_t.exp() * (log_t - log_s)).sum(-1)  # (B, T)
    if mask is not None:
        per_position = torch.where(mask, per_position, torch.zeros_like(per_position))
    return per_position.sum()


def nll_sum(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor | None = None):
    """Sum over valid positions of -log p(target); targets are already shifted (data.TokenStream / fixed_windows)."""
    per_position = F.cross_entropy(_at_least_float32(logits).flatten(0, 1), targets.flatten(), reduction="none")
    per_position = per_position.view_as(targets)
    if mask is not None:
        per_position = torch.where(mask, per_position, torch.zeros_like(per_position))
    return per_position.sum()


# ----------------------------------------------------------------------------
# Data: calibration windows (training split), validation and test windows (validation split)
# ----------------------------------------------------------------------------

@dataclass
class Windows:
    x: torch.Tensor  # (N, T) inputs
    y: torch.Tensor  # (N, T) next-token targets
    split: str
    ids: list[int]  # window indices in that split (window k = tokens [k T, k T + T + 1))
    note: str = ""

    def identity(self) -> dict:
        return {"split": self.split, "windows": len(self.ids), "tokens": int(self.y.numel()),
                "context_length": int(self.x.shape[1]), "window_ids": self.ids, "note": self.note}


def calibration_windows(manifest: str | Path, context_length: int, count: int, seed: int) -> Windows:
    """`count` training windows in the order of a permutation seeded by `seed` (data.TokenStream at cursor 0)."""
    stream = TokenStream(manifest, context_length, seed)
    x, y = stream.batch(0, count)
    ids = [w for _, w in stream.window_ids(0, count)]
    return Windows(x, y, "train", ids, f"TokenStream(seed={seed}) cursor 0..{count - 1}")


def heldout_windows(manifest: str | Path, context_length: int, n_val: int, n_test: int) -> tuple[Windows, Windows]:
    """The first n_val + n_test non-overlapping windows of the validation split: [0, n_val) select the gates,
    [n_val, n_val + n_test) is the test set. They do not overlap, and no training window comes from these documents."""
    x, y, ids = fixed_windows(manifest, "val", n_val + n_test, context_length)
    return (Windows(x[:n_val], y[:n_val], "val", ids[:n_val], "validation (gate selection)"),
            Windows(x[n_val:], y[n_val:], "val", ids[n_val:], "test (final comparison)"))


# ----------------------------------------------------------------------------
# Evaluation and fitting
# ----------------------------------------------------------------------------

def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def evaluate(model: Transformer, plan: Plan, windows: Windows, microbatch: int, device: torch.device,
             gates: ResidualGates | None = None, arms: tuple[str, ...] = ARMS) -> dict:
    """Ground-truth NLL and KL from the teacher for each arm, on the same windows (teacher logits shared)."""
    arms = tuple(a for a in arms if a != "learned" or gates is not None)
    sums = {a: {"nll": 0.0, "kl": 0.0} for a in arms}
    for i in range(0, len(windows.x), microbatch):
        xb, yb = windows.x[i:i + microbatch].to(device), windows.y[i:i + microbatch].to(device)
        teacher = model(xb)
        for arm in arms:
            logits = teacher if arm == "teacher" else arm_logits(model, xb, plan, arm, gates)
            sums[arm]["nll"] += float(nll_sum(logits, yb))
            sums[arm]["kl"] += float(kl_sum(teacher, logits))
    tokens = int(windows.y.numel())
    out = {}
    for arm in arms:
        nll = sums[arm]["nll"] / tokens
        out[arm] = {"nll": nll, "perplexity": math.exp(nll), "kl": sums[arm]["kl"] / tokens, "tokens": tokens,
                    "executed_blocks": executed_blocks(plan, arm),
                    "trainable_parameters": 2 * len(gates.slots) if arm == "learned" else 0}
    return out


@dataclass
class FitSettings:
    lr: float = 0.01  # constant Adam step size; a starting hypothesis, not a tuned value
    microbatch: int = 8  # windows per forward
    accumulation: int = 1  # microbatches per optimizer step
    epochs: int = 1  # passes over the calibration windows
    eval_every: int = 10  # optimizer steps between validation evaluations
    ce_weight: float = 0.0  # optional ground-truth cross-entropy term; 0 = the primary KL-only objective
    # No bounds, clipping, weight decay or penalty on delta: none is applied.


def fit(model: Transformer, plan: Plan, gates: ResidualGates, calib: Windows, val: Windows, s: FitSettings,
        device: torch.device, log=print) -> dict:
    """Fit the deltas by forward KL from the teacher; keep the deltas with the lowest validation KL.

    The teacher runs under no_grad; the student runs WITH autograd although every network parameter is frozen,
    so the gradient reaches each gate through all the later (frozen) blocks.
    """
    freeze(model)
    optimizer = torch.optim.Adam([gates.delta_attn, gates.delta_mlp], lr=s.lr, weight_decay=0.0)
    owned = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert owned == {id(gates.delta_attn), id(gates.delta_mlp)}, "only the gate deltas may be optimized"
    assert not any(p.requires_grad for p in model.parameters()), "the trained network must be frozen"

    per_step = s.microbatch * s.accumulation
    steps_per_epoch = len(calib.x) // per_step
    if steps_per_epoch < 1:
        raise ValueError(f"{len(calib.x)} calibration windows < one optimizer step ({per_step} windows)")
    timing = {"teacher_forward_s": 0.0, "student_forward_backward_s": 0.0, "validation_s": 0.0}

    def validation_kl() -> float:
        t0 = time.perf_counter()
        r = evaluate(model, plan, val, s.microbatch, device, gates, arms=("learned",))["learned"]
        _sync(device)
        timing["validation_s"] += time.perf_counter() - t0
        return r["kl"]

    seen = 0
    best = {"val_kl": validation_kl(), "step": 0, "state": copy.deepcopy(gates.state_dict())}
    history = [{"step": 0, "calibration_tokens": 0, "train_kl": None, "val_kl": best["val_kl"], **_ranges(gates)}]
    log(f"step 0: validation KL {best['val_kl']:.5f} (fixed correction)")
    step = 0
    for _ in range(s.epochs):
        for k in range(steps_per_epoch):
            step += 1
            optimizer.zero_grad(set_to_none=True)
            first = k * per_step
            n_tokens = int(calib.y[first:first + per_step].numel())  # normalize by all valid tokens of the step
            step_kl = 0.0
            for m in range(s.accumulation):
                lo = first + m * s.microbatch
                xb, yb = calib.x[lo:lo + s.microbatch].to(device), calib.y[lo:lo + s.microbatch].to(device)
                t0 = time.perf_counter()
                with torch.no_grad():
                    teacher = model(xb)
                _sync(device)
                t1 = time.perf_counter()
                student = arm_logits(model, xb, plan, "learned", gates)
                kl = kl_sum(teacher, student)
                loss = kl / n_tokens
                if s.ce_weight:
                    loss = loss + s.ce_weight * nll_sum(student, yb) / n_tokens
                loss.backward()
                _sync(device)
                timing["teacher_forward_s"] += t1 - t0
                timing["student_forward_backward_s"] += time.perf_counter() - t1
                step_kl += float(kl.detach())
            grads = torch.cat([gates.delta_attn.grad, gates.delta_mlp.grad])
            if not (math.isfinite(step_kl) and torch.isfinite(grads).all()):
                raise FloatingPointError(f"non-finite KL ({step_kl}) or gate gradient at step {step}")
            optimizer.step()
            seen += n_tokens
            if not all(torch.isfinite(p).all() for p in (gates.delta_attn, gates.delta_mlp)):
                raise FloatingPointError(f"non-finite gate after step {step}")
            if step % s.eval_every == 0 or (k == steps_per_epoch - 1):
                vkl = validation_kl()
                history.append({"step": step, "calibration_tokens": seen, "train_kl": step_kl / n_tokens,
                                "val_kl": vkl, **_ranges(gates)})
                log(f"step {step}: train KL {step_kl / n_tokens:.5f}  validation KL {vkl:.5f}  "
                    f"g_attn [{history[-1]['attention_min']:.3f}, {history[-1]['attention_max']:.3f}]  "
                    f"g_mlp [{history[-1]['mlp_min']:.3f}, {history[-1]['mlp_max']:.3f}]")
                if vkl < best["val_kl"]:
                    best = {"val_kl": vkl, "step": step, "state": copy.deepcopy(gates.state_dict())}
    final_state = copy.deepcopy(gates.state_dict())
    gates.load_state_dict(best["state"])
    return {"history": history, "best_step": best["step"], "best_val_kl": best["val_kl"], "steps": step,
            "calibration_tokens_seen": seen, "timing": timing, "optimizer": optimizer.state_dict(),
            "final_state": final_state}


def _ranges(gates: ResidualGates) -> dict:
    attn, mlp = (t.detach() for t in gates.factors())
    if not len(attn):
        return {}
    return {"attention_min": float(attn.min()), "attention_max": float(attn.max()),
            "mlp_min": float(mlp.min()), "mlp_max": float(mlp.max())}


@torch.no_grad()
def prefill_latency(model: Transformer, plan: Plan, arm: str, x: torch.Tensor, device: torch.device,
                    gates: ResidualGates | None = None, warmup: int = 3, repeats: int = 10) -> dict:
    """Wall time of one forward over a fixed batch (prefill only; says nothing about autoregressive decoding)."""
    factors = None
    if arm == "learned":  # plain floats: no autograd graph in the timed path
        factors = [(float(a), float(m)) for a, m in gates.branch_factors()]
    x = x.to(device)

    def run():
        if arm == "learned":
            return model(x, layers=plan.layers, branch_factors=factors)
        return arm_logits(model, x, plan, arm)

    for _ in range(warmup):
        run()
    _sync(device)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        run()
        _sync(device)
        times.append(time.perf_counter() - t0)
    times.sort()
    return {"median_ms": 1e3 * times[len(times) // 2], "min_ms": 1e3 * times[0], "batch": list(x.shape),
            "device": device.type, "warmup": warmup, "repeats": repeats}


# ----------------------------------------------------------------------------
# Source checkpoint and gate artifacts
# ----------------------------------------------------------------------------

def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def network_fingerprint(model: nn.Module) -> str:
    """sha256 over the name, dtype, shape and raw bytes of every parameter and buffer of the network in memory.

    Taken before and after a run: equal fingerprints mean no original tensor changed by even one bit."""
    h = hashlib.sha256()
    for name, t in sorted([*model.named_parameters(), *model.named_buffers()], key=lambda item: item[0]):
        t = t.detach().cpu().contiguous()
        h.update(f"{name}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


@dataclass
class Source:
    checkpoint_dir: Path
    payload: dict
    cfg: object
    model: Transformer
    sha256: str
    manifest: str
    manifest_sha256: str

    def identity(self) -> dict:
        return {"checkpoint": str(self.checkpoint_dir), "state_sha256": self.sha256,
                "run_id": self.payload.get("run_id"), "step": self.payload.get("step"),
                "tokens": self.payload.get("tokens"), "config_hash": self.payload.get("config_hash"),
                "manifest": self.manifest, "manifest_sha256": self.manifest_sha256}


def architecture(model: Transformer, cfg) -> dict:
    s = scaling_for(cfg)
    return {"applied_depth": len(model.applied_blocks()), "depth": cfg.model.depth,
            "loop_count": cfg.model.loop_count, "width": cfg.model.width, "ffn_dim": cfg.model.ffn_dim,
            "vocab_size": cfg.model.vocab_size, "context_length": cfg.model.context_length,
            "preset": cfg.param.preset, "alpha": s.alpha, "base_depth": cfg.param.base_depth, "m_L": s.m_L,
            "residual_multiplier_attention": s.residual_multiplier, "residual_multiplier_mlp": s.residual_multiplier,
            "readout_multiplier": s.readout_multiplier, "parameters": sum(p.numel() for p in model.parameters())}


def resolve_manifest(path: str, run_dir: Path) -> Path:
    """A relative manifest path is tried from the current directory, then from the repository holding the run."""
    p = Path(path)
    for candidate in (p, run_dir.resolve().parent.parent / p):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"dataset manifest {path} not found (tried the current directory and the run's "
                            "repository); pass --manifest")


def load_source(run_dir: Path, checkpoint_dir: Path | None = None, manifest: str | None = None,
                device: str = "cpu", allow_manifest_mismatch: bool = False) -> Source:
    """The trained network from a full checkpoint (default: the run's latest), frozen, and its dataset manifest.

    The manifest must be the one the network was trained with (same sha256), so tokenizer and splits match."""
    run_dir = Path(run_dir)
    checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else ckpt.latest_full(run_dir)
    payload = ckpt.load(checkpoint_dir, "full")
    cfg = from_dict(payload["config"])
    validate(cfg)
    model = _model(cfg, payload["model"]).to(device)
    freeze(model)
    manifest_path = Path(manifest) if manifest else resolve_manifest(cfg.data.manifest, run_dir)
    _, manifest_sha = load_manifest(manifest_path)
    trained_sha = payload.get("dataset_manifest_sha256")
    if trained_sha and manifest_sha != trained_sha and not allow_manifest_mismatch:
        raise ValueError(f"{manifest_path} (sha256 {manifest_sha[:12]}) is not the manifest the network was trained "
                         f"with ({trained_sha[:12]}): tokenizer or splits may differ")
    return Source(checkpoint_dir, payload, cfg, model, file_sha256(checkpoint_dir / "state.pt"), str(manifest_path),
                  manifest_sha)


def save_artifact(path: Path, gates: ResidualGates, plan: Plan, source: Source, settings: FitSettings,
                  fit_result: dict, splits: dict, seed: int) -> None:
    """Gates and everything needed to rebuild the student, kept apart from the original checkpoint."""
    path.mkdir(parents=True, exist_ok=True)
    payload = {"kind": "residual_gates", "source": source.identity(),
               "architecture": architecture(source.model, source.cfg), "plan": plan.to_dict(),
               "gate_state": gates.state_dict(), "factors": gates.summary(), "settings": asdict(settings),
               "selected_step": fit_result["best_step"], "selected_val_kl": fit_result["best_val_kl"],
               "steps": fit_result["steps"], "calibration_tokens_seen": fit_result["calibration_tokens_seen"],
               "history": fit_result["history"], "optimizer": fit_result["optimizer"],
               "final_gate_state": fit_result["final_state"], "splits": splits, "seed": seed,
               "rng": ckpt.capture_rng(), "code": ckpt.code_identity()}
    torch.save(payload, path / "gates.pt")
    summary = {k: v for k, v in payload.items()
               if k not in ("gate_state", "final_gate_state", "optimizer", "rng", "history")}
    summary["splits"] = {k: {kk: vv for kk, vv in v.items() if kk != "window_ids"} for k, v in splits.items()}
    (path / "gates.json").write_text(json.dumps(summary, indent=2, default=str))


def load_artifact(path: Path, source: Source) -> tuple[ResidualGates, Plan, dict]:
    """Gates for `source`; refuses an artifact fitted on another checkpoint or another architecture."""
    payload = torch.load(Path(path) / "gates.pt", map_location="cpu", weights_only=False)
    if payload.get("kind") != "residual_gates":
        raise ValueError(f"{path} is not a residual-gates artifact")
    if payload["source"]["state_sha256"] != source.sha256:
        raise ValueError(f"{path} was fitted on checkpoint sha256 {payload['source']['state_sha256'][:12]}, "
                         f"not on {source.checkpoint_dir} ({source.sha256[:12]})")
    arch = architecture(source.model, source.cfg)
    if payload["architecture"] != arch:
        diff = {k: (payload["architecture"].get(k), v) for k, v in arch.items() if payload["architecture"].get(k) != v}
        raise ValueError(f"{path}: architecture differs from the source model: {diff}")
    plan = Plan.from_dict(payload["plan"])
    gates = ResidualGates(plan)
    gates.load_state_dict(payload["gate_state"])
    return gates, plan, payload


# ----------------------------------------------------------------------------
# Report
# ----------------------------------------------------------------------------

def recovery(nll: dict) -> float | None:
    """(NLL_naive - NLL_learned) / (NLL_naive - NLL_teacher); None when the denominator is not clearly positive.
    Not clamped: below 0 or above 1 is informative."""
    gap = nll["naive"] - nll["teacher"]
    if "learned" not in nll or gap <= 1e-6:
        return None
    return (nll["naive"] - nll["learned"]) / gap


def write_report(out: Path, results: dict) -> None:
    (out / "results.json").write_text(json.dumps(results, indent=2, default=str))
    test = results["test"]
    teacher_nll = test["teacher"]["nll"]
    lines = [f"# Depth compression: {results['source']['checkpoint']}", "",
             f"Plan: cutoff {results['plan']['cutoff']}, groups of {results['plan']['group_size']}, "
             f"{results['plan']['pattern']} block of each group kept; retained {results['plan']['retained']} "
             f"({len(results['plan']['retained'])} of {results['plan']['applied']} blocks).", "",
             f"Test set: {results['splits']['test']['windows']} windows, {results['splits']['test']['tokens']:,} "
             "tokens (validation split, disjoint from the validation windows used to select the gates).", "",
             "| arm | executed blocks | trainable | NLL (nats/token) | ΔNLL vs teacher | perplexity | KL from teacher |",
             "|---|---|---|---|---|---|---|"]
    for arm, r in test.items():
        lines.append(f"| {arm} | {r['executed_blocks']} | {r['trainable_parameters']} | {r['nll']:.4f} | "
                     f"{r['nll'] - teacher_nll:+.4f} | {r['perplexity']:.3f} | {r['kl']:.4f} |")
    rec = results.get("recovery")
    lines += ["", f"Recovery (NLL_naive − NLL_learned) / (NLL_naive − NLL_teacher): "
                  f"{'n/a' if rec is None else f'{rec:.3f}'} (not clamped)."]
    if "fit" in results:
        f = results["fit"]
        lines += ["", f"Gates: {f['steps']} Adam steps at lr {results['settings']['lr']}, "
                      f"{f['calibration_tokens_seen']:,} calibration tokens; selected step {f['best_step']} "
                      f"(validation KL {f['best_val_kl']:.5f}).",
                  f"Factors: attention {results['factors']['attention_stats']}, MLP {results['factors']['mlp_stats']}."]
    if "latency" in results:
        lines += ["", "Prefill latency (one forward over a fixed batch; not autoregressive decoding):", ""]
        lines += [f"- {arm}: median {r['median_ms']:.2f} ms (min {r['min_ms']:.2f}) on {r['device']}, batch "
                  f"{r['batch']}" for arm, r in results["latency"].items()]
    if "source_preservation" in results:
        sp = results["source_preservation"]
        lines += ["", f"Trained network after the run: parameters and buffers unchanged "
                      f"{sp['parameters_and_buffers_unchanged']} (sha256 {sp['network_fingerprint_after'][:12]}), "
                      f"teacher logits unchanged {sp['teacher_logits_unchanged']}; full path vs. all blocks with unit "
                      f"factors: max logit difference "
                      f"{results['full_model_check']['max_abs_logit_difference_all_blocks_unit_factors']}."]
    lines += ["", "Every arm stores the full checkpoint: the student skips blocks at run time, so the executed "
                  "parameter count is lower but the resident memory is not."]
    (out / "report.md").write_text("\n".join(lines) + "\n")


def write_plots(out: Path, results: dict) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: no plots")
        return
    test = results["test"]
    arms = list(test)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for ax, key, label in ((axes[0], "nll", "test NLL (nats/token)"), (axes[1], "kl", "KL from teacher (nats/token)")):
        ax.bar(arms, [test[a][key] for a in arms], color=["#555", "#c44", "#e90", "#27b"][:len(arms)])
        ax.set_ylabel(label)
        if key == "nll":
            ax.set_ylim(min(test[a]["nll"] for a in arms) * 0.95, max(test[a]["nll"] for a in arms) * 1.02)
    fig.tight_layout()
    fig.savefig(out / "arms.png", dpi=150)
    plt.close(fig)
    if "fit" not in results:
        return
    hist = results["fit"]["history"]
    fig, ax = plt.subplots(figsize=(5, 3.4))
    ax.plot([h["calibration_tokens"] for h in hist], [h["val_kl"] for h in hist], "o-", color="#27b")
    ax.annotate("step 0 = fixed correction", (0, hist[0]["val_kl"]), xytext=(6, 4), textcoords="offset points",
                fontsize=8)
    ax.set_xlabel("calibration tokens")
    ax.set_ylabel("validation KL from teacher")
    fig.tight_layout()
    fig.savefig(out / "val_kl.png", dpi=150)
    plt.close(fig)
    f = results["factors"]
    if f["blocks"]:
        fig, ax = plt.subplots(figsize=(6, 3.4))
        ax.plot(f["blocks"], f["attention"], "o-", label="attention g")
        ax.plot(f["blocks"], f["mlp"], "s-", label="MLP g")
        ax.plot(f["blocks"], f["correction"], "k--", lw=1, label="fixed q")
        ax.set_xlabel("original block index")
        ax.set_ylabel("factor g (multiplies s)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "factors.png", dpi=150)
        plt.close(fig)


# ----------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------

def full_model_check(source: Source, windows: Windows, device: torch.device) -> dict:
    """Full-model mode is the trained network: logits with no layers/factors equal the unwrapped forward (same call),
    and the all-blocks plan with unit factors equals it bitwise."""
    model = source.model
    x = windows.x[:4].to(device)
    with torch.no_grad():
        reference = model(x)
        all_unit = model(x, layers=list(range(len(model.applied_blocks()))),
                         branch_factors=[(1.0, 1.0)] * len(model.applied_blocks()))
    return {"max_abs_logit_difference_all_blocks_unit_factors": float((reference - all_unit).abs().max()),
            "identical": bool(torch.equal(reference, all_unit))}


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Depth compression with learned residual factors (frozen backbone).")
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, help="a full checkpoint directory (default: the run's latest)")
    p.add_argument("--manifest", help="dataset manifest (default: the run's own, checked against its sha256)")
    p.add_argument("--allow-manifest-mismatch", action="store_true")
    p.add_argument("--mode", choices=["baseline", "fit", "evaluate", "check"], default="fit",
                   help="baseline: teacher/naive/fixed on test; fit: fit gates, then all four arms; evaluate: a "
                        "saved gate artifact (--gates); check: full-model invariance")
    p.add_argument("--gates", type=Path, help="gate artifact directory (mode evaluate / check)")
    p.add_argument("--cutoff", type=int, default=0, help="blocks [0, cutoff) kept intact (default 0: a default, "
                                                         "not a reproduction of an earlier experiment)")
    p.add_argument("--group-size", type=int, default=2)
    p.add_argument("--pattern", choices=["first", "last"], default="first")
    p.add_argument("--calib-tokens", type=int, default=65536, help="calibration budget (training split)")
    p.add_argument("--val-sequences", type=int, default=16, help="validation windows (gate selection)")
    p.add_argument("--test-sequences", type=int, default=32, help="test windows (final comparison)")
    p.add_argument("--microbatch", type=int, default=8)
    p.add_argument("--accumulation", type=int, default=1)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--ce-weight", type=float, default=0.0)
    p.add_argument("--max-steps", type=int, help="stop after this many optimizer steps (smoke runs)")
    p.add_argument("--latency", action="store_true", help="also time a prefill forward of each arm")
    p.add_argument("--seed", type=int, default=1234, help="calibration window order")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, help="default: <run-dir>/compression/<plan>")
    args = p.parse_args(argv)

    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    source = load_source(args.run_dir, args.checkpoint, args.manifest, args.device, args.allow_manifest_mismatch)
    model, T = source.model, source.cfg.model.context_length
    if args.gates:
        gates, plan, _ = load_artifact(args.gates, source)
    else:
        plan = make_plan(len(model.applied_blocks()), args.cutoff, args.group_size, args.pattern)
        gates = ResidualGates(plan)
    gates.to(device)
    # One folder per mode, so that a later baseline or evaluate run never overwrites a fit's results.
    out = args.out or (Path(args.run_dir) / "compression" / f"cut{plan.cutoff}_g{plan.group_size}_{plan.pattern}"
                       / args.mode)
    val, test = heldout_windows(source.manifest, T, args.val_sequences, args.test_sequences)
    print(f"source {source.checkpoint_dir} (sha256 {source.sha256[:12]}), {architecture(model, source.cfg)}")
    print(f"plan: retained {plan.layers} of {plan.applied}; corrections {plan.corrections()}")
    fingerprint_before = network_fingerprint(model)
    with torch.no_grad():
        teacher_before = model(test.x[:2].to(device))

    if args.mode == "check":
        result = {**full_model_check(source, test, device), "network_fingerprint": fingerprint_before}
        print(json.dumps(result, indent=2))
        return
    out.mkdir(parents=True, exist_ok=True)
    results = {"source": source.identity(), "architecture": architecture(model, source.cfg), "plan": plan.to_dict(),
               "splits": {"validation": val.identity(), "test": test.identity()}, "seed": args.seed,
               "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
               "code": ckpt.code_identity()}
    arms = ("teacher", "naive", "fixed")
    if args.mode == "fit":
        settings = FitSettings(args.lr, args.microbatch, args.accumulation, args.epochs, args.eval_every,
                               args.ce_weight)
        calib = calibration_windows(source.manifest, T, max(1, args.calib_tokens // T), args.seed)
        if args.max_steps:
            keep = args.max_steps * args.microbatch * args.accumulation
            calib = Windows(calib.x[:keep], calib.y[:keep], calib.split, calib.ids[:keep], calib.note)
        results["splits"]["calibration"] = calib.identity()
        results["settings"] = asdict(settings)
        fit_result = fit(model, plan, gates, calib, val, settings, device)
        save_artifact(out / "gates", gates, plan, source, settings, fit_result, results["splits"], args.seed)
        results["fit"] = {k: v for k, v in fit_result.items() if k not in ("optimizer", "final_state")}
        arms = ARMS
    elif args.mode == "evaluate":
        if not args.gates:
            raise SystemExit("--mode evaluate needs --gates")
        arms = ARMS
    t0 = time.perf_counter()
    results["test"] = evaluate(model, plan, test, args.microbatch, device, gates if "learned" in arms else None, arms)
    _sync(device)
    results["test_evaluation_s"] = time.perf_counter() - t0
    if "learned" in arms:
        results["factors"] = gates.summary()
        results["recovery"] = recovery({a: r["nll"] for a, r in results["test"].items()})
    if args.latency:
        results["latency"] = {a: prefill_latency(model, plan, a, test.x[:args.microbatch], device,
                                                  gates if a == "learned" else None) for a in arms}
    results["full_model_check"] = full_model_check(source, test, device)
    with torch.no_grad():
        teacher_after = model(test.x[:2].to(device))
    fingerprint_after = network_fingerprint(model)
    results["source_preservation"] = {"network_fingerprint_before": fingerprint_before,
                                      "network_fingerprint_after": fingerprint_after,
                                      "parameters_and_buffers_unchanged": fingerprint_before == fingerprint_after,
                                      "teacher_logits_unchanged": bool(torch.equal(teacher_before, teacher_after))}
    if not (fingerprint_before == fingerprint_after and torch.equal(teacher_before, teacher_after)):
        raise RuntimeError(f"the trained network changed during the run: {results['source_preservation']}")
    write_report(out, results)
    write_plots(out, results)
    print((out / "report.md").read_text())


if __name__ == "__main__":
    main()
