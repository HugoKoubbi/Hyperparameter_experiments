"""Probe report: coordinate RMS and drift from a reference state on a fixed probe set.

Runs offline from saved weights, so it cannot touch training RNG or the data cursor.
For every traced activation z and every parameter tensor theta, it reports RMS at the
reference and target, the absolute drift RMS(z_t - z_0), and the drift relative to
RMS(z_0) + FLOOR. Both are kept because normalization can hide amplitude changes.
These are empirical proxies (brief Sec. 9 A/B), not the feature-diversity statistic of [S2].
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import torch

from . import checkpoint as ckpt
from .init_state import load_init
from .config import RunConfig, from_dict, validate
from .data import fixed_windows
from .model import Transformer, build_model
from .parameterization import role_of, scaling_for

FLOOR = 1e-12


def _rms(t: torch.Tensor) -> float:
    return t.double().pow(2).mean().sqrt().item()


def _model(cfg: RunConfig, state: dict) -> Transformer:
    model = build_model(cfg.model, scaling_for(cfg))
    model.load_state_dict(state, strict=True)
    return model.eval()


def _drift(z0: torch.Tensor, zt: torch.Tensor) -> dict:
    d = _rms(zt - z0)
    return {"rms_ref": _rms(z0), "rms_target": _rms(zt), "drift_rms": d, "drift_rel": d / (_rms(z0) + FLOOR)}


SINK = ".attn.attn_sink"
LOGITS = ".attn.attn_logits"


class _SinkTrace(dict):
    """A trace that keeps only the attention-sink and attention-logit statistics, so a full-size forward stays cheap."""

    def __setitem__(self, key, value):
        if key.endswith(SINK) or key.endswith(LOGITS):
            super().__setitem__(key, value)


@torch.no_grad()
def attention_sinks(model: torch.nn.Module, cfg: RunConfig) -> dict:
    """First-token attention per block on the fixed probe windows (Qiu et al. 2025's attention-sink measure).

    `attn_sink/<block>` is the mean over heads, probe sequences and query positions t >= 1 of the
    attention probability on position 0; `attn_sink` averages the blocks. Also, per block, the attention logits
    (model.attention_logit_stats): `attn_logit_max/<block>` the largest |q.k * scale| over heads and causal pairs,
    `attn_logit_std/<block>` their sd (mean over heads), `attn_entropy/<block>` the mean attention entropy (nats);
    `attn_logit_max` is the largest over blocks, `attn_entropy` the mean. Uses no RNG.
    """
    length = min(cfg.data.probe_length, cfg.model.context_length)
    x, _, _ = fixed_windows(cfg.data.manifest, "val", cfg.data.probe_sequences, length)
    trace = _SinkTrace()
    model(x.to(next(model.parameters()).device), trace)
    per_block = {f"attn_sink/{key.removesuffix(SINK)}": value.mean().item() for key, value in trace.items()
                 if key.endswith(SINK)}
    logits = {key.removesuffix(LOGITS): value for key, value in trace.items() if key.endswith(LOGITS)}
    out = {"attn_sink": sum(per_block.values()) / len(per_block), **per_block}
    if logits:
        out["attn_logit_max"] = max(v[:, 0].max().item() for v in logits.values())
        out["attn_entropy"] = sum(v[:, 2].mean().item() for v in logits.values()) / len(logits)
        for b, v in logits.items():
            out[f"attn_logit_max/{b}"] = v[:, 0].max().item()
            out[f"attn_logit_std/{b}"] = v[:, 1].mean().item()
            out[f"attn_entropy/{b}"] = v[:, 2].mean().item()
    return out


@torch.no_grad()
def probe_report(run_dir: Path, target: Path | None = None, reference: str = "init") -> dict:
    run_dir = Path(run_dir)
    target = target or ckpt.latest_full(run_dir)
    tgt = ckpt.load(target, "full")
    ref = load_init(run_dir) if reference == "init" else ckpt.load(run_dir / "snapshots" / reference, "weights")
    cfg = from_dict(tgt["config"])
    validate(cfg)
    if ref["config_hash"] != tgt["config_hash"]:
        raise ValueError("reference and target come from different configurations")

    length = min(cfg.data.probe_length, cfg.model.context_length)
    x, _, window_ids = fixed_windows(cfg.data.manifest, "val", cfg.data.probe_sequences, length)
    trace0, trace_t = {}, {}
    _model(cfg, ref["model"])(x, trace0)
    _model(cfg, tgt["model"])(x, trace_t)

    depth = cfg.model.depth
    applied = depth * cfg.model.loop_count  # relative depth is the position in the unrolled stack
    activations, sinks = [], []
    for key in trace0:
        match = re.match(r"(?:loop(\d+)\.)?block(\d+)\.", key)
        loop = int(match.group(1)) if match and match.group(1) else None
        block = int(match.group(2)) if match else None
        position = None if block is None else (loop or 0) * depth + block
        rel_depth = None if position is None else (position / (applied - 1) if applied > 1 else 0.0)
        where = {"name": key, "loop": loop, "block": block, "relative_depth": rel_depth}
        if key.endswith(LOGITS):  # summary statistics, not an activation
            continue
        if key.endswith(SINK):  # per-head probabilities, not an activation: reported as values, not drift
            sinks.append({**where, "ref": trace0[key].mean().item(), "target": trace_t[key].mean().item(),
                          "target_per_head": trace_t[key].tolist()})
        else:
            activations.append({**where, **_drift(trace0[key], trace_t[key])})

    parameters = [
        {"name": name, "role": role_of(name), **_drift(ref["model"][name], tgt["model"][name])}
        for name in ref["model"]
    ]
    report = {
        "run_id": tgt["run_id"],
        "reference": reference,
        "target": str(target),
        "target_step": tgt["step"],
        "target_tokens": tgt["tokens"],
        "probe_set": {"split": "val", "window_ids": window_ids, "length": length, "rule": "first non-overlapping windows"},
        "scaling": {k: tgt["param_report"][k] for k in ("preset", "alpha", "m_w", "m_L", "residual_multiplier", "readout_multiplier", "attn_scale")},
        "floor": FLOOR,
        "activations": activations,
        "attention_sinks": sinks,
        "parameters": parameters,
    }
    out = run_dir / "probes"
    out.mkdir(exist_ok=True)
    stem = f"probe_step_{tgt['step']:08d}_vs_{reference}"
    (out / f"{stem}.json").write_text(json.dumps(report, indent=2))
    (out / f"{stem}.md").write_text(format_probe(report))
    return report


def format_probe(r: dict) -> str:
    s = r["scaling"]
    lines = [
        f"# Probe report: step {r['target_step']} ({r['target_tokens']:,} tokens) vs {r['reference']}",
        "",
        f"preset={s['preset']} alpha={s['alpha']} m_w={s['m_w']:g} m_L={s['m_L']:g} "
        f"branch x{s['residual_multiplier']:g} readout x{s['readout_multiplier']:g} attn_scale={s['attn_scale']:g}",
        f"probe set: {len(r['probe_set']['window_ids'])} x {r['probe_set']['length']} tokens from val ({r['probe_set']['rule']})",
        "",
        "## Activations",
        "",
        "| name | rel. depth | RMS ref | RMS target | drift RMS | drift / RMS ref |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for a in r["activations"]:
        depth = "" if a["relative_depth"] is None else f"{a['relative_depth']:.2f}"
        lines.append(f"| {a['name']} | {depth} | {a['rms_ref']:.4g} | {a['rms_target']:.4g} | {a['drift_rms']:.4g} | {a['drift_rel']:.4g} |")
    lines += ["", "## Attention sinks", "",
              "Mean attention probability on position 0 (queries t >= 1, all heads); max over heads at the target.", "",
              "| block | rel. depth | ref | target | max head (target) |", "|---|---:|---:|---:|---:|"]
    for s in r["attention_sinks"]:
        depth = "" if s["relative_depth"] is None else f"{s['relative_depth']:.2f}"
        lines.append(f"| {s['name'].removesuffix(SINK)} | {depth} | {s['ref']:.3f} | {s['target']:.3f} | {max(s['target_per_head']):.3f} |")
    lines += ["", "## Parameters", "", "| name | role | RMS ref | drift RMS | drift / RMS ref |", "|---|---|---:|---:|---:|"]
    for p in r["parameters"]:
        lines.append(f"| {p['name']} | {p['role']} | {p['rms_ref']:.4g} | {p['drift_rms']:.4g} | {p['drift_rel']:.4g} |")
    return "\n".join(lines) + "\n"
