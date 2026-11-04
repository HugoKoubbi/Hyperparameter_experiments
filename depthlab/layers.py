"""Residual-stream norms and per-layer contributions, as in Transformers_experiments/Norm_evolution.

For every applied block l with input residual h_l, attention update a_l and MLP update m_l (after the branch
multiplier, so h_{l+1} = h_l + a_l + m_l), on every token of the fixed probe windows:

- activations: ||h_l|| (pre_attn, input of the first norm), ||h_l + a_l|| (pre_mlp) and the input of the final
  norm (pre_final); summarized by median, mean, p05 and p95 over tokens (prenorm-probe `l2_vs_depth`);
- Figure 2 of Csordas, Manning and Potts (NeurIPS 2025), mean over tokens (prenorm-probe `contributions/`):
  (a) ||a_l||/||h_l||, ||m_l||/||h_l + a_l||, ||a_l + m_l||/||h_l||;
  (b) cos(a_l, h_l), cos(m_l, h_l + a_l), cos(a_l + m_l, h_l).

Computed for the latest checkpoint and the init snapshot (same probe windows), so trained and untrained networks
compare directly. Cosines come from the vectors, not from norms. Runs offline on saved weights.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import checkpoint as ckpt
from .config import from_dict, validate
from .data import fixed_windows
from .probe import _model

SERIES = ("rel_attn", "rel_mlp", "rel_both", "cos_attn", "cos_mlp", "cos_both")


class _ResidualTrace(dict):
    """Reduces each block's residual and updates to per-token norms and cosines as the forward records them."""

    def __init__(self):
        super().__init__()
        self.blocks: dict[str, dict[str, torch.Tensor]] = {}
        self.final = None
        self._h = self._ha = self._a = None

    def __setitem__(self, key, value):
        prefix, _, name = key.rpartition(".")
        if name == "resid_in":
            self._h = value.float()
        elif name == "attn_branch_scaled":
            self._a = value.float()
            self._ha = self._h + self._a
        elif name == "mlp_branch_scaled":
            h, a, m, ha = self._h, self._a, value.float(), self._ha
            b = a + m
            self.blocks[prefix] = {
                "h": h.norm(dim=-1), "ha": ha.norm(dim=-1), "a": a.norm(dim=-1), "m": m.norm(dim=-1),
                "b": b.norm(dim=-1),
                "cos_attn": F.cosine_similarity(a, h, dim=-1), "cos_mlp": F.cosine_similarity(m, ha, dim=-1),
                "cos_both": F.cosine_similarity(b, h, dim=-1),
            }
        elif key == "resid_final":
            self.final = value.float().norm(dim=-1)


def _quantiles(v: np.ndarray) -> dict:
    return {"median": float(np.median(v)), "mean": float(v.mean()), "p05": float(np.quantile(v, 0.05)),
            "p95": float(np.quantile(v, 0.95))}


@torch.no_grad()
def residual_statistics(model: torch.nn.Module, x: torch.Tensor, chunk: int = 4) -> dict:
    """Per-block activation quantiles and Figure 2 means over all tokens of x (B, T)."""
    per_block: dict[str, dict[str, list]] = {}
    finals = []
    device = next(model.parameters()).device
    for i in range(0, x.shape[0], chunk):
        trace = _ResidualTrace()
        model(x[i : i + chunk].to(device), trace)
        for prefix, values in trace.blocks.items():
            for name, v in values.items():
                per_block.setdefault(prefix, {}).setdefault(name, []).append(v.flatten().cpu().double().numpy())
        finals.append(trace.final.flatten().cpu().double().numpy())
    blocks = []
    for prefix, values in per_block.items():
        v = {name: np.concatenate(parts) for name, parts in values.items()}
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = {"rel_attn": v["a"] / v["h"], "rel_mlp": v["m"] / v["ha"], "rel_both": v["b"] / v["h"]}
        blocks.append({
            "name": prefix,
            "pre_attn": _quantiles(v["h"]), "pre_mlp": _quantiles(v["ha"]),
            **{k: float(np.nanmean(r)) for k, r in rel.items()},
            **{k: float(np.nanmean(v[k])) for k in ("cos_attn", "cos_mlp", "cos_both")},
        })
    return {"blocks": blocks, "pre_final": _quantiles(np.concatenate(finals)), "tokens": int(x.numel())}


@torch.no_grad()
def layers_report(run_dir: Path, device: str = "cpu") -> dict:
    run_dir = Path(run_dir)
    target = ckpt.latest_full(run_dir)
    tgt = ckpt.load(target, "full")
    init = ckpt.load(run_dir / "snapshots" / "init", "weights")
    cfg = from_dict(tgt["config"])
    validate(cfg)
    length = min(cfg.data.probe_length, cfg.model.context_length)
    x, _, window_ids = fixed_windows(cfg.data.manifest, "val", cfg.data.probe_sequences, length)
    report = {
        "run_id": tgt["run_id"], "target": str(target), "step": tgt["step"], "tokens": tgt["tokens"],
        "preset": tgt["param_report"]["preset"], "alpha": tgt["param_report"]["alpha"],
        "residual_multiplier": tgt["param_report"]["residual_multiplier"],
        "width": cfg.model.width, "depth": cfg.model.depth, "loop_count": cfg.model.loop_count,
        "name": cfg.logging.name or run_dir.name,
        "probe_set": {"split": "val", "window_ids": window_ids, "length": length},
        "trained": residual_statistics(_model(cfg, tgt["model"]).to(device), x),
        "init": residual_statistics(_model(cfg, init["model"]).to(device), x),
    }
    out = run_dir / "analysis"
    out.mkdir(exist_ok=True)
    (out / f"layers_step_{tgt['step']:08d}.json").write_text(json.dumps(report, indent=2))
    return report


def format_layers(r: dict) -> str:
    lines = [f"# Layer effects: {r['name']} step {r['step']} ({r['tokens']:,} tokens), preset {r['preset']}", "",
             "| block | ||h|| median (init) | ||h|| median | ||a+m||/||h|| (init) | ||a+m||/||h|| | cos(a+m, h) (init) | cos(a+m, h) |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for b0, b in zip(r["init"]["blocks"], r["trained"]["blocks"]):
        lines.append(f"| {b['name']} | {b0['pre_attn']['median']:.3g} | {b['pre_attn']['median']:.3g} | "
                     f"{b0['rel_both']:.3f} | {b['rel_both']:.3f} | {b0['cos_both']:+.3f} | {b['cos_both']:+.3f} |")
    f0, f = r["init"]["pre_final"], r["trained"]["pre_final"]
    lines.append(f"| final norm input | {f0['median']:.3g} | {f['median']:.3g} | | | | |")
    return "\n".join(lines) + "\n"
