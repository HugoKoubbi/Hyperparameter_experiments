"""Monte-Carlo over initialization seeds of the residual stream at initialization (no training).

For each depth L and init seed s, the network is drawn exactly as `train.build` draws it (CPU generator seeded
with s, one draw per tensor in name order), then evaluated on fixed validation windows for every alpha. Only the
branch multiplier (m_L ** -alpha) depends on alpha at initialization, so one draw serves all alphas and the alpha
comparison is paired.

Observables per (alpha, L, seed), with h_0 the embedding output and h_l the residual stream after block l:
  inc_<t>     rms(h_{tL} - h_0) / rms(h_0) at normalised depth t in FRACTIONS: the accumulated random increment.
              Independent zero-mean block increments predict mean inc ~ L^(0.5 - alpha) (protocol H3).
  proj        mean over tokens of <u, h_L - h_0> / rms(h_0) for a fixed unit vector u (same for every seed and
              depth): a signed, linear observable of the random path; E = 0, sd ~ L^(0.5 - alpha).
  token_cos   mean pairwise cosine between the tokens of a window in h_L (non-linear functional).
  loss        cross-entropy of the initial logits.
Expectations of these converge in L (weak convergence; the weak-error result predicts O(1/L) for alpha = 0.5);
`summarise` estimates them with seed confidence intervals, depth-to-depth paired differences and exponents.
"""

from __future__ import annotations

import copy

import torch

from .config import from_dict, validate
from .mc import loglog_slope, mean_ci, paired_difference
from .model import build_model, lm_loss
from .parameterization import init_parameters, scaling_for

FRACTIONS = (0.25, 0.5, 0.75, 1.0)
OBSERVABLES = tuple(f"inc_{t:g}" for t in FRACTIONS) + ("proj", "token_cos", "loss")
DIRECTION_SEED = 20261107  # the fixed direction u; independent of every init seed


def _rms(x: torch.Tensor) -> float:
    return float(x.double().pow(2).mean().sqrt())


def _token_cos(h: torch.Tensor) -> float:
    unit = torch.nn.functional.normalize(h.double(), dim=-1)  # (B, T, W)
    t = unit.shape[1]
    s = unit.sum(dim=1)  # sum of unit vectors per window
    pair_sum = (s * s).sum(dim=-1) - t  # sum over i != j of cos(h_i, h_j)
    return float((pair_sum / (t * (t - 1))).mean())


def draw(raw: dict, depth: int, seed: int):
    """The initial network of the run whose config is `raw` with this depth and init seed."""
    raw = copy.deepcopy(raw)
    raw["model"]["depth"] = depth
    raw["train"]["seed"] = seed
    cfg = from_dict(raw)
    validate(cfg)
    torch.manual_seed(seed)  # as train.build
    scaling = scaling_for(cfg)
    model = build_model(cfg.model, scaling)
    init_parameters(model, scaling)
    return cfg, model


@torch.no_grad()
def sample(raw: dict, depths, alphas, seeds, x: torch.Tensor, y: torch.Tensor, device: str = "cpu",
           progress=None) -> list[dict]:
    """One row per (alpha, depth, seed). `raw` is an alpha_family config; its depth, seed and alpha are replaced."""
    x, y = x.to(device), y.to(device)
    width = raw["model"]["d_model"]
    u = torch.randn(width, generator=torch.Generator().manual_seed(DIRECTION_SEED), dtype=torch.float64)
    u = (u / u.norm()).to(device)
    rows = []
    for depth in depths:
        marks = {max(1, round(t * depth)): t for t in FRACTIONS}
        for seed in seeds:
            cfg, model = draw(raw, depth, seed)
            model.to(device).eval()
            blocks = model.applied_blocks()
            h0 = model.embedding(x)
            r0 = _rms(h0)
            for alpha in alphas:
                c = copy.deepcopy(cfg)
                c.param.alpha = alpha
                validate(c)
                s = scaling_for(c)
                for _, block in blocks:
                    block.branch_multiplier = s.residual_multiplier
                h = h0
                row = {"alpha": alpha, "depth": depth, "seed": seed, "m_L": s.m_L,
                       "branch_multiplier": s.residual_multiplier}
                for i, (prefix, block) in enumerate(blocks, start=1):
                    h = block(h, None, prefix)
                    if i in marks:
                        row[f"inc_{marks[i]:g}"] = _rms(h - h0) / r0
                d = (h - h0).double()
                row["proj"] = float((d @ u).mean()) / r0
                row["token_cos"] = _token_cos(h)
                logits = model.readout(model.final_norm(h)) * model.readout_multiplier
                row["loss"] = float(lm_loss(logits.float(), y))
                rows.append(row)
            del model
            if progress is not None:
                progress(depth, seed)
    return rows


def summarise(rows: list[dict]) -> dict:
    """Seed means with 95% CIs, paired depth differences (L vs next L, same seeds) and log-log exponents."""
    alphas = sorted({r["alpha"] for r in rows})
    depths = sorted({r["depth"] for r in rows})
    by = {(r["alpha"], r["depth"]): {} for r in rows}
    for r in rows:
        by[(r["alpha"], r["depth"])][r["seed"]] = r
    out = {"alphas": alphas, "depths": depths, "n_seeds": len({r["seed"] for r in rows}), "cells": [],
           "differences": [], "exponents": []}
    for a in alphas:
        for L in depths:
            cell = {"alpha": a, "depth": L}
            for k in OBSERVABLES:
                cell[k] = mean_ci([r[k] for r in by[(a, L)].values()])
            out["cells"].append(cell)
        for L, L2 in zip(depths, depths[1:]):
            diff = {"alpha": a, "depth": L, "next_depth": L2}
            for k in OBSERVABLES:
                diff[k] = paired_difference({s: r[k] for s, r in by[(a, L)].items()},
                                            {s: r[k] for s, r in by[(a, L2)].items()})
            out["differences"].append(diff)
        for k, stat in (("inc_1", "mean"), ("proj", "sd")):
            fit = loglog_slope({L: {s: r[k] for s, r in by[(a, L)].items()} for L in depths}, stat=stat)
            out["exponents"].append({"alpha": a, "observable": k, "stat": stat, "predicted": 0.5 - a, **fit})
    return out


def format_summary(summary: dict, header: str = "") -> str:
    def ci(c):
        if c["mean"] is None:
            return "-"
        if c["se"] is None:
            return f"{c['mean']:.4g}"
        return f"{c['mean']:.4g} ± {c['hi'] - c['mean']:.2g}"

    lines = [header] if header else []
    lines += [f"Monte-Carlo over {summary['n_seeds']} init seeds per (alpha, depth); ± = 95% Student-t half-width.", ""]
    keys = ("inc_0.5", "inc_1", "proj", "token_cos", "loss")
    lines.append("| alpha | L | " + " | ".join(f"E[{k}]" for k in keys) + " | sd(proj) |")
    lines.append("|---|---|" + "---|" * (len(keys) + 1))
    for c in summary["cells"]:
        sd = "-" if c["proj"]["sd"] is None else f"{c['proj']['sd']:.4g}"
        lines.append(f"| {c['alpha']:g} | {c['depth']} | " + " | ".join(ci(c[k]) for k in keys) + f" | {sd} |")
    lines += ["", "Exponents p in stat ~ L^p (95% seed-bootstrap interval) vs the independent-increment prediction 0.5 - alpha:", ""]
    lines.append("| alpha | observable | p | 95% interval | predicted |")
    lines.append("|---|---|---|---|---|")
    for e in summary["exponents"]:
        p = "-" if e["slope"] is None else f"{e['slope']:.3f}"
        iv = "-" if e["lo"] is None else f"[{e['lo']:.3f}, {e['hi']:.3f}]"
        lines.append(f"| {e['alpha']:g} | {e['stat']}({e['observable']}) | {p} | {iv} | {e['predicted']:.2f} |")
    lines += ["", "Weak convergence: paired E[f(L) - f(next L)] over the same seeds (± 95%); it should shrink as L grows:", ""]
    lines.append("| alpha | L -> next | " + " | ".join(f"Δ{k}" for k in ("inc_1", "token_cos", "loss")) + " |")
    lines.append("|---|---|---|---|---|")
    for d in summary["differences"]:
        lines.append(f"| {d['alpha']:g} | {d['depth']} -> {d['next_depth']} | "
                     + " | ".join(ci(d[k]) for k in ("inc_1", "token_cos", "loss")) + " |")
    return "\n".join(lines)


def format_grid(summaries: dict, header: str = "") -> str:
    """Cross-cell tables for a width x head_dim grid: summaries = {"W<width>_h<head_dim>": summarise(...)}."""
    lines = [header] if header else []
    first = next(iter(summaries.values()))
    alphas, depths = first["alphas"], first["depths"]
    lines.append(f"{first['n_seeds']} init seeds per cell. Same seeds in every cell: at a fixed width the weights are "
                 "identical across head_dim, so head_dim comparisons are paired.\n")

    def cell(summary, a, L, key, stat):
        c = next(c for c in summary["cells"] if c["alpha"] == a and c["depth"] == L)[key]
        return "-" if c[stat] is None else f"{c[stat]:.4g}"

    for key, stat, title in (("proj", "sd", "seed sd of proj (signed random-path readout)"),
                             ("inc_1", "mean", "E[inc_1] = mean of rms(h_L - h_0) / rms(h_0)"),
                             ("token_cos", "sd", "seed sd of the token cosine")):
        for a in alphas:
            lines += [f"### {title}, alpha = {a:g}", "",
                      "| width | d_head | heads | " + " | ".join(f"L = {L}" for L in depths) + " |",
                      "|---|---|---|" + "---|" * len(depths)]
            for label, summ in summaries.items():
                w, h = (int(x[1:]) for x in label.split("_"))
                lines.append(f"| {w} | {h} | {w // h} | " + " | ".join(cell(summ, a, L, key, stat) for L in depths) + " |")
            lines.append("")
    lines += ["### Depth exponent of sd(proj) per cell (95% seed bootstrap; prediction 0.5 - alpha)", "",
              "| width | d_head | " + " | ".join(f"alpha = {a:g}" for a in alphas) + " |", "|---|---|" + "---|" * len(alphas)]
    for label, summ in summaries.items():
        w, h = (int(x[1:]) for x in label.split("_"))
        row = []
        for a in alphas:
            e = next(e for e in summ["exponents"] if e["alpha"] == a and e["observable"] == "proj")
            row.append("-" if e["slope"] is None else f"{e['slope']:+.3f} [{e['lo']:+.2f}, {e['hi']:+.2f}]")
        lines.append(f"| {w} | {h} | " + " | ".join(row) + " |")
    return "\n".join(lines)
