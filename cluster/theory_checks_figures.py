"""Figures for cluster/theory_checks_analysis.py (theory checks at the end of training)."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np

import seed_transfer_analysis as sta
import seed_transfer_stage_s as S

ALPHA_COLOR = {0.5: sta.ALPHA_COLOR[0.5], 0.75: sta.ALPHA_COLOR[0.75], 1.0: sta.ALPHA_COLOR[1.0]}


def _save(fig, out: Path, stem: str) -> list[Path]:
    paths = []
    for ext in ("png", "pdf"):
        p = out / f"{stem}.{ext}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        paths.append(p)
    return paths


def figure_depth(rows: list[dict], out: Path) -> list[Path]:
    """Stage A (width 256, 4 heads), LR x1: four statistics against depth, per alpha, log-log; dots are single runs."""
    plt = S._plt()
    panels = (("drift", "relative displacement of hidden weights\n|W_end − W_0| / |W_0| (median over matrices)"),
              ("feat", "change of the final residual stream\n|h_end − h_0| / |h_0|"),
              ("kern", "per-block kernel change\n|J_end v − J_0 v| / |J_0 v| (median over blocks)"),
              ("lin", "per-block linearization error\n(median over blocks)"))
    fig, axes = plt.subplots(1, 4, figsize=(12.4, 3.4))
    sub = [r for r in rows if r["stage"] == "stage_a" and abs(r["mult"] - 1.0) < 1e-6]
    for ax, (key, title) in zip(axes, panels):
        for a in (0.5, 0.75, 1.0):
            pts = [r for r in sub if r["alpha"] == a or (r["depth"] == 8)]
            by = defaultdict(list)
            for r in pts:
                by[r["depth"]].append(r[key])
            Ls = sorted(by)
            ax.plot([L for L in Ls for _ in by[L]], [v for L in Ls for v in by[L]], "o", ms=2.5, alpha=0.35,
                    color=ALPHA_COLOR[a], markeredgewidth=0)
            ax.plot(Ls, [np.exp(np.mean(np.log(by[L]))) for L in Ls], "-o", lw=1.6, ms=4, color=ALPHA_COLOR[a],
                    label=f"α = {a:g}")
        if key == "drift":  # reference slopes from the depth scaling of the hidden LR, m_L^(alpha - 1)
            for a, ls in ((0.5, ":"), (1.0, "--")):
                ref = np.exp(np.mean(np.log([r["drift"] for r in sub if r["depth"] == 8])))
                Ls = np.array(sorted({r["depth"] for r in sub}))
                ax.plot(Ls, ref * (Ls / 8) ** (a - 1), ls, color=sta.MUTED, lw=1,
                        label=f"slope {a - 1:+.1f} (predicted, α = {a:g})")
        ax.set_xscale("log", base=2)
        if key != "lin":
            ax.set_yscale("log")
            ticks = {"drift": [1.5, 2, 3, 4, 5], "feat": [20, 30, 50, 100], "kern": [10, 20, 30, 50]}[key]
            ax.set_yticks(ticks)
            ax.set_yticklabels([f"{t:g}" for t in ticks])
        depths = sorted({r["depth"] for r in sub})
        ax.set_xticks(depths)
        ax.set_xticklabels([str(L) for L in depths])
        ax.minorticks_off()
        ax.grid(True, color=sta.GRID, linewidth=0.6)
        ax.set_title(title, fontsize=8)
        ax.set_xlabel("depth L")
    axes[0].legend(frameon=False, fontsize=6.5)
    fig.tight_layout()
    paths = _save(fig, out, "figT1_depth_scaling")
    plt.close(fig)
    return paths


def figure_regroup(rows: list[dict], out: Path) -> list[Path]:
    """Sub-network error against sub-network depth L', at initialization and at the end, for the deepest runs."""
    plt = S._plt()
    cases = (("stage_a", 16, 256, "Stage A, width 256, L = 16"), ("var", 16, 512, "var, width 512, L = 16"),
             ("scale", 32, 512, "scale, width 512, L = 32"))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), sharey=True)
    colors = {"stage_a": "#86b6ef", "var": "#2a78d6", "scale": "#0d366b"}
    for ax, tag in zip(axes, ("init", "end")):
        for stage, L, W, lab in cases:
            for a, ls in ((0.5, "-"), (1.0, "--")):
                rs = [r for r in rows if r["stage"] == stage and r["depth"] == L and r["width"] == W and r["alpha"] == a
                      and r["head_dim"] == 64]
                if not rs:
                    continue
                by = defaultdict(list)
                for r in rs:
                    for d, e, _ in r[f"regroup_{tag}"]:
                        by[d].append(e)
                ds = sorted(by)
                ax.plot(ds, [np.median(by[d]) for d in ds], ls, marker="o", ms=4, lw=1.4, color=colors[stage],
                        label=f"{lab}, α = {a:g}")
        ds = np.array([1, 2, 4, 8, 16])
        ax.plot(ds, 0.3 * (ds / 16) ** -0.5, ":", color=sta.MUTED, lw=1, label="slope −½ (NSF, pathwise)")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([1, 2, 4, 8, 16])
        ax.set_xticklabels(["1", "2", "4", "8", "16"])
        ax.minorticks_off()
        ax.grid(True, color=sta.GRID, linewidth=0.6)
        ax.set_xlabel("sub-network depth L′ (groups of L / L′ blocks in parallel)")
        ax.set_title("at initialization" if tag == "init" else "end of training", fontsize=9)
    axes[0].set_ylabel("relative error of the final stream\n(median over runs)")
    axes[1].legend(frameon=False, fontsize=6.5, loc="lower left")
    fig.tight_layout()
    paths = _save(fig, out, "figT2_subnetworks")
    plt.close(fig)
    return paths


def figures(rows: list[dict], res: dict, out: Path) -> list[Path]:
    return figure_depth(rows, out) + figure_regroup(rows, out)
