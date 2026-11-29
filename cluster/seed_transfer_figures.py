"""LR transfer across depth, seed by seed, for the Ceremade seed arms of recipe 2 (29 Nov.).

One figure per seed (house style, cluster/transfer_style.py): final validation loss against eta_base, one curve per
depth, alpha = 1/2 and alpha = 1, and that seed's optimum against depth. A6000 (bf16), depths 8-64, seeds 0-3. The P4
arm (depths 4-8) is left out: one octave of depth is too short to read a transfer (user, 29 Nov.).
Row 2 of every figure (and population.pdf alone): the mean over the seeds per depth, with the +-1 sd band over the
seeds shaded, the least-squares parabola through the mean curve (all 6 LRs, dashed) and its vertex (x); right, that
vertex against depth with a 68% seed-bootstrap interval (optimistic with 4 seeds), next to the local fit on the median
curve. Row 2 shares row 1's loss axis, so the seed can be read against the mean.

The curve of each depth is the linear interpolation, in log(eta), between that seed's 6 points. Two optima on it:
  x  grid: the lowest grid point (the minimum of the interpolation). No bias, but one run decides and the resolution is
     half an octave, the grid step: near the optimum the loss changes by 0.006-0.014 nats per half octave, the size of
     one run's noise, so it jumps between neighbouring LRs.
  <> local: the vertex of the least-squares parabola through the points within +-1 octave of the lowest point (3-5
     points), runs with a loss spike left out (drawn: thin dashed arc over that window). It averages several runs like
     the window fit of hp_transfer_analysis, and a divergence at the grid edge no longer pulls it. Flagged "edge" when
     the lowest point is the first or last LR or the vertex leaves the window (then clamped to the window).
A parabola through all 6 LRs (the earlier version) was pulled by diverged runs on the high-LR side at alpha = 1. Red
rings: runs with a loss spike (results/seed_xfer/report_sx_depth/divergence.json, from cluster/seed_divergence.py).
Points above the panel are drawn at its top edge. Open markers in the optimum panels: flagged "edge". The population
optimum applies the same two rules to the seed-median curve (robust to one diverged seed).

Also overview.pdf: every seed's optimum against depth, both estimators (rows) and both alphas (columns), seeds offset
vertically by a few percent so that equal grid values stay visible, with the population optimum; optima.json lists
both estimators per (GPU, alpha, depth, seed).

  .venv/bin/python cluster/seed_transfer_figures.py   # -> results/seed_xfer/per_seed/{seed_<s>.pdf/png, all_seeds.pdf,
                                                      #    overview.pdf/png, optima.json}
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cluster"))
import seed_depth_report as R  # noqa: E402
import transfer_style as ts  # noqa: E402

OUT = ROOT / "results" / "seed_xfer" / "per_seed"
SPIKES = ROOT / "results" / "seed_xfer" / "report_sx_depth" / "divergence.json"
RED = "#d03030"
GPU_DEPTHS = {"A6000": (8, 16, 32, 64)}
ALL_DEPTHS = (8, 16, 32, 64)
DEPTH_COLOR = dict(zip(ALL_DEPTHS, ts.size_colors(len(ALL_DEPTHS))))
LR_TICKS = ([7e-3, 1e-2, 1.4e-2, 2e-2], ["0.007", "0.010", "0.014", "0.020"])


WINDOW = 1.0  # octaves on each side of the lowest point for the local fit


def minimum(x, y) -> tuple[float, bool]:
    """Minimum of the linear interpolation = the lowest grid point; and whether it is the first or last LR."""
    j = int(np.argmin(y))
    return float(x[j]), j in (0, len(x) - 1)


def local_fit(x, y, keep=None) -> tuple[float, bool, np.ndarray | None, tuple[float, float]]:
    """Vertex of the parabola through the kept points within WINDOW octaves of the lowest kept point.
    Returns (vertex, edge flag, coefficients or None, window). Falls back to the lowest point if fewer than 3 points
    or the parabola opens downward."""
    keep = np.ones(len(x), bool) if keep is None else keep
    xk, yk = x[keep], y[keep]
    j = int(np.argmin(yk))
    w = np.abs(xk - xk[j]) <= WINDOW + 1e-9
    win = (float(xk[w].min()), float(xk[w].max()))
    edge = j in (0, len(xk) - 1)
    if w.sum() < 3:
        return float(xk[j]), True, None, win
    C = np.polyfit(xk[w], yk[w], 2)
    if C[0] <= 0:
        return float(xk[j]), True, None, win
    v = float(-C[1] / (2 * C[0]))
    if not win[0] <= v <= win[1]:
        return min(max(v, win[0]), win[1]), True, C, win
    return v, edge, C, win


def seed_curve(cells, gpu, a, L, s):
    c = cells.get((gpu, a, L))
    if c is None or s not in c["seeds"]:
        return None
    return c["x"], c["Y"][c["seeds"].index(s)]


def population(cells, gpu, a, L, how: str = "local") -> float | None:
    """The same estimator on the seed-median curve."""
    c = cells.get((gpu, a, L))
    if c is None:
        return None
    med = np.median(c["Y"], 0)
    return minimum(c["x"], med)[0] if how == "grid" else local_fit(c["x"], med)[0]


def panel(ax, cells, spikes, gpu, a, s, ylabel: bool, legend: bool = True):
    """One alpha, one GPU, one seed: dots, linear interpolation per depth, cross at its minimum."""
    from matplotlib.lines import Line2D

    curves = [(L, *sc) for L in GPU_DEPTHS[gpu] if (sc := seed_curve(cells, gpu, a, L, s)) is not None]
    if not curves:
        ax.set_visible(False)
        return {}
    lo = min(y.min() for _, _, y in curves)
    top = max(np.sort(y)[-2] for _, _, y in curves) + 0.012  # second highest: one diverged point does not set the range
    out, handles = {}, []
    for L, x, y in curves:
        col = DEPTH_COLOR[L]
        lr = 2 ** x
        ax.plot(lr, y, color=col, lw=2.6, alpha=0.38, solid_capstyle="round", zorder=2)  # straight in log(eta)
        for j in range(len(x)):
            bad = (gpu, a, L, s, round(float(lr[j]), 6)) in spikes
            yy = min(y[j], top)
            ax.plot(lr[j], yy, "^" if y[j] > top else "o", ms=4.2 if y[j] > top else 3.6, color=col, zorder=3,
                    clip_on=False)
            if y[j] > top:
                ax.annotate(f"{y[j]:.2f}", (lr[j], top), xytext=(0, -9), textcoords="offset points", fontsize=5.5,
                            ha="center", color=col)
            if bad:
                ax.plot(lr[j], yy, "o", ms=8.5, mfc="none", mec=RED, mew=1.2, zorder=4, clip_on=False)
        v, edge = minimum(x, y)
        ax.plot(2 ** v, y.min(), "x", color=ts.INK, ms=5, mew=1.3, zorder=5)
        keep = np.array([(gpu, a, L, s, round(float(q), 6)) not in spikes for q in lr])
        vl, edge_l, C, win = local_fit(x, y, keep)
        if C is not None:
            xs = np.linspace(win[0], win[1], 100)
            ax.plot(2 ** xs, np.polyval(C, xs), "--", color=col, lw=1.0, alpha=0.9, zorder=2.5)
            ax.plot(2 ** vl, np.polyval(C, vl), "D", ms=4.5, mfc="white", mec=ts.INK, mew=1.1, zorder=6)
        out[L] = {"grid": v, "grid_edge": edge, "local": vl, "local_edge": edge_l,
                  "spikes_left_out": int((~keep).sum())}
        handles.append(Line2D([], [], marker="o", ls="none", ms=3.5, color=col, label=str(L)))
    ax.set_xscale("log")
    ax.set_xticks([5e-3, 1e-2, 2e-2], ["$5\\cdot10^{-3}$", "$10^{-2}$", "$2\\cdot10^{-2}$"])
    ax.minorticks_off()
    ax.set_ylim(lo - 0.006, top)
    ax.text(0.98, 0.02, f"Min: {lo:.3f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5,
            color=ts.MUTED)
    if legend:
        ax.legend(handles=handles, title="Depth", loc="upper center", handletextpad=0.1, labelspacing=0.25,
                  ncol=len(handles), columnspacing=0.6)
    ax.set_title(f"{gpu}, $\\alpha = {'1/2' if a == 0.5 else '1'}$, seed {s}")
    ax.set_xlabel(r"learning rate $\eta_{base}$")
    if ylabel:
        ax.set_ylabel("final validation loss")
    return out


def lr_axis(ax, depths):
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(depths, [str(L) for L in depths])
    ax.set_yticks(*LR_TICKS)
    ax.set_ylim(6.3e-3, 2.4e-2)
    ax.minorticks_off()
    ax.set_xlabel("depth $L$")


def optimum_panel(ax, cells, gpu, s, optima):
    for k, a in enumerate((0.5, 1.0)):
        depths = [L for L in GPU_DEPTHS[gpu] if (gpu, a, L, s) in optima]
        if not depths:
            continue
        col = ts.ALPHA_COLOR[a]
        tag = f"$\\alpha={'1/2' if a == 0.5 else '1'}$"
        off = 2 ** (0.03 * (2 * k - 1))  # the two alphas side by side when they share a grid value
        o = [optima[(gpu, a, L, s)] for L in depths]
        ax.plot(depths, [2 ** r["local"] for r in o], "-", color=col, lw=1.7, label=f"{tag}, local fit")
        ax.plot(depths, [2 ** r["grid"] * off for r in o], ":", color=col, lw=1.1, label=f"{tag}, grid")
        for L, r in zip(depths, o):
            ax.plot(L, 2 ** r["local"], "D", ms=4.5, color=col, mfc="white" if r["local_edge"] else col, mew=1.2,
                    zorder=4)
            ax.plot(L, 2 ** r["grid"] * off, "x", ms=5, color=col, mew=1.3, zorder=4)
        ax.plot(depths, [2 ** population(cells, gpu, a, L) for L in depths], "--", color=col, lw=0.9, alpha=0.6,
                label=f"{tag}, population (local)")
    lr_axis(ax, GPU_DEPTHS[gpu])
    ax.set_ylabel(r"optimal $\eta_{base}$")
    ax.set_title(f"{gpu}: optimum against depth")
    ax.legend(loc="upper left", fontsize=5.6, ncol=2)


def mean_vertex(x, Y) -> tuple[float | None, np.ndarray]:
    """Vertex of the least-squares parabola (all 6 LRs) through the seed-mean curve."""
    C = np.polyfit(x, Y.mean(0), 2)
    return (float(-C[1] / (2 * C[0])) if C[0] > 0 else None), C


def mean_optimum(cells, gpu, a, L, n_boot: int = 1000) -> tuple[float | None, list[float] | None]:
    """Parabola vertex of the seed mean, with the 68% interval of a seed bootstrap."""
    c = cells.get((gpu, a, L))
    if c is None:
        return None, None
    v, _ = mean_vertex(c["x"], c["Y"])
    rng = np.random.default_rng(L * 10 + int(2 * a))
    S = len(c["Y"])
    boot = [mean_vertex(c["x"], c["Y"][rng.integers(0, S, S)])[0] for _ in range(n_boot)]
    boot = [b for b in boot if b is not None and abs(b - c["x"].mean()) < 3]
    return v, ([float(np.percentile(boot, 16)), float(np.percentile(boot, 84))] if len(boot) > 20 else None)


def mean_panel(ax, cells, gpu, a, ylim=None, ylabel: bool = False, legend: bool = True):
    """Seed mean per depth: line through the means, +-1 sd band over the seeds, parabola on the mean and its vertex."""
    from matplotlib.lines import Line2D

    handles, lo, top = [], math.inf, -math.inf
    for L in GPU_DEPTHS[gpu]:
        c = cells.get((gpu, a, L))
        if c is None:
            continue
        col = DEPTH_COLOR[L]
        x, Y = c["x"], c["Y"]
        lr, m, sd = 2 ** x, Y.mean(0), Y.std(0, ddof=1)
        ax.fill_between(lr, m - sd, m + sd, color=col, alpha=0.16, lw=0, zorder=1)
        ax.plot(lr, m, "-o", color=col, lw=1.6, ms=3.2, zorder=3)
        v, C = mean_vertex(x, Y)
        xs = np.linspace(x.min() - 0.15, x.max() + 0.15, 200)
        ax.plot(2 ** xs, np.polyval(C, xs), "--", color=col, lw=1.1, alpha=0.9, zorder=2)
        if v is not None and x.min() - 0.5 <= v <= x.max() + 0.5:
            ax.plot(2 ** v, np.polyval(C, v), "x", color=ts.INK, ms=5.5, mew=1.4, zorder=5)
        lo, top = min(lo, float((m - sd).min())), max(top, float(np.sort(m + sd)[-2]))
        handles.append(Line2D([], [], color=col, marker="o", ms=3, lw=1.4, label=str(L)))
    ax.set_xscale("log")
    ax.set_xticks([5e-3, 1e-2, 2e-2], ["$5\\cdot10^{-3}$", "$10^{-2}$", "$2\\cdot10^{-2}$"])
    ax.minorticks_off()
    ax.set_ylim(*(ylim or (lo - 0.004, top + 0.008)))
    n = len(next(c for k, c in cells.items() if k[0] == gpu)["seeds"])
    if legend:
        ax.legend(handles=handles, title="Depth", loc="upper center", handletextpad=0.3, labelspacing=0.25,
                  ncol=len(handles), columnspacing=0.6)
    ax.set_title(f"{gpu}, $\\alpha = {'1/2' if a == 0.5 else '1'}$, mean of {n} seeds $\\pm$ sd")
    ax.set_xlabel(r"learning rate $\eta_{base}$")
    if ylabel:
        ax.set_ylabel("final validation loss")


def mean_optimum_panel(ax, cells, gpu):
    for a in (0.5, 1.0):
        col = ts.ALPHA_COLOR[a]
        tag = f"$\\alpha={'1/2' if a == 0.5 else '1'}$"
        depths = list(GPU_DEPTHS[gpu])
        res = [mean_optimum(cells, gpu, a, L) for L in depths]
        v = [2 ** r[0] for r in res]
        err = [[vv - 2 ** r[1][0] for vv, r in zip(v, res)], [2 ** r[1][1] - vv for vv, r in zip(v, res)]]
        ax.errorbar(depths, v, yerr=err, fmt="-x", color=col, lw=1.7, ms=6, mew=1.4, capsize=3,
                    label=f"{tag}: parabola on the mean (68% seed bootstrap)")
        ax.plot(depths, [2 ** population(cells, gpu, a, L, "local") for L in depths], "--", color=col, lw=0.9,
                alpha=0.6, label=f"{tag}: local fit on the median")
    lr_axis(ax, GPU_DEPTHS[gpu])
    ax.set_ylabel(r"optimal $\eta_{base}$")
    ax.set_title(f"{gpu}: population optimum against depth")
    ax.legend(loc="upper left", fontsize=5.6)


def seed_figure(cells, spikes, s, optima, plt):
    """Row 1: the seed (linear interpolation, grid and local-fit optima). Row 2: the mean over the seeds (+-1 sd band,
    parabola on the mean), on the same loss axis as row 1 for each alpha."""
    gpu = "A6000"
    fig, axes = plt.subplots(2, 3, figsize=(12.5, 7.2), gridspec_kw={"width_ratios": [1, 1, 0.8]})
    for k, a in enumerate((0.5, 1.0)):
        for L, res in panel(axes[0, k], cells, spikes, gpu, a, s, ylabel=(k == 0)).items():
            optima[(gpu, a, L, s)] = res
        mean_panel(axes[1, k], cells, gpu, a, ylim=axes[0, k].get_ylim(), ylabel=(k == 0))
    optimum_panel(axes[0, 2], cells, gpu, s, optima)
    mean_optimum_panel(axes[1, 2], cells, gpu)
    fig.tight_layout()
    return fig


def population_figure(cells, plt):
    """The seed-mean row alone, each panel on its own loss range."""
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6), gridspec_kw={"width_ratios": [1, 1, 0.8]})
    for k, a in enumerate((0.5, 1.0)):
        mean_panel(axes[k], cells, "A6000", a, ylabel=(k == 0))
    mean_optimum_panel(axes[2], cells, "A6000")
    fig.tight_layout()
    return fig


def overview(cells, optima, plt):
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7.2), sharex=True, sharey=True)
    for row, (how, name) in enumerate((("grid", "lowest grid point"), ("local", "local fit (+-1 octave, no spikes)"))):
        for ax, a in zip(axes[row], (0.5, 1.0)):
            col = ts.ALPHA_COLOR[a]
            for gpu, mk, ls in (("A6000", "o", "-"),):
                seeds = sorted({k[3] for k in optima if k[0] == gpu and k[1] == a})
                for i, s in enumerate(seeds):
                    off = 2 ** (0.025 * (i - (len(seeds) - 1) / 2)) if how == "grid" else 1.0
                    d = [L for L in GPU_DEPTHS[gpu] if (gpu, a, L, s) in optima]
                    ax.plot(d, [2 ** optima[(gpu, a, L, s)][how] * off for L in d], ls, marker=mk, ms=3, lw=0.9,
                            color=col, alpha=0.5, mfc="white" if gpu == "P4" else col)
                d = list(GPU_DEPTHS[gpu])
                ax.plot(d, [2 ** population(cells, gpu, a, L, how) for L in d], ls, marker=mk, ms=6, lw=2.4,
                        color=ts.INK, mfc="white" if gpu == "P4" else ts.INK,
                        label=f"{gpu}: population, median curve ({len(seeds)} seeds thin)")
            lr_axis(ax, ALL_DEPTHS)
            ax.set_title(f"$\\alpha = {'1/2' if a == 0.5 else '1'}$, {name}")
            ax.legend(loc="upper left", fontsize=6.2)
            if row == 0:
                ax.set_xlabel("")
        axes[row, 0].set_ylabel(r"optimal $\eta_{base}$")
    fig.tight_layout()
    return fig


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    ts.apply_rc()
    OUT.mkdir(parents=True, exist_ok=True)
    cells = R.load_all()
    spikes = {(d["gpu"], d["alpha"], d["depth"], d["seed"], round(d["lr"], 6))
              for d in json.loads(SPIKES.read_text())} if SPIKES.exists() else set()
    cells = {k: c for k, c in cells.items() if k[0] in GPU_DEPTHS}
    seeds = sorted({s for c in cells.values() for s in c["seeds"]})
    optima = {}
    with PdfPages(OUT / "all_seeds.pdf") as book:
        for s in seeds:
            fig = seed_figure(cells, spikes, s, optima, plt)
            fig.savefig(OUT / f"seed_{s}.pdf")
            fig.savefig(OUT / f"seed_{s}.png", dpi=170)
            book.savefig(fig)
            plt.close(fig)
        for name, make in (("population", population_figure), ("overview", lambda c, p: overview(c, optima, p))):
            fig = make(cells, plt)
            fig.savefig(OUT / f"{name}.pdf")
            fig.savefig(OUT / f"{name}.png", dpi=170)
            book.savefig(fig)
            plt.close(fig)
    rows = [{"gpu": g, "alpha": a, "depth": L, "seed": s,
             "eta_star_grid": 2 ** r["grid"], "grid_edge": r["grid_edge"],
             "eta_star_local": 2 ** r["local"], "local_edge": r["local_edge"], "spikes_left_out": r["spikes_left_out"],
             "population_grid": 2 ** population(cells, g, a, L, "grid"),
             "population_local": 2 ** population(cells, g, a, L, "local")}
            for (g, a, L, s), r in sorted(optima.items())]
    (OUT / "optima.json").write_text(json.dumps(rows, indent=1))
    print(f"wrote {OUT.relative_to(ROOT)}: seeds {seeds}")


if __name__ == "__main__":
    main()
