"""Follow-up statistics on the Stage A runs (13 November 2026), for results/seed_transfer/
report_2026-11-13_stage_a_followup.tex.

  .venv/bin/python cluster/seed_transfer_followup.py          # -> results/seed_transfer/stage_a/followup.json,
                                                               #    fig7_*.png/pdf and tab_followup_*.tex

All statistics are computed from the 280 Stage A runs (the per-seed final losses stored in stage_a/analysis.json),
except the prefix-coupling check, which builds the initial models from the Stage A run configurations.

  1. Shape of the seed effect: each seed's deviation from the seed-mean curve, over the 5 LRs, is split into
     orthogonal polynomial components in x = log2(LR multiplier) (constant, linear, quadratic, cubic, quartic).
     A seed that shifts the curve left or right loads the linear component; independent noise at each LR spreads
     over all five. Null: seeds shuffled within each LR column.
  2. Per-seed optima against noise: sd over seeds of each seed's own optimum (grid argmin and fitted vertex), and
     the same statistic when seeds are shuffled within each LR column (pure noise around the same mean curve).
  3. Large deviations (more than 0.08 nats from the cell mean) by LR and sign.
  4. Regret against the number k of proxy seeds: the LR is chosen at depth 8 from the mean of k seeds, used at the
     target depth (16 or 4), and scored on the target seed-mean curve. Three versions: grid, in-sample; fitted
     quadratics, in-sample; grid, held-out (target seeds disjoint from the proxy seeds).
  5. Second-order decomposition of that regret, R(k) ~ (c_t / 2) [b^2 + sigma^2 / (k c_0^2)] (finite-population
     corrected), from fitted quantities, against the resampled fitted regret.
  6. Prefix coupling: which initial tensors are identical between depths and between alphas at the same seed.
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seed_transfer_analysis as sta  # noqa: E402
import seed_transfer_stage_s as sts  # noqa: E402

ROOT = sta.ROOT
sys.path.insert(0, str(ROOT))  # depthlab, for the prefix-coupling check
OUT = ROOT / "results" / "seed_transfer" / "stage_a"
L0 = 8
BIG = 0.08
N_PERM = 4000


def load():
    stats = json.loads((OUT / "analysis.json").read_text())
    land = {(c["alpha"], c["depth"]): np.array(c["per_seed"]) for c in stats["landscape"]}
    mults = stats["landscape"][0]["mults"]
    return stats, land, mults, np.log2(np.asarray(mults)), stats["settings"]["alphas"]


def cells(alphas):
    return [("all", L0)] + [(a, L) for L in (4, 16) for a in alphas]


def _y(land, alphas, a, L):
    return land[(alphas[0] if a == "all" else a, L)]


# ----------------------------------------------------------------------------------------------- 1, 2, 3


def poly_basis(x: np.ndarray) -> np.ndarray:
    """Orthonormal polynomial contrasts over the grid points (rows: degree 0..n-1)."""
    Q, _ = np.linalg.qr(np.vander(x, len(x), increasing=True))
    return Q.T


def components(y: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Sum of squares of the seed deviations (seed-mean removed at each LR) along each polynomial component."""
    r = y - y.mean(axis=0, keepdims=True)
    return ((r @ Q.T) ** 2).sum(axis=0)


def shuffle_seeds(y: np.ndarray, rng) -> np.ndarray:
    return np.column_stack([rng.permutation(col) for col in y.T])


def seed_effect_shape(land, alphas, x, rng):
    Q = poly_basis(x)
    names = ["constant", "linear", "quadratic", "cubic", "quartic"]
    rows, total = [], np.zeros(len(x))
    ys = [_y(land, alphas, a, L) for a, L in cells(alphas)]
    for (a, L), y in zip(cells(alphas), ys):
        ss = components(y, Q)
        total += ss
        rows.append({"alpha": a, "depth": L, "share": (ss / ss.sum()).tolist()})
    obs = total / total.sum()
    null = []
    for _ in range(N_PERM):
        t = sum(components(shuffle_seeds(y, rng), Q) for y in ys)
        null.append(t / t.sum())
    null = np.asarray(null)
    pooled = [{"component": n, "share": float(obs[i]), "null_mean": float(null[:, i].mean()),
               "null_95": [float(np.percentile(null[:, i], 2.5)), float(np.percentile(null[:, i], 97.5))],
               "p_greater": float(np.mean(null[:, i] >= obs[i]))} for i, n in enumerate(names)]
    return {"cells": rows, "pooled": pooled, "components": names}


def own_optima(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each seed's grid argmin and fitted minimiser (quadratic over the grid, no extrapolation)."""
    _, xs, _ = sts.fit_rows(x, y, x.min(), x.max())
    return x[np.argmin(y, axis=1)], xs


def optima_vs_noise(land, alphas, x, rng):
    rows = []
    for a, L in cells(alphas):
        y = _y(land, alphas, a, L)
        g, f = own_optima(y, x)
        null_g, null_f = [], []
        for _ in range(N_PERM // 4):
            gg, ff = own_optima(shuffle_seeds(y, rng), x)
            null_g.append(np.std(gg, ddof=1))
            null_f.append(np.std(ff, ddof=1))
        pct = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
        rows.append({"alpha": a, "depth": L, "sd_grid": float(np.std(g, ddof=1)), "sd_fit": float(np.std(f, ddof=1)),
                     "null_sd_grid": float(np.mean(null_g)), "null_sd_fit": float(np.mean(null_f)),
                     "null_grid_95": pct(null_g), "null_fit_95": pct(null_f),
                     "p_grid_greater": float(np.mean(np.asarray(null_g) >= np.std(g, ddof=1))),
                     "p_fit_greater": float(np.mean(np.asarray(null_f) >= np.std(f, ddof=1)))})
    return rows


def large_deviations(stats):
    big = [p for p in stats["early"]["points"] if abs(p["final_dev"]) > BIG]
    by = {}
    for p in big:
        m = round(p["lr_mult"], 3)
        d = by.setdefault(m, {"mult": m, "worse": 0, "better": 0})
        d["worse" if p["final_dev"] > 0 else "better"] += 1
    return {"threshold": BIG, "n_runs": len(stats["early"]["points"]), "n_large": len(big),
            "by_mult": [by[m] for m in sorted(by)]}


# ----------------------------------------------------------------------------------------------- 4, 5


def regret_vs_k(land, alphas, mults, x, ks=(1, 2, 3, 4, 6, 8)):
    lo, hi = float(x.min()), float(x.max())
    out = []
    for a in alphas:
        Y0 = land[(a, L0)]
        N = len(Y0)
        C0s = sts.fit_rows(x, Y0, lo, hi)[0]  # per-seed proxy coefficients (the mean curve's fit is their mean)
        for L in (16, 4):
            Yt = land[(a, L)]
            Ft = Yt.mean(axis=0)
            Ct, xt, _ = sts.fit_rows(x, Ft[None, :], lo, hi)
            qmin_t = float(sts.qval(Ct[0], xt[0]))
            jt = int(Ft.argmin())
            for k in ks:
                grid, fit, held = [], [], []
                for sub in itertools.combinations(range(N), k):
                    sub = list(sub)
                    j = int(Y0[sub].mean(axis=0).argmin())
                    grid.append(Ft[j] - Ft.min())
                    _, xk, _ = sts.fit_rows(x, C0s[sub].mean(axis=0, keepdims=True) @ np.stack([x * x, x, np.ones_like(x)]),
                                            lo, hi)
                    fit.append(float(sts.qval(Ct[0], xk[0])) - qmin_t)
                    rest = [i for i in range(N) if i not in sub]
                    if len(rest) >= 4:
                        Fr = Yt[rest].mean(axis=0)
                        held.append(Fr[j] - Fr.min())
                out.append({"alpha": a, "depth": L, "k": k, "subsets": len(grid), "grid": float(np.mean(grid)),
                            "fit": float(np.mean(fit)), "held_out": float(np.mean(held)) if held else None})
            floor = float(np.mean(Yt[:, jt] - Yt.min(axis=1)))
            out.append({"alpha": a, "depth": L, "k": "floor", "grid": floor})
    return out


def decomposition(land, alphas, x, ks=(1, 2, 3, 4, 6, 8)):
    """R(k) ~ (c_t / 2) [b^2 + Var(mean of k slopes) / c_0^2], slopes of the seeds' fitted proxy curves at x*_0."""
    lo, hi = float(x.min()), float(x.max())
    out = []
    for a in alphas:
        Y0 = land[(a, L0)]
        N = len(Y0)
        Cs = sts.fit_rows(x, Y0, lo, hi)[0]
        C0 = Cs.mean(axis=0)
        x0 = float(sts.fit_rows(x, (C0 @ np.stack([x * x, x, np.ones_like(x)]))[None, :], lo, hi)[1][0])
        slopes = 2 * Cs[:, 0] * x0 + Cs[:, 1]
        var_pop = float(np.var(slopes))
        for L in (16, 4):
            Ct, xt, _ = sts.fit_rows(x, land[(a, L)].mean(axis=0)[None, :], lo, hi)
            c0, ct = 2 * C0[0], 2 * Ct[0, 0]
            b = x0 - float(xt[0])
            row = {"alpha": a, "depth": L, "x0": x0, "xt": float(xt[0]), "bias_log2": b, "curv_proxy": float(c0),
                   "curv_target": float(ct), "slope_sd": math.sqrt(var_pop * N / (N - 1)),
                   "optimum_sd_one_seed": math.sqrt(var_pop * N / (N - 1)) / abs(c0) if c0 > 0 else None,
                   "bias_part": float(ct / 2 * b * b), "predicted": {}}
            for k in ks:
                var_k = var_pop / k * (N - k) / (N - 1)
                row["predicted"][str(k)] = float(ct / 2 * (b * b + var_k / c0**2)) if c0 > 0 else None
            row["seed_part_k1_infinite_pool"] = float(ct / 2 * var_pop * N / (N - 1) / c0**2) if c0 > 0 else None
            out.append(row)
    return out


# ----------------------------------------------------------------------------------------------- 6


def prefix_coupling(seed: int = 3):
    """Initial tensors of the Stage A configurations at one seed, compared across depths and alphas."""
    from depthlab.config import from_dict, validate
    from depthlab.train import build

    cfg_dir = ROOT / "configs" / "seed_transfer" / "stage_a"

    def params(name):
        cfg = from_dict(copy.deepcopy(json.loads((cfg_dir / f"{name}.json").read_text())))
        validate(cfg)
        model = build(cfg, "cpu")[0]
        return {n: p.detach().clone() for n, p in model.named_parameters()}

    models = {"L4 a0.5": params(f"a0.5_L4_s{seed}_x1"), "L8": params(f"L8_s{seed}_x1"),
              "L16 a0.5": params(f"a0.5_L16_s{seed}_x1"), "L16 a1": params(f"a1_L16_s{seed}_x1")}

    def compare(a, b):
        A, Bm = models[a], models[b]
        shared = [n for n in A if n in Bm and A[n].shape == Bm[n].shape]
        same = [n for n in shared if np.array_equal(A[n].numpy(), Bm[n].numpy())]
        diff = [n for n in shared if n not in same]
        corr = {n: float(np.corrcoef(A[n].flatten().numpy(), Bm[n].flatten().numpy())[0, 1]) for n in diff
                if A[n].numel() > 1}
        blocks = sorted({int(n.split(".")[1]) for n in same if n.startswith("blocks.")})
        return {"pair": [a, b], "shared_tensors": len(shared), "identical": len(same),
                "identical_blocks": blocks, "embedding_identical": "embedding.weight" in same,
                "readout_identical": "readout.weight" in same, "different": diff, "different_corr": corr}

    return {"seed": seed, "init_device": "cpu (build() draws on CPU, then moves the model)",
            "comparisons": [compare("L8", "L16 a0.5"), compare("L4 a0.5", "L8"), compare("L16 a0.5", "L16 a1")]}


# ----------------------------------------------------------------------------------------------- figure, tables


def figure(res, mults):
    plt = sts._plt()
    rk = [r for r in res["regret_vs_k"] if r["depth"] == 16]
    dec = {d["alpha"]: d for d in res["decomposition"] if d["depth"] == 16}
    alphas = sorted({r["alpha"] for r in rk})
    fig, axes = plt.subplots(1, len(alphas), figsize=(7.4, 2.9), sharey=True)
    for ax, a in zip(axes, alphas):
        sta._style(ax)
        pts = [r for r in rk if r["alpha"] == a and r["k"] != "floor"]
        ks = [r["k"] for r in pts]
        color = sta.ALPHA_COLOR[a]
        ax.plot(ks, [r["grid"] for r in pts], "-o", color=color, lw=1.5, ms=4.5, label="measured, grid optimum")
        ax.plot(ks, [r["fit"] for r in pts], "--s", color=color, lw=1.2, ms=4, mfc="white",
                label="measured, fitted curves")
        d = dec[a]
        ax.plot(ks, [d["predicted"][str(k)] for k in ks], ":", color=sta.INK, lw=1.4, label="formula (fitted inputs)")
        ax.axhline(d["bias_part"], color=sta.MUTED, lw=1.0, ls=(0, (1, 2)), label="bias part of the formula")
        floor = next(r["grid"] for r in rk if r["alpha"] == a and r["k"] == "floor")
        ax.axhline(floor, color=sta.MUTED, lw=0.9, ls="-", label="per-run floor (grid)")
        ax.set_ylim(bottom=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ks)
        ax.set_xticklabels([str(k) for k in ks])
        ax.minorticks_off()
        ax.set_xlabel("proxy seeds k (depth 8)")
        ax.set_title(f"α = {a:g}, depth 8 → 16", color=sta.MUTED, fontsize=8.5)
    axes[0].set_ylabel("regret at depth 16 (nats)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    paths = sta._save(fig, OUT / "fig7_regret_vs_k")
    plt.close("all")
    return paths


def _mult_labels(ax, mults, positions=None):
    ax.set_xticks(mults if positions is None else positions)
    ax.set_xticklabels([f"×{m:g}" for m in mults])
    ax.minorticks_off()


def fig_deviations(stats, mults):
    """Every run's final deviation from the mean of its 8 seeds, by LR; runs beyond 0.08 nats in dark."""
    plt = sts._plt()
    pts = stats["early"]["points"]
    pos = {round(m, 3): i for i, m in enumerate(mults)}
    fig, ax = plt.subplots(figsize=(6.0, 3.1))
    sta._style(ax)
    rng = np.random.default_rng(1)
    for p in pts:
        i = pos[round(p["lr_mult"], 3)] + rng.uniform(-0.25, 0.25)
        if abs(p["final_dev"]) > BIG:
            ax.plot(i, p["final_dev"], "o", ms=5, color=sta.INK, mec="white", mew=0.6, zorder=3)
        else:
            ax.plot(i, p["final_dev"], "o", ms=3.2, color=sta.MUTED, alpha=0.35, mec="none", zorder=2)
    for v in (BIG, -BIG):
        ax.axhline(v, color=sta.MUTED, lw=0.8, ls="--", zorder=1)
    ax.axhline(0, color=sta.MUTED, lw=0.6, zorder=1)
    top = max(abs(p["final_dev"]) for p in pts) * 1.15
    ax.set_ylim(-top, top * 1.25)
    for m, i in pos.items():
        n = sum(round(p["lr_mult"], 3) == m for p in pts)
        w = sum(round(p["lr_mult"], 3) == m and p["final_dev"] > BIG for p in pts)
        b = sum(round(p["lr_mult"], 3) == m and p["final_dev"] < -BIG for p in pts)
        ax.annotate(f"{w + b} of {n}\n({w} worse, {b} better)", (i, top * 1.22), ha="center", va="top", fontsize=7,
                    color=sta.INK if w + b else sta.MUTED)
    ax.set_xticks(range(len(mults)))
    ax.set_xticklabels([f"×{m:g}" for m in mults])
    ax.set_xlim(-0.6, len(mults) - 0.4)
    ax.set_xlabel("learning rate (multiple of 4e-3)")
    ax.set_ylabel("final loss − mean of its 8 seeds")
    ax.set_title(f"All {len(pts)} Stage A runs; dark: more than {BIG} nats from their seed mean (dashed lines)",
                 fontsize=8.5, color=sta.MUTED)
    fig.tight_layout()
    paths = sta._save(fig, OUT / "fig8_deviations_by_lr")
    plt.close("all")
    return paths


def fig_shift_vs_noise(land, alphas, x, mults, res):
    """What a seed shift would look like (synthetic) against the measured depth-8 curves, as curves and as
    deviations from the seed mean."""
    plt = sts._plt()
    lo, hi = float(x.min()), float(x.max())
    y = land[(alphas[0], L0)]
    C = sts.fit_rows(x, y.mean(axis=0)[None, :], lo, hi)[0][0]
    a2, b1, c0 = C
    xv = -b1 / (2 * a2)
    vmin = c0 - b1 * b1 / (4 * a2)
    sd_u = next(r["sd_fit"] for r in res["optima_vs_noise"] if r["depth"] == L0)
    u = np.random.default_rng(5).normal(0, sd_u, len(y))
    xf = np.linspace(lo, hi, 121)
    synth = lambda s, t: a2 * (t - xv - u[s]) ** 2 + vmin
    Ysyn = np.array([[synth(s, t) for t in x] for s in range(len(y))])
    m = np.asarray(mults)
    fig, axes = plt.subplots(2, 2, figsize=(7.4, 5.2), sharex=True)
    hs = int(np.argmax(np.abs(u)))
    hr = int(np.argmax(np.ptp(y - y.mean(axis=0), axis=1)))
    for col, (Y, curves, hl, title) in enumerate((
            (Ysyn, True, hs, "Illustration (synthetic): each seed shifts the curve"),
            (y, False, hr, f"Measured: depth {L0}, 8 seeds"))):
        ax, axd = axes[0, col], axes[1, col]
        for a in (ax, axd):
            sta._style(a)
            a.set_xscale("log", base=2)
        D = Y - Y.mean(axis=0)
        for s in range(len(Y)):
            color, lw, z = (sta.ALPHA_COLOR[0.5], 1.6, 3) if s == hl else (sta.MUTED, 0.8, 2)
            alpha = 1 if s == hl else 0.55
            if curves:
                ax.plot(2 ** xf, [synth(s, t) for t in xf], color=color, lw=lw, alpha=alpha, zorder=z)
                ax.plot(m, Y[s], "o", ms=3, color=color, alpha=alpha, zorder=z)
            else:
                ax.plot(m, Y[s], "-o", ms=3, color=color, lw=lw, alpha=alpha, zorder=z)
            axd.plot(m, D[s], "-o", ms=3, color=color, lw=lw, alpha=alpha, zorder=z)
        ax.plot(m, Y.mean(axis=0), "-", color=sta.INK, lw=2.2, zorder=4, label="mean of the 8 seeds")
        axd.axhline(0, color=sta.INK, lw=1.2, zorder=1)
        ax.set_title(title, fontsize=8.5, color=sta.INK)
        axd.set_title("deviation from the seed mean: " + ("smooth, one slope per seed" if curves else "zigzags"),
                      fontsize=8.5, color=sta.MUTED)
        _mult_labels(axd, mults)
        axd.set_xlabel("learning rate (multiple of 4e-3)")
    axes[0, 0].set_ylabel("final val loss")
    axes[1, 0].set_ylabel("loss − seed mean")
    lim = max(abs(np.array(axes[1, 0].get_ylim())).max(), abs(np.array(axes[1, 1].get_ylim())).max())
    for a in axes[1]:
        a.set_ylim(-lim, lim)
    ylo = min(axes[0, 0].get_ylim()[0], axes[0, 1].get_ylim()[0])
    yhi = max(axes[0, 0].get_ylim()[1], axes[0, 1].get_ylim()[1])
    for a in axes[0]:
        a.set_ylim(ylo, yhi)
    from matplotlib.lines import Line2D
    fig.legend(handles=[Line2D([], [], color=sta.INK, lw=2.2, label="mean of the 8 seeds"),
                        Line2D([], [], color=sta.MUTED, lw=0.8, marker="o", ms=3, label="one seed"),
                        Line2D([], [], color=sta.ALPHA_COLOR[0.5], lw=1.6, marker="o", ms=3,
                               label="one seed highlighted")],
               frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    paths = sta._save(fig, OUT / "fig9_shift_vs_noise")
    plt.close("all")
    return paths


def fig_noise_tests(res):
    """Test 1 (shares of the seed variance by polynomial component) and test 2 (spread of per-seed optima), each
    against the range that pure noise gives."""
    plt = sts._plt()
    from matplotlib.lines import Line2D
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.2), gridspec_kw={"width_ratios": [1, 1.5]})
    band = "#c9c8c3"
    pooled = res["seed_effect_shape"]["pooled"]
    sta._style(ax1)
    for i, p in enumerate(pooled):
        ax1.plot([i, i], p["null_95"], color=band, lw=9, solid_capstyle="butt", zorder=1)
        ax1.plot(i, p["share"], "o", ms=7, color=sta.INK, zorder=3)
    ax1.set_xticks(range(len(pooled)))
    ax1.set_xticklabels([p["component"] for p in pooled], fontsize=7.5)
    ax1.set_xlim(-0.6, len(pooled) - 0.4)
    ax1.set_ylim(0, 0.45)
    ax1.set_ylabel("share of the seed variance")
    ax1.set_title("Test 1: shape of the seed deviations\n(pooled over the 7 cells)", fontsize=8.5, color=sta.MUTED)
    ax1.annotate("a shift would push\nthe linear share up", (1, 0.30), xytext=(1.6, 0.39), fontsize=7,
                 color=sta.MUTED, arrowprops={"arrowstyle": "->", "color": sta.MUTED, "lw": 0.7}, va="center")
    sta._style(ax2)
    rows = res["optima_vs_noise"]
    for i, r in enumerate(rows):
        for dx, key, null, mfc in ((-0.14, "sd_fit", "null_fit_95", sta.INK), (0.14, "sd_grid", "null_grid_95", "white")):
            ax2.plot([i + dx, i + dx], r[null], color=band, lw=7, solid_capstyle="butt", zorder=1)
            ax2.plot(i + dx, r[key], "o", ms=5.5, color=sta.INK, mfc=mfc, zorder=3)
    ax2.set_xticks(range(len(rows)))
    ax2.set_xticklabels([f"L {r['depth']}\n" + ("all α" if r["alpha"] == "all" else f"α {r['alpha']:g}") for r in rows],
                        fontsize=7.5)
    ax2.set_xlim(-0.6, len(rows) - 0.4)
    ax2.set_ylabel("sd of per-seed optima (log2 LR)")
    ax2.set_title("Test 2: spread of each seed's own optimal LR", fontsize=8.5, color=sta.MUTED)
    fig.legend(handles=[Line2D([], [], color=sta.INK, marker="o", ls="none", ms=6, label="measured (fitted optimum)"),
                        Line2D([], [], color=sta.INK, marker="o", mfc="white", ls="none", ms=6,
                               label="measured (best grid point)"),
                        Line2D([], [], color=band, lw=7, label="95% range under pure noise (seeds shuffled)")],
               frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    paths = sta._save(fig, OUT / "fig10_noise_tests")
    plt.close("all")
    return paths


def fig_init_schematic():
    """Initial blocks on a common depth axis: depth 8; depth 16 as the code draws it (same seed); depth 16 under
    the protocol's Brownian refinement (not built)."""
    plt = sts._plt()
    from matplotlib.patches import Rectangle
    import matplotlib.colors as mcolors
    ramp = mcolors.LinearSegmentedColormap.from_list("b", ["#cfe0f6", "#1f5aa6"])
    shade = [ramp(i / 7) for i in range(8)]
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    ax.set_xlim(-0.62, 1.2)
    ax.set_ylim(-0.75, 3.15)
    ax.axis("off")
    h = 0.42

    def box(x0, x1, y, fc, hatch=None, label=None, tc=sta.INK):
        ax.add_patch(Rectangle((x0, y), x1 - x0, h, facecolor=fc, edgecolor=sta.INK, lw=0.6, hatch=hatch))
        if label:
            ax.text((x0 + x1) / 2, y + h / 2, label, ha="center", va="center", fontsize=6.5, color=tc)

    def ends(y, emb_same, read_same):
        box(-0.16, -0.04, y, "#8d8c87", label="emb.", tc="white")
        box(1.04, 1.16, y, "#8d8c87" if read_same else "white", hatch=None if read_same else "xxxx",
            label="read." if read_same else None, tc="white")

    rows = [(2.45, "depth 8, seed s"), (1.25, "depth 16, seed s\n(what the code does)"),
            (0.05, "depth 16, Brownian\nrefinement (protocol,\nnot built)")]
    for y, text in rows:
        ax.text(-0.6, y + h / 2, text, ha="left", va="center", fontsize=7.5, color=sta.INK)
    y = rows[0][0]
    ends(y, True, True)
    for l in range(8):
        box(l / 8, (l + 1) / 8, y, shade[l], label=f"b{l}", tc="white" if l > 3 else sta.INK)
    y = rows[1][0]
    ends(y, True, False)
    for l in range(16):
        if l < 8:
            box(l / 16, (l + 1) / 16, y, shade[l], label=f"b{l}", tc="white" if l > 3 else sta.INK)
        else:
            box(l / 16, (l + 1) / 16, y, "white", hatch="////")
    ax.text(0.75, y - 0.06, "8 new blocks (new random draws)", ha="center", va="top", fontsize=7, color=sta.MUTED)
    ax.text(1.1, y - 0.06, "new readout", ha="center", va="top", fontsize=7, color=sta.MUTED)
    ax.text(0.25, y + h + 0.06, "the 8 blocks of depth 8, bit for bit", ha="center", va="bottom", fontsize=7,
            color=sta.MUTED)
    y = rows[2][0]
    ends(y, True, True)
    for l in range(16):
        box(l / 16, (l + 1) / 16, y, shade[l // 2])
    for l in range(8):
        ax.plot([l / 8 + 0.008, (l + 1) / 8 - 0.008], [y - 0.07] * 2, color=sta.MUTED, lw=0.8)
    ax.text(0.5, y - 0.12, "each pair of children b'(2l), b'(2l+1) is drawn so that (b'(2l) + b'(2l+1)) / √2 = b(l)",
            ha="center", va="top", fontsize=7, color=sta.MUTED)
    for yy in (rows[0][0], rows[2][0]):
        pass
    ax.plot([0.5, 0.5], [rows[1][0] - 0.05, rows[0][0] + h + 0.05], color=sta.MUTED, lw=0.8, ls=":")
    ax.annotate("", xy=(0.5, rows[1][0] + h), xytext=(1.0, rows[0][0]),
                arrowprops={"arrowstyle": "->", "color": sta.MUTED, "lw": 0.8, "connectionstyle": "arc3,rad=-0.15"})
    ax.text(0.86, (rows[0][0] + rows[1][0] + h) / 2 + 0.02, "depth 8's whole path\nends half-way", fontsize=7,
            color=sta.MUTED, ha="left", va="center")
    for x0 in np.linspace(0, 1, 5):
        ax.text(x0, -0.62, f"{x0:g}", ha="center", va="center", fontsize=7, color=sta.MUTED)
    ax.plot([0, 1], [-0.5, -0.5], color=sta.MUTED, lw=0.6)
    ax.text(0.5, -0.74, "position in depth (fraction of the blocks)", ha="center", va="center", fontsize=7.5,
            color=sta.INK)
    fig.tight_layout()
    paths = sta._save(fig, OUT / "fig11_init_coupling")
    plt.close("all")
    return paths


def fig_regret_procedure(land, mults, alpha=0.5, target=16):
    """The regret procedure on the measured curves: choose the LR at depth 8 (from one seed, or the mean of 8),
    then read the loss lost on the depth-16 seed-mean curve."""
    plt = sts._plt()
    Y0, Yt = land[(alpha, L0)], land[(alpha, target)]
    Ft = Yt.mean(axis=0)
    m = np.asarray(mults)
    j8 = int(Y0.mean(axis=0).argmin())
    jt = int(Ft.argmin())
    # example seed: one whose own pick differs from the mean's pick and from the target optimum (smallest such regret)
    picks = [(Ft[int(Y0[s].argmin())] - Ft.min(), s) for s in range(len(Y0)) if int(Y0[s].argmin()) not in (j8, jt)]
    s1 = min(picks)[1] if picks else 0
    j1 = int(Y0[s1].argmin())
    blue = sta.ALPHA_COLOR[0.5]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.4, 3.3))
    for ax in (ax1, ax2):
        sta._style(ax)
        ax.set_xscale("log", base=2)
        _mult_labels(ax, mults)
        ax.set_xlabel("learning rate (multiple of 4e-3)")
    for s in range(len(Y0)):
        if s != s1:
            ax1.plot(m, Y0[s], "-o", ms=2.5, lw=0.7, color=sta.MUTED, alpha=0.5)
    ax1.plot(m, Y0[s1], "-o", ms=3.5, lw=1.4, color=blue, label=f"k = 1: seed {s1} alone")
    ax1.plot(m, Y0.mean(axis=0), "-o", ms=4, lw=2.2, color=sta.INK, label="k = 8: mean of all seeds")
    ax1.plot(m[j1], Y0[s1, j1], "*", ms=14, color=blue, mec="white", mew=0.8, zorder=5)
    ax1.plot(m[j8], Y0.mean(axis=0)[j8], "*", ms=14, color=sta.INK, mec="white", mew=0.8, zorder=5)
    ax1.set_title(f"Step 1, depth {L0}: pick the lowest point (★)", fontsize=8.5, color=sta.INK)
    ax1.set_ylabel("final val loss")
    ax1.legend(frameon=False, fontsize=7.5, loc="upper center")
    ax2.plot(m, Ft, "-o", ms=4, lw=2.2, color=sta.INK, zorder=3)
    ax2.axhline(Ft.min(), color=sta.MUTED, lw=0.8, ls="--")
    ax2.annotate(f"best possible (×{mults[jt]:g})", (m[0], Ft.min()), xytext=(0, 3), textcoords="offset points",
                 fontsize=7, color=sta.MUTED, ha="left", va="bottom")
    for j, color, who in ((j1, blue, f"seed {s1} alone (k = 1)"), (j8, sta.INK, "mean of all seeds (k = 8)")):
        ax2.annotate("", xy=(m[j], Ft.min()), xytext=(m[j], Ft[j]),
                     arrowprops={"arrowstyle": "<->", "color": color, "lw": 1.3, "shrinkA": 0, "shrinkB": 0})
        ax2.plot(m[j], Ft[j], "o", ms=8, color=color, mec="white", mew=0.8, zorder=5,
                 label=f"LR picked by {who}: regret {Ft[j] - Ft.min():.3f} nats")
    ax2.set_title(f"Step 2, depth {target}: loss lost at that LR (arrows)", fontsize=8.5, color=sta.INK)
    ax2.set_ylabel(f"mean of 8 seeds at depth {target}")
    ax2.legend(frameon=False, fontsize=7, loc="upper center")
    ax2.set_ylim(Ft.min() - 0.01, Ft.max() + 0.06)
    fig.suptitle(f"α = {alpha:g}. The regret table and figure average this over every subset of k seeds",
                 fontsize=8.5, color=sta.MUTED, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    paths = sta._save(fig, OUT / "fig12_regret_procedure")
    plt.close("all")
    return paths


def fig_design_map():
    """Model shapes (width, head dimension): run, running, proposed; diagonals of constant number of heads."""
    plt = sts._plt()
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    sta._style(ax)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    W = np.array([90, 2900])
    for H in (2, 4, 8, 16, 32, 64):
        ax.plot(W, W / H, color=sta.GRID, lw=0.9, zorder=0)
        xl = min(2300, 140 * H)  # where the diagonal is still inside the box, near its top or right edge
        ax.text(xl, xl / H * 1.06, f"{H} heads", fontsize=6.5, color=sta.MUTED, rotation=31, ha="center",
                va="bottom")
    blue = sta.ALPHA_COLOR[0.5]
    var = [(w, d) for w in (128, 256, 512) for d in (16, 64)]
    heads = [(512, d) for d in (16, 32, 64, 128)]
    width = [(w, 64) for w in (256, 512, 1024, 2048)]
    ax.plot(*zip(*heads), "D", ms=13, mfc="none", mec=blue, mew=1.4, zorder=2)
    ax.plot(*zip(*width), "s", ms=17, mfc="none", mec=blue, mew=1.0, ls="none", zorder=2)
    ax.plot(*zip(*var), "o", ms=8, color="#8d8c87", zorder=3)
    ax.plot(512, 64, "o", ms=11.5, mfc="none", mec=sta.INK, mew=1.0, zorder=3)
    ax.plot(256, 64, "o", ms=6, color=sta.INK, zorder=4)
    ax.set_xlim(90, 2900)
    ax.set_ylim(11, 190)
    ax.set_xticks([128, 256, 512, 1024, 2048])
    ax.set_xticklabels(["128", "256", "512", "1024", "2048"])
    ax.set_yticks([16, 32, 64, 128])
    ax.set_yticklabels(["16", "32", "64", "128"])
    ax.minorticks_off()
    ax.set_xlabel("width W (model dimension)")
    ax.set_ylabel("head dimension")
    handles = [
        Line2D([], [], marker="o", ls="none", color=sta.INK, ms=6, label="Stage A, done: depths 4, 8, 16"),
        Line2D([], [], marker="o", ls="none", color="#8d8c87", ms=8, label="Stage S var, running: depths 8, 16"),
        Line2D([], [], marker="o", ls="none", mfc="none", mec=sta.INK, ms=11,
               label="Stage S scale, running: depths 8, 16, 32"),
        Line2D([], [], marker="D", ls="none", mfc="none", mec=blue, mew=1.4, ms=9,
               label="proposed heads slice: depths 8–64"),
        Line2D([], [], marker="s", ls="none", mfc="none", mec=blue, ms=10, label="proposed width slice: depths 8–32"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=7.2, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    paths = sta._save(fig, OUT / "fig13_design_map")
    plt.close("all")
    return paths


def _cell(a, L):
    return ("all" if a == "all" else f"{a:g}") + f" & {L}"


def tables(res):
    n = sta._num
    written = []
    rows = []
    for c in res["seed_effect_shape"]["cells"]:
        rows.append(_cell(c["alpha"], c["depth"]) + " & " + " & ".join(f"{v:.2f}" for v in c["share"]) + r" \\")
    pooled = res["seed_effect_shape"]["pooled"]
    rows.append(r"\midrule pooled & & " + " & ".join(f"\\textbf{{{p['share']:.2f}}}" for p in pooled) + r" \\")
    rows.append(r"null (shuffled) & & " + " & ".join(f"{p['null_mean']:.2f}" for p in pooled) + r" \\")
    rows.append(r"$p$ (share $\geq$ obs.) & & " + " & ".join(f"{p['p_greater']:.2f}" for p in pooled) + r" \\")
    written.append(sts._table(OUT / "tab_followup_shape.tex", "lrrrrrr",
                              r"$\alpha$ & $L$ & constant & linear & quadratic & cubic & quartic", rows))
    rows = []
    for c in res["optima_vs_noise"]:
        rows.append(_cell(c["alpha"], c["depth"]) + f" & {c['sd_grid']:.2f} & {c['null_sd_grid']:.2f} & "
                    f"{c['sd_fit']:.2f} & {c['null_sd_fit']:.2f} \\\\")
    written.append(sts._table(OUT / "tab_followup_optima.tex", "lrrrrr",
                              r"$\alpha$ & $L$ & sd, grid & noise only & sd, fitted & noise only", rows))
    rows = []
    for d in res["large_deviations"]["by_mult"]:
        rows.append(f"$\\times{d['mult']:g}$ & {d['worse']} & {d['better']} & {d['worse'] + d['better']} \\\\")
    written.append(sts._table(OUT / "tab_followup_large.tex", "lrrr",
                              r"LR & worse than cell mean & better & total", rows))
    rows = []
    rk = res["regret_vs_k"]
    for L in (16, 4):
        for a in sorted({r["alpha"] for r in rk}):
            pts = {r["k"]: r for r in rk if r["alpha"] == a and r["depth"] == L}
            lead = f"{a:g} & $8\\to{L}$"
            for version, label in (("grid", "grid"), ("fit", "fitted"), ("held_out", "held-out")):
                vals = [pts[k].get(version) for k in (1, 2, 4, 8)]
                floor = f"{pts['floor']['grid']:.3f}" if version == "grid" else ""
                rows.append(f"{lead if version == 'grid' else ' & '} & {label} & "
                            + " & ".join("--" if v is None else f"{v:.3f}" for v in vals) + f" & {floor} \\\\")
            rows.append(r"\addlinespace[2pt]")
    written.append(sts._table(OUT / "tab_followup_regret.tex", "llrrrrrr",
                              r"$\alpha$ & depths & version & $k=1$ & $k=2$ & $k=4$ & $k=8$ & per-run floor", rows[:-1]))
    rows = []
    for d in res["decomposition"]:
        if d["depth"] != 16:  # at depth 4 the target optimum is below the grid: no local expansion
            continue
        meas = {r["k"]: r["fit"] for r in rk if r["alpha"] == d["alpha"] and r["depth"] == 16 and r["k"] != "floor"}
        pair = lambda k: f"{d['predicted'][str(k)]:.3f} / {meas[k]:.3f}"
        rows.append(f"{d['alpha']:g} & $\\times{2 ** d['x0']:.2f}$ & $\\times{2 ** d['xt']:.2f}$ & {d['bias_log2']:+.2f} & "
                    f"{d['curv_target']:.3f} & {d['bias_part']:.3f} & {pair(1)} & {pair(2)} & {pair(8)} \\\\")
    written.append(sts._table(OUT / "tab_followup_decomposition.tex", "lrrrrrlll",
                              r"$\alpha$ & proxy opt. & target opt. & $b$ ($\log_2$) & $c_t$ & bias part & "
                              r"$k=1$ & $k=2$ & $k=8$", rows))
    rows = []
    for c in res["prefix_coupling"]["comparisons"]:
        blocks = c["identical_blocks"]
        span = "none" if not blocks else (f"{blocks[0]}--{blocks[-1]}" if len(blocks) > 1 else str(blocks[0]))
        diff = ", ".join(d.replace("_", r"\_") for d in c["different"]) or "none"
        rows.append(f"{c['pair'][0]} vs {c['pair'][1]} & {c['identical']} of {c['shared_tensors']} & "
                    f"{'yes' if c['embedding_identical'] else 'no'} & {span} & {diff} \\\\")
    written.append(sts._table(OUT / "tab_followup_prefix.tex", "llllp{4.2cm}",
                              r"models (seed 3) & identical tensors & embedding & identical blocks & different", rows))
    return written


def main():
    stats, land, mults, x, alphas = load()
    rng = np.random.default_rng(13)
    res = {
        "source": "results/seed_transfer/stage_a/analysis.json (280 Stage A runs, 8 seeds)",
        "mults": mults, "seed_effect_shape": seed_effect_shape(land, alphas, x, rng),
        "optima_vs_noise": optima_vs_noise(land, alphas, x, rng), "large_deviations": large_deviations(stats),
        "regret_vs_k": regret_vs_k(land, alphas, mults, x), "decomposition": decomposition(land, alphas, x),
        "prefix_coupling": prefix_coupling(),
    }
    (OUT / "followup.json").write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {OUT / 'followup.json'}")
    paths = figure(res, mults) + fig_deviations(stats, mults) + fig_shift_vs_noise(land, alphas, x, mults, res)
    paths += fig_noise_tests(res) + fig_init_schematic() + fig_regret_procedure(land, mults) + fig_design_map()
    for p in paths + tables(res):
        print(f"wrote {p}")
    return res


if __name__ == "__main__":
    main()
