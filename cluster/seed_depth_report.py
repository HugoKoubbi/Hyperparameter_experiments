"""Figures and numbers of the 29 November sx_depth report (results/seed_xfer/report_2026-11-29_sx_depth.tex), on the two
Ceremade seed arms of recipe 2: sx_depth_cm_all (A6000 bf16, depths 8-64, seeds 0-3) and sx_depth_p4 (P4 fp32, bitwise
deterministic, depths 4-8, seeds 0-15 as they finish). Works on partial arrays: a seed enters a cell once all 6 LRs of
that cell have finished.

  1. How robust the population optimum is to the estimator: vertex of the seed-mean parabola on 6 LRs (the one the
     analysis reports), on the 4 central LRs, the hp_transfer window fit, the minimum of the smoothing spline drawn in the
     house figure, and the grid argmin; the drift b of eta* ~ L^b for each.            -> estimators.json, optimum.pdf
  2. Landscapes drawn with one model: seed mean +- s.e., the 6-LR parabola and its vertex, and the excess loss over each
     depth's own minimum (so the shift of the optimum is visible).                     -> landscapes_v2.pdf
  3. Seed sd against the LR, and loss spikes (a training-loss jump > 0.4 nats over the median of the previous 10 logs,
     or a gradient norm > 10x its median, after 10% of training).                      -> spread_lr.pdf, spikes.json
  4. Per-seed optima: per-seed curves, per-seed vertices (joint window fit, common curvature) with their fitting noise,
     measured variance against the noise-only prediction, and the correlation of a seed's deviation from the
     seed-mean between neighbouring LRs, between depths and between alphas.            -> seed_optima.pdf, seed_optima.json

  .venv/bin/python cluster/seed_depth_report.py   # -> results/seed_xfer/report_sx_depth/
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cluster"))
import hp_transfer_analysis as ha  # noqa: E402
import seed_spread_interim as ssi  # noqa: E402
import seed_xfer_analysis as sxa  # noqa: E402
import transfer_style as ts  # noqa: E402

OUT = ROOT / "results" / "seed_xfer" / "report_sx_depth"
STAGES = (("sx_depth_cm_all", "A6000"), ("sx_depth_p4", "P4"))
BOOT = 2000
CENTRAL = slice(1, 5)  # 7.1e-3 ... 2e-2
rng = np.random.default_rng(3)


# ------------------------------------------------------------------------------------------------------- data

def load_all() -> dict:
    """{(gpu, alpha, depth): {"seeds", "x" (log2 LR), "Y" seeds x LRs, "runs" {(seed, lr_index): run}}}."""
    cells = {}
    for stage, gpu in STAGES:
        runs = sxa.load(stage)
        T = sxa.table(runs)
        for (a, L, *_), (seeds, x, Y) in T.items():
            lrs = list(2 ** x)
            by = {(r["seed"], min(range(6), key=lambda j: abs(math.log2(r["lr"] / lrs[j])))): r
                  for r in runs if r["alpha"] == a and r["depth"] == L and r["seed"] in seeds}
            cells[(gpu, a, L)] = {"seeds": seeds, "x": x, "Y": Y, "runs": by}
    return cells


def train_log(run: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = [json.loads(line) for line in (ROOT / run["run_dir"] / "metrics.jsonl").read_text().splitlines() if line.strip()]
    t = [r for r in t if r.get("event", "train") == "train" and "loss" in r]
    return (np.array([r["step"] for r in t], float), np.array([r["loss"] for r in t]),
            np.array([r.get("grad_norm") or np.nan for r in t], float))


def spike(run: dict) -> dict | None:
    s, l, g = train_log(run)
    k = len(l) // 10
    up = np.array([l[i] - np.median(l[max(0, i - 10):i]) for i in range(k, len(l))])
    gr = float(np.nanmax(g[k:]) / np.nanmedian(g[k:]))
    if up.max() > 0.4 or gr > 10:
        i = int(np.argmax(up)) + k
        return {"jump": float(up.max()), "at": float(s[i] / s[-1]), "grad_ratio": gr}
    return None


# ------------------------------------------------------------------------------------------------------- estimators

def par_vertex(x, y):
    C = np.polyfit(x, y, 2)
    return (-C[1] / (2 * C[0])) if C[0] > 0 else None


def spline_min(x, y):
    grid = np.linspace(x.min(), x.max(), 400)
    lx = x * math.log(2)
    f = ts.spline(lx, y, grid * math.log(2), lam=math.log(2) ** 4 * 4e-2)
    return float(grid[int(np.argmin(f))])


def estimators(x, m) -> dict:
    w, C = ha.window_fit(2 ** x, m)
    return {"parabola_6": par_vertex(x, m), "parabola_central4": par_vertex(x[CENTRAL], m[CENTRAL]),
            "window_fit": (-C[1] / (2 * C[0])) if C[0] > 0 else None, "spline_min": spline_min(x, m),
            "grid_argmin": float(x[int(np.argmin(m))])}


def drift_b(depths, v) -> float | None:
    if any(a is None for a in v) or len(v) < 2:
        return None
    return float(np.polyfit(np.log2(depths), v, 1)[0])


def part1(cells) -> dict:
    out = {"cells": [], "drift": []}
    for gpu in ("A6000", "P4"):
        for a in (0.5, 1.0):
            keys = sorted((k for k in cells if k[0] == gpu and k[1] == a), key=lambda k: k[2])
            if not keys:
                continue
            depths = [k[2] for k in keys]
            est = {k: estimators(cells[k]["x"], cells[k]["Y"].mean(0)) for k in keys}
            for k in keys:
                out["cells"].append({"gpu": gpu, "alpha": a, "depth": k[2], "n_seeds": len(cells[k]["seeds"]),
                                     **{n: (None if v is None else 1e-2 * 2 ** (v - math.log2(1e-2)))
                                        for n, v in est[k].items()}})
            common = sorted(set.intersection(*(set(cells[k]["seeds"]) for k in keys)))
            rows = {k: [cells[k]["seeds"].index(s) for s in common] for k in keys}
            for name in est[keys[0]]:
                b = drift_b(depths, [est[k][name] for k in keys])
                ci = None
                if name in ("parabola_6", "parabola_central4"):
                    bs = []
                    for _ in range(BOOT):
                        pick = rng.integers(0, len(common), len(common))
                        vv = [estimators(cells[k]["x"], cells[k]["Y"][np.array(rows[k])[pick]].mean(0))[name]
                              for k in keys]
                        bs.append(drift_b(depths, vv))
                    ci = sxa.pct(bs)
                out["drift"].append({"gpu": gpu, "alpha": a, "depths": depths, "seeds": common, "estimator": name,
                                     "b": b, "b_ci": ci})
    return out


# ------------------------------------------------------------------------------------------------------- figures

def lr_ticks(ax):
    ax.set_xscale("log")
    ax.set_xticks([5e-3, 1e-2, 2e-2], ["$5\\cdot10^{-3}$", "$10^{-2}$", "$2\\cdot10^{-2}$"])
    ax.minorticks_off()


def fig_landscapes(cells, plt):
    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.4), sharex=True)
    depths = sorted({k[2] for k in cells if k[0] == "A6000"})
    colors = dict(zip(depths, ts.size_colors(len(depths))))
    for j, a in enumerate((0.5, 1.0)):
        top, bot = axes[0, j], axes[1, j]
        for L in depths:
            c = cells.get(("A6000", a, L))
            if c is None:
                continue
            x, Y = c["x"], c["Y"]
            lr, m, se = 2 ** x, Y.mean(0), Y.std(0, ddof=1) / math.sqrt(len(Y))
            C = np.polyfit(x, m, 2)
            v = -C[1] / (2 * C[0])
            ymin = np.polyval(C, v)
            xs = np.linspace(x.min() - 0.1, x.max() + 0.1, 200)
            col = colors[L]
            top.scatter(np.repeat(lr[None], len(Y), 0).ravel() * np.exp(rng.normal(0, 0.012, Y.size)), Y.ravel(),
                        s=6, color=col, alpha=0.35, lw=0)
            top.errorbar(lr, m, se, fmt="o", ms=4, color=col, capsize=2, lw=1, label=f"depth {L}")
            top.plot(2 ** xs, np.polyval(C, xs), color=col, lw=1.6, alpha=0.7)
            top.plot([2 ** v], [ymin], "x", color=ts.INK, ms=6, mew=1.4, zorder=5)
            bot.errorbar(lr, m - ymin, se, fmt="o", ms=4, color=col, capsize=2, lw=1)
            bot.plot(2 ** xs, np.polyval(C, xs) - ymin, color=col, lw=1.6, alpha=0.7)
            bot.axvline(2 ** v, color=col, lw=1, ls=":")
        top.set_title(f"$\\alpha = {'1/2' if a == 0.5 else '1'}$, A6000, seed mean $\\pm$ s.e.")
        bot.set_ylim(-0.012, 0.11)
        bot.axhline(0, color="0.6", lw=0.6)
        bot.set_xlabel(r"learning rate $\eta_{base}$")
        lr_ticks(bot)
    axes[0, 0].set_ylabel("final validation loss")
    axes[1, 0].set_ylabel("loss above the depth's own minimum")
    h, lab = axes[0, 0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], marker="x", ls="none", color=ts.INK, ms=6, mew=1.4))
    lab.append("parabola vertex")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.legend(h, lab, loc="lower center", ncol=5, frameon=False, fontsize=8)
    return fig


def fig_optimum(p1, plt):
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3), sharey=True)
    names = {"parabola_6": "parabola, 6 LRs (reported)", "parabola_central4": "parabola, 4 central LRs",
             "window_fit": "window fit (hp_transfer)", "spline_min": "spline minimum (house curve)",
             "grid_argmin": "grid argmin"}
    marks = dict(zip(names, ("o", "s", "D", "^", "_")))
    for ax, a in zip(axes, (0.5, 1.0)):
        for i, (n, lab) in enumerate(names.items()):
            for gpu, ls in (("A6000", "-"), ("P4", "--")):
                rows = sorted((c for c in p1["cells"] if c["alpha"] == a and c["gpu"] == gpu and c[n]),
                              key=lambda c: c["depth"])
                if not rows:
                    continue
                dx = 1 + 0.035 * (i - 2)
                ax.plot([c["depth"] * dx for c in rows], [c[n] for c in rows], ls, marker=marks[n],
                        color=ts.ALPHA_COLOR[a], alpha=1.0 if n == "parabola_6" else 0.45, ms=5 if n != "grid_argmin" else 9,
                        mfc="white" if gpu == "P4" else None, lw=1.6 if n == "parabola_6" else 0.8,
                        label=lab if gpu == "A6000" else None)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks([4, 8, 16, 32, 64], ["4", "8", "16", "32", "64"])
        ax.set_yticks([8e-3, 1e-2, 1.4e-2, 2e-2], ["0.008", "0.010", "0.014", "0.020"])
        ax.minorticks_off()
        ax.set_xlabel("depth $L$")
        ax.set_title(f"$\\alpha = {'1/2' if a == 0.5 else '1'}$ (solid A6000, open P4)")
    axes[0].set_ylabel(r"optimal $\eta_{base}$")
    axes[0].legend(fontsize=6.8, frameon=False, loc="upper left")
    fig.tight_layout()
    return fig


def fig_spread(cells, spikes, plt):
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.5), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    depths = sorted({k[2] for k in cells})
    colors = dict(zip(depths, ts.size_colors(len(depths))))
    for ax, a in zip(axes[:2], (0.5, 1.0)):
        for (gpu, aa, L), c in sorted(cells.items()):
            if aa != a:
                continue
            lr = 2 ** c["x"]
            sd = c["Y"].std(0, ddof=1)
            mk, ls, mfc = ("s", "--", "white") if gpu == "P4" else ("o", "-", colors[L])
            ax.plot(lr, sd, ls, marker=mk, ms=4.5, color=colors[L], mfc=mfc, lw=1.2,
                    label=f"{gpu} {L}" if True else None)
            for j in range(6):  # runs with a loss spike
                sp = [s for s in c["seeds"] if (gpu, a, L, s, j) in spikes]
                if sp:
                    ax.plot(lr[j], sd[j], "o", ms=11, mfc="none", mec="#d03030", mew=1.3)
        ax.set_yscale("log")
        ax.set_ylim(1.5e-3, 0.1)
        lr_ticks(ax)
        ax.set_xlabel(r"learning rate $\eta_{base}$")
        ax.set_title(f"$\\alpha = {'1/2' if a == 0.5 else '1'}$: seed sd per LR")
    axes[0].set_ylabel("sd over seeds of the final loss")
    axes[1].plot([], [], "o", ms=11, mfc="none", mec="#d03030", mew=1.3, label="a seed spiked")
    axes[1].legend(fontsize=6.5, frameon=False, ncol=2, loc="upper left")
    ax = axes[2]
    for a, L, j in ((1.0, 64, 4), (0.5, 64, 4)):
        c = cells[("A6000", a, L)]
        for s in c["seeds"]:
            st, l, _ = train_log(c["runs"][(s, j)])
            k = np.convolve(l, np.ones(5) / 5, mode="same")
            sp = (("A6000", a, L, s, j) in spikes)
            ax.plot(st / st[-1], k, color="#d03030" if sp else ts.ALPHA_COLOR[a], lw=1.1 if sp else 0.8,
                    alpha=1 if (sp or a == 1.0) else 0.5,
                    label=(f"$\\alpha=1$, seed {s} (spike)" if sp else None))
    ax.plot([], [], color=ts.ALPHA_COLOR[1.0], label="$\\alpha=1$, other seeds")
    ax.plot([], [], color=ts.ALPHA_COLOR[0.5], alpha=0.5, label="$\\alpha=1/2$, 4 seeds")
    ax.set_ylim(3.9, 5.0)
    ax.set_xlabel("fraction of training")
    ax.set_ylabel("training loss (5-log mean)")
    ax.set_title(r"depth 64, $\eta_{base}=2\cdot10^{-2}$")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    return fig


# ------------------------------------------------------------------------------------------------------- per-seed optima

def joint_window(c) -> dict:
    """Joint fit c_s + b_s x + a x^2 on the 4 central LRs (x in octaves from 1e-2); per-seed vertex, its fitting sd."""
    runs = [{"seed": s, "lr": float(2 ** c["x"][j]), "final": float(c["Y"][i, j])}
            for i, s in enumerate(c["seeds"]) for j in range(6)]
    r = ssi.optimum_fit(runs)
    if r.get("x_star") is None:
        return r
    S = len(r["seeds_opt"])
    # per-seed fitting sd of the vertex (delta method on b_s with a fixed)
    r["x_star_sd"] = [math.sqrt(r["var_x_noise"])] * S
    return r


def residuals(c) -> np.ndarray:
    """Deviation of each run from the seed-mean landscape, y_{s,j} - mean_s y_{s,j}."""
    return c["Y"] - c["Y"].mean(0)


def neighbour_corr(cells) -> dict:
    """Pooled correlation of a seed's deviation at LR j and j+1 (same seed, same cell), normalized per column;
    null from permuting the seeds of one column."""
    def pooled(pairs):
        u = np.concatenate([p[0] for p in pairs])
        v = np.concatenate([p[1] for p in pairs])
        return float(np.corrcoef(u, v)[0, 1])

    out = {}
    for gpu in ("A6000", "P4"):
        pairs = []
        for k, c in cells.items():
            if k[0] != gpu:
                continue
            R = residuals(c)
            R = R / R.std(0, ddof=1)
            pairs += [(R[:, j], R[:, j + 1]) for j in range(5)]
        obs = pooled(pairs)
        null = [pooled([(u, rng.permutation(v)) for u, v in pairs]) for _ in range(2000)]
        out[gpu] = {"r": obs, "null_95": sxa.pct(null), "p_two_sided": float(np.mean(np.abs(null) >= abs(obs))),
                    "n_pairs": int(sum(len(u) for u, _ in pairs))}
    return out


def seed_main_effect(cells) -> list[dict]:
    """Two-way table seeds x LRs without replication: F = MS_seed / MS_interaction (the seed's constant offset)."""
    out = []
    for k, c in sorted(cells.items()):
        Y = c["Y"]
        S, J = Y.shape
        g = Y.mean()
        ss_s = J * ((Y.mean(1) - g) ** 2).sum()
        ss_r = ((Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + g) ** 2).sum()
        F = (ss_s / (S - 1)) / (ss_r / ((S - 1) * (J - 1)))
        # permutation p: shuffle within each LR column
        null = []
        for _ in range(2000):
            P = np.column_stack([rng.permutation(Y[:, j]) for j in range(J)])
            ss_sp = J * ((P.mean(1) - g) ** 2).sum()
            ss_rp = ((P - P.mean(1, keepdims=True) - P.mean(0, keepdims=True) + g) ** 2).sum()
            null.append((ss_sp / (S - 1)) / (ss_rp / ((S - 1) * (J - 1))))
        out.append({"gpu": k[0], "alpha": k[1], "depth": k[2], "n_seeds": S, "F": float(F),
                    "p": float(np.mean(np.array(null) >= F)),
                    "seed_share": float(max(0.0, (ss_s / (S - 1) - ss_r / ((S - 1) * (J - 1))) / J)
                                        / (Y.var(0, ddof=1).mean()))})
    return out


def cross_corr(cells, fits) -> dict:
    """Same seed in two cells: correlation of (a) per-seed vertices, (b) seed offsets (mean deviation over LRs)."""
    out = []
    pairs = [(("P4", a, 4), ("P4", a, 8)) for a in (0.5, 1.0)] + [(("P4", 0.5, L), ("P4", 1.0, L)) for L in (4, 8)]
    pairs += [(("A6000", a, 8), ("A6000", a, L)) for a in (0.5, 1.0) for L in (16, 32, 64)]
    for k1, k2 in pairs:
        if k1 not in cells or k2 not in cells:
            continue
        common = sorted(set(cells[k1]["seeds"]) & set(cells[k2]["seeds"]))
        if len(common) < 3:
            continue
        off = [[residuals(cells[k])[cells[k]["seeds"].index(s)].mean() for s in common] for k in (k1, k2)]
        row = {"a": list(k1), "b": list(k2), "seeds": common, "offset_r": float(np.corrcoef(*off)[0, 1])}
        f1, f2 = fits.get(k1, {}), fits.get(k2, {})
        if f1.get("x_star") and f2.get("x_star"):
            xs = [[f["x_star"][f["seeds_opt"].index(s)] for s in common if s in f1["seeds_opt"] and s in f2["seeds_opt"]]
                  for f in (f1, f2)]
            if len(xs[0]) >= 3:
                row["x_star_r"] = float(np.corrcoef(*xs)[0, 1])
        out.append(row)
    return out


def fig_seed_optima(cells, fits, nc, cc, plt):
    fig = plt.figure(figsize=(12.6, 7.0))
    gs = fig.add_gridspec(2, 4, hspace=0.42, wspace=0.45)
    examples = [("P4", 0.5, 8), ("P4", 1.0, 8), ("A6000", 0.5, 64), ("A6000", 1.0, 64)]
    for i, k in enumerate(examples):
        ax = fig.add_subplot(gs[0, i])
        c, f = cells[k], fits[k]
        lr = 2 ** c["x"]
        pal = [plt.cm.tab10(j % 10) for j in range(len(c["seeds"]))]
        if f.get("x_star"):
            m = c["Y"].mean(0)
            for j, s in enumerate(c["seeds"]):
                ax.plot(lr, c["Y"][j] - m, "-o", ms=2.5, lw=0.8, color=pal[j], alpha=0.85)
        ax.axhline(0, color=ts.INK, lw=1.0)
        ax.set_ylim(-0.045, 0.045)
        lr_ticks(ax)
        ax.set_title(f"{k[0]}, $\\alpha={'1/2' if k[1] == 0.5 else '1'}$, depth {k[2]}", fontsize=9)
        if i == 0:
            ax.set_ylabel("seed's loss $-$ seed mean")
        ax.set_xlabel(r"$\eta_{base}$")
    # per-seed vertices with fitting sd
    ax = fig.add_subplot(gs[1, 0:2])
    order = [k for k in sorted(cells, key=lambda k: (k[0] != "P4", k[1], k[2])) if fits[k].get("x_star")]
    for i, k in enumerate(order):
        f = fits[k]
        xs = np.array(f["x_star"])
        sd = math.sqrt(f["var_x_noise"])
        off = np.linspace(-0.25, 0.25, len(xs))
        ax.errorbar(i + off, xs, yerr=sd, fmt="o", ms=3.5, lw=0.8, capsize=0, color=ts.ALPHA_COLOR[k[1]],
                    mfc="white" if k[0] == "P4" else ts.ALPHA_COLOR[k[1]])
        ax.plot([i - 0.35, i + 0.35], [xs.mean()] * 2, color=ts.INK, lw=1.4)
    ax.set_xticks(range(len(order)), [f"{'½' if k[1] == 0.5 else '1'}\nL{k[2]}" for k in order], fontsize=7)
    nP4 = sum(k[0] == "P4" for k in order)
    ax.axvline(nP4 - 0.5, color="0.7", lw=0.8)
    ax.text(0.5 * (nP4 - 1), 0.97, "P4 fp32, 8 seeds", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=7.5)
    ax.text(0.5 * (nP4 + len(order) - 1), 0.97, "A6000 bf16, 4 seeds", transform=ax.get_xaxis_transform(), ha="center",
            va="top", fontsize=7.5)
    ax.set_xlabel(r"$\alpha$, depth", fontsize=8)
    ax.set_ylabel(r"$\log_2(\eta^*_s/10^{-2})$ (octaves)")
    ax.set_title("per-seed optimum $\\pm$ its fitting sd (bar: seed mean)", fontsize=9)
    # measured variance vs noise-only
    ax = fig.add_subplot(gs[1, 2])
    for k in order:
        f = fits[k]
        lo, hi = f["var_x_ci"] or (f["var_x"], f["var_x"])
        ax.errorbar(f["var_x_noise"], f["var_x"], yerr=[[f["var_x"] - lo], [hi - f["var_x"]]], fmt="s" if k[0] == "P4" else "o",
                    color=ts.ALPHA_COLOR[k[1]], mfc="white" if k[0] == "P4" else ts.ALPHA_COLOR[k[1]], ms=5, capsize=2, lw=0.8)
    g = np.array([3e-3, 0.5])
    ax.plot(g, g, color="0.5", lw=0.8, ls=":")
    ax.set(xscale="log", yscale="log", xlim=(5e-3, 0.3), ylim=(1e-3, 5),
           xlabel="noise-only prediction (octave$^2$)", ylabel=r"measured $\mathrm{Var}_s(\log_2\eta^*_s)$")
    ax.set_title("optimum spread vs. fitting noise", fontsize=9)
    # neighbouring-LR and cross-cell correlations
    ax = fig.add_subplot(gs[1, 3])
    labels, vals, vals2, cis = [], [], [], []
    for gpu in ("P4", "A6000"):
        labels.append(f"neighbouring LRs, {gpu}")
        vals.append(nc[gpu]["r"])
        vals2.append(None)
        cis.append(nc[gpu]["null_95"])
    r8 = 0.707  # two-sided 5% critical |r| for 8 pairs
    for r in cc:
        if r["a"][0] == "P4":
            what = (f"depth 4 vs 8, α {'½' if r['a'][1] == 0.5 else '1'}" if r["a"][2] != r["b"][2]
                    else f"α ½ vs 1, depth {r['a'][2]}")
            labels.append(what)
            vals.append(r["offset_r"])
            vals2.append(r.get("x_star_r"))
            cis.append([-r8, r8])
    y = np.arange(len(vals))[::-1]
    for yy, v, v2, ci in zip(y, vals, vals2, cis):
        ax.plot(ci, [yy, yy], color="0.82", lw=6, solid_capstyle="butt")
        ax.plot(v, yy, "o", color=ts.INK, ms=4.5)
        if v2 is not None:
            ax.plot(v2, yy, "D", mfc="white", mec=ts.INK, ms=4.5)
    ax.plot([], [], "o", color=ts.INK, label="loss deviation")
    ax.plot([], [], "D", mfc="white", mec=ts.INK, label="per-seed optimum")
    ax.plot([], [], color="0.82", lw=6, label="95% null")
    ax.legend(fontsize=6.5, frameon=False, loc="lower left", bbox_to_anchor=(0, -0.42))
    ax.axvline(0, color="0.5", lw=0.8, ls=":")
    ax.set_yticks(y, labels, fontsize=6.8)
    ax.set_xlim(-1, 1)
    ax.set_xlabel("correlation of a seed's deviation")
    ax.set_title("does a seed carry over?", fontsize=9)
    return fig


# ------------------------------------------------------------------------------------------------------- main

def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ts.apply_rc()
    OUT.mkdir(parents=True, exist_ok=True)
    cells = load_all()

    p1 = part1(cells)
    (OUT / "estimators.json").write_text(json.dumps(p1, indent=1))

    spikes = {}
    for (gpu, a, L), c in cells.items():
        for (s, j), r in c["runs"].items():
            sp = spike(r)
            if sp:
                spikes[(gpu, a, L, s, j)] = {**sp, "lr": float(2 ** c["x"][j]), "final": float(c["Y"][c["seeds"].index(s), j]),
                                             "rank_in_cell": int(np.argsort(np.argsort(-c["Y"][:, j]))[c["seeds"].index(s)]) + 1}
    sd_no_spike = []
    for (gpu, a, L), c in sorted(cells.items()):
        for j in range(6):
            keep = [i for i, s in enumerate(c["seeds"]) if (gpu, a, L, s, j) not in spikes]
            sd_no_spike.append({"gpu": gpu, "alpha": a, "depth": L, "lr": float(2 ** c["x"][j]),
                                "sd": float(c["Y"][:, j].std(ddof=1)),
                                "sd_without_spikes": float(c["Y"][keep, j].std(ddof=1)) if len(keep) > 2 else None,
                                "n_spikes": len(c["seeds"]) - len(keep)})
    n_runs = {gpu: sum(len(c["runs"]) for k, c in cells.items() if k[0] == gpu) for gpu in ("A6000", "P4")}
    (OUT / "spikes.json").write_text(json.dumps({
        "rule": "training-loss jump > 0.4 nats over the median of the previous 10 logs, or grad norm > 10x its median, "
                "after 10% of training", "n_runs": n_runs,
        "spikes": [{"gpu": k[0], "alpha": k[1], "depth": k[2], "seed": k[3], **v} for k, v in spikes.items()],
        "sd_per_lr": sd_no_spike}, indent=1))

    fits = {k: joint_window(c) for k, c in cells.items()}
    nc = neighbour_corr(cells)
    me = seed_main_effect(cells)
    cc = cross_corr(cells, fits)
    (OUT / "seed_optima.json").write_text(json.dumps({
        "fits": {f"{k[0]}_a{k[1]}_L{k[2]}": v for k, v in fits.items()}, "neighbour_corr": nc,
        "seed_main_effect": me, "cross_corr": cc}, indent=1))

    for name, fig in (("landscapes_v2", fig_landscapes(cells, plt)), ("optimum", fig_optimum(p1, plt)),
                      ("spread_lr", fig_spread(cells, spikes, plt)),
                      ("seed_optima", fig_seed_optima(cells, fits, nc, cc, plt))):
        fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(OUT / f"{name}.png", dpi=170, bbox_inches="tight")
        plt.close(fig)
    print("wrote", OUT.relative_to(ROOT))


if __name__ == "__main__":
    main()
