"""Analysis of the seed-transfer Stage A runs (protocol H1 + seed variability), from the manifest and run folders.

  .venv/bin/python cluster/seed_transfer_analysis.py             # statistics -> results/seed_transfer/stage_a/analysis.json
  .venv/bin/python cluster/seed_transfer_analysis.py --plot      # + figures (PNG and PDF) from analysis.json only
  .venv/bin/python cluster/seed_transfer_analysis.py --stage var --plot --latex    # Stage S: seed_transfer_stage_s.py

Statistics (balanced design: only init seeds whose 35 runs all completed; shared L0 runs count for every alpha):
  - landscape: seed-mean final val loss per (alpha, L, LR multiplier) with standard errors;
  - optimum: grid argmin and the vertex of a quadratic in log2(multiplier) fitted to the seed-mean landscape
    (flagged when it falls outside the grid);
  - transfer from the proxy L0 = 8 to each target depth: shift of the optimum (log2 units), regret of the proxy's
    argmin on the target, Pearson/Spearman correlation of the two landscapes; 95% paired seed-bootstrap intervals
    (seeds resampled jointly across depths and LRs);
  - seed variability: pooled within-cell seed sd vs the LR effect; share of the seed-related variance that is a
    seed main effect (persistent across LRs) rather than seed x LR interaction;
  - early start: per-run deviation from its cell mean at the first eval (step 250) vs at the end, over every
    completed run;
  - reproducibility: the pilot's L0 lr 4e-3 run vs the identical Stage A run on another GPU.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
STAGE = "stage_a"
L0 = 8
B = 4000


def load(stage: str = STAGE) -> tuple[dict, list[dict]]:
    manifest = json.loads((ROOT / "configs" / "seed_transfer" / stage / "manifest.json").read_text())
    runs = []
    for e in manifest["runs"]:
        d = ROOT / e["run_dir"]
        rec = {k: e[k] for k in ("name", "alphas", "depth", "init_seed", "lr", "lr_mult", "steps", "train_flops")}
        rec["status"] = json.loads((d / "status.json").read_text())["status"] if (d / "status.json").exists() else "missing"
        rec["evals"], rec["final"], rec["elapsed_s"] = [], None, None
        if (d / "metrics.jsonl").exists():
            records = [json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines() if l.strip()]
            rec["evals"] = [(r["step"], r["val_loss"]) for r in records if r.get("event") == "eval"]
            trains = [r for r in records if r.get("event") == "train"]
            if trains and not any(r.get("event") == "resume" for r in records):
                rec["elapsed_s"] = trains[-1]["elapsed_s"]
            if rec["status"] == "completed" and rec["evals"] and rec["evals"][-1][0] == e["steps"]:
                rec["final"] = rec["evals"][-1][1]
        runs.append(rec)
    return manifest, runs


def cells(runs: list[dict], alphas, seeds) -> tuple[dict, list[float], list[int]]:
    """Y[(alpha, L)] = array (seeds x multipliers) of final losses (NaN where missing)."""
    mults = sorted({r["lr_mult"] for r in runs})
    depths = sorted({r["depth"] for r in runs})
    idx = {(a, r["depth"], r["init_seed"], r["lr_mult"]): r["final"] for r in runs for a in r["alphas"]}
    Y = {}
    for a in alphas:
        for L in depths:
            Y[(a, L)] = np.array([[idx.get((a, L, s, m)) if idx.get((a, L, s, m)) is not None else np.nan
                                   for m in mults] for s in seeds], dtype=float)
    return Y, mults, depths


def vertex(x: np.ndarray, y: np.ndarray) -> tuple[float | None, bool]:
    """Vertex of the least-squares parabola; (None, True) if it opens downward. Second value: outside [x0, x1]."""
    a, b, _ = np.polyfit(x, y, 2)
    if a <= 0:
        return None, True
    v = -b / (2 * a)
    return float(v), bool(v < x.min() or v > x.max())


def spearman(u: np.ndarray, v: np.ndarray) -> float:
    ru, rv = np.argsort(np.argsort(u)), np.argsort(np.argsort(v))
    return float(np.corrcoef(ru, rv)[0, 1])


def transfer_stats(Y: dict, mults: list[float], alphas, depths, pick=None) -> dict:
    """Optimum, shift, regret and correlation for one (possibly resampled) seed selection."""
    x = np.log2(np.asarray(mults))
    out = {}
    for a in alphas:
        means = {L: (Y[(a, L)] if pick is None else Y[(a, L)][pick]).mean(axis=0) for L in depths}
        proxy_arg = int(np.argmin(means[L0]))
        vx = {L: vertex(x, means[L]) for L in depths}
        for L in depths:
            v, edge = vx[L]
            out[(a, L)] = {
                "argmin_mult": mults[int(np.argmin(means[L]))], "vertex_log2": v, "vertex_outside_grid": edge,
                "shift_log2": None if v is None or vx[L0][0] is None else v - vx[L0][0],
                "regret": float(means[L][proxy_arg] - means[L].min()),
                "pearson": float(np.corrcoef(means[L0], means[L])[0, 1]),
                "spearman": spearman(means[L0], means[L]),
            }
    return out


def seed_conditioned(Y: dict, mults: list[float], alphas, depths, seeds, n_boot: int = B, rng_seed: int = 1) -> list[dict]:
    """Seed-level transfer under the uncoupled (same-integer) initialization: the control condition of H2/H5/H10.

    For each alpha and target depth L != L0, with eta*_s(L) the grid argmin of seed s's own landscape:
      e_s      = log2 eta*_s(L) - log2 eta*_s(L0)                  per-seed transfer error (H10)
      R[i, j]  = loss_j(L, eta*_i(L0)) - min_eta loss_j(L, eta)    regret matrix (H2): proxy seed i -> target seed j
      R_pop[j] = loss_j(L, eta*_pop(L0)) - min_eta loss_j(L, eta)  the population proxy optimum on target seed j
      rank     = Spearman(seed quality at L0, at L), quality = loss at the population-optimal LR of that depth (H5)
    Intervals: seed bootstrap (pairs resampled jointly); diagonal-minus-off-diagonal and rank use permutations too.
    """
    rng = np.random.default_rng(rng_seed)
    x = np.log2(np.asarray(mults))
    out = []
    for a in alphas:
        Y0 = Y[(a, L0)]
        for L in depths:
            if L == L0:
                continue
            Yt = Y[(a, L)]
            own0, ownt = Y0.argmin(axis=1), Yt.argmin(axis=1)
            e = x[ownt] - x[own0]
            best_t = Yt.min(axis=1)
            R = Yt[:, own0].T - best_t[None, :]  # R[i, j]
            pop0 = int(Y0.mean(axis=0).argmin())
            r_pop = Yt[:, pop0] - best_t
            S = len(seeds)
            off = ~np.eye(S, dtype=bool)
            d_obs = float(np.diag(R).mean() - R[off].mean())
            # permutation null for the diagonal advantage: relabel target seeds
            perm = [np.diag(R[:, pi]).mean() - R[:, pi][off].mean() for pi in (rng.permutation(S) for _ in range(n_boot))]
            q0 = Y0[:, pop0]
            qt = Yt[:, int(Yt.mean(axis=0).argmin())]
            rho = spearman(q0, qt)
            rho_perm = [spearman(q0, rng.permutation(qt)) for _ in range(n_boot)]
            boot_sd, boot_d = [], []
            for _ in range(n_boot):
                pick = rng.integers(0, S, S)
                boot_sd.append(float(np.std(e[pick], ddof=1)))
                Rb = R[np.ix_(pick, pick)]
                same = pick[:, None] == pick[None, :]
                boot_d.append(float(Rb[same].mean() - Rb[~same].mean()) if (~same).any() else np.nan)
            pct = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
            out.append({
                "alpha": a, "depth": L, "e": e.tolist(), "e_mean": float(e.mean()), "e_sd": float(e.std(ddof=1)),
                "e_sd_ci": pct(boot_sd), "R": R.tolist(), "R_diag": float(np.diag(R).mean()),
                "R_offdiag": float(R[off].mean()), "diag_minus_offdiag": d_obs, "diag_minus_offdiag_ci": pct(boot_d),
                "diag_minus_offdiag_p": float(np.mean(np.asarray(perm) <= d_obs)),
                "R_pop": float(r_pop.mean()), "R_own": float(np.diag(R).mean()),
                "rank_spearman": rho, "rank_p": float(np.mean(np.abs(rho_perm) >= abs(rho))),
            })
    return out


def seed_main_effect_p(y: np.ndarray, n_perm: int = 4000, rng_seed: int = 2) -> float:
    """Permutation p-value of the seed main effect in a seeds x LRs table (values shuffled across seeds within each
    LR column, which keeps the LR effect and destroys any persistent seed effect)."""
    rng = np.random.default_rng(rng_seed)

    def share(t):
        r = t - t.mean(axis=0, keepdims=True)
        m = r.mean(axis=1, keepdims=True)
        ss_s, ss_i = (m**2).sum() * t.shape[1], ((r - m) ** 2).sum()
        return ss_s / (ss_s + ss_i)

    obs = share(y)
    null = [share(np.column_stack([rng.permutation(col) for col in y.T])) for _ in range(n_perm)]
    return float(np.mean(np.asarray(null) >= obs))


def analyse(stage: str = STAGE) -> dict:
    manifest, runs = load(stage)
    alphas = manifest["settings"]["alphas"]
    per_seed = {}
    for r in runs:
        per_seed.setdefault(r["init_seed"], []).append(r["final"] is not None)
    seeds = sorted(s for s, ok in per_seed.items() if all(ok))
    status = {}
    for r in runs:
        status[r["status"]] = status.get(r["status"], 0) + 1
    Y, mults, depths = cells(runs, alphas, seeds)
    x = np.log2(np.asarray(mults))

    point = transfer_stats(Y, mults, alphas, depths)
    rng = np.random.default_rng(0)
    boots = [transfer_stats(Y, mults, alphas, depths, rng.integers(0, len(seeds), len(seeds))) for _ in range(B)]

    def interval(key, field):
        vals = [b[key][field] for b in boots if b[key][field] is not None]
        if len(vals) < 0.9 * B:
            return None
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]

    landscape, transfer = [], []
    for a in alphas:
        for L in depths:
            y = Y[(a, L)]
            landscape.append({"alpha": a, "depth": L, "shared": L == L0, "mults": mults,
                              "lr": [manifest["settings"]["center_lr"] * m for m in mults],
                              "mean": y.mean(axis=0).tolist(), "se": (y.std(axis=0, ddof=1) / math.sqrt(len(seeds))).tolist(),
                              "per_seed": y.tolist(), "seeds": seeds})
            p = point[(a, L)]
            transfer.append({"alpha": a, "depth": L, **p,
                             "vertex_mult": None if p["vertex_log2"] is None else 2 ** p["vertex_log2"],
                             "vertex_log2_ci": interval((a, L), "vertex_log2"),
                             "shift_log2_ci": interval((a, L), "shift_log2") if L != L0 else None,
                             "regret_ci": interval((a, L), "regret") if L != L0 else None})

    # seed variability: pooled within-cell sd, LR effect, and seed main effect vs seed x LR interaction
    variability = []
    for a in alphas:
        for L in depths:
            if L == L0 and a != alphas[0]:
                continue
            y = Y[(a, L)]
            resid = y - y.mean(axis=0, keepdims=True)  # remove the LR effect
            seed_main = resid.mean(axis=1, keepdims=True)
            inter = resid - seed_main
            ss_seed = float((seed_main**2).sum() * y.shape[1])
            ss_inter = float((inter**2).sum())
            variability.append({
                "alpha": "all" if L == L0 else a, "depth": L,
                "pooled_seed_sd": float(np.sqrt(y.var(axis=0, ddof=1).mean())),
                "lr_effect_range": float(y.mean(axis=0).max() - y.mean(axis=0).min()),
                "seed_main_share": ss_seed / (ss_seed + ss_inter) if ss_seed + ss_inter > 0 else None,
                # null expectation of the share with no persistent seed effect: df_seed / (df_seed + df_inter)
                "null_share": (len(seeds) - 1) / ((len(seeds) - 1) + (len(seeds) - 1) * (len(mults) - 1)),
                "seed_main_p": seed_main_effect_p(y),
                "per_lr_seed_sd": y.std(axis=0, ddof=1).tolist(),
                "median_seed_sd": float(np.median(y.std(axis=0, ddof=1))),
            })

    # early start: deviation from the cell mean at the first eval and at the end, all completed runs
    groups = {}
    for r in runs:
        if r["final"] is not None and len(r["evals"]) > 1:
            groups.setdefault((tuple(r["alphas"]), r["depth"], r["lr_mult"]), []).append(r)
    early = []
    for key, rs in groups.items():
        if len(rs) < 2:
            continue
        first = np.array([r["evals"][0][1] for r in rs])
        final = np.array([r["final"] for r in rs])
        for r, df, dl in zip(rs, first - first.mean(), final - final.mean()):
            early.append({"name": r["name"], "depth": r["depth"], "lr_mult": r["lr_mult"], "alphas": list(key[0]),
                          "first_step": r["evals"][0][0], "first_dev": float(df), "final_dev": float(dl)})
    fd = np.array([e["first_dev"] for e in early])
    ld = np.array([e["final_dev"] for e in early])
    r_early = float(np.corrcoef(fd, ld)[0, 1])
    slope = float((fd * ld).sum() / (fd**2).sum())
    big = [e for e in early if abs(e["final_dev"]) > 0.08]

    # reproducibility pair and throughput
    pilot = ROOT / "runs/seed_transfer/pilot/L8_s0_lr4.000e-03/metrics.jsonl"
    twin = next((r for r in runs if r["name"] == "L8_s0_x1"), None)
    repro = None
    if pilot.exists() and twin and twin["final"] is not None:
        pe = [json.loads(l) for l in pilot.read_text().splitlines() if '"eval"' in l]
        repro = {"pilot_final": pe[-1]["val_loss"], "stage_a_final": twin["final"],
                 "difference": twin["final"] - pe[-1]["val_loss"],
                 "pilot_evals": [p["val_loss"] for p in pe], "stage_a_evals": [v for _, v in twin["evals"]]}
    speeds = [r["train_flops"] / r["elapsed_s"] / 1e12 for r in runs if r["final"] is not None and r["elapsed_s"]]

    # the bimodal example cell: L0, x1.5
    example = [{"seed": r["init_seed"], "evals": r["evals"]} for r in runs
               if r["depth"] == L0 and r["lr_mult"] == 1.5 and r["final"] is not None and r["init_seed"] in seeds]
    return {
        "stage": stage, "settings": manifest["settings"], "status_counts": status, "balanced_seeds": seeds,
        "n_runs_used": len(seeds) * 35, "bootstrap_resamples": B, "landscape": landscape, "transfer": transfer,
        "variability": variability,
        "early": {"pearson": r_early, "r2": r_early**2, "slope": slope, "n": len(early),
                  "n_large": len(big), "large_runs": big, "points": early, "example_cell": example},
        "reproducibility": repro,
        "seed_conditioned": seed_conditioned(Y, mults, alphas, depths, seeds),
        "throughput_tflops": {"n": len(speeds), "fast": [s for s in speeds if s > 4], "slow": [s for s in speeds if s <= 4]},
    }


# ----------------------------------------------------------------------------------------------- figures

ALPHA_COLOR = {0.5: "#2a78d6", 0.75: "#eb6834", 1.0: "#1baf7a"}  # dataviz reference palette, slots 1-3
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _style(ax):
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def plot(stats: dict, out: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelcolor": INK, "text.color": INK})
    written = []
    alphas = stats["settings"]["alphas"]
    depths = sorted({c["depth"] for c in stats["landscape"]})
    n = len(stats["balanced_seeds"])

    # 1. landscapes, one panel per depth, one line per alpha
    fig, axes = plt.subplots(1, len(depths), figsize=(7.2, 3.1), sharey=True)
    for ax, L in zip(axes, depths):
        _style(ax)
        for c in [c for c in stats["landscape"] if c["depth"] == L]:
            if L == L0 and c["alpha"] != alphas[0]:
                continue
            color = MUTED if L == L0 else ALPHA_COLOR[c["alpha"]]
            label = "all α (identical at L0)" if L == L0 else f"α = {c['alpha']:g}"
            lr = np.asarray(c["lr"])
            mean, se = np.asarray(c["mean"]), np.asarray(c["se"])
            for row in c["per_seed"]:
                ax.plot(lr, row, "o", ms=2.5, color=color, alpha=0.35, zorder=1)
            ax.fill_between(lr, mean - se, mean + se, color=color, alpha=0.15, linewidth=0, zorder=2)
            ax.plot(lr, mean, "-o", lw=1.5, ms=4, color=color, label=label, zorder=3)
            k = int(np.argmin(mean))
            ax.plot(lr[k], mean[k], "*", ms=10, color=color, markeredgecolor="white", markeredgewidth=0.8, zorder=4)
        ax.axvline(stats["settings"]["center_lr"], color=MUTED, lw=0.8, ls="--", zorder=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(lr)
        ax.set_xticklabels([f"{v * 1e3:g}" for v in lr])
        ax.set_xlabel("η_base (×1e-3)")
        ax.set_title(f"L = {L}")
    axes[0].set_ylabel("final val loss (nats/token)")
    handles = {}
    for ax in axes:
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    order = [f"α = {a:g}" for a in alphas] + ["all α (identical at L0)"]
    fig.legend([handles[k] for k in order if k in handles], [k for k in order if k in handles], frameon=False,
               fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 0.93))
    fig.suptitle(f"Final loss vs base LR (mean ± se, {n} seeds; ★ grid optimum; dashed: proxy optimum)",
                 fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    written += _save(fig, out / "fig1_landscapes")

    # 2. optimum location vs depth
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    _style(ax)
    ax.axhspan(-1, 1, color=GRID, alpha=0.5, zorder=0)
    ax.set_ylim(-1.6, 3.0)
    ax.axhline(0, color=MUTED, lw=0.8, ls="--")
    offsets = {a: (i - (len(alphas) - 1) / 2) * 0.06 for i, a in enumerate(alphas)}
    for a in alphas:
        pts = [t for t in stats["transfer"] if t["alpha"] == a and t["vertex_log2"] is not None
               and not (t["vertex_outside_grid"] and t["vertex_log2"] < -1)]
        xs = np.array([t["depth"] * 2 ** offsets[a] for t in pts])
        ys = np.array([t["vertex_log2"] for t in pts])
        lo = np.array([t["vertex_log2_ci"][0] if t["vertex_log2_ci"] else np.nan for t in pts])
        hi = np.array([t["vertex_log2_ci"][1] if t["vertex_log2_ci"] else np.nan for t in pts])
        ax.errorbar(xs, ys, yerr=[ys - lo, hi - ys], fmt="-o", lw=1.5, ms=5, capsize=3, color=ALPHA_COLOR[a],
                    label=f"α = {a:g}")
        for t in stats["transfer"]:
            if t["alpha"] == a and (t["vertex_log2"] is None or (t["vertex_outside_grid"] and t["vertex_log2"] < -1)):
                # no interior optimum, or a vertex extrapolated below the grid
                edge = -1.0 if t["vertex_log2"] is not None else math.log2(t["argmin_mult"])
                ax.plot(t["depth"] * 2 ** offsets[a], edge - 0.12 if edge < 0 else edge + 0.12,
                        "v" if edge < 0 else "^", ms=7, color=ALPHA_COLOR[a])
    ax.annotate("optimum below the grid", (4, -1.12), xytext=(16, 0), textcoords="offset points", fontsize=7.5,
                color=MUTED, va="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks(depths)
    ax.set_xticklabels([str(d) for d in depths])
    ax.set_xlabel("depth L")
    ax.set_ylabel("optimal log2(η / η_proxy)")
    ax.set_title("Fitted optimum (95% seed bootstrap); band: LR grid", fontsize=8.5, color=MUTED)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    written += _save(fig, out / "fig2_optimum_vs_depth")

    # 3. early start predicts the final seed deviation
    e = stats["early"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.0))
    _style(ax1)
    fd = [p["first_dev"] for p in e["points"]]
    ld = [p["final_dev"] for p in e["points"]]
    ax1.axhline(0, color=GRID, lw=0.8)
    ax1.axvline(0, color=GRID, lw=0.8)
    ax1.plot(fd, ld, "o", ms=4, color=ALPHA_COLOR[0.5], alpha=0.6, markeredgecolor="white", markeredgewidth=0.5)
    xx = np.linspace(min(fd), max(fd), 10)
    ax1.plot(xx, e["slope"] * xx, color=MUTED, lw=1, ls="--")
    ax1.set_xlabel("deviation from cell mean, step 250")
    ax1.set_ylabel("deviation from cell mean, end")
    ax1.set_title(f"All completed runs (n = {e['n']}): r = {e['pearson']:.2f}", fontsize=8.5, color=MUTED)
    _style(ax2)
    ends = []
    for ex in e["example_cell"]:
        steps = [s for s, _ in ex["evals"]]
        vals = [v for _, v in ex["evals"]]
        ax2.plot(steps, vals, "-o", lw=1.5, ms=3, color=MUTED)
        ends.append((vals[-1], ex["seed"], steps[-1]))
    ends.sort()
    groups = []
    for v, seed, step in ends:
        if groups and v - groups[-1][0][0] < 0.06:
            groups[-1].append((v, seed, step))
        else:
            groups.append([(v, seed, step)])
    span = ax2.get_ylim()[1] - ax2.get_ylim()[0]
    placed = []
    for g in groups:  # labels pushed apart so they never overlap
        y = sum(v for v, _, _ in g) / len(g)
        if placed and y - placed[-1] < 0.06 * span:
            y = placed[-1] + 0.06 * span
        placed.append(y)
        label = ("seed " if len(g) == 1 else "seeds ") + ", ".join(str(seed) for _, seed, _ in sorted(g, key=lambda t: t[1]))
        ax2.annotate(label, (g[0][2], y), xytext=(4, 0), textcoords="offset points", fontsize=7.5, color=INK,
                     va="center", annotation_clip=False)
    ax2.set_xlabel("optimizer step")
    ax2.set_ylabel("val loss")
    ax2.set_title(f"L = {L0}, η = 1.5 × proxy, {n} seeds", fontsize=8.5, color=MUTED)
    ax2.set_xlim(right=ax2.get_xlim()[1] * 1.12)
    fig.tight_layout()
    written += _save(fig, out / "fig3_early_start")
    plt.close("all")
    return written


def plot_seed_conditioned(stats: dict, out: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sc = [c for c in stats["seed_conditioned"] if c["depth"] > L0]
    fig, axes = plt.subplots(1, len(sc) + 1, figsize=(7.6, 2.6), gridspec_kw={"width_ratios": [1.3] + [1] * len(sc),
                                                                             "wspace": 0.35})
    ax = axes[0]
    _style(ax)
    for i, c in enumerate(sc):
        rng = np.random.default_rng(i)
        ax.plot(i + rng.uniform(-0.12, 0.12, len(c["e"])), c["e"], "o", ms=4, color=ALPHA_COLOR[c["alpha"]], alpha=0.7,
                markeredgecolor="white", markeredgewidth=0.5)
        ax.plot([i - 0.25, i + 0.25], [c["e_mean"]] * 2, color=INK, lw=1.5)
    ax.axhline(0, color=MUTED, lw=0.8, ls="--")
    ax.set_xticks(range(len(sc)))
    ax.set_xticklabels([f"α = {c['alpha']:g}" for c in sc])
    ax.set_ylabel(f"own optimum shift, log2 ({L0} → 16)")
    ax.set_title("per-seed transfer error", fontsize=8.5, color=MUTED)
    vmax = max(np.max(c["R"]) for c in sc)
    for k, (ax, c) in enumerate(zip(axes[1:], sc)):
        im = ax.imshow(np.asarray(c["R"]), cmap="Blues", vmin=0, vmax=vmax)
        ax.set_title(f"R[i, j], α = {c['alpha']:g}", fontsize=8.5, color=MUTED)
        ax.set_xlabel("target seed j", fontsize=8)
        if k == 0:
            ax.set_ylabel("proxy seed i", fontsize=8)
        ax.tick_params(labelsize=7, colors=MUTED)
        ax.set_xticks(range(len(c["R"])))
        ax.set_yticks(range(len(c["R"])))
    fig.colorbar(im, ax=axes[1:].tolist(), fraction=0.025, pad=0.02, label="regret (nats)")
    written = _save(fig, out / "fig5_seed_conditioned")
    plt.close("all")
    return written


def plot_weak_convergence(summary: dict, out: Path) -> list[Path]:
    """|E f(L) - E f(2L)| against L (log-log) for alpha = 0.5, with 95% intervals and reference slopes."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    diffs = [d for d in summary["differences"] if d["alpha"] == 0.5]
    Ls = np.asarray([d["depth"] for d in diffs], dtype=float)
    for ax, (key, label) in zip(axes, (("inc_1", "|ΔE[inc_1]|"), ("token_cos", "|ΔE[token cos]|"))):
        _style(ax)
        y = np.abs([d[key]["mean"] for d in diffs])
        half = np.asarray([d[key]["hi"] - d[key]["mean"] for d in diffs])
        ax.errorbar(Ls, y, yerr=half, fmt="-o", lw=1.5, ms=5, capsize=3, color=ALPHA_COLOR[0.5], label="α = 0.5, measured")
        p = float(np.polyfit(np.log(Ls), np.log(y), 1)[0])
        for slope, ls in ((-1.0, ":"), (-0.5, "--")):
            ax.plot(Ls, y[0] * (Ls / Ls[0]) ** slope, ls, lw=1, color=MUTED, label=f"slope {slope:g}")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(Ls)
        ax.set_xticklabels([f"{int(L)}→{int(2 * L)}" for L in Ls], fontsize=7.5)
        ax.set_xlabel("depth pair")
        ax.set_title(f"{label}: fitted slope {p:.2f}", fontsize=8.5, color=MUTED)
        ax.legend(frameon=False, fontsize=7.5)
        from matplotlib.ticker import FuncFormatter
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if f"{v:.0e}"[0] in "2468" else ""))
    fig.suptitle(f"Weak convergence at initialization ({summary['n_seeds']} seeds): successive differences of expectations",
                 fontsize=8.5, color=MUTED)
    fig.tight_layout()
    written = _save(fig, out / "fig6_weak_convergence")
    plt.close("all")
    return written


def plot_init_mc(summary: dict, out: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    depths = summary["depths"]
    for ax, (obs, stat, label) in zip(axes, (("inc_1", "mean", "mean of rms(h_L - h_0) / rms(h_0)"),
                                             ("proj", "sd", "seed sd of <u, h_L - h_0> / rms(h_0)"))):
        _style(ax)
        for a in summary["alphas"]:
            cells = [c for c in summary["cells"] if c["alpha"] == a]
            ys = [c[obs][stat] for c in cells]
            ax.plot(depths, ys, "-o", lw=1.5, ms=5, color=ALPHA_COLOR[a], label=f"α = {a:g}")
            ref = np.asarray(depths, dtype=float) ** (0.5 - a)
            ax.plot(depths, ys[0] * ref / ref[0], ":", lw=1, color=ALPHA_COLOR[a])
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(depths)
        ax.set_xticklabels([str(d) for d in depths])
        ax.set_xlabel("depth L")
        ax.set_title(label, fontsize=9, color=MUTED)
        ax.legend(frameon=False, fontsize=8)
        from matplotlib.ticker import FuncFormatter, NullFormatter
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if f"{v:g}"[0] in "2468" else ""))
    fig.suptitle(f"Initialization Monte-Carlo, {summary['n_seeds']} seeds (dotted: L^(0.5 - α) through L = 8)",
                 fontsize=8.5, color=MUTED)
    fig.tight_layout()
    written = _save(fig, out / "fig4_init_mc")
    plt.close("all")
    return written


def _save(fig, stem: Path) -> list[Path]:
    paths = [stem.with_suffix(".png"), stem.with_suffix(".pdf")]
    fig.savefig(paths[0], dpi=200)
    fig.savefig(paths[1])
    return paths


# ----------------------------------------------------------------------------------------------- LaTeX tables


def _num(v, fmt="{:+.2f}"):
    return "--" if v is None else "$" + fmt.format(v).replace("-", "-") + "$"


def _ci(c, fmt="{:+.2f}"):
    return "" if not c else r"\,{\footnotesize[" + _num(c[0], fmt) + ", " + _num(c[1], fmt) + "]}"


def latex_tables(stats: dict, init_summary: dict | None, out: Path) -> list[Path]:
    """Booktabs tables generated from analysis.json (and the init Monte-Carlo summary), for the LaTeX report."""
    written = []
    alphas = stats["settings"]["alphas"]

    first = lambda c: (c["depth"] != L0, c["alpha"], c["depth"])  # the shared L0 row first, then by alpha and depth
    rows = []
    for t in sorted(stats["transfer"], key=first):
        if t["depth"] == L0 and t["alpha"] != alphas[0]:
            continue
        a = "all" if t["depth"] == L0 else f"{t['alpha']:g}"
        below = t["vertex_mult"] is not None and t["vertex_outside_grid"] and t["vertex_log2"] < -1
        if t["vertex_mult"] is None or below:
            vtx = r"\textit{edge}" if t["vertex_mult"] is None else r"\textit{below}"
        elif t["vertex_outside_grid"]:
            vtx = _num(t["vertex_mult"], "{:.2f}") + r"$^\dagger$"
        else:
            vtx = _num(t["vertex_mult"], "{:.2f}")
        shift = ("--" if t["depth"] == L0 or t["shift_log2"] is None or below
                 else _num(t["shift_log2"]) + _ci(t["shift_log2_ci"]))
        regret = "--" if t["depth"] == L0 else _num(t["regret"], "{:.3f}") + _ci(t["regret_ci"], "{:.2f}")
        corr = "--" if t["depth"] == L0 else _num(t["pearson"])
        rows.append(f"{a} & {t['depth']} & $\\times{t['argmin_mult']:g}$ & {vtx} & {shift} & {regret} & {corr} \\\\")
    body = "\n".join(rows)
    (out / "tab_transfer.tex").write_text(rf"""\begin{{tabular}}{{lrrrlll}}
\toprule
$\alpha$ & $L$ & grid argmin & vertex & shift $\Delta\log_2\eta^\star$ & regret (nats) & Pearson \\
\midrule
{body}
\bottomrule
\end{{tabular}}
""")
    written.append(out / "tab_transfer.tex")

    rows = []
    for v in sorted(stats["variability"], key=lambda v: (v["depth"] != L0, str(v["alpha"]), v["depth"])):
        a = v["alpha"] if isinstance(v["alpha"], str) else f"{v['alpha']:g}"
        rows.append(f"{a} & {v['depth']} & {_num(v['pooled_seed_sd'], '{:.3f}')} & {_num(v.get('median_seed_sd'), '{:.3f}')} & "
                    f"{_num(v['lr_effect_range'], '{:.3f}')} & {_num(v['seed_main_share'], '{:.2f}')} & "
                    f"{_num(v.get('seed_main_p'), '{:.3f}')} \\\\")
    null = stats["variability"][0]["null_share"]
    (out / "tab_variability.tex").write_text(rf"""\begin{{tabular}}{{lrrrrrr}}
\toprule
$\alpha$ & $L$ & pooled sd & median sd & LR effect & seed share (null ${null:.2f}$) & $p$ \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
""")
    written.append(out / "tab_variability.tex")

    seeds = stats["balanced_seeds"]
    rows = []
    for c in sorted(stats["landscape"], key=first):
        if c["depth"] == L0 and c["alpha"] != alphas[0]:
            continue
        a = "all" if c["depth"] == L0 else f"{c['alpha']:g}"
        best = int(np.argmin(c["mean"]))
        for j, m in enumerate(c["mults"]):
            vals = [row[j] for row in c["per_seed"]]
            sd = float(np.std(vals, ddof=1))
            mean = f"{c['mean'][j]:.3f}"
            mean = rf"\textbf{{{mean}}}" if j == best else mean
            lead = f"{a} & {c['depth']}" if j == 0 else " & "
            rows.append(f"{lead} & $\\times{m:g}$ & {c['lr'][j] * 1e3:g} & " + " & ".join(f"{v:.3f}" for v in vals)
                        + f" & {mean} & {sd:.3f} \\\\")
        rows.append(r"\addlinespace[2pt]")
    (out / "tab_per_seed.tex").write_text(rf"""\begin{{longtable}}{{lrrr{'r' * len(seeds)}rr}}
\toprule
$\alpha$ & $L$ & mult. & $\eta_{{\mathrm{{base}}}}$ ($10^{{-3}}$) & {' & '.join(f'seed {s}' for s in seeds)} & mean & sd \\
\midrule
\endhead
{chr(10).join(rows[:-1])}
\bottomrule
\end{{longtable}}
""")
    written.append(out / "tab_per_seed.tex")

    rows = []
    for c in stats.get("seed_conditioned", []):
        rows.append(f"{c['alpha']:g} & ${L0} \\to {c['depth']}$ & {_num(c['e_mean'])} & {_num(c['e_sd'], '{:.2f}')}{_ci(c['e_sd_ci'])} & "
                    f"{_num(c['R_own'], '{:.3f}')} & {_num(c['R_offdiag'], '{:.3f}')} & {_num(c['R_pop'], '{:.3f}')} & "
                    f"{_num(c['diag_minus_offdiag_p'], '{:.2f}')} & {_num(c['rank_spearman'])} ({_num(c['rank_p'], '{:.2f}')}) \\\\")
    if rows:
        (out / "tab_seed_conditioned.tex").write_text(rf"""\begin{{tabular}}{{llrlrrrrl}}
\toprule
$\alpha$ & depths & mean $e_s$ & sd $e_s$ & $R$ own & $R$ other & $R$ pop. & $p_{{\mathrm{{diag}}}}$ & rank $\rho$ ($p$) \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
""")
        written.append(out / "tab_seed_conditioned.tex")

    if init_summary:
        rows = []
        for e in init_summary["exponents"]:
            obs = r"$\mathbb{E}\,[\mathrm{inc}_1]$" if e["observable"] == "inc_1" else r"$\mathrm{sd}\,[\mathrm{proj}]$"
            rows.append(f"{e['alpha']:g} & {obs} & {_num(e['slope'], '{:+.3f}')}{_ci([e['lo'], e['hi']], '{:+.3f}')} & "
                        f"{_num(e['predicted'], '{:+.2f}')} \\\\")
        (out / "tab_init_exponents.tex").write_text(rf"""\begin{{tabular}}{{llll}}
\toprule
$\alpha$ & statistic & exponent $p$ (95\% bootstrap) & prediction $\tfrac12-\alpha$ \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
""")
        written.append(out / "tab_init_exponents.tex")
        rows = []
        for d in init_summary["differences"]:
            cells = []
            for k in ("inc_1", "token_cos"):
                c = d[k]
                cells.append(_num(c["mean"], "{:+.4f}") + (r" $\pm$ " + f"{c['hi'] - c['mean']:.4f}" if c["hi"] is not None else ""))
            rows.append(f"{d['alpha']:g} & ${d['depth']} \\to {d['next_depth']}$ & " + " & ".join(cells) + r" \\")
        (out / "tab_init_differences.tex").write_text(rf"""\begin{{tabular}}{{llll}}
\toprule
$\alpha$ & $L \to L'$ & $\mathbb{{E}}[\mathrm{{inc}}_1(L) - \mathrm{{inc}}_1(L')]$ & $\mathbb{{E}}[\cos(L) - \cos(L')]$ \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
""")
        written.append(out / "tab_init_differences.tex")
    return written


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--latex", action="store_true", help="write the LaTeX tables next to the figures")
    parser.add_argument("--init-mc", type=Path, default=None, help="init_mc summary.json to plot as fig4")
    parser.add_argument("--stage", choices=(STAGE, "var", "scale"), default=STAGE,
                        help="var / scale: the Stage S analysis (cluster/seed_transfer_stage_s.py)")
    args = parser.parse_args(argv)
    if args.stage != STAGE:
        import sys
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        import seed_transfer_stage_s
        seed_transfer_stage_s.run(args.stage, plot=args.plot, latex=args.latex)
        return
    out = ROOT / "results" / "seed_transfer" / STAGE
    out.mkdir(parents=True, exist_ok=True)
    stats = analyse()
    (out / "analysis.json").write_text(json.dumps(stats, indent=1, default=float) + "\n")
    print(f"wrote {(out / 'analysis.json').relative_to(ROOT)}: seeds {stats['balanced_seeds']}, status {stats['status_counts']}")
    if args.plot:
        for p in plot(json.loads((out / "analysis.json").read_text()), out):
            print(f"wrote {p.relative_to(ROOT)}")
        for p in plot_seed_conditioned(json.loads((out / "analysis.json").read_text()), out):
            print(f"wrote {p.relative_to(ROOT)}")
        if args.init_mc:
            init = json.loads(args.init_mc.read_text())
            for p in plot_init_mc(init, out) + plot_weak_convergence(init, out):
                print(f"wrote {p.relative_to(ROOT)}")
    if args.latex:
        init = json.loads(args.init_mc.read_text()) if args.init_mc else None
        for p in latex_tables(json.loads((out / "analysis.json").read_text()), init, out):
            print(f"wrote {p.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
