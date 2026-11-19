"""Partial look at Stage S `scale` (W 512, d_head 64) while its depth-32 runs are still finishing, plus the
early-training diagnostics of the run-to-run spread, measured on `var`.

  .venv/bin/python cluster/seed_transfer_scale_partial.py     # -> results/seed_transfer/scale/partial.json, figS6_*

What it computes (all measured, nothing modelled):
  - the 8-seed mean landscapes at L 8 and 16 (var, W 512, d_head 64) and every finished depth-32 scale run, with
    the difference (L32 run) - (L16 seed mean) per LR and alpha;
  - the seed residual of every var run (final loss minus the mean over seeds at the same W, d_head, L, alpha, LR):
    its sd at each eval step, its correlation with the val loss at step 250 and with the step at which the train
    loss first drops below 6.0 (escape from the initial plateau), and its correlation between neighbouring LRs,
    depths and alphas at the same seed;
  - duplicate pairs (var replicates and scale runs identical to var runs) by GPU pair.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seed_transfer_analysis as sta  # noqa: E402
import seed_transfer_stage_s as S  # noqa: E402

ROOT = S.ROOT
OUT = ROOT / "results" / "seed_transfer" / "scale"
SHAPE = (512, 64)
ESCAPE = 6.0  # train-loss level that marks the end of the initial plateau (~7.0)
SPIKE_STEPS, SPIKE_JUMP = 200, 0.15  # "early spike": the logged train loss rises by > 0.15 between two logs (every
# 10 steps) within the first 200 steps
GRID_EXTENSION = {8: (0.5, 2 ** -1.5), 32: (4.0, 2 ** 2.5)}  # proposed extra LR multipliers per depth (scale)


def curves(stage: str) -> dict:
    manifest = json.loads((ROOT / "configs" / "seed_transfer" / stage / "manifest.json").read_text())
    out = {}
    for task, e in enumerate(manifest["runs"]):
        p = ROOT / e["run_dir"] / "metrics.jsonl"
        if not p.exists():
            continue
        recs = [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
        tr = [r for r in recs if r["event"] == "train"]
        below = [r["step"] for r in tr if r["loss"] < ESCAPE]
        early = [r["loss"] for r in tr if r["step"] <= SPIKE_STEPS]
        out[task] = {"evals": {r["step"]: r["val_loss"] for r in recs if r["event"] == "eval"},
                     "escape": below[0] if below else math.nan,
                     "spike": bool(len(early) > 1 and np.max(np.diff(early)) > SPIKE_JUMP),
                     "train": [(r["step"], r["loss"], r["grad_norm"]) for r in tr]}
    return out


def seed_residuals(runs: list[dict], cur: dict) -> dict:
    """Per original var run: residual of the final loss (and of each eval) from the seed mean at its landscape
    point. Only points where every seed is complete enter."""
    groups = defaultdict(list)
    for r in runs:
        if not r["replicate"] and r["final"] is not None and math.isfinite(r["final"]):
            groups[(r["width"], r["head_dim"], r["depth"], r["alphas"], r["mult"])].append(r)
    res = {}
    for k, rs in groups.items():
        steps = sorted(set.intersection(*(set(cur[r["task"]]["evals"]) for r in rs)))
        E = np.array([[cur[r["task"]]["evals"][s] for s in steps] for r in rs])
        esc = np.array([cur[r["task"]]["escape"] for r in rs], float)
        for i, r in enumerate(rs):
            res[k + (r["seed"],)] = {"final": r["final"] - np.mean([q["final"] for q in rs]), "n": len(rs),
                                     "evals": dict(zip(steps, (E[i] - E.mean(axis=0)).tolist())),
                                     "escape": float(esc[i] - np.nanmean(esc)), "spike": cur[r["task"]]["spike"]}
    return res


def run_sd(res: dict, shape: tuple) -> float:
    """Per-run sd of the final loss at a fixed (W, d_head, L, alpha, LR), pooled over landscape points (each residual
    is around an n-seed mean, hence the n / (n - 1))."""
    v = [x["final"] ** 2 * x["n"] / (x["n"] - 1) for k, x in res.items() if k[:2] == shape]
    return float(np.sqrt(np.mean(v)))


def seed_main_effect(res: dict) -> list[dict]:
    """sd over seeds of a seed's mean residual (over all its LRs, depths and alphas), against the value it would have
    if residuals were independent of the seed (run sd / sqrt(points per seed))."""
    out = []
    for shape in sorted({k[:2] for k in res}):
        by = defaultdict(list)
        for k, x in res.items():
            if k[:2] == shape:
                by[k[5]].append(x["final"])
        means = np.array([np.mean(v) for v in by.values()])
        n = float(np.mean([len(v) for v in by.values()]))
        allr = np.array([x["final"] for k, x in res.items() if k[:2] == shape])
        k = len(means) - 1  # 95% range of sd(seed means) / null sd under no seed effect: sqrt(chi2_k / k)
        out.append({"shape": list(shape), "sd_seed_means": float(means.std(ddof=1)),
                    "null_sd": float(allr.std() / math.sqrt(n)), "points_per_seed": n, "n_seeds": len(means),
                    "null_ratio_95": [math.sqrt(S.chi2_quantile(0.025, k) / k), math.sqrt(S.chi2_quantile(0.975, k) / k)]})
    return out


def noise_vs_e(var_runs: list[dict], res: dict, rng) -> list[dict]:
    """Per (W, d_head, alpha), depth 8 -> 16: observed sd over seeds of the per-seed optimum shift e_s, and the sd
    that independent per-run noise would give, (a) with the duplicate-pair sigma of seed_transfer_stage_s and (b)
    with the per-run sd measured across seeds. Same refit procedure as seed_transfer_stage_s.seed_transfer."""
    mults = sorted({r["mult"] for r in var_runs})
    x = np.log2(np.asarray(mults))
    table = S.landscape_table(var_runs, mults)
    noise = S.noise_floor(S.duplicate_pairs(var_runs), sorted({(r["width"], r["head_dim"]) for r in var_runs}))
    out = []
    for cell in noise["cells"]:
        W, hd = cell["width"], cell["head_dim"]
        s_run = run_sd(res, (W, hd))
        for a in (0.5, 1.0):
            e, n_dup, n_run = [], [], []
            for s in range(8):
                y0, yt = table.get((W, hd, S.L0, (0.5, 1.0), s)), table.get((W, hd, 16, (a,), s))
                if y0 is None or yt is None:
                    continue
                t_dup = S.seed_transfer(x, y0, yt, cell["sigma_used"], rng, S.K_NOISE)
                t_run = S.seed_transfer(x, y0, yt, s_run, rng, S.K_NOISE)
                if t_dup and t_run:
                    e.append(t_dup["e"])
                    n_dup.append(t_dup["noise_var_e"])
                    n_run.append(t_run["noise_var_e"])
            out.append({"width": W, "head_dim": hd, "alpha": a, "n_seeds": len(e), "sd_e": float(np.std(e, ddof=1)),
                        "sigma_dup": cell["sigma_used"], "noise_sd_e_dup": float(np.sqrt(np.mean(n_dup))),
                        "sigma_run": s_run, "noise_sd_e_run": float(np.sqrt(np.mean(n_run)))})
    return out


def spikes(res: dict) -> dict:
    sp = np.array([x["spike"] for x in res.values()])
    fin = np.array([x["final"] for x in res.values()])
    return {"n_runs": len(sp), "n_spike": int(sp.sum()), "mean_resid_spike": float(fin[sp].mean()),
            "mean_resid_other": float(fin[~sp].mean())}


def cross_gpu_traces(var_runs: list[dict], scale_runs: list[dict], cv: dict, cs: dict) -> list[dict]:
    """scale runs identical to a var run on a different GPU type: val-loss gap (scale - var) at every eval."""
    index = {S.key(r): r for r in var_runs if not r["replicate"]}
    out = []
    for r in scale_runs:
        v = index.get(S.key(r))
        if not v or r["final"] is None or v["final"] is None or r["gpu"] == v["gpu"] or None in (r["gpu"], v["gpu"]):
            continue
        ev_s, ev_v = cs[r["task"]]["evals"], cv[v["task"]]["evals"]
        steps = sorted(set(ev_s) & set(ev_v))
        diverge = next((a[0] for a, b in zip(cs[r["task"]]["train"], cv[v["task"]]["train"]) if abs(a[1] - b[1]) > 1e-3), None)
        out.append({"name": r["name"], "gpus": [v["gpu"], r["gpu"]], "steps": steps,
                    "gap": [ev_s[s] - ev_v[s] for s in steps], "first_step_train_differs": diverge,
                    "var_task": v["task"], "scale_task": r["task"]})
    return out


def costs(scale_manifest: dict, scale_runs: list[dict]) -> dict:
    """Cost of the pending duplicate tasks, of the pending depth-32 tasks and of the proposed grid extension, from
    the manifest FLOPs and the median measured throughput per GPU type."""
    entries = scale_manifest["runs"]
    thr = defaultdict(list)
    for r in scale_runs:
        if r["tflops"] and r["gpu"] not in (None, "mixed"):
            thr[r["gpu"]].append(r["tflops"])
    tflops = {g: float(np.median(v)) for g, v in thr.items()}
    pending = [i for i, r in enumerate(scale_runs) if r["status"] == "missing"]
    flops = lambda ids: float(sum(entries[i]["train_flops"] for i in ids))
    per_depth = {e["depth"]: e["train_flops"] for e in entries}
    seeds = len({e["init_seed"] for e in entries})
    ext = {L: len(m) * seeds * (1 if L == S.L0 else 2) for L, m in GRID_EXTENSION.items()}
    groups = {"pending_duplicates_L8_L16": [i for i in pending if entries[i]["depth"] <= 16],
              "pending_L32": [i for i in pending if entries[i]["depth"] == 32]}
    out = {"tflops_median": tflops, "groups": {}}
    for name, ids in groups.items():
        f = flops(ids)
        out["groups"][name] = {"tasks": ids, "n": len(ids), "pflop": f / 1e15,
                               "gpu_hours": {g: f / t / 1e12 / 3600 for g, t in tflops.items()}}
    f = sum(n * per_depth[L] for L, n in ext.items())
    out["groups"]["proposed_grid_extension"] = {"runs": ext, "mults": {L: list(m) for L, m in GRID_EXTENSION.items()},
                                                "pflop": f / 1e15,
                                                "gpu_hours": {g: f / t / 1e12 / 3600 for g, t in tflops.items()}}
    return out


def vertices(var_stats: dict) -> list[dict]:
    """Seed-mean optimum per shape and depth from results/seed_transfer/var/analysis.json (the Stage S analysis)."""
    out = []
    for p in var_stats["population"]:
        by = {(t["alpha"], t["depth"]): t for t in p["transfer"]}
        for a in (0.5, 1.0):
            t8, t16 = by[(a, S.L0)], by[(a, 16)]
            out.append({"width": p["width"], "head_dim": p["head_dim"], "alpha": a, "n_seeds": len(p["seeds"]),
                        "vertex8": t8["vertex_log2"], "outside8": t8["vertex_outside_grid"], "argmin8": t8["argmin_mult"],
                        "vertex16": t16["vertex_log2"], "outside16": t16["vertex_outside_grid"],
                        "argmin16": t16["argmin_mult"], "regret": t16["regret"], "regret_ci": t16["regret_ci"]})
    return out


def depth32_tests(d32: dict, s_run: float) -> dict:
    """Depth convergence on the triple 8 -> 16 -> 32 at width 512 (seed means pooled over the LRs; seeds of each depth
    resampled independently), and the size of the per-run noise for reference."""
    rng = np.random.default_rng(0)
    out = {"sigma_run": s_run, "triple": []}
    for a in (0.5, 1.0):
        Y = {L: np.asarray(d32["rows"][f"{L}_{a:g}"]) for L in (8, 16, 32)}

        def stat(idx):
            mu = {L: Y[L][idx[L]].mean(axis=0) for L in Y}
            d1, d2 = float((mu[8] - mu[16]).mean()), float((mu[16] - mu[32]).mean())
            return d1, d2, d1 / d2 if d2 else math.nan
        d1, d2, R = stat({L: np.arange(len(Y[L])) for L in Y})
        draws = np.array([stat({L: rng.integers(0, len(Y[L]), len(Y[L])) for L in Y}) for _ in range(2000)])
        pos = draws[:, 2][draws[:, 2] > 0]
        out["triple"].append({"alpha": a, "d8_16": d1, "d16_32": d2, "R": R, "p": math.log2(R) if R > 0 else None,
                              "d8_16_ci": np.percentile(draws[:, 0], [2.5, 97.5]).tolist(),
                              "d16_32_ci": np.percentile(draws[:, 1], [2.5, 97.5]).tolist(),
                              "p_ci": np.percentile(np.log2(pos), [2.5, 97.5]).tolist() if len(pos) > 1800 else None,
                              "frac_R_le_1": float((draws[:, 2] <= 1).mean())})
    return out


def corr(pairs) -> dict:
    a = np.asarray(pairs, float)
    a = a[np.isfinite(a).all(axis=1)]
    return {"r": float(np.corrcoef(a[:, 0], a[:, 1])[0, 1]), "n": len(a)}


def early_stats(res: dict) -> dict:
    out = {"by_shape": [], "persistence": {}}
    keys = list(res)
    fin = [res[k]["final"] for k in keys]
    out["corr_final_val250"] = corr([(res[k]["evals"].get(250, math.nan), res[k]["final"]) for k in keys])
    out["corr_final_escape"] = corr([(res[k]["escape"], res[k]["final"]) for k in keys])
    out["final_resid_sd"] = float(np.sqrt(np.mean(np.square(fin))))
    steps = sorted({s for k in keys for s in res[k]["evals"]})
    for shape in sorted({k[:2] for k in keys}) + ["all"]:
        ks = [k for k in keys if shape == "all" or k[:2] == shape]
        # residuals around an n-seed mean: rescale by n / (n - 1) to estimate the per-run variance
        sd = {s: float(np.sqrt(np.mean([res[k]["evals"][s] ** 2 * res[k]["n"] / (res[k]["n"] - 1)
                                        for k in ks if s in res[k]["evals"]]))) for s in steps}
        out["by_shape"].append({"shape": shape if shape == "all" else list(shape), "run_sd_by_step": sd})
    mults = sorted({k[4] for k in keys})
    adj, dep, alp = [], [], []
    for (W, hd, L, al, m, s), v in res.items():
        i = mults.index(m)
        nxt = (W, hd, L, al, mults[i + 1], s) if i + 1 < len(mults) else None
        if nxt in res:
            adj.append((v["final"], res[nxt]["final"]))
        if L == S.L0:
            dep += [(v["final"], res[(W, hd, 16, (a,), m, s)]["final"]) for a in (0.5, 1.0) if (W, hd, 16, (a,), m, s) in res]
        if L == 16 and al == (0.5,) and (W, hd, 16, (1.0,), m, s) in res:
            alp.append((v["final"], res[(W, hd, 16, (1.0,), m, s)]["final"]))
    out["persistence"] = {"adjacent_lr": corr(adj), "depth_8_16": corr(dep), "alpha_05_1": corr(alp)}
    return out


def duplicate_table(var_runs: list[dict], scale_runs: list[dict]) -> list[dict]:
    pairs = S.duplicate_pairs(var_runs)
    index = {S.key(r): r for r in var_runs if not r["replicate"]}
    for r in scale_runs:
        v = index.get(S.key(r))
        if v and r["final"] is not None and v["final"] is not None and math.isfinite(r["final"]) and math.isfinite(v["final"]):
            pairs.append(S.pair_record(v, r, "var/scale"))
    by = defaultdict(list)
    for p in pairs:
        by[" / ".join(sorted(g or "?" for g in p["gpus"]))].append(p["diff"])
    return [{"gpus": g, "n": len(d), "rms_diff": float(np.sqrt(np.mean(np.square(d)))),
             "max_abs_diff": float(np.max(np.abs(d))), "exactly_equal": int(sum(x == 0 for x in d))}
            for g, d in sorted(by.items())]


def depth32(var_runs: list[dict], scale_runs: list[dict], mults: list[float]) -> dict:
    """Width 512, d_head 64: seed-mean landscapes at depth 8 and 16 (var, 8 seeds) and 32 (scale, 3 seeds), the depth-32
    minus depth-16 difference per LR, best grid points, and every depth-32 run."""
    W, hd = SHAPE
    tv, ts = S.landscape_table(var_runs, mults), S.landscape_table(scale_runs, mults)
    out = {"mults": mults, "reference": [], "runs": [], "rows": {}, "l32": [], "best": []}
    for a in (0.5, 1.0):
        for L, table, al, seeds in ((8, tv, (0.5, 1.0), range(8)), (16, tv, (a,), range(8)), (32, ts, (a,), range(3))):
            Y = np.array([table[(W, hd, L, al, s)] for s in seeds if (W, hd, L, al, s) in table
                          and np.isfinite(table[(W, hd, L, al, s)]).all()])
            out["rows"][f"{L}_{a:g}"] = Y.tolist()
            entry = {"depth": L, "alpha": a, "n_seeds": len(Y), "mean": Y.mean(axis=0).tolist(),
                     "se": (Y.std(axis=0, ddof=1) / math.sqrt(len(Y))).tolist()}
            if L < 32 and not (L == 8 and a == 1.0):
                out["reference"].append(dict(entry, alpha="all" if L == 8 else a))
            m = np.asarray(entry["mean"])
            k = int(np.argmin(m))
            C = np.polyfit(np.log2(mults), m, 2)
            vert = -C[1] / (2 * C[0]) if C[0] > 0 else None
            out["best"].append({"depth": L, "alpha": a, "argmin": mults[k], "min": float(m[k]),
                                "top_minus_min": float(m[-1] - m[k]),
                                "vertex_mult": None if vert is None else float(2 ** vert),
                                "vertex_inside": vert is not None and np.log2(mults[0]) < vert < np.log2(mults[-1])})
        r16 = np.asarray(out["rows"][f"16_{a:g}"]); r32 = np.asarray(out["rows"][f"32_{a:g}"])
        se = np.sqrt(r16.var(axis=0, ddof=1) / len(r16) + r32.var(axis=0, ddof=1) / len(r32))
        out["l32"].append({"alpha": a, "n_seeds": len(r32), "mean": r32.mean(axis=0).tolist(),
                           "se": (r32.std(axis=0, ddof=1) / math.sqrt(len(r32))).tolist(),
                           "minus_L16": (r32.mean(axis=0) - r16.mean(axis=0)).tolist(), "minus_L16_se": se.tolist(),
                           "seed_argmin": [mults[int(np.argmin(row))] for row in r32]})
    for r in scale_runs:
        if r["depth"] == 32 and r["final"] is not None:
            out["runs"].append({"name": r["name"], "alpha": r["alphas"][0], "seed": r["seed"], "mult": r["mult"],
                                "final": r["final"], "gpu": r["gpu"]})
    return out


def figure(d32: dict, early: dict, res: dict, out: Path) -> list[Path]:
    plt = S._plt()
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 6.9))
    axes[0, 1].sharey(axes[0, 0])
    mults = np.asarray(d32["mults"])
    depth_color = {8: sta.MUTED, 16: sta.ALPHA_COLOR[0.5], 32: sta.ALPHA_COLOR[0.75]}
    ref8 = next(e for e in d32["reference"] if e["depth"] == 8)
    for ax, a in zip(axes[0], (0.5, 1.0)):
        for e in (ref8, next(e for e in d32["reference"] if e["depth"] == 16 and e["alpha"] == a)):
            m, se = np.asarray(e["mean"]), np.asarray(e["se"])
            c = depth_color[e["depth"]]
            ax.fill_between(mults, m - se, m + se, color=c, alpha=0.18, linewidth=0)
            ax.plot(mults, m, "-o", lw=1.5, ms=4, color=c, label=f"L = {e['depth']}: mean of {e['n_seeds']} seeds ± se")
        e32 = next(e for e in d32["l32"] if e["alpha"] == a)
        m, se = np.asarray(e32["mean"]), np.asarray(e32["se"])
        ax.fill_between(mults, m - se, m + se, color=depth_color[32], alpha=0.18, linewidth=0)
        ax.plot(mults, m, "-o", lw=1.5, ms=4, color=depth_color[32], label=f"L = 32: mean of {e32['n_seeds']} seeds ± se")
        for q in d32["runs"]:
            if q["alpha"] == a:
                ax.plot(q["mult"], q["final"], "o", ms=3, color=depth_color[32], alpha=0.45, markeredgewidth=0,
                        label="L = 32: single runs")
        S._mult_axis(ax, mults)
        ax.grid(True, color=sta.GRID, linewidth=0.6)
        ax.set_title(f"α = {a:g}  (W 512, d_head 64)", fontsize=9)
        ax.set_xlabel("LR multiplier (centre 4e-3)")
        ax.set_ylabel("final val loss (nats)")
    S._figure_legend(fig, axes[0], y=1.04)
    ax = axes[1, 0]
    steps = sorted(int(s) for s in early["by_shape"][-1]["run_sd_by_step"])
    other = False
    for row in early["by_shape"]:
        sd = row["run_sd_by_step"]
        y = [sd[s] if s in sd else sd[str(s)] for s in steps]
        if row["shape"] == "all":
            ax.plot(steps, y, "-o", lw=2, ms=4, color=sta.INK, label="all 6 shapes pooled", zorder=3)
        elif tuple(row["shape"]) == SHAPE:
            ax.plot(steps, y, "-o", lw=1.5, ms=4, color=sta.ALPHA_COLOR[0.5], label="W 512, d_head 64", zorder=2)
        else:
            ax.plot(steps, y, "-", lw=0.8, color="#b9b8b3", zorder=1, label=None if other else "other shapes")
            other = True
    ax.set_ylim(0, None)
    ax.grid(True, color=sta.GRID, linewidth=0.6)
    ax.set_xlabel("training step (1,525 = 50M tokens)")
    ax.set_ylabel("run-to-run sd of val loss (nats)")
    ax.set_title("Seed spread at a fixed configuration and LR (var)", fontsize=9)
    ax.legend(frameon=False, fontsize=7)
    ax = axes[1, 1]
    xy = np.array([(v["evals"][250], v["final"]) for v in res.values() if 250 in v["evals"]])
    ax.plot(xy[:, 0], xy[:, 1], "o", ms=3, color=sta.ALPHA_COLOR[0.5], alpha=0.45, markeredgewidth=0)
    ax.axhline(0, color=sta.MUTED, lw=0.6)
    ax.axvline(0, color=sta.MUTED, lw=0.6)
    ax.grid(True, color=sta.GRID, linewidth=0.6)
    c = early["corr_final_val250"]
    ax.set_title(f"Final residual vs residual at step 250: r = {c['r']:.2f} (n = {c['n']})", fontsize=9)
    ax.set_xlabel("val loss at step 250 minus seed mean (nats)")
    ax.set_ylabel("final val loss minus seed mean (nats)")
    fig.tight_layout()
    paths = []
    for ext in ("png", "pdf"):
        p = out / f"figS6_scale_partial.{ext}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


GPU_SHORT = {"NVIDIA RTX A6000": "A6000", "Tesla P4": "P4", "Tesla T4": "T4", "Quadro RTX 4000": "RTX 4000"}
DEPTH_RAMP = {8: "#86b6ef", 16: "#2a78d6", 32: "#0d366b"}  # dataviz sequential blue, steps 250 / 450 / 700
WIDTH_COLOR = {128: sta.ALPHA_COLOR[0.5], 256: sta.ALPHA_COLOR[0.75], 512: sta.ALPHA_COLOR[1.0]}  # slots 1-3


def seed_stats(table: dict, key: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rows (seeds x LRs) of one landscape, and per LR the mean, the sd over seeds (ddof 1) and the seed count;
    unfinished runs (NaN) are left out point by point."""
    Y = np.array([table[k] for k in sorted(table) if k[:4] == key and np.isfinite(table[k]).any()])
    n = np.isfinite(Y).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nanmean(Y, axis=0)
        sd = np.where(n > 1, np.nanstd(Y, axis=0, ddof=1), np.nan)
    return Y, mean, sd, n


def figure_grid(var_runs: list[dict], scale_runs: list[dict], mults: list[float], out: Path) -> list[Path]:
    """Loss against LR for every width (columns) and head dimension x alpha (rows); depths 8 / 16 (var, 8 seeds,
    band = +-1 sd over seeds, dots = single runs) and 32 (scale, W 512 / d_head 64 only, seed 0 so far)."""
    plt = S._plt()
    table = S.landscape_table(var_runs, mults)
    t32 = S.landscape_table([r for r in scale_runs if r["depth"] == 32], mults)
    widths = sorted({r["width"] for r in var_runs})
    head_dims = sorted({r["head_dim"] for r in var_runs})
    rows = [(hd, a) for hd in head_dims for a in (0.5, 1.0)]
    m = np.asarray(mults)
    fig, axes = plt.subplots(len(rows), len(widths), figsize=(9.6, 2.45 * len(rows)), sharex=True)
    for j, W in enumerate(widths):
        for i, (hd, a) in enumerate(rows):
            ax = axes[i, j]
            if i:
                ax.sharey(axes[0, j])
            for L, key, tab in ((8, (W, hd, 8, (0.5, 1.0)), table), (16, (W, hd, 16, (a,)), table),
                                (32, (W, hd, 32, (a,)), t32)):
                Y, mean, sd, n = seed_stats(tab, key) if any(k[:4] == key for k in tab) else (None,) * 4
                if Y is None or not len(Y):
                    continue
                c = DEPTH_RAMP[L]
                for row in Y:
                    ax.plot(m, row, "o", ms=2.2, color=c, alpha=0.4, markeredgewidth=0, zorder=1)
                ax.fill_between(m, mean - sd, mean + sd, color=c, alpha=0.18, linewidth=0, zorder=2)
                ax.plot(m, mean, "-o", lw=1.6, ms=3.5, color=c, zorder=3,
                        label=f"L = {L}: mean over seeds, band ± 1 sd" + (" (both α)" if L == 8 else "")
                        + (" (scale, 3 seeds)" if L == 32 else ""))
                k = int(np.nanargmin(mean))
                ax.plot(m[k], mean[k], "*", ms=9, color=c, markeredgecolor="white", markeredgewidth=0.7, zorder=5)
            S._mult_axis(ax, mults)
            ax.tick_params(labelsize=7)
            ax.grid(True, color=sta.GRID, linewidth=0.6)
            ax.text(0.97, 0.95, f"{W // hd} heads", transform=ax.transAxes, ha="right", va="top", fontsize=7,
                    color=sta.MUTED)
            if i == 0:
                ax.set_title(f"width {W}", fontsize=9)
            if j == 0:
                ax.set_ylabel(f"d_head {hd}, α = {a:g}\nfinal val loss", fontsize=8)
            if i == len(rows) - 1:
                ax.set_xlabel("LR multiplier (× 4e-3)", fontsize=8)
    S._figure_legend(fig, axes, y=1.02)
    fig.tight_layout()
    paths = []
    for ext in ("png", "pdf"):
        p = out / f"figS8_landscapes_width_depth.{ext}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def sd_summary(var_runs: list[dict], mults: list[float]) -> list[dict]:
    """Seed sd per (d_head, L, W): root-mean of the per-LR variances over seeds (and over the two alphas at L 16),
    over all LRs, the two lowest and the three highest."""
    table = S.landscape_table(var_runs, mults)
    out = []
    for hd in sorted({r["head_dim"] for r in var_runs}):
        for L in (8, 16):
            for W in sorted({r["width"] for r in var_runs}):
                keys = [(W, hd, 8, (0.5, 1.0))] if L == 8 else [(W, hd, 16, (0.5,)), (W, hd, 16, (1.0,))]
                v = np.array([seed_stats(table, k)[2] ** 2 for k in keys])
                out.append({"head_dim": hd, "depth": L, "width": W, "sd_all": float(np.sqrt(np.nanmean(v))),
                            "sd_low": float(np.sqrt(np.nanmean(v[:, :2]))), "sd_high": float(np.sqrt(np.nanmean(v[:, 2:]))),
                            "low_mults": mults[:2], "high_mults": mults[2:]})
    return out


def figure_sd(var_runs: list[dict], mults: list[float], out: Path) -> list[Path]:
    """sd over seeds of the final loss at each LR, per width (colour) and depth (line style), one panel per head
    dimension (var; depth 16 pools the two alphas: root-mean of their variances)."""
    plt = S._plt()
    table = S.landscape_table(var_runs, mults)
    widths = sorted({r["width"] for r in var_runs})
    head_dims = sorted({r["head_dim"] for r in var_runs})
    m = np.asarray(mults)
    fig, axes = plt.subplots(1, len(head_dims), figsize=(9.2, 3.4), sharey=True)
    for ax, hd in zip(axes, head_dims):
        for W in widths:
            for L, keys, ls, mk in ((8, [(W, hd, 8, (0.5, 1.0))], "-", "o"),
                                    (16, [(W, hd, 16, (0.5,)), (W, hd, 16, (1.0,))], "--", "s")):
                var = np.nanmean([seed_stats(table, k)[2] ** 2 for k in keys], axis=0)
                ax.plot(m, np.sqrt(var), ls, marker=mk, lw=1.5, ms=4.5, color=WIDTH_COLOR[W],
                        markeredgecolor="white", markeredgewidth=0.6, label=f"width {W}, L = {L}")
        S._mult_axis(ax, mults)
        ax.grid(True, color=sta.GRID, linewidth=0.6)
        ax.set_title(f"d_head {hd}", fontsize=9)
        ax.set_xlabel("LR multiplier (× 4e-3)")
    top = max(max(l.get_ydata().max() for l in ax.get_lines()) for ax in axes)
    axes[0].set_ylim(0, 1.06 * top)
    axes[0].set_ylabel("sd over seeds of the final val loss (nats)")
    handles, labels = axes[0].get_legend_handles_labels()  # legend fills column by column: width per column
    order = sorted(range(len(labels)), key=lambda i: (int(labels[i].split()[1][:-1]), int(labels[i].split("L = ")[1])))
    fig.legend([handles[i] for i in order], [labels[i] for i in order], frameon=False, fontsize=7.5, ncol=3,
               loc="upper center", bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    paths = []
    for ext in ("png", "pdf"):
        p = out / f"figS9_seed_sd_width_depth.{ext}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def short(g: str) -> str:
    return " / ".join(GPU_SHORT.get(x.strip(), x.strip()) for x in g.split("/"))


def figure_pairs(traces: list[dict], early: dict, cv: dict, cs: dict, out: Path) -> list[Path]:
    """Left: train loss of the cross-GPU pair with the largest final gap. Right: val-loss gap of every cross-GPU
    pair against the step, with what two independent runs would give (sqrt(2) x run sd, W 512, d_head 64)."""
    plt = S._plt()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 3.4))
    # the example pair described in the report (fallback: the largest final gap)
    worst = next((t for t in traces if t["name"] == "W512_h64_a0.5_L16_s0_x2"),
                 max(traces, key=lambda t: abs(t["gap"][-1])))
    for task, curves_, gpu, c in ((worst["var_task"], cv, worst["gpus"][0], sta.ALPHA_COLOR[0.5]),
                                  (worst["scale_task"], cs, worst["gpus"][1], sta.ALPHA_COLOR[0.75])):
        tr = [t for t in curves_[task]["train"] if t[0] <= 400]
        a1.plot([t[0] for t in tr], [t[1] for t in tr], "-", lw=1.5, color=c, label=f"{GPU_SHORT.get(gpu, gpu)}")
    a1.set_title(f"{worst['name']}: same config and seed, two GPUs", fontsize=9)
    a1.set_xlabel("training step")
    a1.set_ylabel("train loss (nats)")
    a1.grid(True, color=sta.GRID, linewidth=0.6)
    a1.legend(frameon=False, fontsize=8)
    sd = next(r["run_sd_by_step"] for r in early["by_shape"] if r["shape"] == list(SHAPE))
    steps = sorted(int(s) for s in sd)
    for t in traces:
        hl = t is worst
        a2.plot(t["steps"], np.abs(t["gap"]), "-", lw=1.5 if hl else 0.9, color=sta.ALPHA_COLOR[0.75] if hl else "#b9b8b3",
                zorder=3 if hl else 1, label="pair on the left" if hl else None)
    a2.plot(steps, [math.sqrt(2) * sd[s] for s in steps], "--", lw=1.5, color=sta.INK,
            label="two independent runs (√2 × run sd)")
    a2.plot([], [], "-", lw=0.9, color="#b9b8b3", label=f"other cross-GPU pairs (n = {len(traces) - 1})")
    a2.set_ylim(0, None)
    a2.set_title("|val-loss gap| between the two copies", fontsize=9)
    a2.set_xlabel("training step")
    a2.set_ylabel("nats")
    a2.grid(True, color=sta.GRID, linewidth=0.6)
    a2.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    paths = []
    for ext in ("png", "pdf"):
        p = out / f"figS7_cross_gpu_pairs.{ext}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def _tab(name: str, spec: str, header: str, rows: list[str]) -> Path:
    path = OUT / f"tab_partial_{name}.tex"
    path.write_text("\\begin{tabular}{" + spec + "}\n\\toprule\n" + header + " \\\\\n\\midrule\n"
                    + " \\\\\n".join(rows) + " \\\\\n\\bottomrule\n\\end{tabular}\n")
    return path


def latex_tables(out: dict) -> list[Path]:
    paths = []
    rows = [f"{short(d['gpus'])} & {d['n']} & {d['exactly_equal']} & {d['rms_diff']:.4f} & {d['max_abs_diff']:.3f}"
            for d in out["duplicates"]]
    paths.append(_tab("duplicates", "lrrrr", "GPU pair & pairs & bitwise equal & rms difference & max $|$difference$|$",
                      rows))
    rows = [f"{c['width']} & {c['head_dim']} & {c['alpha']:g} & {c['n_seeds']} & {c['sd_e']:.2f} & {c['sigma_dup']:.4f} & "
            f"{c['noise_sd_e_dup']:.2f} & {c['sigma_run']:.4f} & {c['noise_sd_e_run']:.2f}" for c in out["noise_vs_e"]]
    paths.append(_tab("noise_e", "rrrr|r|rr|rr",
                      "$W$ & $d_\\text{head}$ & $\\alpha$ & seeds & sd of $e_s$ & $\\sigma_\\text{dup}$ & noise sd & "
                      "$\\sigma_\\text{run}$ & noise sd", rows))
    d32 = out["depth32"]
    mults = d32["mults"]
    rows = []
    for e in d32["l32"]:
        rows.append(f"{e['alpha']:g} & $L = 32$ & " + " & ".join(f"{m:.3f} ({s:.3f})" for m, s in zip(e["mean"], e["se"])))
        rows.append(f" & $L_{{32}} - L_{{16}}$ & " + " & ".join(f"${m:+.3f}$ ({s:.3f})" for m, s in
                                                             zip(e["minus_L16"], e["minus_L16_se"])))
    paths.append(_tab("depth32", "rl" + "c" * len(mults),
                      "$\\alpha$ & & " + " & ".join(f"$\\times{m:.3g}$" for m in mults), rows))
    rows = []
    for b in d32["best"]:
        if b["depth"] == 8 and b["alpha"] == 1.0:
            continue
        v = "none (concave)" if b["vertex_mult"] is None else f"$\\times{b['vertex_mult']:.2f}$" + ("" if b["vertex_inside"] else "$^\\dagger$")
        rows.append(f"{'all' if b['depth'] == 8 else format(b['alpha'], 'g')} & {b['depth']} & $\\times{b['argmin']:.3g}$ & "
                    f"{b['min']:.3f} & {v} & {b['top_minus_min']:.3f}")
    paths.append(_tab("depth32_best", "rrcrcr", "$\\alpha$ & depth & best grid point & loss there & vertex & "
                      "loss at $\\times2.83$ minus best", rows))
    rows = [f"{t['alpha']:g} & {t['d8_16']:.3f} [{t['d8_16_ci'][0]:.3f}, {t['d8_16_ci'][1]:.3f}] & "
            f"{t['d16_32']:.3f} [{t['d16_32_ci'][0]:.3f}, {t['d16_32_ci'][1]:.3f}] & {t['R']:.2f} & "
            + ("---" if t["p"] is None else f"{t['p']:.2f}") + " & "
            + ("---" if t["p_ci"] is None else f"[{t['p_ci'][0]:.2f}, {t['p_ci'][1]:.2f}]") + f" & {t['frac_R_le_1']:.2f}"
            for t in d32["tests"]["triple"]]
    paths.append(_tab("depth32_triple", "rcccccc", "$\\alpha$ & $E_8 - E_{16}$ [95\\%] & $E_{16} - E_{32}$ [95\\%] & $R$ & $p$ & "
                      "95\\% interval of $p$ & $P(R \\le 1)$", rows))
    rows = []

    def opt(v, L):
        x, outside, arg = v[f"vertex{L}"], v[f"outside{L}"], v[f"argmin{L}"]
        vert = "none (concave)" if x is None else f"$\\times{2 ** x:.2f}$" + ("$^\\dagger$" if outside else "")
        return f"$\\times{arg:.2g}$ & {vert}"

    for v in out["vertices"]:
        ci = v["regret_ci"]
        rows.append(f"{v['width']} & {v['head_dim']} & {v['alpha']:g} & {v['n_seeds']} & {opt(v, 8)} & {opt(v, 16)} & "
                    f"{v['regret']:.3f}" + (f" [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""))
    paths.append(_tab("vertices", "rrrrlllll", "$W$ & $d_\\text{head}$ & $\\alpha$ & seeds & "
                      "\\multicolumn{2}{l}{$L = 8$: best grid point, vertex} & "
                      "\\multicolumn{2}{l}{$L = 16$: best grid point, vertex} & regret (nats) [95\\%]", rows))
    steps = sorted(int(s) for s in out["early"]["by_shape"][0]["run_sd_by_step"])
    rows = []
    for r in out["early"]["by_shape"]:
        sd = r["run_sd_by_step"]
        lab = "all" if r["shape"] == "all" else f"{r['shape'][0]} / {r['shape'][1]}"
        rows.append(lab + " & " + " & ".join(f"{sd[s]:.3f}" for s in steps))
    paths.append(_tab("sd_by_step", "l" + "r" * len(steps), "$W$ / $d_\\text{head}$ & " +
                      " & ".join(f"{s:,}" for s in steps), rows))
    rows = [f"{m['shape'][0]} / {m['shape'][1]} & {m['points_per_seed']:.0f} & {m['sd_seed_means']:.4f} & "
            f"{m['null_sd']:.4f} & {m['sd_seed_means'] / m['null_sd']:.2f} & "
            f"[{m['null_ratio_95'][0]:.2f}, {m['null_ratio_95'][1]:.2f}]" for m in out["seed_main_effect"]]
    paths.append(_tab("seed_main", "lrrrrc", "$W$ / $d_\\text{head}$ & runs per seed & sd of seed means & "
                      "if no seed effect & ratio & 95\\% range if no effect", rows))
    sds = out["sd_width_depth"]
    widths = sorted({c["width"] for c in sds})
    rows = []
    for hd, L in sorted({(c["head_dim"], c["depth"]) for c in sds}):
        cells = [next(c for c in sds if (c["head_dim"], c["depth"], c["width"]) == (hd, L, W)) for W in widths]
        rows.append(f"{hd} & {L} & " + " & ".join(f"{c['sd_all']:.3f} & {c['sd_low']:.3f} & {c['sd_high']:.3f}"
                                                  for c in cells))
    paths.append(_tab("sd_width_depth", "rr" + "|rrr" * len(widths),
                      "& & " + " & ".join(f"\\multicolumn{{3}}{{c}}{{$W = {W}$}}" for W in widths) + " \\\\\n"
                      "$d_\\text{head}$ & $L$" + " & all & low & high" * len(widths), rows))
    return paths


def main() -> None:
    scale_manifest, scale_runs = S.load("scale")
    _, var_runs = S.load("var")
    mults = sorted({r["mult"] for r in var_runs})
    cv, cs = curves("var"), curves("scale")
    res = seed_residuals(var_runs, cv)
    early = early_stats(res)
    d32 = depth32(var_runs, scale_runs, mults)
    rng = np.random.default_rng(0)
    var_stats = json.loads((ROOT / "results" / "seed_transfer" / "var" / "analysis.json").read_text())
    traces = cross_gpu_traces(var_runs, scale_runs, cv, cs)
    d32["tests"] = depth32_tests(d32, run_sd(res, SHAPE))
    out = {"depth32": d32, "early": early, "duplicates": duplicate_table(var_runs, scale_runs),
           "noise_vs_e": noise_vs_e(var_runs, res, rng), "seed_main_effect": seed_main_effect(res),
           "spikes": spikes(res), "cross_gpu_traces": traces, "vertices": vertices(var_stats),
           "costs": costs(scale_manifest, scale_runs), "sd_width_depth": sd_summary(var_runs, mults),
           "status": {st: dict(sorted({r["status"]: sum(q["status"] == r["status"] for q in rs) for r in rs}.items()))
                      for st, rs in (("var", var_runs), ("scale", scale_runs))},
           "var_incomplete": [(r["name"], r["status"]) for r in var_runs if r["final"] is None],
           "var_gpus": dict(sorted({g: sum(r["gpu"] == g for r in var_runs) for g in {r["gpu"] for r in var_runs}}.items(),
                                   key=lambda kv: str(kv[0])))}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "partial.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps({k: out[k] for k in ("status", "var_incomplete", "var_gpus", "duplicates", "spikes",
                                           "seed_main_effect", "costs")}, indent=1, default=float))
    print("early:", json.dumps({k: early[k] for k in ("corr_final_val250", "corr_final_escape", "final_resid_sd", "persistence")}))
    for c in out["noise_vs_e"]:
        print(f"  W{c['width']} h{c['head_dim']} a{c['alpha']:g}: sd e {c['sd_e']:.2f}  noise (dup {c['sigma_dup']:.4f}) "
              f"{c['noise_sd_e_dup']:.2f}  noise (run {c['sigma_run']:.4f}) {c['noise_sd_e_run']:.2f}")
    for t in traces:
        print(f"  pair {t['name']:30s} {t['gpus']} diverges at {t['first_step_train_differs']} gap250 "
              f"{t['gap'][0]:+.3f} final {t['gap'][-1]:+.3f}")
    for e in d32["l32"]:
        print(f"  L32 a{e['alpha']:g} mean", " ".join(f"{m:.3f}" for m in e["mean"]), "| minus L16",
              " ".join(f"{m:+.3f}({s:.3f})" for m, s in zip(e["minus_L16"], e["minus_L16_se"])), "| seed argmins", e["seed_argmin"])
    for b in d32["best"]:
        print("  best", b)
    for t in d32["tests"]["triple"]:
        print("  triple", t)
    paths = figure(d32, early, res, OUT) + figure_pairs(traces, early, cv, cs, OUT) + latex_tables(out)
    paths += figure_grid(var_runs, scale_runs, mults, OUT) + figure_sd(var_runs, mults, OUT)
    for p in paths:
        print("wrote", p)


if __name__ == "__main__":
    main()
