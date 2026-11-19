"""Analysis of Stage S of the seed-transfer campaign (docs/seed_conditioned_transfer_campaign.md, H10 and Stage S):
`var` (width x head dimension, depth 8 -> 16) and `scale` (width 512, depths 8 / 16 / 32).

  .venv/bin/python cluster/seed_transfer_analysis.py --stage var                    # -> results/seed_transfer/var/
  .venv/bin/python cluster/seed_transfer_analysis.py --stage var --plot --latex
  .venv/bin/python cluster/seed_transfer_analysis.py --stage scale --plot --latex   # takes the var runs it lacks

Inputs: configs/seed_transfer/<stage>/manifest.json, the run folders it names (status.json, metrics.jsonl) and the
Slurm logs logs/cluster/seedtr_<stage>.<job>_<task>.out, whose "node ... gpu ..." line gives the GPU of each run. It
works on partial results: missing runs are counted, and a seed enters a statistic once the runs it needs are done.
Outputs: analysis.json (all statistics), runs_tidy.csv (one row per run), and with --plot / --latex the figures and
booktabs tables, in results/seed_transfer/<stage>/.

Per-seed optimum. For a landscape (W, d_head, alpha, L, seed s), x = log2(LR multiplier) on the 5-point grid and
q_s,L is the least-squares parabola through the final losses:
  x*_s(L) = minimiser of q_s,L over the scanned interval: the vertex when it lies inside, else the better end (no
            extrapolation; optima at an end are counted as "edge")
  e_s     = x*_s(L) - x*_s(L0)                    per-seed depth-transfer error, L0 = 8 (protocol H10)
  r_s     = q_s,L(x*_s(L0)) - q_s,L(x*_s(L))      regret of the seed's own proxy optimum on its fitted target curve
The grid versions (argmin over the 5 points, regret read off the grid) are reported too. A diverged run leaves its
point out: 4 of 5 points are enough, and the interval shrinks to the finite points.

Noise floor. Duplicate runs (same config and seed, LR x1) give the run-to-run sd sigma = rms(difference) / sqrt(2)
per (W, d_head), also split into pairs on the same and on different GPU types (chi-square intervals). sigma is
propagated to e_s and r_s by refitting each seed's two landscapes with N(0, sigma^2) added to every point (parametric
bootstrap; assumes one sigma at every LR), and the mean propagated variance is subtracted from Var_s(e), Var_s(r).

H10. Per (W, d_head, alpha): mean, sd and variance over seeds of e_s and r_s, raw and noise-corrected; 95% percentile
intervals from a seed bootstrap (the duplicate pairs are resampled too, for the correction). Per alpha: least-squares
fit of log Var_s(e) on log W and log d_head (Var ~ W^b_W d_head^b_d), with intervals from resampling the seeds of
each cell independently; cells with the same number of heads (128/16 and 512/64: 8 heads) are compared directly.

H1 (population transfer), per (W, d_head): seed-mean landscapes, vertex shift, regret of the proxy's argmin and
landscape correlation (the Stage A functions of seed_transfer_analysis.py), with seed-bootstrap intervals when at
least 5 seeds are complete; the uncoupled seed control (regret matrix, seed ranks) from 3 seeds.

GPU check. Final losses minus the cell mean over seeds and minus the landscape mean over LRs, by GPU type, with a
permutation test (labels shuffled within each (W, d_head)); duplicate pairs by GPU pair. Resumed runs (the trainer
logged a "resume") may have trained on two GPUs: they are flagged and left out of the check.

scale reuses var: a scale run that is not complete is replaced by the var run with the same configuration (W 512,
d_head 64, depths 8 and 16, seeds 0-2, same LR); when both are complete they are extra duplicate pairs.
"""

from __future__ import annotations

import csv
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seed_transfer_analysis as sta  # noqa: E402  (Stage A statistics and figure style)

ROOT = sta.ROOT
L0 = sta.L0
B = 2000  # bootstrap resamples
K_NOISE = 2000  # noise draws per seed, for the propagated noise floor
MIN_POINTS = 4  # finite points a landscape needs (one diverged run allowed)
MIN_BOOT_SEEDS = 5  # fewer seeds: point estimates only
MIN_PAIRS = 3  # duplicate pairs for a per-(W, d_head) noise floor; fewer: the pooled one
Z975 = 1.959963984540054
NODE_LINE = re.compile(r"^node (\S+) gpu (.+?)\s*$")
ALREADY = re.compile(r"^run already (completed|diverged)")


# ----------------------------------------------------------------------------------------------- runs


def gpu_from_logs(stage: str, task: int, root: Path = ROOT) -> tuple[list[str], list[str]]:
    """Nodes and GPU names of the Slurm sessions that trained array task `task`: every log of every submission
    (a requeued task appends a session), skipping sessions that found the run already finished."""
    nodes, gpus = [], []
    for log in sorted((root / "logs" / "cluster").glob(f"seedtr_{stage}.*_{task}.out")):
        session = None
        for line in log.read_text(errors="replace").splitlines() + [None]:
            if line is None or line.startswith(f"task {task}:"):
                if session and session["node"] and not session["already"]:
                    nodes.append(session["node"])
                    gpus.append(session["gpu"])
                session = {"node": None, "gpu": None, "already": False}
                continue
            if session is None:
                continue
            m = NODE_LINE.match(line)
            if m and session["node"] is None:
                session["node"], session["gpu"] = m.group(1), m.group(2)
            elif ALREADY.match(line):
                session["already"] = True
    return nodes, gpus


def record(stage: str, task: int, e: dict, root: Path = ROOT) -> dict:
    d = root / e["run_dir"]
    status = json.loads((d / "status.json").read_text())["status"] if (d / "status.json").exists() else (
        "started" if d.exists() else "missing")
    evals, resumed, elapsed = [], False, None
    if (d / "metrics.jsonl").exists():
        records = [json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines() if l.strip()]
        evals = [(r["step"], r["val_loss"]) for r in records if r.get("event") == "eval"]
        resumed = any(r.get("event") == "resume" for r in records)
        trains = [r for r in records if r.get("event") == "train"]
        if trains and not resumed:
            elapsed = trains[-1]["elapsed_s"]
    final = None
    if status == "diverged":
        final = math.inf
    elif status == "completed" and evals and evals[-1][0] == e["steps"]:
        final = float(evals[-1][1]) if math.isfinite(evals[-1][1]) else math.inf
    nodes, gpus = gpu_from_logs(stage, task, root)
    names = sorted(set(gpus))
    if len(names) > 1:
        gpu = "mixed"
    elif names and not (resumed and len(gpus) < 2):  # a resumed run with one logged session: earlier GPU unknown
        gpu = names[0]
    else:
        gpu = None
    return {"stage": stage, "task": task, "name": e["name"], "width": e["width"], "head_dim": e["head_dim"],
            "heads": e["heads"], "depth": e["depth"], "alphas": tuple(float(a) for a in e["alphas"]),
            "seed": e["init_seed"], "lr": e["lr"], "mult": round(float(e["lr_mult"]), 4),
            "replicate": e.get("replicate", 0), "params": e["params_total"], "train_flops": e["train_flops"],
            "status": status, "final": final, "first_eval_loss": evals[0][1] if evals else None, "resumed": resumed,
            "tflops": e["train_flops"] / elapsed / 1e12 if final is not None and elapsed else None,
            "nodes": sorted(set(nodes)), "gpu": gpu}


def load(stage: str, root: Path = ROOT) -> tuple[dict, list[dict]]:
    manifest = json.loads((root / "configs" / "seed_transfer" / stage / "manifest.json").read_text())
    return manifest, [record(stage, task, e, root) for task, e in enumerate(manifest["runs"])]


def key(r: dict) -> tuple:
    return r["width"], r["head_dim"], r["depth"], r["alphas"], r["seed"], r["mult"]


def landscape_table(runs: list[dict], mults: list[float]) -> dict:
    """{(W, d_head, L, alphas, seed): finals over the multipliers} for the original runs (NaN: not done, inf:
    diverged)."""
    pos = {m: i for i, m in enumerate(mults)}
    table = {}
    for r in runs:
        if r["replicate"]:
            continue
        y = table.setdefault((r["width"], r["head_dim"], r["depth"], r["alphas"], r["seed"]), np.full(len(mults), np.nan))
        if r["final"] is not None:
            y[pos[r["mult"]]] = r["final"]
    return table


# ----------------------------------------------------------------------------------------------- per-seed optima


def fit_rows(x: np.ndarray, Y: np.ndarray, lo: float, hi: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Least-squares parabolas through each row of Y (k, n) at the points x (n,). Returns the coefficients (k, 3),
    the minimisers over [lo, hi] (k,) and whether each minimiser is an end of the interval (k,)."""
    C = Y @ np.linalg.pinv(np.stack([x * x, x, np.ones_like(x)], axis=1)).T
    a, b = C[:, 0], C[:, 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        v = -b / (2 * a)
    inside = (a > 0) & (v > lo) & (v < hi)
    ends = np.where(a * lo * lo + b * lo <= a * hi * hi + b * hi, lo, hi)
    return C, np.where(inside, v, ends), ~inside


def qval(C: np.ndarray, t):
    return C[..., 0] * t * t + C[..., 1] * t + C[..., 2]


def fit_landscape(x: np.ndarray, y: np.ndarray) -> dict | None:
    """None until every run of the landscape is done (NaN) or if fewer than MIN_POINTS are finite."""
    m = np.isfinite(y)
    if np.isnan(y).any() or m.sum() < MIN_POINTS:
        return None
    xs, ys = x[m], y[m]
    C, xstar, edge = fit_rows(xs, ys[None, :], float(xs.min()), float(xs.max()))
    return {"C": C[0], "x": float(xstar[0]), "edge": bool(edge[0]), "lo": float(xs.min()), "hi": float(xs.max()),
            "mask": m, "rmse": float(np.sqrt(np.mean((ys - qval(C[0], xs)) ** 2))), "grid_x": float(xs[np.argmin(ys)])}


def seed_transfer(x: np.ndarray, y0: np.ndarray, yt: np.ndarray, sigma: float | None, rng, k: int = K_NOISE) -> dict | None:
    """e_s, r_s (fitted and grid) of one seed from its proxy (y0) and target (yt) landscapes, and the variance of
    e_s and r_s that run-to-run noise of sd sigma would produce."""
    f0, ft = fit_landscape(x, y0), fit_landscape(x, yt)
    if f0 is None or ft is None:
        return None
    x0 = min(max(f0["x"], ft["lo"]), ft["hi"])
    proxy_arg = int(np.argmin(np.where(np.isfinite(y0), y0, np.inf)))
    out = {"x0": f0["x"], "xt": ft["x"], "e": ft["x"] - f0["x"], "r": float(qval(ft["C"], x0) - qval(ft["C"], ft["x"])),
           "edge0": f0["edge"], "edget": ft["edge"], "rmse0": f0["rmse"], "rmset": ft["rmse"],
           "e_grid": ft["grid_x"] - f0["grid_x"], "r_grid": float(yt[proxy_arg] - yt[np.isfinite(yt)].min()),
           "noise_var_e": None, "noise_var_r": None}
    if sigma:
        m0, mt = f0["mask"], ft["mask"]
        _, x0k, _ = fit_rows(x[m0], y0[m0] + rng.normal(0.0, sigma, (k, int(m0.sum()))), f0["lo"], f0["hi"])
        Ct, xtk, _ = fit_rows(x[mt], yt[mt] + rng.normal(0.0, sigma, (k, int(mt.sum()))), ft["lo"], ft["hi"])
        rk = qval(Ct, np.clip(x0k, ft["lo"], ft["hi"])) - qval(Ct, xtk)
        out["noise_var_e"] = float(np.var(xtk - x0k, ddof=1))
        out["noise_var_r"] = float(np.var(rk, ddof=1))
    return out


# ----------------------------------------------------------------------------------------------- noise floor


def chi2_quantile(p: float, k: int) -> float:
    """Wilson-Hilferty approximation (no scipy on the cluster)."""
    z = Z975 if p > 0.5 else -Z975
    return k * (1 - 2 / (9 * k) + z * math.sqrt(2 / (9 * k))) ** 3


def sigma_stats(diffs) -> dict:
    """Run-to-run sd from duplicate differences d ~ N(0, 2 sigma^2): sum d^2 / (2 sigma^2) ~ chi2(n)."""
    d = np.asarray([v for v in diffs], dtype=float)
    n = len(d)
    if n == 0:
        return {"n": 0, "sigma": None, "sigma_ci": None, "mean_diff": None}
    ss = float((d**2).sum() / 2)
    return {"n": n, "sigma": math.sqrt(ss / n),
            "sigma_ci": [math.sqrt(ss / chi2_quantile(0.975, n)), math.sqrt(ss / chi2_quantile(0.025, n))],
            "mean_diff": float(d.mean())}


def pair_record(a: dict, b: dict, kind: str) -> dict:
    known = all(r["gpu"] not in (None, "mixed") for r in (a, b))
    return {"width": a["width"], "head_dim": a["head_dim"], "depth": a["depth"], "alphas": list(a["alphas"]),
            "seed": a["seed"], "mult": a["mult"], "names": [a["name"], b["name"]], "diff": b["final"] - a["final"],
            "gpus": [a["gpu"], b["gpu"]], "same_gpu": a["gpu"] == b["gpu"] if known else None, "kind": kind}


def duplicate_pairs(runs: list[dict]) -> list[dict]:
    done = lambda r: r["final"] is not None and math.isfinite(r["final"])
    originals = {key(r): r for r in runs if not r["replicate"]}
    return [pair_record(originals[key(r)], r, "replicate") for r in runs
            if r["replicate"] and done(r) and key(r) in originals and done(originals[key(r)])]


def noise_floor(pairs: list[dict], shapes: list[tuple]) -> dict:
    def split(ps):
        return {"all": sigma_stats(p["diff"] for p in ps),
                "same_gpu": sigma_stats(p["diff"] for p in ps if p["same_gpu"] is True),
                "different_gpu": sigma_stats(p["diff"] for p in ps if p["same_gpu"] is False),
                "unknown_gpu": sum(p["same_gpu"] is None for p in ps)}

    pooled = split(pairs)
    cells = []
    for W, hd in shapes:
        c = split([p for p in pairs if (p["width"], p["head_dim"]) == (W, hd)])
        if c["all"]["n"] >= MIN_PAIRS:
            used, source = c["all"]["sigma"], "cell"
        elif pooled["all"]["n"] >= MIN_PAIRS:
            used, source = pooled["all"]["sigma"], "pooled"
        else:
            used, source = None, "none"
        cells.append({"width": W, "head_dim": hd, **c, "sigma_used": used, "sigma_source": source})
    by_pair = {}
    for p in pairs:
        if p["same_gpu"] is None:
            continue
        g = tuple(sorted(p["gpus"]))
        by_pair.setdefault(g, []).append(p["diff"] if tuple(p["gpus"]) == g else -p["diff"])
    return {"pairs": pairs, "pooled": pooled, "cells": cells,
            "by_gpu_pair": [{"gpus": list(g), "n": len(v), "mean_diff": float(np.mean(v)),
                             "rms_diff": float(np.sqrt(np.mean(np.square(v))))} for g, v in sorted(by_pair.items())]}


# ----------------------------------------------------------------------------------------------- H10 statistics


def _pct(v) -> list[float]:
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


def h10_cell(items: list[dict], sigma: float | None, diffs: list[float], rng, n_boot: int) -> tuple[dict, dict | None]:
    """Seed statistics of e_s and r_s for one (W, d_head, alpha, L), and the bootstrap draws of the variances."""
    n = len(items)
    out = {"n_seeds": n, "seeds": [i["seed"] for i in items]}
    if n < 2:
        return out, None
    e, r = np.array([i["e"] for i in items]), np.array([i["r"] for i in items])
    eg, rg = np.array([i["e_grid"] for i in items]), np.array([i["r_grid"] for i in items])
    ve, vr = float(np.var(e, ddof=1)), float(np.var(r, ddof=1))
    ne = float(np.mean([i["noise_var_e"] for i in items])) if sigma else None
    nr = float(np.mean([i["noise_var_r"] for i in items])) if sigma else None
    out.update({
        "e_mean": float(e.mean()), "e_sd": math.sqrt(ve), "e_var": ve, "e_var_noise": ne,
        "e_var_corrected": None if ne is None else ve - ne,
        "e_sd_corrected": None if ne is None else math.sqrt(max(ve - ne, 0.0)),
        "e_robust_sd": float(1.4826 * np.median(np.abs(e - np.median(e)))),
        "e_grid_mean": float(eg.mean()), "e_grid_sd": float(eg.std(ddof=1)),
        "r_mean": float(r.mean()), "r_sd": math.sqrt(vr), "r_var": vr, "r_var_noise": nr,
        "r_var_corrected": None if nr is None else vr - nr,
        "r_sd_corrected": None if nr is None else math.sqrt(max(vr - nr, 0.0)),
        "r_grid_mean": float(rg.mean()), "r_grid_sd": float(rg.std(ddof=1)) if np.isfinite(rg).all() else None,
        "n_edge": int(sum(i["edge0"] or i["edget"] for i in items)),
        "fit_rmse_median": float(np.median([v for i in items for v in (i["rmse0"], i["rmset"])])),
    })
    if n < MIN_BOOT_SEEDS or not n_boot:
        return out, None
    picks = rng.integers(0, n, (n_boot, n))
    ve_b, vr_b = np.var(e[picks], axis=1, ddof=1), np.var(r[picks], axis=1, ddof=1)
    scale = np.ones(n_boot)
    if sigma and len(diffs):
        d = np.asarray(diffs, dtype=float)
        scale = (d[rng.integers(0, len(d), (n_boot, len(d)))] ** 2).mean(axis=1) / 2 / sigma**2
    vec_b = None if ne is None else ve_b - ne * scale
    vrc_b = None if nr is None else vr_b - nr * scale
    out.update({"e_mean_ci": _pct(e[picks].mean(axis=1)), "e_sd_ci": _pct(np.sqrt(ve_b)), "e_var_ci": _pct(ve_b),
                "e_var_corrected_ci": None if vec_b is None else _pct(vec_b),
                "r_mean_ci": _pct(r[picks].mean(axis=1)), "r_sd_ci": _pct(np.sqrt(vr_b)),
                "r_var_corrected_ci": None if vrc_b is None else _pct(vrc_b)})
    return out, {"e_var": ve_b, "e_var_corrected": vec_b, "r_var": vr_b, "r_var_corrected": vrc_b}


def h10_regression(h10: list[dict], boot: dict, alpha: float, depth: int, field: str) -> dict | None:
    """log Var = c + b_W log W + b_d log d_head over the (W, d_head) cells of one alpha and target depth."""
    cells = [c for c in h10 if c["alpha"] == alpha and c["depth"] == depth and (c.get(field) or 0) > 0
             and boot.get((c["width"], c["head_dim"], alpha, depth), {}).get(field) is not None]
    if len(cells) < 4 or len({c["width"] for c in cells}) < 2 or len({c["head_dim"] for c in cells}) < 2:
        return None
    X = np.column_stack([np.ones(len(cells)), np.log([c["width"] for c in cells]), np.log([c["head_dim"] for c in cells])])
    P = np.linalg.pinv(X)
    coef = P @ np.log([c[field] for c in cells])
    V = np.stack([boot[(c["width"], c["head_dim"], alpha, depth)][field] for c in cells])  # cells x n_boot
    ok = (V > 0).all(axis=0)
    Cb = P @ np.log(V[:, ok])
    resid = np.log([c[field] for c in cells]) - X @ coef
    return {"alpha": alpha, "depth": depth, "field": field, "cells": [[c["width"], c["head_dim"]] for c in cells],
            "intercept": float(coef[0]), "b_width": float(coef[1]), "b_head_dim": float(coef[2]),
            "b_heads_at_fixed_width": float(-coef[2]),
            "b_width_ci": _pct(Cb[1]) if ok.sum() else None, "b_head_dim_ci": _pct(Cb[2]) if ok.sum() else None,
            "boot_used": int(ok.sum()), "boot_total": int(len(ok)),
            "residual_sd": float(np.sqrt((resid**2).sum() / max(len(cells) - 3, 1)))}


def same_heads(h10: list[dict], boot: dict) -> list[dict]:
    """Cells with the same number of heads (W / d_head): sd ratio of e_s, widest over narrowest."""
    out = []
    for a, L in sorted({(c["alpha"], c["depth"]) for c in h10}):
        groups = {}
        for c in h10:
            if (c["alpha"], c["depth"]) == (a, L) and (c.get("e_var") or 0) > 0:
                groups.setdefault(c["heads"], []).append(c)
        for heads, cs in sorted(groups.items()):
            if len(cs) < 2:
                continue
            small, large = min(cs, key=lambda c: c["width"]), max(cs, key=lambda c: c["width"])
            bs, bl = (boot.get((c["width"], c["head_dim"], a, L)) for c in (small, large))
            ci = None
            if bs and bl:
                ok = (bs["e_var"] > 0) & (bl["e_var"] > 0)
                ci = _pct(np.sqrt(bl["e_var"][ok] / bs["e_var"][ok]))
            out.append({"alpha": a, "depth": L, "heads": heads, "small": [small["width"], small["head_dim"]],
                        "large": [large["width"], large["head_dim"]],
                        "sd_ratio": math.sqrt(large["e_var"] / small["e_var"]), "sd_ratio_ci": ci})
    return out


# ----------------------------------------------------------------------------------------------- H1, GPU check


def population(table: dict, shape: tuple, alphas: list[float], depths: list[int], mults: list[float],
               seeds: list[int], center: float | None, rng, n_boot: int) -> dict:
    """Stage A's population statistics for one (W, d_head), on the seeds whose whole design there is finite."""
    W, hd = shape
    land = lambda a, L, s: table.get((W, hd, L, tuple(alphas) if L == L0 else (a,), s))
    bal = [s for s in seeds if all(land(a, L, s) is not None and np.isfinite(land(a, L, s)).all()
                                   for a in alphas for L in depths)]
    res = {"width": W, "head_dim": hd, "heads": W // hd, "seeds": bal, "landscapes": [], "transfer": [], "seed_control": []}
    if len(bal) < 2:
        return res
    Y = {(a, L): np.array([land(a, L, s) for s in bal]) for a in alphas for L in depths}
    for L in depths:
        for a in alphas[:1] if L == L0 else alphas:
            y = Y[(a, L)]
            res["landscapes"].append({
                "alpha": "all" if L == L0 else a, "depth": L, "mults": mults,
                "lr": [center * m for m in mults] if center else None, "mean": y.mean(axis=0).tolist(),
                "se": (y.std(axis=0, ddof=1) / math.sqrt(len(bal))).tolist(), "per_seed": y.tolist(),
                "pooled_seed_sd": float(np.sqrt(y.var(axis=0, ddof=1).mean())),
                "lr_effect_range": float(y.mean(axis=0).max() - y.mean(axis=0).min())})
    point = sta.transfer_stats(Y, mults, alphas, depths)
    boots = []
    if len(bal) >= MIN_BOOT_SEEDS and n_boot:
        boots = [sta.transfer_stats(Y, mults, alphas, depths, rng.integers(0, len(bal), len(bal))) for _ in range(n_boot)]

    def interval(k, field):
        vals = [b[k][field] for b in boots if b[k][field] is not None]
        return _pct(vals) if boots and len(vals) >= 0.9 * len(boots) else None

    for a in alphas:
        for L in depths:
            p = point[(a, L)]
            res["transfer"].append({
                "alpha": a, "depth": L, **p, "vertex_mult": None if p["vertex_log2"] is None else 2 ** p["vertex_log2"],
                "vertex_log2_ci": interval((a, L), "vertex_log2"),
                "shift_log2_ci": interval((a, L), "shift_log2") if L != L0 else None,
                "regret_ci": interval((a, L), "regret") if L != L0 else None})
    if len(bal) >= 3:
        res["seed_control"] = sta.seed_conditioned(Y, mults, alphas, depths, bal, n_boot=min(n_boot, 1000) or 1)
    return res


def _centre(values: np.ndarray, groups: list) -> tuple[np.ndarray, np.ndarray]:
    """values minus their group mean, and the group size of each value."""
    idx = {}
    for i, g in enumerate(groups):
        idx.setdefault(g, []).append(i)
    out, size = values.copy(), np.zeros(len(values), dtype=int)
    for ii in idx.values():
        out[ii] -= values[ii].mean()
        size[ii] = len(ii)
    return out, size


def gpu_check(runs: list[dict], rng, n_perm: int) -> dict:
    rows = [r for r in runs if not r["replicate"] and r["final"] is not None and math.isfinite(r["final"])]
    if not rows:
        return {"n_used": 0, "by_gpu": [], "by_node": [], "p_value": None}
    y = np.array([r["final"] for r in rows])
    r1, n1 = _centre(y, [(r["width"], r["head_dim"], r["depth"], r["alphas"], r["mult"]) for r in rows])
    r2, n2 = _centre(r1, [(r["width"], r["head_dim"], r["depth"], r["alphas"], r["seed"]) for r in rows])
    use = [i for i, r in enumerate(rows) if r["gpu"] not in (None, "mixed") and not r["resumed"] and n1[i] > 1 and n2[i] > 1]
    res, labels = r2[use], np.array([rows[i]["gpu"] for i in use])
    types = sorted(set(labels.tolist()))

    def summary(lab_of):
        out = []
        for g in sorted({lab_of(i) for i in use}):
            v = np.array([r2[i] for i in use if lab_of(i) == g])
            out.append({"label": g, "n": len(v), "mean_residual": float(v.mean()),
                        "se": float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else None})
        return out

    p = None
    if len(types) >= 2:
        stat = lambda lab: sum(res[lab == g].sum() ** 2 / (lab == g).sum() for g in types if (lab == g).any())
        strata = {}
        for j, i in enumerate(use):
            strata.setdefault((rows[i]["width"], rows[i]["head_dim"]), []).append(j)
        obs, null = stat(labels), []
        for _ in range(n_perm):
            lab = labels.copy()
            for jj in strata.values():
                lab[jj] = rng.permutation(lab[jj])
            null.append(stat(lab))
        p = float(np.mean(np.asarray(null) >= obs - 1e-12))
    return {"n_used": len(use), "n_unknown_gpu": sum(r["gpu"] in (None, "mixed") for r in rows),
            "resumed": [r["name"] for r in rows if r["resumed"]], "by_gpu": summary(lambda i: rows[i]["gpu"]),
            "by_node": summary(lambda i: "+".join(rows[i]["nodes"])), "p_value": p, "n_perm": n_perm}


# ----------------------------------------------------------------------------------------------- analysis


def substitute_from_var(runs: list[dict], root: Path) -> tuple[list[dict], list[str], list[dict], list[dict]]:
    """scale: take the identical var run where the scale run is not complete; pair them where both are."""
    if not (root / "configs" / "seed_transfer" / "var" / "manifest.json").exists():
        return runs, [], [], []
    var_runs = load("var", root)[1]
    index = {key(r): r for r in var_runs if not r["replicate"]}
    done = lambda r: r["final"] is not None and math.isfinite(r["final"])
    out, used, cross = [], [], []
    for r in runs:
        v = index.get(key(r))
        if v is not None and math.isclose(v["lr"], r["lr"], rel_tol=1e-9):
            if r["final"] is None and v["final"] is not None:
                used.append(v["name"])
                r = v
            elif done(r) and done(v):
                cross.append(pair_record(v, r, "var/scale"))
        out.append(r)
    shape = {(r["width"], r["head_dim"]) for r in runs}
    var_pairs = [p for p in duplicate_pairs(var_runs) if (p["width"], p["head_dim"]) in shape]
    return out, used, cross, var_pairs


def analyse(stage: str, root: Path = ROOT, n_boot: int = B, k_noise: int = K_NOISE) -> tuple[dict, list[dict]]:
    manifest, runs = load(stage, root)
    settings = manifest["settings"]
    alphas = [float(a) for a in settings["alphas"]]
    substituted, pairs = [], []
    if stage == "scale":
        runs, substituted, cross, var_pairs = substitute_from_var(runs, root)
        pairs = var_pairs + cross
    pairs = pairs + duplicate_pairs(runs)
    mults = sorted({r["mult"] for r in runs})
    x = np.log2(np.asarray(mults))
    shapes = sorted({(r["width"], r["head_dim"]) for r in runs})
    depths = sorted({r["depth"] for r in runs})
    targets = [L for L in depths if L != L0]
    seeds = sorted({r["seed"] for r in runs})
    table = landscape_table(runs, mults)
    noise = noise_floor(pairs, shapes)
    rng = np.random.default_rng(0)

    per_seed, h10, boot, pops = [], [], {}, []
    for W, hd in shapes:
        nc = next(c for c in noise["cells"] if (c["width"], c["head_dim"]) == (W, hd))
        sigma = nc["sigma_used"]
        diffs = [p["diff"] for p in pairs if nc["sigma_source"] == "pooled" or (p["width"], p["head_dim"]) == (W, hd)]
        for a in alphas:
            for L in targets:
                items = []
                for s in seeds:
                    y0, yt = table.get((W, hd, L0, tuple(alphas), s)), table.get((W, hd, L, (a,), s))
                    t = None if y0 is None or yt is None else seed_transfer(x, y0, yt, sigma, rng, k_noise)
                    if t:
                        items.append({"width": W, "head_dim": hd, "heads": W // hd, "alpha": a, "depth": L, "seed": s, **t})
                per_seed += items
                cell, draws = h10_cell(items, sigma, diffs, rng, n_boot)
                h10.append({"width": W, "head_dim": hd, "heads": W // hd, "alpha": a, "depth": L, "sigma": sigma,
                            "sigma_source": nc["sigma_source"], **cell})
                if draws:
                    boot[(W, hd, a, L)] = draws
        center = settings["center_lr"].get(str(W)) if isinstance(settings["center_lr"], dict) else settings["center_lr"]
        pops.append(population(table, (W, hd), alphas, depths, mults, seeds, center, rng, n_boot))

    status = Counter(r["status"] for r in runs)
    coverage = []
    for W, hd in shapes:
        rs = [r for r in runs if (r["width"], r["head_dim"]) == (W, hd)]
        coverage.append({"width": W, "head_dim": hd, "runs": len(rs), "complete": sum(r["final"] is not None for r in rs),
                         "diverged": sum(r["status"] == "diverged" for r in rs),
                         "resumed": [r["name"] for r in rs if r["resumed"]]})
    speeds = {}
    for r in runs:
        if r["tflops"] and r["gpu"] not in (None, "mixed"):
            speeds.setdefault(r["gpu"], []).append(r["tflops"])
    stats = {
        "stage": stage, "settings": settings, "reference_depth": L0, "mults": mults, "log2_mults": x.tolist(),
        "status_counts": dict(status), "coverage": coverage, "substituted_from_var": substituted,
        "methods": {"bootstrap": n_boot, "noise_draws": k_noise, "min_points": MIN_POINTS,
                    "min_boot_seeds": MIN_BOOT_SEEDS, "min_pairs": MIN_PAIRS},
        "noise": noise, "per_seed": per_seed, "h10": h10,
        "regression": [g for a in alphas for L in targets for f in ("e_var", "e_var_corrected", "r_var")
                       if (g := h10_regression(h10, boot, a, L, f))],
        "same_heads": same_heads(h10, boot), "population": pops, "gpu_check": gpu_check(runs, rng, n_boot),
        "throughput_tflops": {g: {"n": len(v), "median": float(np.median(v))} for g, v in sorted(speeds.items())},
    }
    return stats, runs


# ----------------------------------------------------------------------------------------------- report


def _f(v, fmt="{:.3f}") -> str:
    return "-" if v is None else fmt.format(v)


def _fci(c, fmt="{:.2f}") -> str:
    return "" if not c else " [" + fmt.format(c[0]) + ", " + fmt.format(c[1]) + "]"


def print_summary(stats: dict) -> None:
    print(f"stage {stats['stage']}: status {stats['status_counts']}")
    if stats["substituted_from_var"]:
        print(f"  {len(stats['substituted_from_var'])} runs taken from var (identical configuration)")
    for c in stats["coverage"]:
        resumed = f", resumed {c['resumed']}" if c["resumed"] else ""
        print(f"  W {c['width']:4d} d_head {c['head_dim']:3d}: {c['complete']}/{c['runs']} complete, "
              f"{c['diverged']} diverged{resumed}")
    print("\nnoise floor from duplicate pairs: run-to-run sd sigma (nats) [95%], n pairs")
    for c in stats["noise"]["cells"]:
        a, s, d = c["all"], c["same_gpu"], c["different_gpu"]
        print(f"  W {c['width']:4d} d_head {c['head_dim']:3d}: {_f(a['sigma'], '{:.4f}')}{_fci(a['sigma_ci'], '{:.4f}')} "
              f"n {a['n']}; same GPU {_f(s['sigma'], '{:.4f}')} (n {s['n']}), different {_f(d['sigma'], '{:.4f}')} "
              f"(n {d['n']}); used: {c['sigma_source']}")
    print("\nper-seed depth-transfer error e_s (log2 LR) and regret r_s (nats), L0 = 8 -> L")
    print(f"  {'W':>4s} {'dh':>3s} {'H':>3s} {'alpha':>5s} {'L':>3s} {'n':>2s} {'mean e':>7s} {'sd e [95%]':>22s} "
          f"{'noise sd':>8s} {'corr sd':>7s} {'sd r':>6s} {'edge':>4s}")
    for c in stats["h10"]:
        if c["n_seeds"] < 2:
            print(f"  {c['width']:4d} {c['head_dim']:3d} {c['heads']:3d} {c['alpha']:5g} {c['depth']:3d} {c['n_seeds']:2d}  (too few seeds)")
            continue
        noise_sd = None if c["e_var_noise"] is None else math.sqrt(c["e_var_noise"])
        print(f"  {c['width']:4d} {c['head_dim']:3d} {c['heads']:3d} {c['alpha']:5g} {c['depth']:3d} {c['n_seeds']:2d} "
              f"{c['e_mean']:+7.3f} {c['e_sd']:7.3f}{_fci(c.get('e_sd_ci')):>15s} {_f(noise_sd):>8s} "
              f"{_f(c['e_sd_corrected']):>7s} {c['r_sd']:6.4f} {c['n_edge']:4d}")
    if stats["regression"]:
        print("\nlog Var_s = c + b_W log W + b_d log d_head  [95%, seeds resampled within cells]")
        for g in stats["regression"]:
            print(f"  alpha {g['alpha']:g} L {g['depth']} {g['field']:>15s}: b_W {g['b_width']:+.2f}{_fci(g['b_width_ci'])}"
                  f"  b_d {g['b_head_dim']:+.2f}{_fci(g['b_head_dim_ci'])}  ({len(g['cells'])} cells, "
                  f"{g['boot_used']}/{g['boot_total']} draws)")
    for s in stats["same_heads"]:
        print(f"  {s['heads']} heads, alpha {s['alpha']:g}: sd e at {s['large'][0]}/{s['large'][1]} over "
              f"{s['small'][0]}/{s['small'][1]} = {s['sd_ratio']:.2f}{_fci(s['sd_ratio_ci'])}")
    print("\npopulation transfer (seed-mean landscape, balanced seeds)")
    for p in stats["population"]:
        for t in p["transfer"]:
            if t["depth"] == L0:
                continue
            print(f"  W {p['width']:4d} d_head {p['head_dim']:3d} alpha {t['alpha']:g} L {t['depth']}: n {len(p['seeds'])}, "
                  f"shift {_f(t['shift_log2'], '{:+.2f}')}{_fci(t['shift_log2_ci'])}, "
                  f"regret {_f(t['regret'], '{:.4f}')}{_fci(t['regret_ci'], '{:.4f}')}, Pearson {_f(t['pearson'], '{:.2f}')}")
    g = stats["gpu_check"]
    if g["by_gpu"]:
        print(f"\nGPU check ({g['n_used']} runs; residual after removing cell and landscape means), p = {_f(g['p_value'])}")
        for b in g["by_gpu"]:
            print(f"  {b['label']:>24s}: n {b['n']:4d}, mean residual {b['mean_residual']:+.4f} ± {_f(b['se'], '{:.4f}')}")
    for b in stats["noise"]["by_gpu_pair"]:
        print(f"  duplicate pairs, loss on {b['gpus'][1]} - loss on {b['gpus'][0]}: n {b['n']}, "
              f"mean {b['mean_diff']:+.4f}, rms {b['rms_diff']:.4f}")


def write_tidy(runs: list[dict], path: Path) -> None:
    fields = ["stage", "task", "name", "width", "head_dim", "heads", "depth", "alphas", "seed", "lr", "mult",
              "replicate", "status", "final", "first_eval_loss", "resumed", "gpu", "nodes", "tflops", "params",
              "train_flops"]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in runs:
            w.writerow({**{k: r[k] for k in fields}, "alphas": "/".join(f"{a:g}" for a in r["alphas"]),
                        "nodes": "+".join(r["nodes"])})


# ----------------------------------------------------------------------------------------------- figures

HD_STYLE = {16: ("--", "s"), 32: ("-.", "^"), 64: ("-", "o"), 128: (":", "D")}  # d_head: line style and marker


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "axes.labelcolor": sta.INK, "text.color": sta.INK})
    return plt


def _mult_axis(ax, mults):
    ax.set_xscale("log", base=2)
    ax.set_xticks(mults)
    ax.set_xticklabels([f"×{m:.2g}" for m in mults])
    ax.minorticks_off()


def _draw_landscape(ax, entry, color, label):
    m, mean, se = np.asarray(entry["mults"]), np.asarray(entry["mean"]), np.asarray(entry["se"])
    for row in entry["per_seed"]:
        ax.plot(m, row, "o", ms=2.5, color=color, alpha=0.35, zorder=1)
    ax.fill_between(m, mean - se, mean + se, color=color, alpha=0.15, linewidth=0, zorder=2)
    ax.plot(m, mean, "-o", lw=1.5, ms=4, color=color, label=label, zorder=3)
    k = int(np.argmin(mean))
    ax.plot(m[k], mean[k], "*", ms=10, color=color, markeredgecolor="white", markeredgewidth=0.8, zorder=4)


def _landscape_label(e):
    return f"L = {e['depth']} (all α)" if e["alpha"] == "all" else f"L = {e['depth']}, α = {e['alpha']:g}"


def _landscape_color(e):
    return sta.MUTED if e["alpha"] == "all" else sta.ALPHA_COLOR[e["alpha"]]


def _figure_legend(fig, axes, y=0.995):
    handles = {}
    for ax in np.ravel(axes):
        for h, lab in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(lab, h)
    fig.legend(list(handles.values()), list(handles), frameon=False, fontsize=8, ncol=min(len(handles), 4),
               loc="upper center", bbox_to_anchor=(0.5, y))


def plot_landscapes(stats: dict, out: Path) -> list[Path]:
    """var: one panel per (W, d_head); scale: one panel per depth."""
    plt = _plt()
    pops = [p for p in stats["population"] if p["landscapes"]]
    if not pops:
        return []
    if stats["stage"] == "scale" or len(pops) == 1:
        p = pops[0]
        depths = sorted({e["depth"] for e in p["landscapes"]})
        fig, axes = plt.subplots(1, len(depths), figsize=(2.6 * len(depths) + 0.4, 3.0), sharey=True, squeeze=False)
        for ax, L in zip(axes[0], depths):
            sta._style(ax)
            for e in [e for e in p["landscapes"] if e["depth"] == L]:
                _draw_landscape(ax, e, _landscape_color(e), _landscape_label(e) if L == L0 else f"α = {e['alpha']:g}")
            _mult_axis(ax, stats["mults"])
            ax.set_title(f"L = {L}", color=sta.MUTED)
            ax.set_xlabel("LR multiplier")
        axes[0, 0].set_ylabel("final val loss (nats/token)")
        fig.suptitle(f"W = {p['width']}, d_head = {p['head_dim']}: mean ± se over {len(p['seeds'])} seeds, ★ grid optimum",
                     fontsize=8.5, color=sta.MUTED, y=0.9)
        _figure_legend(fig, axes)
        fig.tight_layout(rect=(0, 0, 1, 0.86))
        fig.subplots_adjust(top=0.74)
    else:
        widths = sorted({p["width"] for p in pops})
        hds = sorted({p["head_dim"] for p in pops})
        fig, axes = plt.subplots(len(hds), len(widths), figsize=(7.4, 2.7 * len(hds) + 0.7), squeeze=False)
        for i, hd in enumerate(hds):
            for j, W in enumerate(widths):
                ax = axes[i, j]
                sta._style(ax)
                p = next((p for p in pops if (p["width"], p["head_dim"]) == (W, hd)), None)
                if p is None:
                    ax.set_axis_off()
                    continue
                for e in p["landscapes"]:
                    _draw_landscape(ax, e, _landscape_color(e), _landscape_label(e))
                _mult_axis(ax, stats["mults"])
                ax.set_title(f"W {W}, d_head {hd}\n{W // hd} heads, {len(p['seeds'])} seeds", color=sta.MUTED, fontsize=8.5)
                if i == len(hds) - 1:
                    ax.set_xlabel("LR multiplier")
                if j == 0:
                    ax.set_ylabel("final val loss")
        _figure_legend(fig, axes)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
    paths = sta._save(fig, out / f"figS1_{stats['stage']}_landscapes")
    plt.close("all")
    return paths


def plot_transfer_errors(stats: dict, out: Path) -> list[Path]:
    """Per-seed e_s by cell; hollow markers: an optimum at the edge of the grid."""
    plt = _plt()
    groups = sorted({(c["alpha"], c["depth"]) for c in stats["per_seed"]})
    if not groups:
        return []
    cells = sorted({(c["head_dim"], c["width"]) for c in stats["per_seed"]})
    fig, axes = plt.subplots(1, len(groups), figsize=(3.7 * len(groups) + 0.3, 3.2), sharey=True, squeeze=False)
    for ax, (a, L) in zip(axes[0], groups):
        sta._style(ax)
        ax.axhline(0, color=sta.MUTED, lw=0.8, ls="--")
        for i, (hd, W) in enumerate(cells):
            pts = [c for c in stats["per_seed"] if (c["alpha"], c["depth"], c["head_dim"], c["width"]) == (a, L, hd, W)]
            if not pts:
                continue
            jit = np.random.default_rng(i).uniform(-0.15, 0.15, len(pts))
            for dx, c in zip(jit, pts):
                edge = c["edge0"] or c["edget"]
                ax.plot(i + dx, c["e"], "o", ms=4.5, color=sta.ALPHA_COLOR[a], mfc="white" if edge else sta.ALPHA_COLOR[a],
                        alpha=0.8, markeredgewidth=1)
            ax.plot([i - 0.28, i + 0.28], [np.mean([c["e"] for c in pts])] * 2, color=sta.INK, lw=1.5)
        ax.set_xticks(range(len(cells)))
        ax.set_xticklabels([f"{W}/{hd}\n{W // hd} h" for hd, W in cells], fontsize=7.5)
        ax.set_xlabel("W / d_head", fontsize=8)
        ax.set_title(f"α = {a:g}, L {L0} → {L}", color=sta.MUTED)
    axes[0, 0].set_ylabel("e_s = own optimum shift (log2 LR)")
    fig.suptitle("Per-seed depth-transfer error (bar: mean; hollow: an optimum at the edge of the grid)",
                 fontsize=8.5, color=sta.MUTED, y=0.99)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    paths = sta._save(fig, out / f"figS2_{stats['stage']}_transfer_error")
    plt.close("all")
    return paths


def plot_h10(stats: dict, out: Path) -> list[Path]:
    """sd over seeds of e_s and r_s against width, one line per d_head, with the propagated noise floor."""
    plt = _plt()
    from matplotlib.lines import Line2D
    h10 = [c for c in stats["h10"] if c["n_seeds"] >= 2]
    widths = sorted({c["width"] for c in h10})
    if len(widths) < 2:
        return []
    cols = sorted({(c["depth"], c["alpha"]) for c in h10})
    hds = sorted({c["head_dim"] for c in h10})
    fig, axes = plt.subplots(2, len(cols), figsize=(3.5 * len(cols) + 0.4, 5.2), sharex=True, squeeze=False)
    for j, (L, a) in enumerate(cols):
        for i, (q, label) in enumerate((("e", "sd_s of e_s (log2 LR)"), ("r", "sd_s of r_s (nats)"))):
            ax = axes[i, j]
            sta._style(ax)
            positive = True
            for hd in hds:
                cs = sorted([c for c in h10 if (c["depth"], c["alpha"], c["head_dim"]) == (L, a, hd)], key=lambda c: c["width"])
                if not cs:
                    continue
                ls, mk = HD_STYLE.get(hd, ("-", "o"))
                W = [c["width"] for c in cs]
                sd = np.array([c[f"{q}_sd"] for c in cs])
                ci = [c.get(f"{q}_sd_ci") or [s, s] for c, s in zip(cs, sd)]
                ax.errorbar(W, sd, yerr=[sd - [c[0] for c in ci], [c[1] for c in ci] - sd], fmt=mk, ls=ls, lw=1.5, ms=5,
                            capsize=3, color=sta.ALPHA_COLOR.get(a, sta.INK))
                noise = [math.sqrt(c[f"{q}_var_noise"]) if c.get(f"{q}_var_noise") else np.nan for c in cs]
                ax.plot(W, noise, ls=":", marker=mk, ms=4, color=sta.MUTED, mfc="white", lw=1)
                positive &= bool((sd > 0).all())
            ax.set_xscale("log", base=2)
            ax.set_xticks(widths)
            ax.set_xticklabels([str(w) for w in widths])
            ax.minorticks_off()
            if positive:
                from matplotlib.ticker import FuncFormatter
                ax.set_yscale("log")
                ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if f"{v:.0e}"[0] in "25" else ""))
            if i == 0:
                ax.set_title(f"α = {a:g}, L {L0} → {L}", color=sta.MUTED)
            else:
                ax.set_xlabel("width W")
            if j == 0:
                ax.set_ylabel(label)
    handles = [Line2D([], [], color=sta.INK, ls=HD_STYLE.get(hd, ("-", "o"))[0], marker=HD_STYLE.get(hd, ("-", "o"))[1],
                      lw=1.5, ms=5, label=f"d_head {hd}") for hd in hds]
    handles.append(Line2D([], [], color=sta.MUTED, ls=":", marker="o", mfc="white", lw=1, ms=4,
                          label="propagated run-to-run noise"))
    fig.legend(handles=handles, frameon=False, fontsize=8, ncol=len(handles), loc="upper center", bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    paths = sta._save(fig, out / f"figS3_{stats['stage']}_h10")
    plt.close("all")
    return paths


def plot_noise(stats: dict, out: Path) -> list[Path]:
    """Duplicate-pair differences by cell: filled = same GPU type, hollow = different, cross = unknown."""
    plt = _plt()
    pairs = stats["noise"]["pairs"]
    if not pairs:
        return []
    cells = sorted({(p["head_dim"], p["width"]) for p in pairs})
    fig, ax = plt.subplots(figsize=(1.0 * len(cells) + 2.4, 3.0))
    sta._style(ax)
    ax.axhline(0, color=sta.MUTED, lw=0.8, ls="--")
    for i, (hd, W) in enumerate(cells):
        ps = [p for p in pairs if (p["head_dim"], p["width"]) == (hd, W)]
        jit = np.random.default_rng(i).uniform(-0.18, 0.18, len(ps))
        for dx, p in zip(jit, ps):
            if p["same_gpu"] is None:
                ax.plot(i + dx, p["diff"], "x", ms=5, color=sta.MUTED)
            else:
                ax.plot(i + dx, p["diff"], "o", ms=5, color=sta.INK, mfc=sta.INK if p["same_gpu"] else "white", alpha=0.8)
        c = next(c for c in stats["noise"]["cells"] if (c["width"], c["head_dim"]) == (W, hd))
        if c["all"]["sigma"] is not None:
            ax.annotate(f"σ {c['all']['sigma']:.3f}\nn {c['all']['n']}", (i, 1.0), xycoords=("data", "axes fraction"),
                        ha="center", va="top", fontsize=7, color=sta.MUTED)
    ax.set_xticks(range(len(cells)))
    ax.set_xticklabels([f"{W}/{hd}" for hd, W in cells], fontsize=7.5)
    ax.set_xlim(-0.6, len(cells) - 0.4)
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.35 * (hi - lo))
    ax.set_xlabel("W / d_head")
    ax.set_ylabel("loss(duplicate) − loss(original)")
    ax.set_title("Duplicate runs (filled: same GPU type, hollow: different, ×: unknown)", fontsize=8.5, color=sta.MUTED)
    fig.tight_layout()
    paths = sta._save(fig, out / f"figS4_{stats['stage']}_noise")
    plt.close("all")
    return paths


def plot_optimum_vs_depth(stats: dict, out: Path) -> list[Path]:
    """Per-seed optima (thin) and the seed-mean landscape's vertex (thick) against depth, per alpha (scale)."""
    plt = _plt()
    depths = sorted({c["depth"] for c in stats["per_seed"]})
    if not depths:
        return []
    shapes = sorted({(c["width"], c["head_dim"]) for c in stats["per_seed"]})
    W, hd = shapes[-1]
    fig, ax = plt.subplots(figsize=(5.2, 3.3))
    sta._style(ax)
    x = stats["log2_mults"]
    ax.axhspan(min(x), max(x), color=sta.GRID, alpha=0.5, zorder=0)
    alphas = sorted({c["alpha"] for c in stats["per_seed"]})
    for k, a in enumerate(alphas):
        off = 2 ** ((k - (len(alphas) - 1) / 2) * 0.06)
        pts = [c for c in stats["per_seed"] if c["alpha"] == a and (c["width"], c["head_dim"]) == (W, hd)]
        for s in sorted({c["seed"] for c in pts}):
            cs = sorted([c for c in pts if c["seed"] == s], key=lambda c: c["depth"])
            ax.plot([L0 * off] + [c["depth"] * off for c in cs], [cs[0]["x0"]] + [c["xt"] for c in cs], "-o", lw=0.8,
                    ms=3, color=sta.ALPHA_COLOR[a], alpha=0.45)
        pop = next((p for p in stats["population"] if (p["width"], p["head_dim"]) == (W, hd)), None)
        tr = sorted([t for t in (pop or {}).get("transfer", []) if t["alpha"] == a and t["vertex_log2"] is not None],
                    key=lambda t: t["depth"])
        if tr:
            ax.plot([t["depth"] * off for t in tr], [t["vertex_log2"] for t in tr], "-D", lw=2, ms=6,
                    color=sta.ALPHA_COLOR[a], label=f"α = {a:g}, seed-mean vertex")
    ax.set_xscale("log", base=2)
    ax.set_xticks([L0] + depths)
    ax.set_xticklabels([str(L) for L in [L0] + depths])
    ax.minorticks_off()
    ax.set_xlabel("depth L")
    ax.set_ylabel("optimal log2(LR multiplier)")
    ax.set_title(f"W {W}, d_head {hd}: per-seed optima (thin lines); shaded: LR grid", fontsize=8.5, color=sta.MUTED)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    paths = sta._save(fig, out / f"figS5_{stats['stage']}_optimum_vs_depth")
    plt.close("all")
    return paths


def figures(stats: dict, out: Path) -> list[Path]:
    paths = plot_landscapes(stats, out) + plot_transfer_errors(stats, out) + plot_noise(stats, out)
    paths += plot_h10(stats, out) if stats["stage"] == "var" else plot_optimum_vs_depth(stats, out)
    return paths


# ----------------------------------------------------------------------------------------------- LaTeX tables


def _table(path: Path, spec: str, header: str, rows: list[str]) -> Path:
    path.write_text(f"\\begin{{tabular}}{{{spec}}}\n\\toprule\n{header} \\\\\n\\midrule\n" + "\n".join(rows)
                    + "\n\\bottomrule\n\\end{tabular}\n")
    return path


def latex_tables(stats: dict, out: Path) -> list[Path]:
    n, ci, stage = sta._num, sta._ci, stats["stage"]
    written = []
    rows = []
    for c in stats["h10"]:
        if c["n_seeds"] < 2:
            continue
        noise_sd = None if c["e_var_noise"] is None else math.sqrt(c["e_var_noise"])
        rows.append(f"{c['width']} & {c['head_dim']} & {c['heads']} & {c['alpha']:g} & ${L0}\\to{c['depth']}$ & "
                    f"{c['n_seeds']} & {n(c['e_mean'])}{ci(c.get('e_mean_ci'))} & {n(c['e_sd'], '{:.2f}')}{ci(c.get('e_sd_ci'))} & "
                    f"{n(noise_sd, '{:.2f}')} & {n(c['e_sd_corrected'], '{:.2f}')} & {n(c['r_sd'], '{:.4f}')} & {c['n_edge']} \\\\")
    if rows:
        written.append(_table(out / f"tab_{stage}_h10.tex", "rrrlrrllrrrr",
                              r"$W$ & $d_{\mathrm{head}}$ & heads & $\alpha$ & depths & $n$ & mean $e_s$ & sd $e_s$ & "
                              r"noise sd & corr.\ sd & sd $r_s$ & edge", rows))
    rows = []
    for g in stats["regression"]:
        q = {"e_var": r"$\mathrm{Var}_s(e)$", "e_var_corrected": r"$\mathrm{Var}_s(e)$, corrected",
             "r_var": r"$\mathrm{Var}_s(r)$"}[g["field"]]
        rows.append(f"{g['alpha']:g} & {q} & {n(g['b_width'])}{ci(g['b_width_ci'])} & "
                    f"{n(g['b_head_dim'])}{ci(g['b_head_dim_ci'])} & {len(g['cells'])} \\\\")
    if rows:
        written.append(_table(out / f"tab_{stage}_regression.tex", "lllll",
                              r"$\alpha$ & quantity & $b_W$ & $b_{d}$ & cells", rows))
    rows = []
    for c in stats["noise"]["cells"]:
        a, s, d = c["all"], c["same_gpu"], c["different_gpu"]
        rows.append(f"{c['width']} & {c['head_dim']} & {a['n']} & {n(a['sigma'], '{:.4f}')}{ci(a['sigma_ci'], '{:.4f}')} & "
                    f"{s['n']} & {n(s['sigma'], '{:.4f}')} & {d['n']} & {n(d['sigma'], '{:.4f}')} \\\\")
    written.append(_table(out / f"tab_{stage}_noise.tex", "rrrlrrrr",
                          r"$W$ & $d_{\mathrm{head}}$ & pairs & $\sigma$ (nats) & same GPU & $\sigma$ & other GPU & $\sigma$",
                          rows))
    rows = []
    for p in stats["population"]:
        sds = {(e["alpha"], e["depth"]): e["pooled_seed_sd"] for e in p["landscapes"]}
        for t in p["transfer"]:
            if t["depth"] == L0:
                continue
            vtx = "--" if t["vertex_mult"] is None else n(t["vertex_mult"], "{:.2f}") + (
                r"$^\dagger$" if t["vertex_outside_grid"] else "")
            rows.append(f"{p['width']} & {p['head_dim']} & {t['alpha']:g} & {t['depth']} & {len(p['seeds'])} & {vtx} & "
                        f"{n(t['shift_log2'])}{ci(t['shift_log2_ci'])} & {n(t['regret'], '{:.4f}')}{ci(t['regret_ci'], '{:.3f}')} & "
                        f"{n(t['pearson'])} & {n(sds.get((t['alpha'], t['depth'])), '{:.3f}')} \\\\")
    if rows:
        written.append(_table(out / f"tab_{stage}_population.tex", "rrlrrrllrr",
                              r"$W$ & $d_{\mathrm{head}}$ & $\alpha$ & $L$ & $n$ & vertex & shift $\Delta\log_2\eta^\star$ & "
                              r"regret (nats) & Pearson & seed sd", rows))
    g = stats["gpu_check"]
    if g["by_gpu"]:
        rows = [f"{b['label']} & {b['n']} & {n(b['mean_residual'], '{:+.4f}')} & {n(b['se'], '{:.4f}')} \\\\" for b in g["by_gpu"]]
        rows.append(rf"\midrule \multicolumn{{4}}{{l}}{{permutation $p = {_f(g['p_value'])}$ ({g['n_perm']} draws)}} \\")
        written.append(_table(out / f"tab_{stage}_gpu.tex", "lrrr", r"GPU & runs & mean residual & se", rows))
    return written


# ----------------------------------------------------------------------------------------------- entry point


def run(stage: str, plot: bool = False, latex: bool = False, root: Path = ROOT, n_boot: int = B,
        k_noise: int = K_NOISE) -> dict:
    if not (root / "configs" / "seed_transfer" / stage / "manifest.json").exists():
        raise SystemExit(f"configs/seed_transfer/{stage}/manifest.json not found: run this on the cluster, or copy "
                         f"configs/seed_transfer/{stage}/, runs/seed_transfer/{stage}/ (status.json and metrics.jsonl "
                         f"are enough) and logs/cluster/seedtr_{stage}.* here first")
    out = root / "results" / "seed_transfer" / stage
    out.mkdir(parents=True, exist_ok=True)
    stats, runs = analyse(stage, root, n_boot, k_noise)
    (out / "analysis.json").write_text(json.dumps(stats, indent=1, default=float) + "\n")
    write_tidy(runs, out / "runs_tidy.csv")
    print_summary(stats)
    print(f"\nwrote {out / 'analysis.json'} and {out / 'runs_tidy.csv'}")
    stats = json.loads((out / "analysis.json").read_text())  # figures and tables from the file only
    for p in (figures(stats, out) if plot else []) + (latex_tables(stats, out) if latex else []):
        print(f"wrote {p}")
    return stats
