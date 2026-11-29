"""Analysis of the seed-variance package (cluster/seed_xfer.py), from the fetched metrics. Works on partial data: a seed
enters a cell only when all its LRs of that cell have finished.

sx_depth (width 512, depths 8-32, seeds 0-15, 6 LRs, both alphas):
  - per-seed optimum x*_s = vertex of the least-squares parabola in log2(LR) of seed s's own landscape; its spread
    sd_s(x*) with a seed-bootstrap interval, next to the fitting noise (parametric bootstrap of each seed's residuals);
  - population optimum: vertex of the seed-mean landscape (seed bootstrap); A1: the drift b in eta* ~ L^b, joint
    bootstrap over the seeds complete at every depth;
  - sd over seeds of the final loss at the population-best grid LR (A4: against depth and alpha);
  - A6: R(k), proxy depth 8 seeds 8-15 (all subsets of size k) -> fresh target seeds 0-7 at depths 16, 24, 32, regret
    on the target's fitted seed-mean parabola; A7: R(1) - R(8) against sd_s(x*);
  - A10: Var(x*) against slope noise / curvature, Var_s(delta_s') / F''^2;
  - H2 control / literature H2: seed_transfer_analysis.seed_conditioned (per-seed transfer error e_s, regret matrix,
    Spearman of seed quality) with proxy depth 8 under the same-integer pairing;
  - the seed spread along training: sd over seeds of the validation loss at every evaluation.
sx_ladder (+ the 100 M rung from sx_depth, seeds 0-7): per (alpha, depth, horizon T) the same sd_s at the best LR and
  sd_s(x*); slope of log sd against log T and the fit sd^2 = V_inf + c T^-beta, seed bootstrap. Pre-registered verdicts:
  diminishes (slope interval below 0); V_inf compatible with 0 (its interval reaches 0: vanishing not excluded,
  not proven) or persists (interval above 0).
sx_w0 (width transfer at depths 4, 8): vertex of each seed-mean curve (hp_transfer_analysis.window_fit), its range over
  widths 128-1024 against the 1/2-octave gate, and the per-width LR centres that sx_width reads.

  .venv/bin/python cluster/seed_xfer_analysis.py                    # phase 1 -> results/seed_xfer/<stage>/analysis.json
  .venv/bin/python cluster/seed_xfer_analysis.py --stage sx_w0 --plot
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cluster"))
import hp_transfer_analysis as ha  # noqa: E402
import seed_transfer_analysis as sta  # noqa: E402
import seed_xfer as sx  # noqa: E402

OUT = ROOT / "results" / "seed_xfer"
BOOT = 2000
PROXY = 8
PROXY_SEEDS, TARGET_SEEDS = tuple(range(8, 16)), tuple(range(8))
KS = (1, 2, 4, 8)
W0_GATE = 0.5  # octaves of eta_base over widths 128-1024


# ------------------------------------------------------------------------------------------------------- loading

def load(stage: str) -> list[dict]:
    if stage == "sx_depth_cm_all":  # the A6000 seed series, depths 8-64, seeds 0-3, one GPU type
        runs = [r for st in ("sx_depth_cm", "sx_depth_cm_deep")
                if (ROOT / "configs" / "seed_xfer" / st / "manifest.json").exists() for r in load(st)]
        runs = [r for r in runs if r["seed"] < 4]
        hm = ROOT / "configs" / "hp_transfer" / "xfer100m_w512" / "manifest.json"
        if hm.exists():  # seed 0 at depths 32 and 64: recipe 2's own A6000 runs (same configs, evaluations aside)
            K = {round(sx.lr(k), 10): k for k in sx.K_DEPTH}
            runs += _load_entries([{**e, "alpha": e["alphas"][0], "width": 512, "head_dim": 64,
                                    "lr_k": K[round(e["lr"], 10)], "array": stage}
                                   for e in json.loads(hm.read_text())["runs"]
                                   if e["gpu"] == "a6000" and e["seed"] == 0 and e["variant"] == "base"
                                   and len(e["alphas"]) == 1 and e["depth"] in (32, 64) and round(e["lr"], 10) in K])
        return runs
    manifest = json.loads((ROOT / "configs" / "seed_xfer" / stage / "manifest.json").read_text())
    runs = []
    for e in manifest["runs"]:
        d = ROOT / e["run_dir"]
        status = json.loads((d / "status.json").read_text())["status"] if (d / "status.json").exists() else "missing"
        evals = []
        if (d / "metrics.jsonl").exists():
            for line in (d / "metrics.jsonl").read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r.get("event") == "eval":
                        evals.append((r["step"], r["val_loss"]))
        final = evals[-1][1] if status == "completed" and evals and evals[-1][0] == e["steps"] else None
        if final is not None and not math.isfinite(final):
            final = None
        runs.append({**e, "status": status, "evals": evals, "final": final})
    if stage == "sx_depth":  # seeds 0-1 at depths 8/16/32 on its 6 LRs are sx_epsqk's base arm (same configs)
        em = ROOT / "configs" / "seed_xfer" / "sx_epsqk" / "manifest.json"
        if em.exists():
            K = set(sx.K_DEPTH)
            runs += _load_entries([{**e, "array": stage} for e in json.loads(em.read_text())["runs"]
                                   if e.get("arm") == "base" and e["lr_k"] in K
                                   and sx.in_epsqk_base(e["depth"], e["lr_k"], e["seed"])])
    if stage == "sx_depth_p4":  # reuse recipe 2's P4 runs (bitwise identical configs; fp32 P4 is deterministic)
        hm = ROOT / "configs" / "hp_transfer" / "xfer100m_w512" / "manifest.json"
        if hm.exists():
            import hp_transfer as hx

            K = {round(sx.lr(k), 10): k for k in sx.K_DEPTH}
            for e in json.loads(hm.read_text())["runs"]:
                k = K.get(round(e["lr"], 10))
                if (e["gpu"] != "p4" or e["variant"] != "base" or len(e["alphas"]) != 1 or k is None
                        or not sx.in_xfer_p4(e["depth"], k, e["seed"])):
                    continue
                e2 = {**e, "alpha": e["alphas"][0], "width": 512, "head_dim": 64, "lr_k": k, "array": stage}
                runs += [r for r in _load_entries([e2])]
    return runs


def _load_entries(entries: list[dict]) -> list[dict]:
    out = []
    for e in entries:
        d = ROOT / e["run_dir"]
        status = json.loads((d / "status.json").read_text())["status"] if (d / "status.json").exists() else "missing"
        evals = []
        if (d / "metrics.jsonl").exists():
            for line in (d / "metrics.jsonl").read_text().splitlines():
                if line.strip():
                    r = json.loads(line)
                    if r.get("event") == "eval":
                        evals.append((r["step"], r["val_loss"]))
        final = evals[-1][1] if status == "completed" and evals and evals[-1][0] == e["steps"] else None
        if final is not None and not math.isfinite(final):
            final = None
        out.append({**e, "status": status, "evals": evals, "final": final})
    return out


def table(runs: list[dict], seeds=None) -> dict:
    """{(alpha, depth, width, head_dim, tokens): (seeds, log2 LRs, Y seeds x LRs)}, complete seeds only."""
    groups = {}
    for r in runs:
        key = (r["alpha"], r["depth"], r["width"], r["head_dim"], r["train_tokens"])
        groups.setdefault(key, []).append(r)
    out = {}
    for key, g in groups.items():
        lrs = sorted({r["lr"] for r in g})
        by = {(r["seed"], r["lr"]): r["final"] for r in g}
        ok = sorted(s for s in {r["seed"] for r in g} if (seeds is None or s in seeds)
                    and all(by.get((s, x)) is not None for x in lrs))
        if ok:
            out[key] = (ok, np.log2(lrs), np.array([[by[(s, x)] for x in lrs] for s in ok]))
    return out


# ------------------------------------------------------------------------------------------------------- statistics

def pct(v, q=(2.5, 97.5)) -> list[float] | None:
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=float)
    return [float(np.percentile(v, q[0])), float(np.percentile(v, q[1]))] if len(v) > 10 else None


def vertex(x, y) -> float | None:
    v, _ = sta.vertex(x, y)
    return v


def per_seed_optima(x, Y) -> list[float | None]:
    return [vertex(x, y) for y in Y]


def fit_noise_sd(x, Y, rng, n: int = 200) -> float | None:
    """Typical sd of a per-seed vertex from its own fitting noise (parametric bootstrap of the parabola residuals)."""
    sds = []
    for y in Y:
        C = np.polyfit(x, y, 2)
        if C[0] <= 0 or len(x) <= 3:
            continue
        resid = y - np.polyval(C, x)
        sigma = math.sqrt(float(resid @ resid) / (len(x) - 3))
        v = [vertex(x, np.polyval(C, x) + rng.normal(0, sigma, len(x))) for _ in range(n)]
        v = [a for a in v if a is not None]
        if len(v) > 10:
            sds.append(float(np.std(v)))
    return float(np.sqrt(np.mean(np.square(sds)))) if sds else None


def cell_stats(x, Y, rng) -> dict:
    S = len(Y)
    xs = per_seed_optima(x, Y)
    good = np.array([v for v in xs if v is not None])
    mean = Y.mean(axis=0)
    pop = vertex(x, mean)
    best = int(np.argmin(mean))
    sd_best = float(Y[:, best].std(ddof=1)) if S > 1 else None
    boot_pop, boot_sdx, boot_sdl = [], [], []
    for _ in range(BOOT):
        pick = rng.integers(0, S, S)
        boot_pop.append(vertex(x, Y[pick].mean(axis=0)))
        g = [xs[i] for i in pick if xs[i] is not None]
        boot_sdx.append(float(np.std(g, ddof=1)) if len(g) > 2 else None)
        boot_sdl.append(float(Y[pick, best].std(ddof=1)))
    # A10: slope noise over curvature at the population optimum
    pred = None
    C = np.polyfit(x, mean, 2)
    if pop is not None and C[0] > 0 and S > 2:
        slopes = [np.polyfit(x, y - mean, 1)[0] for y in Y]
        pred = float(np.var(slopes, ddof=1) / (2 * C[0]) ** 2)
    return {
        "n_seeds": S, "seeds": None, "lr_log2": x.tolist(), "mean": mean.tolist(), "per_seed": Y.tolist(),
        "pop_vertex_log2": pop, "pop_vertex_ci": pct(boot_pop), "pop_vertex_lr": None if pop is None else 2 ** pop,
        "x_star": xs, "x_star_excluded": int(sum(v is None for v in xs)),
        "sd_x_star": float(np.std(good, ddof=1)) if len(good) > 2 else None, "sd_x_star_ci": pct(boot_sdx),
        "sd_x_star_fit_noise": fit_noise_sd(x, Y, rng),
        "best_lr_log2": float(x[best]), "sd_loss_best": sd_best, "sd_loss_best_ci": pct(boot_sdl),
        "curvature_per_octave2": float(C[0]), "var_pred_slope_noise": pred,
    }


def drift(T: dict, alpha: float, depths, rng) -> dict | None:
    """A1: b in eta* ~ L^b from the population vertices, joint seed bootstrap over the seeds complete at every depth."""
    keys = [k for k in T if k[0] == alpha and k[1] in depths]
    if len(keys) < 2:
        return None
    common = sorted(set.intersection(*(set(T[k][0]) for k in keys)))
    if len(common) < 3:
        return None
    L = np.log2([k[1] for k in keys])

    def slope(pick):
        v = []
        for k in keys:
            seeds, x, Y = T[k]
            rows = [seeds.index(common[i]) for i in pick]
            v.append(vertex(x, Y[rows].mean(axis=0)))
        if any(a is None for a in v):
            return None
        return float(np.polyfit(L, v, 1)[0])

    obs = slope(range(len(common)))
    boot = [slope(rng.integers(0, len(common), len(common))) for _ in range(BOOT)]
    ci = pct(boot)
    verdict = None
    if ci:
        verdict = "accept" if (abs(obs) < 0.25 and ci[0] > -0.5 and ci[1] < 0.5) else (
            "refute" if abs(obs) >= 0.5 else "inconclusive")
    return {"alpha": alpha, "depths": [k[1] for k in keys], "seeds": common, "b": obs, "b_ci": ci, "A1": verdict}


def regret_k(T: dict, alpha: float, target: int) -> dict | None:
    """A6: R(k), proxy sets from seeds 8-15 at depth 8, regret on the fitted seed-mean parabola of target seeds 0-7."""
    kp = next((k for k in T if k[0] == alpha and k[1] == PROXY), None)
    kt = next((k for k in T if k[0] == alpha and k[1] == target), None)
    if kp is None or kt is None:
        return None
    sp, xp, Yp = T[kp]
    st, xt, Yt = T[kt]
    prox = [i for i, s in enumerate(sp) if s in PROXY_SEEDS]
    targ = [i for i, s in enumerate(st) if s in TARGET_SEEDS]
    if len(prox) < 2 or len(targ) < 2:
        return None
    C = np.polyfit(xt, Yt[targ].mean(axis=0), 2)
    if C[0] <= 0:
        return None
    out = {"alpha": alpha, "target": target, "n_proxy": len(prox), "n_target": len(targ), "R": {}}
    for k in KS:
        if k > len(prox):
            continue
        vals = []
        for sub in itertools.combinations(prox, k):
            m = Yp[list(sub)].mean(axis=0)
            v = vertex(xp, m)
            vals.append(ha.regret_at(C, v if v is not None else float(xp[int(np.argmin(m))])))
        out["R"][str(k)] = float(np.mean(vals))
    return out


def spread_curves(runs: list[dict]) -> list[dict]:
    """sd over seeds of the validation loss at every evaluation, per (alpha, depth, LR, tokens), all finished seeds."""
    groups = {}
    for r in runs:
        if r["final"] is not None:
            groups.setdefault((r["alpha"], r["depth"], r["width"], r["head_dim"], r["train_tokens"], r["lr"]),
                              []).append(dict(r["evals"]))
    out = []
    for (a, d, w, dh, t, lr), curves in sorted(groups.items()):
        if len(curves) < 3:
            continue
        steps = sorted(set.intersection(*(set(c) for c in curves)))
        out.append({"alpha": a, "depth": d, "width": w, "head_dim": dh, "tokens": t, "lr": lr, "n": len(curves),
                    "steps": steps, "sd": [float(np.std([c[s] for c in curves], ddof=1)) for s in steps]})
    return out


def analyse_depth(rng, stage: str = "sx_depth") -> dict:
    runs = load(stage)
    T = table(runs)
    cells = []
    for key in sorted(T):
        seeds, x, Y = T[key]
        if len(seeds) < 3:
            continue
        c = cell_stats(x, Y, rng)
        c.update(alpha=key[0], depth=key[1], seeds=seeds)
        cells.append(c)
    depths = sorted({k[1] for k in T})
    res = {"stage": stage, "runs_finished": sum(r["final"] is not None for r in runs), "runs": len(runs),
           "cells": cells, "drift": [d for a in (0.5, 1.0) if (d := drift(T, a, depths, rng))],
           "regret_k": [r for a in (0.5, 1.0) for L in depths if L != PROXY and (r := regret_k(T, a, L))],
           "spread_time": spread_curves(runs)}
    # A7: R(1) - R(8) against the per-seed optimum spread at the proxy
    sdx = {(c["alpha"], c["depth"]): c["sd_x_star"] for c in cells}
    res["flatness"] = [{"alpha": r["alpha"], "target": r["target"], "sd_x_star_proxy": sdx.get((r["alpha"], PROXY)),
                        "R1_minus_R8": r["R"]["1"] - r["R"]["8"]} for r in res["regret_k"] if {"1", "8"} <= set(r["R"])]
    # A10 across cells
    pairs = [(c["sd_x_star"] ** 2, c["var_pred_slope_noise"]) for c in cells
             if c["sd_x_star"] and c["var_pred_slope_noise"]]
    if len(pairs) >= 4:
        a, b = np.log(np.array(pairs)).T
        slope, icpt = np.polyfit(b, a, 1)
        r2 = 1 - np.var(a - (slope * b + icpt)) / np.var(a)
        res["slope_noise"] = {"slope": float(slope), "r2": float(r2), "n_cells": len(pairs)}
    # same-integer seed-conditioned control (grid argmins), seeds complete at every depth of an alpha
    sc = []
    for a in (0.5, 1.0):
        keys = [k for k in T if k[0] == a]
        if len(keys) < 2 or not any(k[1] == PROXY for k in keys):
            continue
        common = sorted(set.intersection(*(set(T[k][0]) for k in keys)))
        if len(common) < 4:
            continue
        Y = {(a, k[1]): T[k][2][[T[k][0].index(s) for s in common]] for k in keys}
        mults = list(2 ** T[keys[0]][1])
        sc += sta.seed_conditioned(Y, mults, [a], sorted(k[1] for k in keys), common, n_boot=500)
    res["seed_conditioned"] = [{k: v for k, v in r.items() if k != "R"} for r in sc]
    return res


# ------------------------------------------------------------------------------------------------------- ladder

def ladder_fit(Ts, sds) -> tuple[float, float, float] | None:
    """sd^2 = V_inf + c T^-beta, least squares on sd^2 over a beta grid; V_inf >= 0."""
    t, v = np.asarray(Ts, float) / 1e8, np.asarray(sds, float) ** 2
    if len(t) < 3 or not np.all(np.isfinite(v)):
        return None
    best = None
    for beta in np.linspace(0.05, 3, 60):
        A = np.column_stack([np.ones_like(t), t ** -beta])
        coef, *_ = np.linalg.lstsq(A, v, rcond=None)
        if coef[0] < 0:
            coef = np.array([0.0, float(np.linalg.lstsq(A[:, 1:], v, rcond=None)[0][0])])
        sse = float(np.sum((A @ coef - v) ** 2))
        if best is None or sse < best[0]:
            best = (sse, float(coef[0]), float(coef[1]), float(beta))
    return best[1], best[2], best[3]


def analyse_ladder(rng) -> dict:
    runs = load("sx_ladder") + [r for r in load("sx_depth") if r["seed"] < 8]
    T = table(runs, seeds=set(range(8)))
    out = []
    for a in (0.5, 1.0):
        for L in sorted({k[1] for k in T if k[0] == a}):
            keys = sorted((k for k in T if k[0] == a and k[1] == L and k[4] in {sx.tokens(h) for h in sx.HORIZONS}
                           | {sx.BASE_TOKENS}), key=lambda k: k[4])
            if len(keys) < 3:
                continue
            common = sorted(set.intersection(*(set(T[k][0]) for k in keys)))
            if len(common) < 4:
                continue
            tok = [k[4] for k in keys]

            def stats(pick):
                sdl, sdx = [], []
                for k in keys:
                    seeds, x, Y = T[k]
                    Ys = Y[[seeds.index(common[i]) for i in pick]]
                    sdl.append(float(Ys[:, int(np.argmin(Ys.mean(axis=0)))].std(ddof=1)))
                    xs = [v for v in per_seed_optima(x, Ys) if v is not None]
                    sdx.append(float(np.std(xs, ddof=1)) if len(xs) > 2 else np.nan)
                return sdl, sdx

            sdl, sdx = stats(range(len(common)))
            slope = lambda s: float(np.polyfit(np.log(tok), np.log(np.maximum(s, 1e-9)), 1)[0])
            boot_slope, boot_vinf = [], []
            for _ in range(BOOT // 4):
                b_sdl, _ = stats(rng.integers(0, len(common), len(common)))
                boot_slope.append(slope(b_sdl))
                f = ladder_fit(tok, b_sdl)
                boot_vinf.append(None if f is None else f[0])
            fit = ladder_fit(tok, sdl)
            ci_s, ci_v = pct(boot_slope), pct(boot_vinf)
            out.append({"alpha": a, "depth": L, "seeds": common, "tokens": tok, "sd_loss_best": sdl, "sd_x_star": sdx,
                        "slope_log_sd_log_T": slope(sdl), "slope_ci": ci_s,
                        "fit": None if fit is None else {"V_inf": fit[0], "c": fit[1], "beta": fit[2]},
                        "V_inf_ci": ci_v,
                        "diminishes": None if ci_s is None else bool(ci_s[1] < 0),
                        "verdict_limit": None if ci_v is None else ("compatible_with_zero" if ci_v[0] <= 1e-12 else "persists")})
    return {"stage": "sx_ladder", "cells": out}


# ------------------------------------------------------------------------------------------------------- width check

def analyse_w0(rng) -> dict:
    runs = load("sx_w0")
    T = table(runs)
    rows = []
    for key in sorted(T):
        seeds, x, Y = T[key]
        mean = Y.mean(axis=0)
        w, C = ha.window_fit(2 ** x, mean)
        v = -C[1] / (2 * C[0]) if C[0] > 0 else None
        sigma = float(np.std(Y[0] - Y[1]) / 2) if len(seeds) >= 2 else ha.UNSTABLE / 10  # sd of the 2-seed mean
        boot = []
        for _ in range(BOOT // 4):
            _, Cb = ha.window_fit(2 ** x, mean + rng.normal(0, sigma, len(x)))
            boot.append(-Cb[1] / (2 * Cb[0]) if Cb[0] > 0 else None)
        rows.append({"alpha": key[0], "depth": key[1], "width": key[2], "seeds": seeds, "lr_log2": x.tolist(),
                     "mean": mean.tolist(), "vertex_log2": v, "vertex_ci": pct(boot),
                     "vertex_lr": None if v is None else 2 ** v})
    gate = []
    for a, L in sorted({(r["alpha"], r["depth"]) for r in rows}):
        g = [r for r in rows if r["alpha"] == a and r["depth"] == L and r["vertex_log2"] is not None]
        if len(g) >= 2:
            span = max(r["vertex_log2"] for r in g) - min(r["vertex_log2"] for r in g)
            gate.append({"alpha": a, "depth": L, "widths": [r["width"] for r in g], "span_octaves": span,
                         "pass": bool(span < W0_GATE)})
    centres = {}
    for W in sorted({r["width"] for r in rows}):
        v = [r["vertex_log2"] for r in rows if r["width"] == W and r["vertex_log2"] is not None]
        if v:
            centres[str(W)] = float(2 ** np.mean(v))
    return {"stage": "sx_w0", "curves": rows, "gate": gate,
            "gate_pass": bool(gate) and all(g["pass"] for g in gate), "centres": centres}


# ------------------------------------------------------------------------------------------------------- eps x QK-norm

def analyse_epsqk(rng, stage: str = "sx_epsqk") -> dict:
    """sx_epsqk: per (arm, alpha, depth) the window-parabola vertex of the seed-mean curve (hp_transfer_analysis's fit),
    a parametric bootstrap with the pooled residual noise, and per (arm, alpha) the drift gamma in eta* ~ L^gamma
    (joint bootstrap over depths). Question: does eps 1e-16 and/or QK-norm remove the alpha = 1/2 drift?"""
    runs = [r for r in load(stage) if r["final"] is not None]
    if stage == "sx_wd":  # its baseline (relative rule, lambda 0.1) is sx_epsqk's base arm
        if (ROOT / "configs" / "seed_xfer" / "sx_epsqk" / "manifest.json").exists():
            runs += [r for r in load("sx_epsqk") if r["final"] is not None and r["arm"] == "base"]
    cells = {}
    for r in runs:
        cells.setdefault((r["arm"], r["alpha"], r["depth"]), {}).setdefault(r["lr"], []).append(r["final"])
    fits, resid = {}, []
    for key, d in cells.items():
        lrs = np.array(sorted(d))
        y = np.array([np.mean(d[x]) for x in lrs])
        if len(lrs) < 5:
            continue
        w, C = ha.window_fit(lrs, y)
        if C[0] <= 0:
            continue
        fits[key] = (lrs, y, w, C)
        resid += list(y[w] - np.polyval(C, np.log2(lrs[w])))
    sigma = float(np.std(resid, ddof=3)) if len(resid) > 10 else 0.01
    rows = []
    boots = {}
    for key, (lrs, y, w, C) in sorted(fits.items()):
        v = -C[1] / (2 * C[0])
        b = []
        for _ in range(BOOT // 4):
            _, Cb = ha.window_fit(lrs, np.polyval(C, np.log2(lrs)) * w + y * ~w + rng.normal(0, sigma, len(lrs)))
            b.append(-Cb[1] / (2 * Cb[0]) if Cb[0] > 0 else np.nan)
        boots[key] = np.array(b)
        rows.append({"arm": key[0], "alpha": key[1], "depth": key[2], "vertex_lr": 2 ** v, "vertex_log2_ci": pct(b),
                     "best_loss": float(y.min()), "n_lrs": len(lrs),
                     "n_seeds": int(np.median([len(cells[key][x]) for x in lrs]))})
    gam = []
    arms = list(sx.EPSQK_ARMS) if stage == "sx_epsqk" else ["base", *sx.WD_ARMS]
    for arm in arms:
        for a in (0.5, 1.0):
            ks = sorted(k for k in boots if k[0] == arm and k[1] == a)
            if len(ks) < 3:
                continue
            L = np.log2([k[2] for k in ks])
            obs = float(np.polyfit(L, [-fits[k][3][1] / (2 * fits[k][3][0]) for k in ks], 1)[0])
            B = np.column_stack([boots[k] for k in ks])
            sl = [np.polyfit(L, row, 1)[0] for row in B if np.all(np.isfinite(row))]
            gam.append({"arm": arm, "alpha": a, "depths": [k[2] for k in ks], "gamma": obs, "gamma_ci95": pct(sl)})
    return {"stage": stage, "runs_finished": len(runs), "noise_sd": sigma, "fits": rows, "gamma": gam,
            "curves": {f"{k[0]}|{k[1]:g}|{k[2]}": {str(x): v for x, v in d.items()} for k, d in cells.items()}}


def analyse_rep(rng) -> dict:
    """sx_depth_rep: same-seed reruns of sx_depth seeds 0-3 on the A100. Per (alpha, depth): per-run sd of the rerun
    differences against the sd over seeds of sx_depth, at the final step and along training."""
    a = {r["name"]: r for r in load("sx_depth") if r["final"] is not None}
    b = {r["name"]: r for r in load("sx_depth_rep") if r["final"] is not None}
    out = []
    for key in sorted({(r["alpha"], r["depth"]) for r in b.values()}):
        pairs = [(a[n], b[n]) for n in b if n in a and (b[n]["alpha"], b[n]["depth"]) == key]
        if len(pairs) < 3:
            continue
        d = np.array([x["final"] - y["final"] for x, y in pairs])
        noise_sd = float(np.sqrt(np.mean(d ** 2) / 2))
        seed_sd = [c["sd_loss_best"] for c in analyse_depth.cache.get("cells", [])
                   if (c["alpha"], c["depth"]) == key] if hasattr(analyse_depth, "cache") else []
        out.append({"alpha": key[0], "depth": key[1], "pairs": len(pairs), "rerun_sd": noise_sd,
                    "seed_sd": seed_sd[0] if seed_sd else None,
                    "share": (noise_sd ** 2 / seed_sd[0] ** 2) if seed_sd and seed_sd[0] else None})
    return {"stage": "sx_depth_rep", "cells": out}


# ------------------------------------------------------------------------------------------------------- figures

def figures(stage: str, res: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import transfer_style as ts

    col, ink, muted = sta.ALPHA_COLOR, sta.INK, sta.MUTED
    if stage in ("sx_depth", "sx_depth_cm", "sx_depth_p4", "sx_depth_cm_all"):
        import transfer_style as ts

        ts.apply_rc()
        cells = res["cells"]
        depths = sorted({c["depth"] for c in cells})
        colors = dict(zip(depths, ts.size_colors(len(depths))))
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1), sharey=True)
        for ax, a in zip(axes, (0.5, 1.0)):
            groups = []
            for L in depths:
                c = next((c for c in cells if c["alpha"] == a and c["depth"] == L), None)
                if c is None:
                    continue
                lr = 2 ** np.asarray(c["lr_log2"])
                Y = np.asarray(c["per_seed"])
                groups.append({"label": f"{L}", "color": colors[L], "x": np.tile(lr, len(Y)), "y": Y.ravel(),
                               "opt": None if c["pop_vertex_log2"] is None else 2 ** c["pop_vertex_log2"]})
            ts.transfer_panel(ax, groups, legend_title="Depth", span=0.22,
                              ylabel="final validation loss" if a == 0.5 else None,
                              title=f"Depth transfer ($\\alpha = {'1/2' if a == 0.5 else '1'}$), every seed")
        fig.tight_layout()
        fig.savefig(out / "landscapes.png", dpi=200)
        fig.savefig(out / "landscapes.pdf")
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
        for a in (0.5, 1.0):
            cs = sorted((c for c in cells if c["alpha"] == a), key=lambda c: c["depth"])
            for ax, key, ci in ((axes[0], "sd_x_star", "sd_x_star_ci"), (axes[1], "sd_loss_best", "sd_loss_best_ci")):
                pts = [(c["depth"], c[key], c[ci]) for c in cs if c[key] is not None]
                if not pts:
                    continue
                L, y, e = zip(*pts)
                lo = [v - (q[0] if q else v) for v, q in zip(y, e)]
                hi = [(q[1] if q else v) - v for v, q in zip(y, e)]
                ax.errorbar(L, y, yerr=[lo, hi], color=col[a], marker="o", ms=5, lw=2, capsize=3,
                            label=f"$\\alpha$ = {a:g}")
            fn = [(c["depth"], c["sd_x_star_fit_noise"]) for c in cs if c["sd_x_star_fit_noise"]]
            if fn:
                axes[0].plot(*zip(*fn), color=col[a], ls=":", lw=1.2)
            rk = [r for r in res["regret_k"] if r["alpha"] == a and r["target"] == max(r2["target"] for r2 in res["regret_k"])]
            for r in rk:
                ks = sorted(int(k) for k in r["R"])
                axes[2].plot(ks, [r["R"][str(k)] for k in ks], color=col[a], marker="o", ms=5, lw=2,
                             label=f"$\\alpha$ = {a:g}, 8 $\\to$ {r['target']}")
        axes[0].set(xlabel="depth", ylabel=r"sd over seeds of $x^*_s$ (octaves)", title="per-seed optimum (dotted: fit noise)",
                    ylim=(0, 1))  # the 6-LR parabola cannot fit alpha = 1's high-LR cliff: its fit noise runs off-scale
        axes[1].set(xlabel="depth", ylabel="sd over seeds (nats)", title="final loss at the best LR")
        axes[2].set(xlabel="proxy seeds k", ylabel="regret on fresh targets (nats)", title="R(k)", xscale="log")
        axes[2].set_xticks(list(KS), [str(k) for k in KS])
        axes[2].minorticks_off()
        for ax in axes:
            sta._style(ax)
            ax.title.set_fontsize(9)
            ax.legend(fontsize=7, frameon=False)
        fig.tight_layout()
        fig.savefig(out / "seed_variance.png", dpi=150)
        fig.savefig(out / "seed_variance.pdf")
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
        depths = sorted({s["depth"] for s in res["spread_time"]})
        for ax, a in zip(axes, (0.5, 1.0)):
            sta._style(ax)
            for j, L in enumerate(depths):
                cand = [s for s in res["spread_time"] if s["alpha"] == a and s["depth"] == L and s["tokens"] == sx.BASE_TOKENS]
                if not cand:
                    continue
                s = min(cand, key=lambda s: abs(math.log2(s["lr"] / 1e-2)))  # the LR nearest 1e-2
                f = np.asarray(s["steps"]) / max(s["steps"])
                ax.plot(f, s["sd"], color=col[a], alpha=0.35 + 0.65 * (j + 1) / len(depths), lw=1.6,
                        label=f"depth {L}")
            ax.set(yscale="log", xlabel="fraction of training", title=f"$\\alpha$ = {a:g}, $\\eta$ = 1e-2")
            ax.legend(fontsize=7, frameon=False)
        axes[0].set_ylabel("sd over seeds of the validation loss")
        fig.tight_layout()
        fig.savefig(out / "spread_time.png", dpi=150)
        fig.savefig(out / "spread_time.pdf")
        plt.close(fig)
    elif stage == "sx_ladder":
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
        for c in res["cells"]:
            ls = "-" if c["depth"] == min(x["depth"] for x in res["cells"]) else "--"
            lab = f"$\\alpha$ = {c['alpha']:g}, depth {c['depth']}"
            axes[0].plot(np.asarray(c["tokens"]) / 1e6, c["sd_loss_best"], color=col[c["alpha"]], ls=ls, marker="o",
                         ms=5, lw=2, label=lab)
            axes[1].plot(np.asarray(c["tokens"]) / 1e6, c["sd_x_star"], color=col[c["alpha"]], ls=ls, marker="o",
                         ms=5, lw=2, label=lab)
        axes[0].set(xscale="log", yscale="log", xlabel="training tokens (M)", ylabel="sd over seeds (nats)",
                    title="final loss at the best LR")
        axes[1].set(xscale="log", xlabel="training tokens (M)", ylabel="sd over seeds (octaves)",
                    title="per-seed optimum")
        ticks = sorted({t / 1e6 for c in res["cells"] for t in c["tokens"]})
        for ax in axes:
            sta._style(ax)
            ax.title.set_fontsize(9)
            ax.legend(fontsize=7, frameon=False)
            ax.set_xticks(ticks, [f"{t:.0f}" for t in ticks])
            ax.minorticks_off()
        fig.tight_layout()
        fig.savefig(out / "ladder.png", dpi=150)
        fig.savefig(out / "ladder.pdf")
        plt.close(fig)
    elif stage == "sx_epsqk":
        import transfer_style as ts

        ts.apply_rc()
        depths = sorted({f["depth"] for f in res["fits"]}) or list(sx.EPSQK_DEPTHS)
        colors = dict(zip(depths, ts.size_colors(len(depths))))
        names = {"base": r"recipe 2 ($\epsilon$ 1e-8)", "eps16": r"$\epsilon$ 1e-16", "qk": "QK-norm",
                 "eps16qk": r"$\epsilon$ 1e-16 + QK-norm"}
        fig, axes = plt.subplots(2, 5, figsize=(16, 6.2), gridspec_kw={"width_ratios": [1, 1, 1, 1, 0.8]})
        vert = {(f["arm"], f["alpha"], f["depth"]): f["vertex_lr"] for f in res["fits"]}
        for i, a in enumerate((0.5, 1.0)):
            for j, arm in enumerate(sx.EPSQK_ARMS):
                ax = axes[i, j]
                groups = []
                for L in depths:
                    d = res["curves"].get(f"{arm}|{a:g}|{L}")
                    if not d:
                        continue
                    xs = [float(x) for x, ys in d.items() for _ in ys]
                    ys = [y for _, v in d.items() for y in v]
                    groups.append({"label": str(L), "color": colors[L], "x": xs, "y": ys, "opt": vert.get((arm, a, L))})
                ts.transfer_panel(ax, groups, legend_title="Depth" if j == 0 else None, span=0.3,
                                  ylabel="final validation loss" if j == 0 else None,
                                  xlabel=r"learning rate $\eta_{base}$" if i == 1 else None,
                                  title=f"{names[arm]}, $\\alpha = {'1/2' if a == 0.5 else '1'}$")
            ax = axes[i, 4]
            g = [x for x in res["gamma"] if x["alpha"] == a]
            for j, x in enumerate(g):
                ci = x["gamma_ci95"] or [x["gamma"], x["gamma"]]
                ax.errorbar([x["gamma"]], [j], xerr=[[x["gamma"] - ci[0]], [ci[1] - x["gamma"]]], marker="o", ms=4,
                            capsize=2, color=ts.ALPHA_COLOR[a])
            ax.axvline(0, color=ts.MUTED, lw=0.8)
            ax.set_yticks(range(len(g)), [names[x["arm"]] for x in g])
            ax.set_xlabel(r"drift $\gamma$ in $\eta^* \propto L^\gamma$ (95%)")
            ax.set_title(f"$\\alpha = {'1/2' if a == 0.5 else '1'}$")
        fig.tight_layout()
        fig.savefig(out / "epsqk.png", dpi=200)
        fig.savefig(out / "epsqk.pdf")
        plt.close(fig)
    elif stage == "sx_w0":
        # Complete(d)P house style: final loss against eta_base, one curve per width, a panel per (alpha, depth)
        ts.apply_rc()
        runs = [r for r in load("sx_w0") if r["final"] is not None]
        depths = sorted({r["depth"] for r in res["curves"]})
        widths = sorted({r["width"] for r in res["curves"]})
        wcol = dict(zip(widths, ts.size_colors(len(widths))))
        vert = {(r["alpha"], r["depth"], r["width"]): r["vertex_lr"] for r in res["curves"]}
        fig, axes = plt.subplots(2, len(depths), figsize=(4.6 * len(depths), 7.0), squeeze=False)
        for i, a in enumerate((0.5, 1.0)):
            for j, L in enumerate(depths):
                groups = []
                for W in widths:
                    g = [r for r in runs if r["alpha"] == a and r["depth"] == L and r["width"] == W]
                    if g:
                        groups.append({"label": str(W), "color": wcol[W], "x": [r["lr"] for r in g],
                                       "y": [r["final"] for r in g], "opt": vert.get((a, L, W))})
                ts.transfer_panel(axes[i, j], groups, legend_title="Width", span=0.6,
                                  title=f"$\\alpha = {'1/2' if a == 0.5 else '1'}$, depth {L}",
                                  ylabel="final validation loss" if j == 0 else None,
                                  xlabel=r"learning rate $\eta_{base}$" if i == 1 else "")
        fig.tight_layout()
        fig.savefig(out / "width_transfer.png", dpi=200)
        fig.savefig(out / "width_transfer.pdf")
        plt.close(fig)
        # the optimum (parabola vertex, 95% bootstrap) against width; intervals clipped to the LR grid
        fig, axes = plt.subplots(1, len(depths), figsize=(4.6 * len(depths), 3.4), squeeze=False, sharey=True)
        grid = np.log2([r["lr"] for r in runs])
        lo_g, hi_g = grid.min() - 0.25, grid.max() + 0.25
        for ax, L in zip(axes[0], depths):
            sta._style(ax)
            for a, dx in ((0.5, -0.03), (1.0, 0.03)):
                g = sorted((r for r in res["curves"] if r["alpha"] == a and r["depth"] == L and r["vertex_log2"]),
                           key=lambda r: r["width"])
                if not g:
                    continue
                W = np.log2([r["width"] for r in g]) + dx
                y = np.array([r["vertex_log2"] for r in g])
                ci = np.array([r["vertex_ci"] or [v, v] for v, r in zip(y, g)]).clip(lo_g, hi_g)
                ax.errorbar(W, y, yerr=[y - ci[:, 0], ci[:, 1] - y], color=col[a], marker="o", ms=5, lw=2,
                            capsize=3, label=f"$\\alpha$ = {a:g}")
            ax.set_xticks(np.log2(widths), [str(w) for w in widths])
            ax.set_ylim(lo_g, hi_g)
            ax.set(xlabel="width ($d_{head}$ = 64)", title=f"depth {L}")
            ax.legend(fontsize=7, frameon=False)
        axes[0, 0].set_ylabel(r"optimal $\log_2 \eta_{base}$")
        fig.tight_layout()
        fig.savefig(out / "width_optimum.png", dpi=200)
        fig.savefig(out / "width_optimum.pdf")
        plt.close(fig)


# ------------------------------------------------------------------------------------------------------- main

def _depth_cached(rng):
    res = analyse_depth(rng)
    analyse_depth.cache = res
    return res


ANALYSES = {"sx_depth": _depth_cached, "sx_epsqk": analyse_epsqk, "sx_wd": lambda rng: analyse_epsqk(rng, "sx_wd"), "sx_depth_rep": analyse_rep, "sx_depth_cm": lambda rng: analyse_depth(rng, "sx_depth_cm"),
            "sx_depth_p4": lambda rng: analyse_depth(rng, "sx_depth_p4"),
            "sx_depth_cm_all": lambda rng: analyse_depth(rng, "sx_depth_cm_all"),
            "sx_ladder": analyse_ladder, "sx_w0": analyse_w0}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="phase1", help="sx_depth, sx_ladder, sx_w0 or phase1 (default)")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args(argv)
    stages = {"phase1": ["sx_w0", "sx_epsqk", "sx_wd"], "phase2": ["sx_depth", "sx_ladder", "sx_depth_rep"],
              "jz": ["sx_w0", "sx_epsqk", "sx_wd", "sx_depth", "sx_ladder", "sx_depth_rep"]}.get(args.stage, [args.stage])
    for st in stages:
        if st != "sx_depth_cm_all" and not (ROOT / "configs" / "seed_xfer" / st / "manifest.json").exists():
            print(f"{st}: no manifest (configs/seed_xfer/{st}); fetch it with jz.sh fetch")
            continue
        res = ANALYSES[st](np.random.default_rng(1))
        out = OUT / st
        out.mkdir(parents=True, exist_ok=True)
        (out / "analysis.json").write_text(json.dumps(res, indent=1) + "\n")
        print(f"{st}: wrote {(out / 'analysis.json').relative_to(ROOT)}")
        if args.plot:
            figures(st, res, out)


if __name__ == "__main__":
    main()
