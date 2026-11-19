"""Aggregate the E0 theory checks (cluster/theory_checks.py outputs) and test them against the predictions of the
Jean-Zay protocol (docs/jean_zay_protocol.tex, B4 and B10).

  .venv/bin/python cluster/theory_checks_analysis.py            # tables + fits -> results/seed_transfer/theory_checks/
  .venv/bin/python cluster/theory_checks_analysis.py --plot     # also the figures

Per run (one JSON per finished run, end of training against initialization):
  drift      median over hidden matrices of |W_end - W_0| / |W_0| (RMS), also per matrix type
  spec       median over hidden matrices of sigma_max(W_end - W_0) / sigma_max(W_0)
  feat       relative change of the final residual stream on the probe set, |h_end - h_0| / |h_0|
  lin        median over blocks of the linearization error |dDelta - J_0 dtheta| / |dDelta|
  kern       median over blocks of the kernel-change proxy |J_end v - J_0 v| / |J_0 v|
  adam       median over hidden matrices of median(sqrt(v_hat)) / eps
  regroup    for the initial and the trained network: relative error of the final stream of each sub-network
             (groups of k blocks in parallel, depth L' = L / k) against the full network
Fits: log(statistic) = c + b log L across depths at fixed (stage, shape, alpha, LR multiplier), pooled over seeds, with
a seed bootstrap. Predictions (MODEL): hidden-weight displacement ~ L^(alpha - 1) if every Adam step moves a coordinate
by about its LR (hidden LR ~ m_L^(alpha - 1)); output-feature change independent of L (maximal update); in the NSF
regime, linearization error and kernel change small; sub-network error at initialization ~ L'^(-1/2).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cluster"))
IN = ROOT / "results" / "seed_transfer" / "theory_checks"
STAGES = ("stage_a", "stage_a_ext", "var", "scale")  # stage_a_ext (depths 6, 12, 24) joins stage_a
TYPES = ("attn.w_qkv", "attn.w_out", "mlp.w_gate_up", "mlp.w_down")
B = 2000


def mult_of(name: str) -> float:
    m = re.search(r"_x([0-9.]+)", name)
    return round(float(m.group(1)), 4) if m else math.nan


def summarise(stage: str, r: dict) -> dict:
    hid = [w for w in r["weights"] if w["role"] == "hidden_matrix"]
    out = {"stage": "stage_a" if stage == "stage_a_ext" else stage, "source": stage, "name": r["name"], "width": r["shape"]["width"], "head_dim": r["shape"]["head_dim"],
           "depth": r["shape"]["depth"], "alpha": r["param"]["alpha"], "seed": r["seed"], "lr": r["optim"]["lr"],
           "mult": mult_of(r["name"]), "loss_init": r["summary"]["loss_init"], "loss_end": r["summary"]["loss_end"],
           "drift": float(np.median([w["drift_rel"] for w in hid])),
           "spec": float(np.median([w["spec_drift"] / w["spec0"] for w in hid])),
           "rms_ratio": float(np.median([w["rmsT"] / w["rms0"] for w in hid])),
           "feat": r["summary"]["final_stream_change_rel"],
           "lin": float(np.median([b["linearization_error_rel"] for b in r["linear"]])),
           "func": float(np.median([b["function_change_rel"] for b in r["linear"]])),
           "kern": float(np.median([np.mean(b["kernel_change_rel"]) for b in r["linear"]])),
           "adam": float(np.median([w["adam"]["sqrt_v_over_eps_median"] for w in hid if "adam" in w])),
           "below_eps": float(np.median([w["adam"]["frac_below_eps"] for w in hid if "adam" in w])),
           "emb_drift": next(w["drift_rel"] for w in r["weights"] if w["name"] == "embedding.weight"),
           "readout_drift": next(w["drift_rel"] for w in r["weights"] if w["name"] == "readout.weight")}
    for t in TYPES:
        out[f"drift_{t}"] = float(np.median([w["drift_rel"] for w in hid if w["name"].endswith(t)]))
    for tag in ("init", "end"):
        out[f"regroup_{tag}"] = [(s["depth"], s["final_stream_error_rel"], s["kl_full_to_sub"])
                                 for s in r["regroup"][tag]["subnetworks"]]
    return out


def load() -> list[dict]:
    rows = []
    for stage in STAGES:
        for f in sorted((IN / stage).glob("*.json")) if (IN / stage).exists() else []:
            rows.append(summarise(stage, json.loads(f.read_text())))
    return rows


def depth_fit(rows: list[dict], key: str, rng) -> dict | None:
    """Slope of log(key) on log(depth), seeds resampled within each depth."""
    by = defaultdict(list)
    for r in rows:
        if r[key] > 0 and math.isfinite(r[key]):
            by[r["depth"]].append(math.log(r[key]))
    if len(by) < 2:
        return None
    Ls = sorted(by)
    x = np.log(np.array(Ls, float))

    def slope(samples):
        y = np.array([np.mean(s) for s in samples])
        return float(np.polyfit(x, y, 1)[0])
    b = slope([by[L] for L in Ls])
    draws = [slope([np.asarray(by[L])[rng.integers(0, len(by[L]), len(by[L]))] for L in Ls]) for _ in range(B)]
    return {"slope": b, "ci": np.percentile(draws, [2.5, 97.5]).tolist(), "depths": Ls,
            "means": {L: float(np.exp(np.mean(by[L]))) for L in Ls}, "n": {L: len(by[L]) for L in Ls}}


def regroup_slope(pairs) -> float | None:
    pts = [(d, e) for d, e, _ in pairs if d >= 1 and e > 0]
    if len(pts) < 2:
        return None
    x, y = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
    return float(np.polyfit(x, y, 1)[0])


def analyse(rows: list[dict]) -> dict:
    rng = np.random.default_rng(0)
    keys = ("drift", "spec", "feat", "lin", "kern", "adam", "func", "rms_ratio")
    fits = []
    groups = defaultdict(list)
    for r in rows:
        groups[(r["stage"], r["width"], r["head_dim"], r["alpha"], r["mult"])].append(r)
    for (stage, W, hd, a, m), rs in sorted(groups.items()):
        # depth-8 runs are shared by the alphas: add them to every alpha's group (they carry alpha = first of them)
        shared = [r for (st2, W2, hd2, a2, m2), rr in groups.items() for r in rr
                  if st2 == stage and (W2, hd2, m2) == (W, hd, m) and r["depth"] == 8 and a2 != a]
        cell = rs + shared
        if len({r["depth"] for r in cell}) < 2:
            continue
        for k in keys:
            f = depth_fit(cell, k, rng)
            if f:
                fits.append({"stage": stage, "width": W, "head_dim": hd, "alpha": a, "mult": m, "stat": k, **f})
    for r in rows:
        r["regroup_slope_init"] = regroup_slope(r["regroup_init"])
        r["regroup_slope_end"] = regroup_slope(r["regroup_end"])
    pooled = []
    for (stage, a), sub in sorted({(f["stage"], f["alpha"]): None for f in fits}.items()):
        for k in keys:
            sl = [f["slope"] for f in fits if (f["stage"], f["alpha"], f["stat"]) == (stage, a, k)]
            if sl:
                pooled.append({"stage": stage, "alpha": a, "stat": k, "median_slope": float(np.median(sl)),
                               "q25": float(np.percentile(sl, 25)), "q75": float(np.percentile(sl, 75)), "cells": len(sl)})
    reg = []
    for (stage, L, a), rs in sorted(defaultdict(list, {}).items()):
        pass
    by = defaultdict(list)
    for r in rows:
        by[(r["stage"], r["depth"], r["alpha"])].append(r)
    for (stage, L, a), rs in sorted(by.items()):
        si = [r["regroup_slope_init"] for r in rs if r["regroup_slope_init"] is not None]
        se = [r["regroup_slope_end"] for r in rs if r["regroup_slope_end"] is not None]
        reg.append({"stage": stage, "depth": L, "alpha": a, "n": len(rs),
                    "slope_init": float(np.median(si)) if si else None, "slope_end": float(np.median(se)) if se else None,
                    "lin": float(np.median([r["lin"] for r in rs])), "kern": float(np.median([r["kern"] for r in rs])),
                    "drift": float(np.median([r["drift"] for r in rs])), "feat": float(np.median([r["feat"] for r in rs])),
                    "adam": float(np.median([r["adam"] for r in rs])), "below_eps": float(np.median([r["below_eps"] for r in rs]))})
    return {"runs": len(rows), "fits": fits, "pooled_slopes": pooled, "by_depth": reg}


def write_csv(rows: list[dict], path: Path) -> None:
    cols = [k for k in rows[0] if not k.startswith("regroup_")] + ["regroup_slope_init", "regroup_slope_end"]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--plot", action="store_true")
    args = p.parse_args()
    rows = load()
    res = analyse(rows)
    (IN / "analysis.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    write_csv(rows, IN / "runs_summary.csv")
    print(f"{res['runs']} runs")
    for q in res["pooled_slopes"]:
        print(f"  {q['stage']:8s} alpha {q['alpha']:<5g} {q['stat']:9s} slope vs log L: median {q['median_slope']:+.2f} "
              f"[IQR {q['q25']:+.2f}, {q['q75']:+.2f}] over {q['cells']} cells")
    for q in res["by_depth"]:
        print(f"  {q['stage']:8s} L{q['depth']:<3d} a{q['alpha']:<5g} n {q['n']:3d}  drift {q['drift']:.2f} feat {q['feat']:.1f} "
              f"lin {q['lin']:.2f} kern {q['kern']:.1f} adam {q['adam']:.0f} below_eps {q['below_eps']:.3f} "
              f"regroup slope init {q['slope_init']} end {q['slope_end']}")
    if args.plot:
        import theory_checks_figures as figs  # noqa: E402
        for path in figs.figures(rows, res, IN):
            print("wrote", path)


if __name__ == "__main__":
    main()
