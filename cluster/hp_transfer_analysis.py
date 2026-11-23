"""Analysis of the LR-transfer stage xfer100m_w512 (cluster/hp_transfer.py), from the fetched metrics.

One seed per (alpha, depth, LR), so the noise is estimated from the curves themselves: a parabola in log2 LR is fitted
to every finished curve within 1.5 octaves of its best point (points more than 0.3 above the best, i.e. unstable runs,
left out); the pooled residual sd is the run-to-run noise. A parametric bootstrap (fitted values + that noise, refitted
with depth_series_analysis.vertex) gives each optimum an interval, and, jointly over depths, the drift exponent
gamma in eta* ~ L^gamma (0 = perfect transfer). Also: the P4 fp32 / A6000 bf16 offset on the depth-8 bridge, the loss at
the optimum against depth, and the stable LR range (loss within 0.05 of the curve's best).

  .venv/bin/python cluster/hp_transfer_analysis.py   # writes results/hp_transfer/<stage>/analysis.{json,png,pdf}
  .venv/bin/python cluster/hp_transfer_analysis.py --cluster jeanzay   # stage xfer100m_w512_jz
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cluster"))
import hp_transfer as hx  # noqa: E402
from depth_series_analysis import vertex  # noqa: E402

WINDOW = 1.5  # octaves around the best point for the noise fit
UNSTABLE = 0.3  # loss above the best that marks a run as off the parabola
STABLE = 0.05  # loss within this of the best counts as the stable range
BOOT = 4000


def curves(rows: list[dict]) -> dict:
    out = {}
    for r in rows:
        if r["final_val_loss"] is None or r["variant"] != "base" or r["seed"] != 0:
            continue
        for a in r["alphas"]:
            out.setdefault((a, r["depth"], r["gpu"]), []).append((r["lr"], r["final_val_loss"]))
    # complete = every central LR finished; the alpha-1/2 high LRs (hx.HIGH_MULTS), when there, extend the curve.
    # Diverged runs (inf) never enter a fit: the window keeps points within UNSTABLE of the best.
    central = {round(m, 6) for m in hx.MULTS}
    return {k: sorted(v) for k, v in out.items() if central <= {round(lr / hx.CENTER_LR, 6) for lr, _ in v}}


def window_fit(lrs: np.ndarray, y: np.ndarray):
    x = np.log2(lrs)
    k = int(np.argmin(y))
    w = (np.abs(x - x[k]) <= WINDOW + 1e-9) & (y <= y[k] + UNSTABLE)
    C = np.polyfit(x[w], y[w], 2)
    return w, C


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cluster", choices=list(hx.CLUSTERS), default="ceremade")
    cluster = ap.parse_args().cluster
    stage, PRIMARY = hx.CLUSTERS[cluster]["stage"], hx.primary(cluster)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config_dir, _, out = hx.paths(stage)
    manifest = json.loads((config_dir / "manifest.json").read_text())
    cs = curves(hx.final_losses(manifest))
    rng = np.random.default_rng(0)

    # pooled noise
    resid, dof = [], 0
    fits = {}
    for key, pts in cs.items():
        lrs, y = map(np.array, zip(*pts))
        w, C = window_fit(lrs, y)
        fits[key] = (lrs, y, w, C)
        resid += list(y[w] - np.polyval(C, np.log2(lrs[w])))
        dof += int(w.sum()) - 3
    sigma = math.sqrt(sum(r * r for r in resid) / dof)

    # bootstrap of the optima
    res = {"stage": stage, "noise_sd": sigma, "noise_dof": dof, "curves": [], "gamma": {}, "bridge": {}}
    boot = {}
    for key, (lrs, y, w, C) in fits.items():
        base = vertex(lrs, y)
        yhat = y.copy()
        yhat[w] = np.polyval(C, np.log2(lrs[w]))
        draws = [vertex(lrs, yhat + rng.normal(0, sigma, len(y)) * w) for _ in range(BOOT)]
        ok = np.array([np.log2(d) for d in draws if d is not None])
        boot[key] = ok if len(ok) > 0.8 * BOOT else None
        k = int(np.argmin(y))
        stable = lrs[y <= y[k] + STABLE]
        res["curves"].append({
            "alpha": key[0], "depth": key[1], "gpu": key[2], "vertex_lr": base,
            "vertex_lr_boot_median": None if boot[key] is None else float(2 ** np.median(ok)),
            "vertex_lr_16_84": None if boot[key] is None else [float(2 ** np.percentile(ok, 16)), float(2 ** np.percentile(ok, 84))],
            "boot_success": len(ok) / BOOT, "best_lr": float(lrs[k]), "best_loss": float(y[k]),
            "parabola_min_loss": float(np.polyval(C, -C[1] / (2 * C[0]))) if C[0] > 0 else None,
            "curvature_per_octave2": float(C[0]), "stable_lr_range": [float(stable.min()), float(stable.max())],
            "loss_at_4e-2": float(y[np.argmin(np.abs(np.log2(lrs / (4 * hx.CENTER_LR))))]),
            # stability edge: first LR above the best whose loss is UNSTABLE above it or non-finite (None: not reached)
            "edge_lr": next((float(lr) for lr, v in zip(lrs[k:], y[k:]) if not v <= y[k] + UNSTABLE), None),
            "max_lr": float(lrs[-1]),
        })

    # drift exponent: primary curve per depth, joint bootstrap (central value: bootstrap median; the raw vertices, where
    # a curve's argmin sits on a single low point, can lie at the edge of the bootstrap distribution)
    for alpha in hx.ALPHAS:
        keys = sorted((k for k in boot if k[0] == alpha and k[2] == PRIMARY[k[1]] and boot[k] is not None),
                      key=lambda k: k[1])
        if len(keys) < 3:
            continue
        xL = np.log2([k[1] for k in keys])
        n = min(len(boot[k]) for k in keys)
        slopes = [np.polyfit(xL, [boot[k][i] for k in keys], 1)[0] for i in range(n)]
        point = np.polyfit(xL, [math.log2(next(c["vertex_lr"] for c in res["curves"] if (c["alpha"], c["depth"], c["gpu"]) == k)
                                          or 2 ** np.median(boot[k])) for k in keys], 1)[0]
        res["gamma"][f"{alpha:g}"] = {"depths": [k[1] for k in keys], "slope": float(np.median(slopes)),
                                      "slope_raw_vertices": float(point),
                                      "ci68": [float(np.percentile(slopes, 16)), float(np.percentile(slopes, 84))],
                                      "ci95": [float(np.percentile(slopes, 2.5)), float(np.percentile(slopes, 97.5))]}

    # bridge at depth 8
    for alpha in hx.ALPHAS:
        a, b = cs.get((alpha, 8, "p4")), cs.get((alpha, 8, "a6000"))
        if a and b:
            a = [p for p in a if p[0] in dict(b)]  # the bridge has the central LRs only
            d = np.array([dict(b)[lr] - la for lr, la in a])
            res["bridge"][f"{alpha:g}"] = {"a6000_minus_p4": d.tolist(), "mean": float(d.mean()), "sd": float(d.std(ddof=1))}

    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(res, indent=1) + "\n")

    # figure: optimum with intervals, best loss against depth, bridge
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    for alpha, m, off in zip(hx.ALPHAS, ("o", "s"), (-0.04, 0.04)):
        cc = sorted((c for c in res["curves"] if c["alpha"] == alpha and c["gpu"] == PRIMARY[c["depth"]]),
                    key=lambda c: c["depth"])
        with_ci = [c for c in cc if c["vertex_lr_16_84"]]
        x = np.array([c["depth"] for c in with_ci]) * 2 ** off
        med = np.array([c["vertex_lr_boot_median"] for c in with_ci])
        lo = med - np.array([c["vertex_lr_16_84"][0] for c in with_ci])
        hi = np.array([c["vertex_lr_16_84"][1] for c in with_ci]) - med
        g = res["gamma"].get(f"{alpha:g}")
        lab = f"$\\alpha$ = {alpha:g}" + (f", $\\gamma$ = {g['slope']:+.2f} [{g['ci95'][0]:+.2f}, {g['ci95'][1]:+.2f}]" if g else "")
        axes[0].errorbar(x, med, yerr=[lo, hi], marker=m, capsize=3, label=lab)
        axes[1].plot([c["depth"] for c in cc], [c["best_loss"] for c in cc], marker=m, label=f"$\\alpha$ = {alpha:g}")
        if f"{alpha:g}" in res["bridge"]:
            axes[2].plot(sorted(dict(cs[(alpha, 8, "a6000")])), res["bridge"][f"{alpha:g}"]["a6000_minus_p4"], marker=m,
                         label=f"$\\alpha$ = {alpha:g}: mean {res['bridge'][f'{alpha:g}']['mean']:+.4f}")
    axes[0].axhline(hx.CENTER_LR, color="0.6", lw=0.8)
    axes[0].set(xscale="log", yscale="log", xlabel="depth L", ylabel="optimal $\\eta_{base}$ (vertex, 16-84%)",
                title=f"optimum against depth (noise sd {sigma:.3f})")
    axes[0].set_xscale("log", base=2)
    axes[0].set_yscale("log", base=2)
    axes[1].set_xscale("log", base=2)
    axes[1].set(xlabel="depth L", ylabel="best final validation loss", title="loss at the best LR")
    axes[2].axhspan(-sigma, sigma, color="0.9")
    axes[2].axhline(0, color="0.5", lw=0.8)
    axes[2].set_xscale("log", base=2)
    axes[2].set(xlabel="$\\eta_{base}$", ylabel="A6000 bf16 $-$ P4 fp32", title="depth-8 bridge (grey: $\\pm$ noise sd)")
    for ax in axes:
        ax.legend(fontsize=8, frameon=False)
    fig.suptitle(f"{stage}: LR transfer analysis, seed 0", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"analysis.{ext}", dpi=160)

    print(f"pooled noise sd {sigma:.4f} ({dof} dof)")
    for c in sorted(res["curves"], key=lambda c: (c["alpha"], c["depth"], c["gpu"])):
        ci = c["vertex_lr_16_84"]
        print(f"alpha {c['alpha']:g} L{c['depth']:2d} {c['gpu']:5s} vertex "
              f"{'-' if c['vertex_lr'] is None else format(c['vertex_lr'], '.2e')}  boot "
              f"{'-' if ci is None else f'{c[chr(118)+'ertex_lr_boot_median']:.2e} [{ci[0]:.2e}, {ci[1]:.2e}]'}"
              f"  best {c['best_loss']:.4f}  curv {c['curvature_per_octave2']:.4f}  stable "
              f"{c['stable_lr_range'][0]:.1e}-{c['stable_lr_range'][1]:.1e}  @4e-2 {c['loss_at_4e-2']:.3f}"
              f"  edge {'-' if c['edge_lr'] is None else format(c['edge_lr'], '.2e')} (to {c['max_lr']:.2e})")
    for a, g in res["gamma"].items():
        print(f"gamma alpha {a}: {g['slope']:+.3f}  68% {g['ci68'][0]:+.3f} {g['ci68'][1]:+.3f}  95% {g['ci95'][0]:+.3f} "
              f"{g['ci95'][1]:+.3f}  depths {g['depths']}")
    for a, b in res["bridge"].items():
        print(f"bridge alpha {a}: A6000 - P4 mean {b['mean']:+.4f} sd {b['sd']:.4f}  {np.round(b['a6000_minus_p4'], 4).tolist()}")
    print(f"wrote {(out / 'analysis.png').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
