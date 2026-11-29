"""Drift exponent gamma of recipe 2's optimal LR on depth subsets, and the regret of regression-corrected LR transfer.
Methodology: docs/fit_methodology.tex. Reuses hp_transfer_analysis's estimator (curves, window_fit, vertex, BOOT,
the pooled noise and the parametric bootstrap, rng seed 0, same draw order) and checks that the all-depth gamma equals
the one stored in results/hp_transfer/xfer100m_w512/analysis.json before writing anything.

  .venv/bin/python cluster/gamma_fits.py   # -> results/hp_transfer/xfer100m_w512/gamma_fits.json
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cluster"))
import hp_transfer as hx  # noqa: E402
import hp_transfer_analysis as ha  # noqa: E402

CLUSTER = "ceremade"
SUBSETS = {  # name -> depth filter
    "2-64": lambda L: True,
    "2-12": lambda L: L <= 12,
    "4-8": lambda L: 4 <= L <= 8,
    "16-64": lambda L: L >= 16,
    "20-64": lambda L: L > 16,
    "24-64": lambda L: L >= 24,
}
PROXY_SETS = ((8,), (4, 8), (2, 4, 8), (4, 8, 12))  # proxies for the regression-corrected transfer
TARGET_MIN = 16


def bootstrap(cs: dict) -> tuple[float, int, dict, dict]:
    """Pooled noise and bootstrap draws of each curve's optimum, exactly as hp_transfer_analysis.analysis()."""
    rng = np.random.default_rng(0)
    resid, dof, fits = [], 0, {}
    for key, pts in cs.items():
        lrs, y = map(np.array, zip(*pts))
        w, C = ha.window_fit(lrs, y)
        fits[key] = (lrs, y, w, C)
        resid += list(y[w] - np.polyval(C, np.log2(lrs[w])))
        dof += int(w.sum()) - 3
    sigma = math.sqrt(sum(r * r for r in resid) / dof)
    boot = {}
    for key, (lrs, y, w, C) in fits.items():
        yhat = y.copy()
        yhat[w] = np.polyval(C, np.log2(lrs[w]))
        draws = [ha.vertex(lrs, yhat + rng.normal(0, sigma, len(y)) * w) for _ in range(ha.BOOT)]
        ok = np.array([np.log2(d) for d in draws if d is not None])
        boot[key] = ok if len(ok) > 0.8 * ha.BOOT else None
    return sigma, dof, fits, boot


def slope_draws(keys: list, boot: dict) -> np.ndarray:
    xL = np.log2([k[1] for k in keys])
    n = min(len(boot[k]) for k in keys)
    return np.array([np.polyfit(xL, [boot[k][i] for k in keys], 1)[0] for i in range(n)])


def main() -> None:
    stage, primary = hx.CLUSTERS[CLUSTER]["stage"], hx.primary(CLUSTER)
    config_dir, _, out = hx.paths(stage)
    cs = ha.curves(hx.final_losses(json.loads((config_dir / "manifest.json").read_text())))
    sigma, dof, fits, boot = bootstrap(cs)
    stored = json.loads((out / "analysis.json").read_text())["gamma"]
    res = {"stage": stage, "noise_sd": sigma, "noise_dof": dof, "boot": ha.BOOT, "gamma": {}, "transfer": {}}
    for alpha in hx.ALPHAS:
        keys = sorted((k for k in boot if k[0] == alpha and k[2] == primary[k[1]] and boot[k] is not None),
                      key=lambda k: k[1])
        a = f"{alpha:g}"
        G = {}
        for name, sel in SUBSETS.items():
            ks = [k for k in keys if sel(k[1])]
            if len(ks) < 2:
                continue
            s = slope_draws(ks, boot)
            G[name] = {"depths": [k[1] for k in ks], "gamma": float(np.median(s)),
                       "ci68": [float(np.percentile(s, q)) for q in (16, 84)],
                       "ci95": [float(np.percentile(s, q)) for q in (2.5, 97.5)], "p_positive": float(np.mean(s > 0))}
        if abs(G["2-64"]["gamma"] - stored[a]["slope"]) > 1e-9:  # same estimator, same draws: must reproduce
            raise SystemExit(f"alpha {a}: gamma {G['2-64']['gamma']} != stored {stored[a]['slope']}")
        res["gamma"][a] = G
        # regression-corrected transfer: optimum x*_L = median of its bootstrap draws (log2 LR); curvature = the
        # window-fit x^2 coefficient; regret of a predicted x at depth L = curvature_L * (x - x*_L)^2
        xs = {k[1]: float(np.median(boot[k])) for k in keys}
        curv = {k[1]: float(fits[k][3][0]) for k in keys}
        targets = [L for L in xs if L >= TARGET_MIN]
        T = {}
        for P in PROXY_SETS:
            if len(P) == 1:
                g, pred = 0.0, (lambda L, P=P: xs[P[0]])
            else:
                g, b = np.polyfit(np.log2(P), [xs[L] for L in P], 1)
                pred = (lambda L, g=g, b=b: g * math.log2(L) + b)
            err = {L: pred(L) - xs[L] for L in targets}
            reg = {L: curv[L] * err[L] ** 2 for L in targets}
            T["-".join(map(str, P))] = {"gamma_fit": float(g), "error_octaves": err, "regret": reg,
                                        "regret_max": max(reg.values()), "regret_mean": float(np.mean(list(reg.values())))}
        res["transfer"][a] = {"optimum_lr": {L: 2 ** x for L, x in xs.items()}, "curvature": curv, "targets": targets,
                              "proxies": T}
    (out / "gamma_fits.json").write_text(json.dumps(res, indent=1))
    print(f"noise sd {sigma:.4f} ({dof} dof), {ha.BOOT} draws; all-depth gamma reproduces analysis.json")
    for a, G in res["gamma"].items():
        print(f"alpha {a}")
        for name, g in G.items():
            print(f"  {name:6s} gamma {g['gamma']:+.3f}  68% [{g['ci68'][0]:+.2f}, {g['ci68'][1]:+.2f}]  "
                  f"95% [{g['ci95'][0]:+.2f}, {g['ci95'][1]:+.2f}]  P>0 {g['p_positive']:.3f}")
        for P, t in res["transfer"][a]["proxies"].items():
            print(f"  proxies {P:8s} fitted gamma {t['gamma_fit']:+.2f}  regret max {t['regret_max']:.4f} "
                  f"mean {t['regret_mean']:.4f}  error at 64 {t['error_octaves'][64]:+.2f} oct")
    print("wrote", out / "gamma_fits.json")


if __name__ == "__main__":
    main()
