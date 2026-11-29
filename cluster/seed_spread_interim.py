"""Interim seed spread of recipe 2 (E5 Ceremade arms): sx_depth_p4 (fp32 P4, bitwise deterministic, depths 4-8) and
sx_depth_cm_all (A6000 bf16, depths 8-64). Final validation loss sd over seeds, pooled over the three central LRs
(7.1e-3, 1e-2, 1.41e-2) so every cell has the same LR window, with chi-square intervals; the same pooled sd along
training. Works on partial arrays: a run enters as soon as it has finished.

Also, per cell:
  - relative variance of the final loss, Var(L)/mean(L)^2 (pooled over the same three LRs);
  - the per-seed optimal LR on the window 7.1e-3 ... 2e-2 (x = log2(eta/1e-2) in octaves): one joint least-squares fit
    y_{s,x} = c_s + b_s x + a x^2 (a per-seed level and slope, one curvature per cell), every seed with >= 3 LRs in the
    window; x*_s = -b_s / (2a), Var_s(x*) with a chi-square interval, and the variance expected if every seed had the
    same optimum and only the per-LR noise moved its vertex: mean_s Var(b_s) / (4 a^2) from the fit's residuals (A10).

  .venv/bin/python cluster/seed_spread_interim.py   # -> results/seed_xfer/seed_spread_interim/{summary.json,seed_spread.pdf,png}
"""

from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cluster"))
import seed_xfer_analysis as sxa  # noqa: E402
import transfer_style as ts  # noqa: E402

MID = (0.0071, 0.01, 0.0141)
WIN = (0.0071, 0.01, 0.0141, 0.02)
FRACS = (0.1, 0.25, 0.5, 0.75, 1.0)
OUT = ROOT / "results" / "seed_xfer" / "seed_spread_interim"
# two-sided 95% chi-square quantiles (scipy is not in the venv): dof -> (q_0.025, q_0.975)
CHI2 = {1: (0.00098, 5.024), 2: (0.0506, 7.378), 3: (0.2158, 9.348), 4: (0.4844, 11.143), 5: (0.8312, 12.833),
        6: (1.2373, 14.449), 7: (1.6899, 16.013), 8: (2.1797, 17.535), 9: (2.7004, 19.023), 21: (10.2829, 35.479)}


def chi2_q(dof: int) -> tuple[float, float] | None:
    """Two-sided 95% chi-square quantiles: the table, else Wilson-Hilferty (error < 1% for dof >= 10)."""
    if dof in CHI2:
        return CHI2[dof]
    if dof < 10:
        return None
    c = 2 / (9 * dof)
    return tuple(dof * (1 - c + z * math.sqrt(c)) ** 3 for z in (-1.959964, 1.959964))


def var_ci(v: float, dof: int) -> list[float] | None:
    q = chi2_q(dof)
    return [v * dof / q[1], v * dof / q[0]] if q else None


def optimum_fit(runs: list[dict]) -> dict:
    """Joint fit c_s + b_s x + a x^2 on the LR window; per-seed vertex and its noise-only variance."""
    pts = collections.defaultdict(dict)
    for r in runs:
        if any(near(r["lr"], m) for m in WIN):
            pts[r["seed"]][math.log2(r["lr"] / 1e-2)] = r["final"]
    seeds = sorted(s for s, d in pts.items() if len(d) >= 3)
    if len(seeds) < 2:
        return {}
    rows, y = [], []
    S = len(seeds)
    for i, s in enumerate(seeds):
        for x, v in pts[s].items():
            row = np.zeros(2 * S + 1)
            row[i], row[S + i], row[-1] = 1.0, x, x * x
            rows.append(row)
            y.append(v)
    X, y = np.array(rows), np.array(y)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    a, b = beta[-1], beta[S:2 * S]
    dof_res = len(y) - X.shape[1]
    out = {"seeds_opt": seeds, "n_points": len(y), "curvature": float(a)}
    if a <= 0 or dof_res <= 0:
        return {**out, "x_star": None}
    sigma2 = float(((y - X @ beta) ** 2).sum() / dof_res)
    cov = sigma2 * np.linalg.inv(X.T @ X)
    xs = -b / (2 * a)
    var_x = float(np.var(xs, ddof=1))
    pred = float(np.mean([cov[S + i, S + i] for i in range(S)]) / (4 * a * a))
    lo, hi = min(math.log2(m / 1e-2) for m in WIN), max(math.log2(m / 1e-2) for m in WIN)
    if not lo <= xs.mean() <= hi:  # the seed-mean optimum lies outside the window: vertices are extrapolations
        return {**out, "x_star": None, "unresolved": "optimum outside the LR window", "pop_eta": float(1e-2 * 2 ** xs.mean())}
    return {**out, "x_star": xs.tolist(), "eta_star": (1e-2 * 2 ** xs).tolist(), "pop_eta": float(1e-2 * 2 ** xs.mean()),
            "var_x": var_x, "var_x_ci": var_ci(var_x, S - 1), "var_x_noise": pred, "resid_sd": math.sqrt(sigma2)}


def near(a: float, b: float) -> bool:
    return abs(a - b) / b < 0.02


def pooled(groups) -> tuple[float, int]:
    ss = dof = 0
    for v in groups:
        v = np.asarray(v)
        if len(v) > 1:
            ss += float(((v - v.mean()) ** 2).sum())
            dof += len(v) - 1
    return (math.sqrt(ss / dof), dof) if dof else (float("nan"), 0)


def summarize() -> list[dict]:
    rows = []
    for stage, gpu in (("sx_depth_p4", "P4 fp32"), ("sx_depth_cm_all", "A6000 bf16")):
        runs = [r for r in sxa.load(stage) if r["final"] is not None]
        cells = collections.defaultdict(list)
        for r in runs:
            if any(near(r["lr"], m) for m in MID):
                cells[(r["alpha"], r["depth"])].append(r)
        for (alpha, depth), rs in sorted(cells.items()):
            by_lr = collections.defaultdict(list)
            for r in rs:
                by_lr[round(r["lr"], 5)].append(r)
            sd, dof = pooled([[r["final"] for r in v] for v in by_lr.values()])
            mean = float(np.mean([r["final"] for r in rs]))
            q = chi2_q(dof)
            ci = [sd * math.sqrt(dof / q[1]), sd * math.sqrt(dof / q[0])] if q else None
            steps = sorted({s for r in rs for s, _ in r["evals"]})
            T = max(steps)
            along = []
            for f in FRACS:
                s = min(steps, key=lambda x: abs(x - f * T))
                along.append(pooled([[dict(r["evals"])[s] for r in v if s in dict(r["evals"])]
                                     for v in by_lr.values()])[0])
            rows.append({"stage": stage, "gpu": gpu, "alpha": alpha, "depth": depth, "sd": sd, "dof": dof, "ci95": ci,
                         "n_runs": len(rs), "seeds": sorted({r["seed"] for r in rs}),
                         "fracs": list(FRACS), "sd_along": along, "mean_loss": mean,
                         "rel_var": (sd / mean) ** 2, "rel_var_ci": var_ci((sd / mean) ** 2, dof),
                         **optimum_fit([r for r in runs if r["alpha"] == alpha and r["depth"] == depth])})
    return rows


def plot(rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ts.apply_rc()
    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(12.5, 3.5))

    def style(r):
        c = ts.ALPHA_COLOR[r["alpha"]]
        p4 = r["gpu"].startswith("P4")
        return c, ("s" if p4 else "o"), (1.05 if p4 else 0.95), ("white" if p4 else c), ("--" if p4 else "-")

    def series(ax, key, ci_key=None, scale=1.0):
        for r in rows:
            if r.get(key) is None:
                continue
            c, mk, dx, mfc, _ = style(r)
            v = r[key] * scale
            err = None
            if ci_key and r.get(ci_key):
                lo, hi = (x * scale for x in r[ci_key])
                err = [[v - lo], [hi - v]]
            ax.errorbar(r["depth"] * dx, v, yerr=err, fmt=mk, color=c, mfc=mfc, ms=5, capsize=2, lw=1)
        for alpha in (0.5, 1.0):
            for gpu in ("A6000 bf16", "P4 fp32"):
                rr = sorted((r for r in rows if r["alpha"] == alpha and r["gpu"] == gpu and r.get(key) is not None),
                            key=lambda r: r["depth"])
                if rr:
                    ax.plot([r["depth"] for r in rr], [r[key] * scale for r in rr], "--" if gpu.startswith("P4") else "-",
                            color=ts.ALPHA_COLOR[alpha], lw=1, alpha=0.6)
        ax.set_xscale("log", base=2)
        ax.set_xticks([4, 8, 16, 32, 64], ["4", "8", "16", "32", "64"])
        ax.set_xlabel("depth $L$")

    series(a1, "rel_var", "rel_var_ci", 1e6)
    a1.set_yscale("log")
    a1.set_ylabel(r"$\mathrm{Var}_s(\mathcal{L})/\bar{\mathcal{L}}^2$  ($\times10^{-6}$)")
    for r in rows:
        if r.get("x_star") is None:
            r["var_x"] = r["var_x_ci"] = r["var_x_noise"] = None
    series(a2, "var_x", "var_x_ci")
    for r in rows:  # noise-only prediction: same optimum for every seed
        if r.get("var_x_noise") is not None:
            c, mk, dx, mfc, _ = style(r)
            a2.plot(r["depth"] * dx, r["var_x_noise"], "_", color=c, ms=12, mew=2)
    a2.set_yscale("log")
    a2.set_ylabel(r"$\mathrm{Var}_s(\log_2\eta^*_s)$  (octave$^2$)")
    for r in rows:  # second half of training: sd at the end over sd at mid-training
        c, mk, dx, mfc, _ = style(r)
        a3.plot(r["depth"] * dx, r["sd_along"][-1] / r["sd_along"][2], mk, color=c, mfc=mfc, ms=6)
    a3.axhline(1.0, color="0.5", lw=0.8, ls=":")
    a3.set_xscale("log", base=2)
    a3.set_xticks([4, 8, 16, 32, 64], ["4", "8", "16", "32", "64"])
    a3.set_xlabel("depth $L$")
    a3.set_ylabel("seed sd: end / mid-training")
    h = [plt.Line2D([], [], color=ts.ALPHA_COLOR[a], lw=2, label=f"$\\alpha={'1/2' if a == 0.5 else '1'}$")
         for a in (0.5, 1.0)]
    h += [plt.Line2D([], [], marker="o", ls="-", color="k", label="A6000 bf16"),
          plt.Line2D([], [], marker="s", mfc="white", ls="--", color="k", label="P4 fp32")]
    a1.legend(handles=h, frameon=False, fontsize=8, loc="upper left")
    a2.legend(handles=[plt.Line2D([], [], marker="_", ls="", color="k", ms=12, mew=2,
                                  label="noise only")],
              frameon=False, fontsize=8, loc="lower left")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"seed_spread.{ext}", dpi=200)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rows = summarize()
    (OUT / "summary.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(f"{r['gpu']:10s} a={r['alpha']} L={r['depth']:2d} sd={r['sd']:.4f} meanL={r['mean_loss']:.4f} "
              f"relvar={r['rel_var']*1e6:.2f}e-6 CI={[round(x*1e6, 2) for x in r['rel_var_ci']]} "
              f"rel_sd={100*math.sqrt(r['rel_var']):.3f}% | opt: seeds={r.get('seeds_opt')} a={r.get('curvature', float('nan')):.4f} "
              + (f"var_x={r['var_x']:.4f} CI={[round(x, 4) for x in r['var_x_ci']]} sd_x={math.sqrt(r['var_x']):.3f} "
                 f"noise={r['var_x_noise']:.4f} pop_eta={r['pop_eta']:.4f}" if r.get("x_star") else f"unresolved ({r.get('unresolved', 'no vertex')})"))
    plot(rows)
    print("wrote", OUT)
