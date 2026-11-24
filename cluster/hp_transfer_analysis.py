"""Analysis of the LR-transfer stage xfer100m_w512 (cluster/hp_transfer.py), from the fetched metrics.

One seed per (alpha, depth, LR), so the noise is estimated from the curves themselves: a parabola in log2 LR is fitted
to every finished curve within 1.5 octaves of its best point (points more than 0.3 above the best, i.e. unstable runs,
left out); the pooled residual sd is the run-to-run noise. A parametric bootstrap (fitted values + that noise, refitted
with depth_series_analysis.vertex) gives each optimum an interval, and, jointly over depths, the drift exponent
gamma in eta* ~ L^gamma (0 = perfect transfer). Also: the P4 fp32 / A6000 bf16 offset on the depth-8 bridge, the loss at
the optimum against depth, and the stable LR range (loss within 0.05 of the curve's best).

Near-optimal bands (23 Nov.): the LRs whose fitted loss is within delta of the fitted minimum (same window fit as the
noise), with bootstrap intervals on both ends. Per alpha: the interval common to every depth (a single LR within delta of
optimal everywhere) and the bootstrap probability that it is non-empty; the worst regret at each deeper target of
accepting any LR of a proxy depth's band; the largest grid regret over depths of each fixed LR. Figure lr_bands.{png,pdf}.

High LRs (23 Nov.): training-loss traces at the top LRs, and the final loss against the effective LR of the hidden
matrices, eta_base * m_L^(alpha - 1) (the depth factor of their Adam LR; m_L = L / base depth). At alpha = 1 the blocks
get eta_base at every depth, at alpha = 1/2 only eta_base / sqrt(m_L): if the alpha = 1 stall at 4e-2 is set by the
blocks, alpha = 1/2 should stall where its effective LR reaches the same value, at eta_base ~ (2.8-4)e-2 * sqrt(m_L).
Stability edge (24 Nov., alpha 1/2 arrays x5.66-x32): per curve, the eta_base above the optimum at which the final loss
first exceeds the best by 0.1 / 0.3 / 1.0 (log-linear interpolation between grid points), against that prediction;
and the largest gradient norm of each run (alpha 1/2 fails by spikes, alpha 1 by a stall with normal gradients).
Figure high_lr.{png,pdf}.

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
DELTAS = (0.01, 0.02, 0.05)  # near-optimal tolerances (nats); 0.01 is about the per-run noise of this recipe
BOOT_BAND = 1000
PROXIES = (4, 8)  # proxy depths for the band transfer
MINIMAX_MIN_DEPTH = 4  # the depth-2 seed-0 best (x1.41) is 0.06 below seeds 1-2 at the same LR: a lucky point
STALL = (2 * math.sqrt(2) * 1e-2, 4e-2)  # alpha = 1: x2.83 trains at every depth, x4 stalls from depth 12
TRACE_DEPTHS = (8, 16, 32, 64)
EDGE_DELTAS = (0.1, 0.3, 1.0)  # loss above the curve's best that defines the stability edge
HIGH_TRACE = 2 ** 3.5  # alpha 1/2 trace shown at x11.3, its first LR past the edge from depth 16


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


def band(C: np.ndarray, delta: float) -> tuple[float, float] | None:
    """log2-LR interval where the fitted parabola is within delta of its minimum (None if not convex)."""
    if C[0] <= 0:
        return None
    v, h = -C[1] / (2 * C[0]), math.sqrt(delta / C[0])
    return v - h, v + h


def regret_at(C: np.ndarray, x: float) -> float:
    return float(C[0] * (x + C[1] / (2 * C[0])) ** 2)


def near_optimal(fits: dict, sigma: float, primary: dict, rng) -> dict:
    """Bands, their common interval over depths, band transfer from a proxy depth, minimax grid regret."""
    out = {"deltas": list(DELTAS), "alphas": {}}
    draws = {}  # key -> list of window-fit coefficients on bootstrap curves
    for key, (lrs, y, w, C) in fits.items():
        yhat = y.copy()
        yhat[w] = np.polyval(C, np.log2(lrs[w]))
        draws[key] = [window_fit(lrs, yhat + rng.normal(0, sigma, len(y)) * w)[1] for _ in range(BOOT_BAND)]
    for alpha in hx.ALPHAS:
        keys = sorted((k for k in fits if k[0] == alpha and k[2] == primary[k[1]]), key=lambda k: k[1])
        if not keys:
            continue
        A = {"depths": [k[1] for k in keys], "bands": {}, "common": {}, "transfer": {}, "minimax": {}}
        for d in DELTAS:
            rows = []
            for k in keys:
                lrs, y, w, C = fits[k]
                b = band(C, d)
                bs = np.array([bb if (bb := band(c, d)) else (np.nan, np.nan) for c in draws[k]])
                xw = np.log2(lrs[w])
                rows.append({
                    "depth": k[1], "lo": None if b is None else 2 ** b[0], "hi": None if b is None else 2 ** b[1],
                    "lo_16_84": [float(2 ** np.nanpercentile(bs[:, 0], q)) for q in (16, 84)],
                    "hi_16_84": [float(2 ** np.nanpercentile(bs[:, 1], q)) for q in (16, 84)],
                    "concave_draws": float(np.isnan(bs[:, 0]).mean()),
                    "extrapolated": bool(b is not None and (b[0] < xw.min() - 1e-9 or b[1] > xw.max() + 1e-9))})
            A["bands"][f"{d:g}"] = rows
            ok = [r for r in rows if r["lo"] is not None]
            lo, hi = max(r["lo"] for r in ok), min(r["hi"] for r in ok)
            # joint bootstrap: is there a common LR in each draw? (a concave draw does not constrain that depth)
            per = np.array([[bb if (bb := band(draws[k][i], d)) else (-np.inf, np.inf) for k in keys]
                            for i in range(BOOT_BAND)])
            cl, ch = per[:, :, 0].max(axis=1), per[:, :, 1].min(axis=1)
            A["common"][f"{d:g}"] = {"lo": lo if lo <= hi else None, "hi": hi if lo <= hi else None,
                                     "p_nonempty": float((cl <= ch).mean()),
                                     "width_octaves_median": float(np.median(np.maximum(ch - cl, 0)))}
            for P in PROXIES:
                pk = next((k for k in keys if k[1] == P), None)
                if pk is None or band(fits[pk][3], d) is None:
                    continue
                pb = band(fits[pk][3], d)
                A["transfer"][f"{d:g}_L{P}"] = {
                    str(k[1]): max(regret_at(fits[k][3], pb[0]), regret_at(fits[k][3], pb[1]))
                    for k in keys if k[1] > P and fits[k][3][0] > 0}
        mults = sorted({round(lr / hx.CENTER_LR, 6) for k in keys for lr in fits[k][0]})
        for m in mults:
            regs = []
            for k in keys:
                lrs, y = fits[k][0], fits[k][1]
                i = np.flatnonzero(np.isclose(lrs / hx.CENTER_LR, m))
                if k[1] >= MINIMAX_MIN_DEPTH and len(i) and np.isfinite(y[i[0]]):
                    regs.append(float(y[i[0]] - y[np.isfinite(y)].min()))
            if len(regs) == sum(k[1] >= MINIMAX_MIN_DEPTH for k in keys):
                A["minimax"][f"{m:g}"] = max(regs)
        out["alphas"][f"{alpha:g}"] = A
    return out


def traces(manifest: dict, primary: dict) -> dict:
    """Training-loss traces (and LR) of the seed-0 base runs at the two top central LRs, per (alpha, depth, mult)."""
    out = {}
    for e in manifest["runs"]:
        m = round(e["lr_mult"], 3)
        if e["variant"] != "base" or e["seed"] != 0 or e["gpu"] != primary.get(e["depth"]) or m < 2.8:
            continue
        f = ROOT / e["run_dir"] / "metrics.jsonl"
        if not f.exists():
            continue
        rec = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        tr = [r for r in rec if r.get("event") == "train"]
        if not tr or tr[-1]["step"] < e["steps"] - 1:
            continue
        for a in e["alphas"]:
            out[(a, e["depth"], m)] = (np.array([r["step"] for r in tr]), np.array([r["loss"] for r in tr]),
                                       e["lr"] * np.array([r["lr_scale"] for r in tr]),
                                       np.array([r.get("grad_norm", np.nan) for r in tr], dtype=float))
    return out


def smooth(y: np.ndarray, n: int = 25) -> np.ndarray:
    """Running mean; NaN where the window would run past either end."""
    z = np.convolve(y, np.ones(n) / n, mode="same")
    z[: n // 2] = np.nan
    z[len(z) - n // 2:] = np.nan
    return z


def high_lr(manifest: dict, cs: dict, primary: dict) -> dict:
    """Stall diagnostics at the top LRs and the predicted alpha = 1/2 stall onset."""
    tr = traces(manifest, primary)
    res = {"stall_band_alpha1": list(STALL), "runs": [], "predicted_onset_alpha_half": {}}
    for (a, L, m), (s, y, lr, gn) in sorted(tr.items()):
        ys = smooth(y)
        peak = int(np.argmin(np.abs(s - 600)))
        later = (s > s[peak]) & (s < s[-1] - 100)
        rise = float(np.nanmax(ys[later]) - ys[peak]) if later.any() else 0.0  # loss going back up after step 600
        below = next((int(k) for k, v in zip(s, ys) if k > 50 and v < 5.5), None)
        res["runs"].append({"alpha": a, "depth": L, "mult": m, "loss_600": float(ys[peak]), "rise_after_600": rise,
                            "first_below_5p5": below, "max_grad_norm": float(np.nanmax(gn)),
                            "lr_at_first_below_5p5": None if below is None else float(lr[s == below][0])})
    for L in hx.DEPTHS:
        mL = L / hx.BASE_DEPTH
        res["predicted_onset_alpha_half"][str(L)] = [STALL[0] * math.sqrt(mL), STALL[1] * math.sqrt(mL)]
    res["edge"] = edges(cs, primary)
    res["_traces"] = tr
    return res


def edges(cs: dict, primary: dict) -> list[dict]:
    """Per primary curve: eta_base where the final loss first exceeds the best by each of EDGE_DELTAS (log-linear
    interpolation; None when the grid stops below it), with the predicted alpha 1/2 onset for comparison."""
    out = []
    for (a, L, g), pts in sorted(cs.items()):
        if g != primary[L]:
            continue
        lrs, y = map(np.array, zip(*pts))
        y = np.where(np.isfinite(y), y, 99.0)
        k = int(np.argmin(y))
        row = {"alpha": a, "depth": L, "best_lr": float(lrs[k]), "max_lr": float(lrs[-1])}
        for d in EDGE_DELTAS:
            e = None
            for i in range(k, len(y) - 1):
                if y[i + 1] > y[k] + d:
                    x0, x1 = math.log2(lrs[i]), math.log2(lrs[i + 1])
                    e = float(2 ** (x0 + (y[k] + d - y[i]) / (y[i + 1] - y[i]) * (x1 - x0)))
                    break
            row[f"edge_{d:g}"] = e
        out.append(row)
    return out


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

    res["near_optimal"] = near_optimal(fits, sigma, PRIMARY, rng)
    hl = high_lr(manifest, cs, PRIMARY)
    tr = hl.pop("_traces")
    res["high_lr"] = hl

    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis.json").write_text(json.dumps(res, indent=1) + "\n")
    band_figure(res, sigma, out, stage, plt)
    high_lr_figure(res, cs, tr, PRIMARY, out, stage, plt)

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
    no = res["near_optimal"]["alphas"]
    for a, A in no.items():
        for d, c in A["common"].items():
            rng_txt = "empty" if c["lo"] is None else f"[{c['lo']:.2e}, {c['hi']:.2e}]"
            print(f"band alpha {a} delta {d}: common to all depths {rng_txt}  P(non-empty) {c['p_nonempty']:.2f}")
        for kk, t in A["transfer"].items():
            print(f"band transfer alpha {a} delta_proxy {kk}: worst regret " + " ".join(f"L{T}:{v:.3f}" for T, v in t.items()))
        print(f"fixed LR, max grid regret over depths >= {MINIMAX_MIN_DEPTH}, alpha {a}: "
              + " ".join(f"x{m}:{v:.3f}" for m, v in A["minimax"].items()))
    for r in res["high_lr"]["runs"]:
        print(f"high LR alpha {r['alpha']:g} L{r['depth']:2d} x{r['mult']:g}: loss@600 {r['loss_600']:.2f} rise after "
              f"{r['rise_after_600']:+.2f}  below 5.5 at step {r['first_below_5p5']} (LR "
              f"{'-' if r['lr_at_first_below_5p5'] is None else format(r['lr_at_first_below_5p5'], '.3f')})")
    for r in res["high_lr"]["edge"]:
        f = lambda v: "   >max" if v is None else f"{v:7.3f}"
        print(f"edge alpha {r['alpha']:g} L{r['depth']:2d}: best {r['best_lr']:.3f}  +0.1 {f(r['edge_0.1'])}  +0.3 "
              f"{f(r['edge_0.3'])}  +1.0 {f(r['edge_1'])}  (grid to {r['max_lr']:.3f})")
    print("predicted alpha 1/2 stall onset (eta_base): " + " ".join(
        f"L{L}:{p[0]:.3f}-{p[1]:.3f}" for L, p in res["high_lr"]["predicted_onset_alpha_half"].items()))
    print(f"wrote {(out / 'analysis.png').relative_to(ROOT)}, lr_bands.png, high_lr.png")


def band_figure(res: dict, sigma: float, out: Path, stage: str, plt) -> None:
    no = res["near_optimal"]["alphas"]
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.8))
    colors = {"0.5": "C0", "1": "C1"}
    for ax, (a, A) in zip(axes[:2], no.items()):
        rows01, rows02 = A["bands"]["0.01"], A["bands"]["0.02"]
        for i, (r1, r2) in enumerate(zip(rows01, rows02)):
            if r2["lo"] is not None:
                ax.plot([r2["lo"], r2["hi"]], [i, i], color=colors[a], alpha=0.3, lw=7, solid_capstyle="butt")
            if r1["lo"] is not None:
                ax.plot([r1["lo"], r1["hi"]], [i, i], color=colors[a], lw=3, solid_capstyle="butt")
                ax.plot([math.sqrt(r1["lo"] * r1["hi"])] * 2, [i - 0.25, i + 0.25], color="k", lw=1.2)
                for q in ("lo_16_84", "hi_16_84"):
                    ax.plot(r1[q], [i - 0.3] * 2, color="k", lw=0.8)
                if r1["extrapolated"]:
                    ax.plot(r1["hi"], i, ">", color="k", ms=4)
        c = A["common"]["0.01"]
        if c["lo"] is not None:
            ax.axvspan(c["lo"], c["hi"], color="0.85", zorder=0)
        ax.set_yticks(range(len(rows01)), [f"L={r['depth']}" for r in rows01])
        ax.set_xscale("log", base=2)
        ax.set(xlabel="$\\eta_{base}$",
               title=f"$\\alpha$ = {a}: band within 0.01 (dark) / 0.02 (light)\n"
                     f"grey: common at 0.01, P(non-empty) {c['p_nonempty']:.2f}")
        ax.title.set_fontsize(9)
    ax = axes[2]
    for a, A in no.items():
        for P, ls in zip(PROXIES, ("--", "-")):
            t = A["transfer"].get(f"0.01_L{P}")
            if t:
                ax.plot([int(T) for T in t], list(t.values()), ls, marker="o", color=colors[a],
                        label=f"$\\alpha$ = {a}, proxy L={P}")
    ax.axhline(sigma, color="0.5", lw=0.8, ls=":")
    ax.set_xscale("log", base=2)
    ax.set(xlabel="target depth", ylabel="worst regret (fitted)",
           title="any LR within 0.01 at the proxy:\nworst regret at the target (dotted: noise sd)")
    ax.title.set_fontsize(9)
    ax.legend(fontsize=8, frameon=False)
    ax = axes[3]
    for a, A in no.items():
        m = np.array([float(k) for k in A["minimax"]]) * hx.CENTER_LR
        v = np.array(list(A["minimax"].values()))
        ax.plot(m, np.minimum(v, 0.2), marker="o", color=colors[a], label=f"$\\alpha$ = {a}")
        ax.plot(m[v > 0.2], [0.2] * int((v > 0.2).sum()), "^", color=colors[a], ms=9)
    ax.axhline(sigma, color="0.5", lw=0.8, ls=":")
    ax.set_xscale("log", base=2)
    ax.set(xlabel="$\\eta_{base}$ used at every depth", ylabel="largest regret over depths (grid)", ylim=(0, 0.21),
           title=f"one LR at every depth {MINIMAX_MIN_DEPTH}-64: worst grid regret\n(triangles: > 0.2; dotted: noise sd)")
    ax.title.set_fontsize(9)
    ax.legend(fontsize=8, frameon=False)
    fig.suptitle(f"{stage}: near-optimal LR bands (local parabola fits, seed 0; bootstrap 16-84% on the band ends)",
                 fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"lr_bands.{ext}", dpi=160)
    plt.close(fig)


def high_lr_figure(res: dict, cs: dict, tr: dict, primary: dict, out: Path, stage: str, plt) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(20, 5.0))
    cmap = plt.get_cmap("viridis")
    col = {L: cmap(i / (len(hx.DEPTHS) - 1)) for i, L in enumerate(hx.DEPTHS)}
    ax = axes[0]
    for (a, L, m), (s, y, lr, gn) in sorted(tr.items()):
        if L not in (16, 32, 64) or not ((a == 1 and m == 4.0) or (a == 0.5 and math.isclose(m, HIGH_TRACE, rel_tol=1e-3))):
            continue
        ax.plot(s, smooth(y), "-" if a == 1 else "--", color=col[L], lw=1.4,
                label=f"L={L}, $\\alpha$ = {a:g}, $\\eta_{{base}}$ = {lr.max():.3f} (max |g| {np.nanmax(gn):.0f})")
    ax.set(xlabel="step", ylabel="training loss (25-step mean)", ylim=(4.0, 7.6),
           title="past the edge: $\\alpha$ = 1 at 4e-2 (solid) stalls with normal gradients;\n"
                 "$\\alpha$ = 1/2 at 0.113 (dashed) stalls (L32) or spikes (L16, L64), recovers in the decay")
    ax.title.set_fontsize(9)
    ax.legend(fontsize=6.5, frameon=False, loc="upper right")
    ax = axes[1]
    YMAX = 4.6
    for (a, L, g), pts in sorted(cs.items()):
        if g != primary[L]:
            continue
        lrs, y = map(np.array, zip(*pts))
        x = lrs * (L / hx.BASE_DEPTH) ** (a - 1)
        ax.plot(x, np.minimum(y, YMAX), "-" if a == 1 else "--", marker="s" if a == 1 else "o", ms=3, color=col[L],
                lw=1, label=f"L={L}" if a != 1 else None)
        ax.plot(x[y > YMAX], [YMAX] * int((y > YMAX).sum()), "^", color=col[L], ms=7)
    ax.axvspan(*STALL, color="0.9", zorder=0)
    ax.set_xscale("log", base=2)
    ax.set(xlabel="effective hidden LR $\\eta_{base}\\, m_L^{\\alpha-1}$", ylabel="final validation loss",
           ylim=(3.9, YMAX + 0.03),
           title="against the LR the blocks get (grey: where $\\alpha$ = 1 stalls);\n"
                 "$\\alpha$ = 1/2 (dashed) breaks at 0.017-0.03, $\\alpha$ = 1 (solid) at 0.03 (triangles: > 4.6)")
    ax.title.set_fontsize(9)
    ax.legend(fontsize=7, frameon=False, ncol=2)
    ax = axes[2]
    Ls = np.array(hx.DEPTHS, dtype=float)
    mL = Ls / hx.BASE_DEPTH
    ax.fill_between(Ls, STALL[0] * np.sqrt(mL), STALL[1] * np.sqrt(mL), color="C0", alpha=0.12,
                    label="$\\alpha$ = 1/2 predicted if set by the blocks: (2.8-4)e-2 $\\sqrt{m_L}$")
    for a, c, mk, off in ((0.5, "C0", "o", -0.03), (1.0, "C1", "s", 0.03)):
        rows = [r for r in res["high_lr"]["edge"] if r["alpha"] == a and r["edge_0.3"] is not None]
        if not rows:
            continue
        x = np.array([r["depth"] for r in rows]) * 2 ** off
        e3 = np.array([r["edge_0.3"] for r in rows])
        lo = np.array([r["edge_0.1"] or r["edge_0.3"] for r in rows])
        hi = np.array([r["edge_1"] or r["edge_0.3"] for r in rows])
        ax.errorbar(x, e3, yerr=[e3 - lo, hi - e3], marker=mk, color=c, capsize=3,
                    label=f"$\\alpha$ = {a:g}: loss +0.3 above best (bars: +0.1 to +1.0)")
        ax.plot(x, [r["best_lr"] for r in rows], mk, mfc="none", color=c, ms=5)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set(xlabel="depth L", ylabel="$\\eta_{base}$",
           title="stability edge against depth (open symbols: best grid LR)")
    ax.title.set_fontsize(9)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    fig.suptitle(f"{stage}: behaviour at the highest LRs (seed 0; no run is non-finite)", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"high_lr.{ext}", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
