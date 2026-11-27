"""Stage A shape (width 256, 4 heads) at every available depth: Stage A (4, 8, 16) + stage_a_ext (6, 12, 24)
+ the extra LRs of stage_a_lr / stage_a_lr24 when present. Final validation loss at 5e7 tokens.

  .venv/bin/python cluster/depth_series_analysis.py      # -> results/seed_transfer/depth_series/

Per (alpha, depth, LR): seed means over the finished seeds (a cell needs >= 6 seeds). Per alpha:
  - fit E_L(x) = E_inf(x) + C(x) L^-p, one p per alpha, across depths, pooled over the LRs (least squares on seed
    means); 95% interval from resampling seeds within each cell;
  - Richardson ratios on the chains (4, 8, 16) and (6, 12, 24);
  - the optimum per depth: best grid point and vertex of the parabola in log2 LR (the LR grid is the union of the
    stages' grids).
  - extras (with --no-extras to skip): bootstrap interval of each vertex and of the slope of log2(vertex) against
    log2(depth), resampling seeds jointly across LRs (a seed is one initialization, shared by the LRs of a depth);
    a seed main-effect test per (alpha, depth) (two-way additive model over the LRs, permutation within each LR);
    the seed spread per LR; the regret at depths 16 and 24 of the LR picked at a shallower proxy with k seeds.
Diverged runs count as missing (reported separately).
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "seed_transfer" / "depth_series"
STAGES = ("stage_a", "stage_a_ext", "stage_a_lr", "stage_a_lr24", "var")  # var: only its width-256 / d_head-64 runs
B = 1000


def load():
    runs = []
    for st in STAGES:
        p = ROOT / "configs" / "seed_transfer" / st / "manifest.json"
        if not p.exists():
            continue
        for e in json.loads(p.read_text())["runs"]:
            if st == "var" and ((e.get("width"), e.get("head_dim")) != (256, 64) or e.get("replicate", 0)):
                continue  # var's 256 x 64 cells are the Stage A configuration (same final loss where they overlap)
            d = ROOT / e["run_dir"]
            status = json.loads((d / "status.json").read_text())["status"] if (d / "status.json").exists() else "missing"
            final = None
            if status == "completed":
                ev = [json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines() if '"eval"' in l]
                if ev and ev[-1]["step"] == e["steps"]:
                    final = ev[-1]["val_loss"]
            for a in ((0.5, 0.75, 1.0) if e["depth"] == 8 else e["alphas"]):  # depth 8 = base: one network for all alphas
                runs.append({"stage": st, "alpha": a, "depth": e["depth"], "seed": e["init_seed"],
                             "mult": round(e["lr_mult"], 4), "status": status, "final": final})
    return runs


def cells(runs):
    c = defaultdict(dict)
    for r in runs:
        if r["final"] is not None and math.isfinite(r["final"]):
            # a run present in two stages (same configuration and seed) counts once: the first stage in STAGES wins
            # (37 of the 72 Stage A / var duplicates ran on another GPU type and differ, rms 0.03 nats)
            c[(r["alpha"], r["depth"], r["mult"])].setdefault(r["seed"], r["final"])
    return c


def fit_power(depths, Y):
    """Y[L] = array over mults of seed means; fit E_inf(x) + C(x) L^-p with one p: grid over p, linear LS inside."""
    best = None
    Ls = np.array(depths, float)
    for p in np.linspace(0.05, 3.0, 296):
        X = np.stack([np.ones_like(Ls), Ls ** -p], 1)
        res = 0.0
        for j in range(Y.shape[1]):
            coef, r, *_ = np.linalg.lstsq(X, Y[:, j], rcond=None)
            res += float(np.sum((X @ coef - Y[:, j]) ** 2))
        if best is None or res < best[1]:
            best = (p, res)
    return best[0]


def analyse(runs):
    c = cells(runs)
    rng = np.random.default_rng(0)
    out = {"status": defaultdict(lambda: defaultdict(int)), "alphas": []}
    seen = set()
    for r in runs:  # one count per run (a shared depth-8 run appears once per alpha in `runs`)
        key = (r["stage"], r["depth"], r["seed"], r["mult"], r["alpha"] if r["depth"] != 8 else None)
        if key not in seen:
            seen.add(key)
            out["status"][r["stage"]][r["status"]] += 1
    for a in (0.5, 0.75, 1.0):
        mults = sorted({m for (al, L, m) in c if al == a})
        ok = lambda L, m: len(c.get((a, L, m), {})) >= 6  # noqa: E731
        depths = sorted({L for (al, L, m) in c if al == a and ok(L, m)})
        common = [m for m in mults if all(ok(L, m) for L in depths)]
        depths_full = [L for L in depths if all(ok(L, m) for m in common)]
        res = {"alpha": a, "depths": depths_full, "mults_common": common, "per_depth": []}
        for L in depths:
            ms = [m for m in mults if ok(L, m)]
            if not ms:  # too few finished seeds at this depth so far
                continue
            mean = np.array([np.mean(list(c[(a, L, m)].values())) for m in ms])
            x = np.log2(ms)
            k = int(np.argmin(mean))
            vert = vertex(ms, mean)
            res["per_depth"].append({"depth": L, "mults": ms, "mean": mean.tolist(),
                                     "n": [len(c[(a, L, m)]) for m in ms], "best_mult": ms[k], "best": float(mean[k]),
                                     "vertex_mult": vert, "edge": k in (0, len(ms) - 1)})
        if len(depths_full) >= 3 and common:
            Y = np.array([[np.mean(list(c[(a, L, m)].values())) for m in common] for L in depths_full])
            p = fit_power(depths_full, Y)
            draws = []
            for _ in range(B):
                Yb = np.array([[np.mean(rng.choice(list(c[(a, L, m)].values()), len(c[(a, L, m)])))
                                for m in common] for L in depths_full])
                draws.append(fit_power(depths_full, Yb))
            res["power_fit"] = {"p": p, "ci": np.percentile(draws, [2.5, 97.5]).tolist()}
            for chain in ((4, 8, 16), (6, 12, 24)):
                if all(L in depths_full for L in chain):
                    def gaps(pick):
                        E = {L: np.array([pick(list(c[(a, L, m)].values())) for m in common]) for L in chain}
                        return float((E[chain[0]] - E[chain[1]]).mean()), float((E[chain[1]] - E[chain[2]]).mean())
                    d1, d2 = gaps(np.mean)
                    pb = [math.log2(x / y) for x, y in (gaps(lambda v: np.mean(rng.choice(v, len(v))))
                                                       for _ in range(B)) if x > 0 and y > 0]
                    res.setdefault("chains", []).append({"chain": chain, "d1": d1, "d2": d2, "R": d1 / d2,
                                                         "p": math.log2(d1 / d2) if d1 / d2 > 0 else None,
                                                         "p_ci": np.percentile(pb, [2.5, 97.5]).tolist(),
                                                         "p_valid_draws": len(pb) / B})
        out["alphas"].append(res)
    return out


BASE_LR = 4e-3  # the LR multipliers are relative to eta_base = 4e-3


def alpha_tex(a):
    return {0.5: "1/2", 0.75: "3/4", 1.0: "1"}.get(a, f"{a:g}")


def figure(out, c, path):
    """Complete^(d)P house style (transfer_style): one panel per alpha, every finished seed of a cell a dot coloured by
    depth, the smooth curve through the seed means, a cross at the parabola vertex (best grid point at an edge)."""
    import sys
    sys.path.insert(0, str(ROOT / "cluster"))
    import seed_transfer_stage_s as S
    import transfer_style as ts
    plt = S._plt()
    ts.apply_rc()
    colors = dict(zip(DEPTHS, ts.size_colors(len(DEPTHS))))
    ys = [y for res in out["alphas"] for pd in res["per_depth"] for m in pd["mults"]
          for y in c[(res["alpha"], pd["depth"], m)].values()]
    ymin, ymax = min(ys) - 0.015, min(ys) + 0.6  # one range for the three panels; high-LR blow-ups leave the top
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.4))
    for ax, res in zip(axes, out["alphas"]):
        a = res["alpha"]
        groups = []
        for pd in res["per_depth"]:
            x, y = [], []
            for m in pd["mults"]:
                v = list(c[(a, pd["depth"], m)].values())
                x += [m * BASE_LR] * len(v)
                y += v
            groups.append({"label": str(pd["depth"]), "color": colors.get(pd["depth"], ts.INK), "x": x, "y": y,
                           "opt": None if pd["vertex_mult"] is None else pd["vertex_mult"] * BASE_LR})
        ts.transfer_panel(ax, groups, legend_title="Depth", ymin=ymin, ymax=ymax,
                          ylabel="final validation loss" if ax is axes[0] else None,
                          title=f"Depth transfer ($\\alpha = {alpha_tex(a)}$)")
        xs = [x for g in groups for x in g["x"]]
        ax.set_xlim(min(xs) / 1.25, max(xs) * 2.6)  # room on the right for the legend, clear of the high-LR dots
        pf = res.get("power_fit")
        if pf:
            ax.text(0.03, 0.97, f"fit $p$ = {pf['p']:.2f} [{pf['ci'][0]:.2f}, {pf['ci'][1]:.2f}]",
                    transform=ax.transAxes, ha="left", va="top", fontsize=6.5, color=ts.MUTED)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=200, bbox_inches="tight")
    plt.close(fig)


ALPHAS = (0.5, 0.75, 1.0)
DEPTHS = (4, 6, 8, 12, 16, 24)
STAGE_A_GRID = (0.25, 2 ** -1.5, 0.5, 0.75, 1.0, 1.5, 2.0, 2 ** 1.5, 4.0, 2 ** 2.5)


def vertex(ms, mean):
    """Vertex of the parabola in log2 LR through the LR points within a factor 2 of the best one (a window in log2 LR,
    not in grid points, so that pooled grids with near-coincident points, x1.41 and x1.5, fit as well as regular ones);
    None at a grid edge, for a non-convex fit, or for a vertex outside the window."""
    x = np.log2(ms)
    k = int(np.argmin(mean))
    if k in (0, len(ms) - 1):
        return None
    w = np.abs(x - x[k]) <= 1.01
    if w.sum() < 3:
        return None
    C = np.polyfit(x[w], np.asarray(mean)[w], 2)
    if C[0] <= 0:
        return None
    v = -C[1] / (2 * C[0])
    return float(2 ** v) if abs(v - x[k]) <= 1.0 else None


def matrix(c, a, L):
    """(LRs, seeds, loss[seed, LR]) over the seeds finished at every LR of this (alpha, depth)."""
    ms = sorted(m for (al, LL, m) in c if al == a and LL == L)
    if not ms:
        return [], [], np.zeros((0, 0))
    seeds = sorted(set.intersection(*[set(c[(a, L, m)]) for m in ms]))
    return ms, seeds, np.array([[c[(a, L, m)][s] for m in ms] for s in seeds])


def seed_F(Y):
    """F statistic of the seed main effect in loss[seed, LR] = mu_LR + s_seed + e (no interaction term)."""
    r = Y - Y.mean(0)
    se = r.mean(1)
    res = r - se[:, None]
    nS, nM = Y.shape
    ms_seed = nM * np.sum(se ** 2) / (nS - 1)
    ms_res = np.sum(res ** 2) / ((nS - 1) * (nM - 1))
    return ms_seed / ms_res, ms_seed, ms_res, se


def extras(c, n_boot=2000, n_perm=4000):
    rng = np.random.default_rng(1)
    out = {"vertex": [], "slopes": [], "seed_effect": [], "sd_by_lr": {}, "sd_by_rel": {}, "steps": [], "regret": []}
    for a in ALPHAS:
        draws = {}
        for L in DEPTHS:
            ms, seeds, Y = matrix(c, a, L)
            if len(seeds) < 6:
                continue
            v0 = vertex(ms, Y.mean(0))
            idx = [rng.integers(0, len(seeds), len(seeds)) for _ in range(n_boot)]
            draws[L] = [vertex(ms, Y[i].mean(0)) for i in idx]
            ok = np.log2([d for d in draws[L] if d is not None])
            best = np.bincount([int(np.argmin(Y[i].mean(0))) for i in idx], minlength=len(ms)) / n_boot
            out["vertex"].append({"alpha": a, "depth": L, "mults": ms, "vertex": v0,
                                  "ci_log2": np.percentile(ok, [2.5, 97.5]).tolist() if len(ok) else None,
                                  "edge_frac": 1 - len(ok) / n_boot, "best_freq": best.tolist()})
        for Ls in ((4, 6, 8, 12, 16), (6, 8, 12, 16)):
            if not all(L in draws for L in Ls):
                continue
            sl = [np.polyfit(np.log2(Ls), np.log2(v), 1)[0] for v in zip(*[draws[L] for L in Ls])
                  if all(x is not None for x in v)]
            out["slopes"].append({"alpha": a, "depths": Ls, "median": float(np.median(sl)),
                                  "ci": np.percentile(sl, [2.5, 97.5]).tolist(), "n": len(sl)})
    by_m, by_rel = defaultdict(list), defaultdict(list)
    for a in ALPHAS:
        for L in DEPTHS:
            if L == 8 and a != 0.5:  # depth 8 is one set of runs shared by the alphas
                continue
            ms, seeds, Y = matrix(c, a, L)
            if len(seeds) < 6 or len(ms) < 3:
                continue
            f0, ms_seed, ms_res, se = seed_F(Y)
            fr0 = seed_F(np.argsort(np.argsort(Y, 0), 0).astype(float))[0]
            perm = [np.stack([rng.permutation(col) for col in Y.T], 1) for _ in range(n_perm)]
            pv = float(np.mean([seed_F(P)[0] >= f0 for P in perm]))
            pr = float(np.mean([seed_F(np.argsort(np.argsort(P, 0), 0).astype(float))[0] >= fr0 for P in perm]))
            out["seed_effect"].append({"alpha": a, "depth": L, "n_lr": len(ms), "n_seed": len(seeds), "F": f0, "p": pv,
                                       "p_rank": pr, "sd_seed": math.sqrt(max(0.0, (ms_seed - ms_res) / len(ms))),
                                       "sd_resid": math.sqrt(ms_res), "seed_effects": dict(zip(seeds, se.tolist()))})
            mu = Y.mean(0)
            k = int(np.argmin(mu))
            for j, m in enumerate(ms):
                by_m[m].append(float(Y[:, j].std(ddof=1)))
                by_rel[j - k].append(float(Y[:, j].std(ddof=1)))
            grid = [j for j, m in enumerate(ms) if any(abs(m - g) < 1e-3 for g in STAGE_A_GRID)]
            if len(grid) == 10:  # jump and plateau on the regular grid (ratio sqrt 2) (pooled x0.71 / x1.41 left out)
                ms_g, mu_g = [ms[j] for j in grid], Y.mean(0)[grid]
                kg = int(np.argmin(mu_g))
            if len(grid) == 10 and 0 < kg < 9:
                out["steps"].append({"alpha": a, "depth": L, "best_mult": ms_g[kg], "left": float(mu_g[kg - 1] - mu_g[kg]),
                                     "right": float(mu_g[kg + 1] - mu_g[kg]),
                                     "plateau_max": float(mu_g[kg + 2:].max() - mu_g[kg]) if kg + 2 < 10 else None})
    out["sd_by_lr"] = {f"{m:g}": {"median": float(np.median(v)), "n": len(v)} for m, v in sorted(by_m.items())}
    out["sd_by_rel"] = {str(d): {"median": float(np.median(v)), "n": len(v)} for d, v in sorted(by_rel.items())}
    for a in ALPHAS:
        for T in (16, 24):
            msT, _, YT = matrix(c, a, T)
            if not msT:
                continue
            muT = dict(zip(msT, YT.mean(0)))
            bestT = min(muT.values())
            for P in (4, 6, 8, 12):
                msP, seeds, YP = matrix(c, a, P)
                if len(seeds) < 8:
                    continue
                for k in (1, 2, 4, 8):
                    regs, outside = [], 0
                    for S in itertools.combinations(range(len(seeds)), k):
                        m = msP[int(np.argmin(YP[list(S)].mean(0)))]
                        if m in muT:
                            regs.append(float(muT[m] - bestT))
                        else:
                            outside += 1
                    out["regret"].append({"alpha": a, "proxy": P, "target": T, "k": k,
                                          "mean": float(np.mean(regs)) if regs else None,
                                          "p_gt_005": float(np.mean(np.array(regs) > 0.05)) if regs else None,
                                          "outside_target_grid": outside})
    return out


def print_extras(ex):
    for v in ex["vertex"]:
        ci = "-" if v["ci_log2"] is None else f"[{2 ** v['ci_log2'][0]:.2f}, {2 ** v['ci_log2'][1]:.2f}]"
        print(f"  a{v['alpha']} L{v['depth']:2d}: vertex {'edge' if v['vertex'] is None else round(v['vertex'], 2)} "
              f"95% {ci} edge {v['edge_frac']:.2f}")
    for sl in ex["slopes"]:
        print(f"  a{sl['alpha']} slope over {sl['depths']}: {sl['median']:.2f} {np.round(sl['ci'], 2).tolist()} oct/doubling")
    for se in ex["seed_effect"]:
        print(f"  seed effect a{se['alpha']} L{se['depth']}: F {se['F']:.2f} p {se['p']:.3f} rank-p {se['p_rank']:.3f} "
              f"sd_seed {se['sd_seed']:.3f} sd_resid {se['sd_resid']:.3f}")
    print("  seed sd by LR:", {m: round(v["median"], 3) for m, v in ex["sd_by_lr"].items()})
    print("  seed sd by grid steps from the best:", {d: round(v["median"], 3) for d, v in ex["sd_by_rel"].items()})
    for r in ex["regret"]:
        if r["k"] in (1, 8):
            print(f"  regret a{r['alpha']} {r['proxy']}->{r['target']} k{r['k']}: {r['mean']:.3f} P>0.05 {r['p_gt_005']:.2f}")


def figure_extras(ex, path):
    import sys
    sys.path.insert(0, str(ROOT / "cluster"))
    import seed_transfer_stage_s as S
    import transfer_style as ts
    plt = S._plt()
    ts.apply_rc()
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.2))
    ax = axes[0]
    for i, a in enumerate(ALPHAS):
        vs = [v for v in ex["vertex"] if v["alpha"] == a]
        dx = 2 ** ((i - 1) * 0.04)
        for v in vs:
            if v["vertex"] is not None:
                lo, hi = 2 ** v["ci_log2"][0], 2 ** v["ci_log2"][1]
                ax.errorbar(v["depth"] * dx, v["vertex"], yerr=[[v["vertex"] - lo], [hi - v["vertex"]]], fmt="o", ms=4,
                            capsize=2, lw=1.2, color=ts.ALPHA_COLOR[a])
            else:
                ax.plot(v["depth"] * dx, v["mults"][-1], "^", ms=6, color=ts.ALPHA_COLOR[a])
        xs = [v["depth"] * dx for v in vs if v["vertex"] is not None]
        ax.plot(xs, [v["vertex"] for v in vs if v["vertex"] is not None], "-", lw=1.2, color=ts.ALPHA_COLOR[a],
                label=f"$\\alpha = {alpha_tex(a)}$")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks(DEPTHS, [str(L) for L in DEPTHS])
    ax.minorticks_off()
    ax.set_xlabel("depth $L$")
    ax.set_ylabel("optimal LR multiplier (vertex, 95%)")
    ax.set_title("Optimum against depth (▲: grid edge)")
    ax.legend(loc="upper left")
    ax = axes[1]
    rel = sorted((int(d), v["median"], v["n"]) for d, v in ex["sd_by_rel"].items() if v["n"] >= 8)
    ax.plot([r[0] for r in rel], [r[1] for r in rel], "-o", ms=4, lw=1.2, color=ts.INK)
    ax.axvline(0, color=ts.MUTED, lw=0.8, ls=":")
    ax.set_xlabel("grid steps from the cell's best LR (factor $\\sqrt{2}$ each)")
    ax.set_ylabel("seed sd of the final loss (median over cells)")
    ax.set_title("Seed spread peaks just above the optimum")
    ax = axes[2]
    for a in ALPHAS:
        for P, ls in ((8, "-"), (4, ":")):
            rs = [r for r in ex["regret"] if r["alpha"] == a and r["proxy"] == P and r["target"] == 16]
            if rs:
                ax.plot([r["k"] for r in rs], [r["mean"] for r in rs], ls, marker="o", ms=3.5, lw=1.2,
                        color=ts.ALPHA_COLOR[a], label=f"$\\alpha = {alpha_tex(a)}$, proxy $L = {P}$")
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 2, 4, 8], ["1", "2", "4", "8"])
    ax.minorticks_off()
    ax.set_xlabel("proxy seeds $k$")
    ax.set_ylabel("regret at depth 16 (nats)")
    ax.set_title("Regret of the proxy's best LR at depth 16")
    ax.legend(ncol=2, loc="center", columnspacing=0.8, handlelength=1.8)  # between the two bands of curves
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-extras", action="store_true", help="skip the bootstrap, seed and regret analyses")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    runs = load()
    out = analyse(runs)
    if not args.no_extras:
        out["extras"] = extras(cells(runs))
    out["status"] = {k: dict(v) for k, v in out["status"].items()}
    (OUT / "analysis.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(json.dumps(out["status"]))
    for res in out["alphas"]:
        print(f"alpha {res['alpha']}: depths with all common LRs {res['depths']}, LRs {res['mults_common']}")
        for pd in res["per_depth"]:
            print(f"  L{pd['depth']:3d}: best x{pd['best_mult']} ({pd['best']:.3f}){' EDGE' if pd['edge'] else ''} vertex "
                  f"{'-' if pd['vertex_mult'] is None else round(pd['vertex_mult'], 2)}  seeds {pd['n']}")
        if "power_fit" in res:
            print(f"  power fit p = {res['power_fit']['p']:.2f} {res['power_fit']['ci']}")
        for ch in res.get("chains", []):
            print(f"  chain {ch['chain']}: d1 {ch['d1']:.3f} d2 {ch['d2']:.3f} R {ch['R']:.2f} p {ch['p']} "
                  f"CI {np.round(ch['p_ci'], 2).tolist()}")
    figure(out, cells(runs), OUT / "figD1_landscapes_by_depth")
    if "extras" in out:
        print_extras(out["extras"])
        figure_extras(out["extras"], OUT / "figD2_optimum_noise_regret")


if __name__ == "__main__":
    main()
