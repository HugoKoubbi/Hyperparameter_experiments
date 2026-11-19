"""Width x head-dim x depth details for the scale report, pooling every run of a configuration: var (8 seeds),
scale (3 seeds), and at width 256 / d_head 64 (the Stage A shape) also stage_a, stage_a_ext and stage_a_lr. Runs that
appear in two stages with the same configuration (identical final loss) are counted once.

  .venv/bin/python cluster/scale_details.py      # -> results/seed_transfer/scale/details.json, figS10, tab_details_*.tex

Per (width, head_dim, alpha, depth), on the 5-point grid x0.71-x2.83 (scale: same grid, depths 8/16/32):
  - seed-mean landscape, vertex (local parabola in log2 LR) with a 95% interval from resampling seeds jointly across LRs
    (and the share of resamples whose best point is at a grid edge), best loss, seed sd at the best point;
  - escape threshold eta_c: LR where the median step to training loss 5 first exceeds 300 above the fastest LR
    (as for Stage A, cluster/lr_drift_mechanism.py), or "above the grid";
  - drift of the vertex between consecutive depths, as the exponent gamma of vertex ~ L^gamma, with its interval;
  - from the theory-check JSONs at x1: residual stream entering the final norm / embedding, and first block / embedding,
    at initialization.
"""

from __future__ import annotations

import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "seed_transfer" / "scale"
B = 2000
CROSS = 300


def load():
    """(W, hd, alpha, L, mult) -> {seed: (final loss, step to training loss 5)}."""
    cells = defaultdict(dict)
    # first stage wins for a run present twice (same configuration and seed): the Stage A family, then var, then scale.
    # Half of those duplicates ran on another GPU type and differ slightly (rms 0.03 nats); they are not new seeds.
    for st in ("stage_a", "stage_a_ext", "stage_a_lr", "stage_a_lr24", "var", "scale"):
        p = ROOT / "configs" / "seed_transfer" / st / "manifest.json"
        if not p.exists():
            continue
        for e in json.loads(p.read_text())["runs"]:
            if e.get("replicate", 0):
                continue
            d = ROOT / e["run_dir"]
            if not (d / "metrics.jsonl").exists():
                continue
            rows = [json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines()]
            ev = [r for r in rows if r.get("event") == "eval"]
            tr = [r for r in rows if r.get("event") == "train"]
            if not ev or ev[-1]["step"] != e["steps"] or not math.isfinite(ev[-1]["val_loss"]):
                continue
            steps = np.array([r["step"] for r in tr])
            sm = np.convolve([r["loss"] for r in tr], np.ones(5) / 5, mode="same")
            k = np.where((sm < 5.0) & (steps > 20))[0]
            esc = int(steps[k[0]]) if len(k) else np.nan
            alphas = e["alphas"]
            if e["depth"] == 8 and e.get("width", 256) == 256 and e.get("head_dim", 64) == 64:
                alphas = (0.5, 0.75, 1.0)  # the base depth of the Stage A shape: one network for every alpha
            for a in alphas:
                key = (e.get("width", 256), e.get("head_dim", 64), a, e["depth"], round(e["lr_mult"], 3))
                cells[key].setdefault(e["init_seed"], (ev[-1]["val_loss"], esc))  # var and scale share some runs
    return cells


def vertex(ms, mean):
    """Parabola in log2 LR through the LR points within a factor 2 of the best one (a grid-independent window, so
    pooled grids with near-coincident points such as x1.41 and x1.5 do not destabilize the fit); None at a grid edge,
    for a non-convex fit, or for a vertex outside the window."""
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


def eta_c(ms, med):
    if np.all(np.isnan(med)):
        return None
    k0 = int(np.nanargmin(med))
    for j in range(k0, len(ms) - 1):
        if med[j] < CROSS <= med[j + 1]:
            x0, x1 = math.log2(ms[j]), math.log2(ms[j + 1])
            return 2 ** (x0 + (CROSS - med[j]) / (med[j + 1] - med[j]) * (x1 - x0))
    return None


def analyse(cells):
    rng = np.random.default_rng(0)
    groups = defaultdict(list)
    for (W, hd, a, L, m) in cells:
        groups[(W, hd, a, L)].append(m)
    out = []
    draws_by = {}
    for (W, hd, a, L), ms in sorted(groups.items()):
        nmax = max(len(cells[(W, hd, a, L, m)]) for m in set(ms))
        need = 2 if nmax < 6 else 6  # scale has 3 seeds; elsewhere drop LR points with fewer than 6 seeds
        ms = sorted(m for m in set(ms) if len(cells[(W, hd, a, L, m)]) >= need)
        if len(ms) < 3:
            continue
        per = [np.array([v for v in cells[(W, hd, a, L, m)].values()], float) for m in ms]  # (seeds, 2) per LR
        seeds = sorted(set.union(*[set(cells[(W, hd, a, L, m)]) for m in ms]))
        mean = np.array([x[:, 0].mean() for x in per])
        med_esc = np.array([np.nanmedian(x[:, 1]) for x in per])
        k = int(np.argmin(mean))
        dr = []
        for _ in range(B):  # resample seeds within each LR point
            dr.append(vertex(ms, np.array([x[rng.integers(0, len(x), len(x)), 0].mean() for x in per])))
        draws_by[(W, hd, a, L)] = dr
        ok = np.log2([d for d in dr if d is not None])
        ec = eta_c(ms, med_esc)
        out.append({"width": W, "head_dim": hd, "heads": W // hd, "alpha": a, "depth": L, "seeds": len(seeds),
                    "mults": ms, "mean": mean.tolist(), "best_mult": ms[k], "best_loss": float(mean[k]),
                    "sd_at_best": float(per[k][:, 0].std(ddof=1)), "vertex": vertex(ms, mean),
                    "n_per_lr": [len(x) for x in per],
                    "edge": k in (0, len(ms) - 1), "edge_low": k == 0,
                    "vertex_ci": (2 ** np.percentile(ok, [2.5, 97.5])).tolist() if len(ok) > 20 else None,
                    "edge_frac": 1 - len(ok) / B, "eta_c": ec, "eta_c_above_grid": ec is None and k < len(ms) - 1,
                    "median_escape": med_esc.tolist()})
    drifts = []
    for (W, hd, a, L) in draws_by:
        L2 = 2 * L
        if (W, hd, a, L2) not in draws_by:
            continue
        pairs = [math.log2(y / x) for x, y in zip(draws_by[(W, hd, a, L)], draws_by[(W, hd, a, L2)]) if x and y]
        c0 = next(c for c in out if (c["width"], c["head_dim"], c["alpha"], c["depth"]) == (W, hd, a, L))
        c1 = next(c for c in out if (c["width"], c["head_dim"], c["alpha"], c["depth"]) == (W, hd, a, L2))
        val = math.log2(c1["vertex"] / c0["vertex"]) if c0["vertex"] and c1["vertex"] else None
        drifts.append({"width": W, "head_dim": hd, "alpha": a, "from": L, "to": L2, "drift": val,
                       "ci": np.percentile(pairs, [2.5, 97.5]).tolist() if len(pairs) > 200 else None,
                       "valid_draws": len(pairs) / B,
                       "eta_c_drift": (math.log2(c1["eta_c"] / c0["eta_c"]) if c0["eta_c"] and c1["eta_c"] else None)})
    return out, drifts


def init_stream():
    rows = []
    for st in ("var", "scale"):
        for f in glob.glob(str(ROOT / "results/seed_transfer/theory_checks" / st / "*_x1.json")):
            j = json.loads(Path(f).read_text())
            b = j["blocks"]
            emb = b[0]["init"]["stream_rms"]
            fin = math.hypot(b[-1]["init"]["stream_rms"], b[-1]["init"]["increment_rms"])
            sh = j["shape"]
            rows.append({"width": sh["width"], "head_dim": sh["head_dim"], "depth": sh["depth"],
                         "alpha": j["param"]["alpha"], "final_over_emb": fin / emb,
                         "block0_over_emb": b[0]["init"]["increment_rms"] / emb})
    agg = defaultdict(list)
    for r in rows:
        agg[(r["width"], r["head_dim"], r["alpha"], r["depth"])].append(r)
    return [{"width": k[0], "head_dim": k[1], "alpha": k[2], "depth": k[3], "n": len(v),
             "final_over_emb": float(np.mean([x["final_over_emb"] for x in v])),
             "block0_over_emb": float(np.mean([x["block0_over_emb"] for x in v]))} for k, v in sorted(agg.items())]


def fmt(x, nd=2):
    return "---" if x is None else f"{x:.{nd}f}"


def tables(out, drifts, init):
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r"width, $d_\text{head}$ & $\alpha$ & $L$ & vertex [95\%] & $\eta_c$ & best loss & sd at best \\", r"\midrule"]
    for c in out:
        if c["depth"] == 8 and c["alpha"] != 0.5:
            continue  # depth 8 is shared by both alphas
        a = "both" if c["depth"] == 8 else f"{c['alpha']:g}"
        if c["vertex"] is not None:
            ci = c["vertex_ci"]
            v = f"$\\times{c['vertex']:.2f}$" + (f" {{\\scriptsize[{ci[0]:.2f}, {ci[1]:.2f}]}}" if ci else "")
        else:
            v = r"$\le\times0.71$ (edge)" if c["edge_low"] else r"$\ge\times2.83$ (edge)"
        ec = f"$\\times{c['eta_c']:.2f}$" if c["eta_c"] else (r"$>\times2.83$" if c["eta_c_above_grid"] else "---")
        lines.append(f"{c['width']}, {c['head_dim']} & {a} & {c['depth']} & {v} & {ec} & {c['best_loss']:.3f} & "
                     f"{c['sd_at_best']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_details_cells.tex").write_text("\n".join(lines) + "\n")
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"width, $d_\text{head}$ & $\alpha$ & depths & vertex drift (oct.\ per doubling) [95\%] & drift of $\eta_c$ \\",
             r"\midrule"]
    for d in drifts:
        ci = d["ci"] if d["valid_draws"] >= 0.5 else None  # an interval from few non-edge resamples is not meaningful
        v = fmt(d["drift"]) + (f" {{\\scriptsize[{ci[0]:.2f}, {ci[1]:.2f}]}}" if ci else "")
        if d["drift"] is None:
            v = "edge" + (f" {{\\scriptsize[{ci[0]:.2f}, {ci[1]:.2f}]}}" if ci else "")
        lines.append(f"{d['width']}, {d['head_dim']} & {d['alpha']:g} & {d['from']} $\\to$ {d['to']} & {v} & "
                     f"{fmt(d['eta_c_drift'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_details_drift.tex").write_text("\n".join(lines) + "\n")
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"width, $d_\text{head}$ & $\alpha$ & $L$ & final stream / embedding & block 0 / embedding \\", r"\midrule"]
    for r in init:
        lines.append(f"{r['width']}, {r['head_dim']} & {r['alpha']:g} & {r['depth']} & {r['final_over_emb']:.1f} & "
                     f"{r['block0_over_emb']:.2f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tab_details_init.tex").write_text("\n".join(lines) + "\n")


def figure(out, path):
    sys.path.insert(0, str(ROOT / "cluster"))
    import seed_transfer_analysis as sta
    import seed_transfer_stage_s as S
    plt = S._plt()
    shapes = sorted({(c["width"], c["head_dim"]) for c in out})
    ncol = 3
    nrow = math.ceil(len(shapes) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(10, 3.1 * nrow), sharey=True, squeeze=False)
    axes = axes.flatten()
    for ax in axes[len(shapes):]:
        ax.set_visible(False)
    for ax, (W, hd) in zip(axes, shapes):
        for a in (0.5, 1.0):
            cs = sorted((c for c in out if (c["width"], c["head_dim"]) == (W, hd) and c["alpha"] == a), key=lambda c: c["depth"])
            Ls = [c["depth"] for c in cs]
            v = [c["vertex"] if c["vertex"] else (c["mults"][0] if c["edge_low"] else c["mults"][-1]) for c in cs]
            ax.plot(Ls, v, "-o", ms=4, lw=1.4, color=sta.ALPHA_COLOR[a], label=f"α = {a:g} optimum")
            for c, y in zip(cs, v):
                if c["vertex"] is not None and c["vertex_ci"]:
                    lo, hi = c["vertex_ci"]
                    ax.errorbar(c["depth"] * (0.96 if a == 0.5 else 1.04), y, yerr=[[y - lo], [hi - y]], fmt="none",
                                lw=0.9, capsize=2, color=sta.ALPHA_COLOR[a], alpha=0.8)
            for c, y in zip(cs, v):
                if c["vertex"] is None:
                    ax.plot(c["depth"], y, "v" if c["edge_low"] else "^", ms=8, color=sta.ALPHA_COLOR[a])
            e = [(c["depth"], c["eta_c"]) for c in cs if c["eta_c"]]
            if e:
                ax.plot(*zip(*e), "--s", ms=3.5, lw=1.0, color=sta.ALPHA_COLOR[a], alpha=0.7, label=f"α = {a:g} η_c")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.set_xticks(sorted({c["depth"] for c in out if (c["width"], c["head_dim"]) == (W, hd)}))
        ax.set_xticklabels([str(L) for L in sorted({c["depth"] for c in out if (c["width"], c["head_dim"]) == (W, hd)})])
        ax.set_title(f"width {W}, d_head {hd} ({W // hd} heads)", fontsize=8)
        ax.set_xlabel("depth")
        ax.grid(True, color=sta.GRID, linewidth=0.6)
    for i in range(0, len(shapes), ncol):
        axes[i].set_ylabel("LR multiplier (× 4e-3)")
    axes[0].legend(frameon=False, fontsize=6)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=200, bbox_inches="tight")
    plt.close(fig)


def figure_width(out, path):
    """Optimum and escape threshold against width at depths 8 and 16 (both head dims; depth 8 shared by the alphas)."""
    sys.path.insert(0, str(ROOT / "cluster"))
    import seed_transfer_analysis as sta
    import seed_transfer_stage_s as S
    plt = S._plt()
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.4), sharey=True)
    for ax, L in zip(axes, (8, 16)):
        for a in ((0.5,) if L == 8 else (0.5, 1.0)):
            for hd, ls in ((16, "--"), (64, "-")):
                cs = sorted((c for c in out if c["depth"] == L and c["alpha"] == a and c["head_dim"] == hd),
                            key=lambda c: c["width"])
                col = sta.INK if L == 8 else sta.ALPHA_COLOR[a]
                tag = "both α" if L == 8 else f"α = {a:g}"
                Ws = [c["width"] for c in cs]
                v = [c["vertex"] if c["vertex"] else c["mults"][0] for c in cs]
                ax.plot(Ws, v, ls, marker="o", ms=4, lw=1.4, color=col, label=f"{tag}, d_head {hd}: optimum")
                for c, y in zip(cs, v):
                    if c["vertex"] is None:
                        ax.plot(c["width"], y, "v", ms=8, color=col)
                e = [(c["width"], c["eta_c"]) for c in cs if c["eta_c"]]
                if e:
                    ax.plot(*zip(*e), ls, marker="s", ms=3, lw=0.9, color=col, alpha=0.55, label=f"{tag}, d_head {hd}: η_c")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.set_xticks([128, 256, 512], ["128", "256", "512"])
        ax.set_xlabel("width")
        ax.set_title(f"depth {L}", fontsize=9)
        ax.grid(True, color=sta.GRID, linewidth=0.6)
        ax.legend(frameon=False, fontsize=6, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    axes[0].set_ylabel("LR multiplier (× 4e-3)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    out, drifts = analyse(load())
    init = init_stream()
    (OUT / "details.json").write_text(json.dumps({"cells": out, "drifts": drifts, "init": init}, indent=1, default=float) + "\n")
    for c in out:
        print(f"W{c['width']} hd{c['head_dim']} a{c['alpha']} L{c['depth']:2d} n{c['seeds']}: vertex {fmt(c['vertex'])} "
              f"{np.round(c['vertex_ci'], 2).tolist() if c['vertex_ci'] else ''} edge_frac {c['edge_frac']:.2f} "
              f"eta_c {fmt(c['eta_c'])}{' (above grid)' if c['eta_c_above_grid'] else ''} best {c['best_loss']:.3f} "
              f"sd {c['sd_at_best']:.3f} esc {np.round(c['median_escape']).tolist()}")
    for d in drifts:
        print(f"drift W{d['width']} hd{d['head_dim']} a{d['alpha']} {d['from']}->{d['to']}: {fmt(d['drift'])} "
              f"{np.round(d['ci'], 2).tolist() if d['ci'] else ''} valid {d['valid_draws']:.2f} eta_c {fmt(d['eta_c_drift'])}")
    for r in init:
        print(f"init W{r['width']} hd{r['head_dim']} a{r['alpha']} L{r['depth']} n{r['n']}: final/emb {r['final_over_emb']:.1f} "
              f"block0/emb {r['block0_over_emb']:.2f}")
    tables(out, drifts, init)
    figure(out, OUT / "figS10_optimum_threshold_width")
    figure_width(out, OUT / "figS11_optimum_threshold_vs_width")


if __name__ == "__main__":
    main()
