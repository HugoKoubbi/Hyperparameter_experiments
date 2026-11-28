"""Ablation stages of the LR drift with depth (abl_base_depth2, abl_batch4, abl_attn, abl_wd0, abl_cdp,
abl_emb10) against the
baseline (Stage A + stage_a_lr: same shape, seeds, data order and LR points).

  .venv/bin/python cluster/ablation_analysis.py      # -> results/seed_transfer/ablation/{analysis.json, figA1}

Per (arm, alpha, depth): seed-mean final-loss landscape over the 7 LRs x0.35-x2.83, vertex (local parabola in log2 LR)
with a 95% interval from resampling seeds jointly across LRs, best loss, and the escape threshold eta_c (the LR at
which the median step to training loss 5 first exceeds 300 above the fastest LR). Per (arm, alpha): the drift
gamma = log2(vertex_16 / vertex_4) / 2, the exponent of vertex ~ L^gamma, with its interval, and the same for eta_c.
The baseline uses seeds 0-3 (the arms' seeds) and, separately, all 8 seeds. Missing stages are skipped.
Decision rule (report_2026-11-18_code_audit): an arm explains the drift if its exponent gamma is below 0.25
with an interval that excludes the baseline's.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "seed_transfer" / "ablation"
MULTS = (2 ** -1.5, 0.5, 0.75, 1.0, 1.5, 2.0, 2 ** 1.5)
ARMS = {
    "baseline": ("stage_a", "stage_a_lr"),
    "base_depth2": ("abl_base_depth2",),
    "batch4": ("abl_batch4",),
    "attn_inv_width": ("abl_attn",),
    "wd0": ("abl_wd0",),
    "complete_d_p": ("abl_cdp",),
    "embedding_x10": ("abl_emb10",),
}
DEPTHS = (4, 16)
B = 2000
CROSS = 300


def runs_of(stages):
    """Final validation loss and step to training loss 5 per (alpha, depth, mult, seed)."""
    out = {}
    for st in stages:
        p = ROOT / "configs" / "seed_transfer" / st / "manifest.json"
        if not p.exists():
            continue
        for e in json.loads(p.read_text())["runs"]:
            if e["depth"] not in DEPTHS or not any(math.isclose(e["lr_mult"], m, rel_tol=1e-6) for m in MULTS):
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
            m = min(MULTS, key=lambda x: abs(x - e["lr_mult"]))
            for a in e["alphas"]:
                out[(a, e["depth"], m, e["init_seed"])] = (ev[-1]["val_loss"], int(steps[k[0]]) if len(k) else np.nan)
    return out


def vertex(mean):
    x = np.log2(MULTS)
    k = int(np.argmin(mean))
    if k in (0, len(MULTS) - 1):
        return None
    lo, hi = max(0, k - 2), min(len(MULTS), k + 3)
    C = np.polyfit(x[lo:hi], mean[lo:hi], 2)
    return float(2 ** (-C[1] / (2 * C[0]))) if C[0] > 0 else None


def eta_c(med):
    k0 = int(np.nanargmin(med))
    for j in range(k0, len(MULTS) - 1):
        if med[j] < CROSS <= med[j + 1]:
            x0, x1 = math.log2(MULTS[j]), math.log2(MULTS[j + 1])
            return 2 ** (x0 + (CROSS - med[j]) / (med[j + 1] - med[j]) * (x1 - x0))
    return None


def cell(runs, a, L, seeds):
    """(seeds kept, loss[seed, mult], escape[seed, mult]) for seeds complete at every LR."""
    ok = [s for s in seeds if all((a, L, m, s) in runs for m in MULTS)]
    if not ok:
        return [], None, None
    loss = np.array([[runs[(a, L, m, s)][0] for m in MULTS] for s in ok])
    esc = np.array([[runs[(a, L, m, s)][1] for m in MULTS] for s in ok], float)
    return ok, loss, esc


def analyse_arm(runs, seeds, rng):
    res = []
    for a in sorted({k[0] for k in runs}):
        per, draws, draws_c = {}, {}, {}
        for L in DEPTHS:
            ok, loss, esc = cell(runs, a, L, seeds)
            if len(ok) < 3:
                continue
            mean = loss.mean(0)
            idx = [rng.integers(0, len(ok), len(ok)) for _ in range(B)]
            draws[L] = [vertex(loss[i].mean(0)) for i in idx]
            draws_c[L] = [eta_c(np.nanmedian(esc[i], 0)) for i in idx]
            v = vertex(mean)
            okv = np.log2([d for d in draws[L] if d is not None])
            per[L] = {"seeds": ok, "mean": mean.tolist(), "best_mult": MULTS[int(np.argmin(mean))],
                      "best_loss": float(mean.min()), "vertex": v,
                      "vertex_ci": (2 ** np.percentile(okv, [2.5, 97.5])).tolist() if len(okv) else None,
                      "edge_frac": 1 - len(okv) / B, "eta_c": eta_c(np.nanmedian(esc, 0)),
                      "median_escape": np.nanmedian(esc, 0).tolist()}
        r = {"alpha": a, "depths": per}
        if all(L in per for L in DEPTHS):
            doublings = math.log2(DEPTHS[1] / DEPTHS[0])
            for key, dr, name in (("vertex", draws, "drift"), ("eta_c", draws_c, "drift_eta_c")):
                v0, v1 = per[DEPTHS[0]][key], per[DEPTHS[1]][key]
                pairs = [math.log2(y / x) / doublings for x, y in zip(dr[DEPTHS[0]], dr[DEPTHS[1]]) if x and y]
                r[name] = {"value": math.log2(v1 / v0) / doublings if v0 and v1 else None,
                           "ci": np.percentile(pairs, [2.5, 97.5]).tolist() if pairs else None,
                           "valid_draws": len(pairs) / B}
        res.append(r)
    return res


BASE_LR = 4e-3  # the LR multipliers are relative to eta_base = 4e-3


def alpha_tex(a):
    return {0.5: "1/2", 0.75: "3/4", 1.0: "1"}.get(a, f"{a:g}")


def figure(out, raw, path):
    """Complete^(d)P house style (transfer_style): one panel per (arm, alpha), alpha = 1 first, every seed of the
    analysis (seeds 0-3, complete at every LR) a dot coloured by depth, the smooth curve through the seed means, a
    cross at the parabola vertex (best grid point at an edge). One y-range for every panel."""
    sys.path.insert(0, str(ROOT / "cluster"))
    import seed_transfer_stage_s as S
    import transfer_style as ts
    from matplotlib.ticker import NullFormatter
    plt = S._plt()
    ts.apply_rc()
    colors = dict(zip(DEPTHS, ts.size_colors(len(DEPTHS))))
    arms = [k for k in out if k != "baseline_8seeds" and out[k]]
    alphas = sorted({r["alpha"] for arm in arms for r in out[arm]}, key=lambda a: (a != 1.0, a))
    panels = []
    for a in alphas:
        for arm in arms:
            for r in out[arm]:
                if r["alpha"] != a:
                    continue
                groups = []
                for L in DEPTHS:
                    p = r["depths"].get(L)
                    if p is None:
                        continue
                    ok, loss, _ = cell(raw[arm], a, L, p["seeds"])
                    groups.append({"label": str(L), "color": colors[L],
                                   "x": np.tile(np.array(MULTS) * BASE_LR, len(ok)), "y": loss.ravel(),
                                   "opt": None if p["vertex"] is None else p["vertex"] * BASE_LR})
                panels.append((arm, a, groups, min(p["best_loss"] for p in r["depths"].values())))
    ys = np.concatenate([g["y"] for _, _, gs, _ in panels for g in gs])
    ymin, ymax = ys.min() - 0.05, 4.32  # one range: the arms' minima differ by up to 0.4 nats
    ncol = 4
    nrow = -(-len(panels) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(2.6 * ncol, 2.35 * nrow), squeeze=False)
    for k, ax in enumerate(axes.flat):
        if k >= len(panels):
            ax.remove()
            continue
        arm, a, groups, best = panels[k]
        ts.transfer_panel(ax, groups, legend_title="Depth", ymin=ymin, ymax=ymax,
                          xlabel=r"learning rate $\eta_{base}$" if k + ncol >= len(panels) else None,
                          ylabel="final validation loss" if k % ncol == 0 else None,
                          title=f"{arm} ($\\alpha = {alpha_tex(a)}$)", legend_loc="best", min_note=False)
        # the Min note bottom left (transfer_panel puts it bottom right, where some arms have their optimum)
        ax.text(0.02, 0.02, f"Min: {best:.3f}", transform=ax.transAxes, ha="left", va="bottom", fontsize=6.5,
                color=ts.MUTED)
        ax.set_xlim(MULTS[0] * BASE_LR / 1.3, MULTS[-1] * BASE_LR * 1.3)
        ax.set_xticks([2e-3, 4e-3, 8e-3], ["0.002", "0.004", "0.008"])
        ax.xaxis.set_minor_formatter(NullFormatter())
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    out, raw = {}, {}
    for arm, stages in ARMS.items():
        runs = raw[arm] = runs_of(stages)
        if arm == "baseline":
            out["baseline_8seeds"] = analyse_arm(runs, range(8), rng)
        out[arm] = analyse_arm(runs, range(4), rng) if runs else []
    (OUT / "analysis.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    for arm, res in out.items():
        for r in res:
            d = r.get("drift", {})
            dc = r.get("drift_eta_c", {})
            fmt = lambda x: "-" if x is None else f"{x:.2f}"  # noqa: E731
            cells = "  ".join(f"L{L}: vertex {fmt(p['vertex'])} eta_c {fmt(p['eta_c'])} best {p['best_loss']:.3f} "
                              f"(n {len(p['seeds'])})" for L, p in r["depths"].items())
            print(f"{arm:16s} a{r['alpha']:<4g} drift {fmt(d.get('value'))} {np.round(d.get('ci') or [], 2).tolist()}"
                  f"  drift(eta_c) {fmt(dc.get('value'))}  |  {cells}")
    figure(out, raw, OUT / "figA1_ablation_landscapes")


if __name__ == "__main__":
    main()
