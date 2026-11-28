"""Per-module LR stage (abl_modlr): which module's learning rate wants to move with depth?

  .venv/bin/python cluster/modlr_analysis.py      # -> results/seed_transfer/modlr/{analysis.json, figM2}

At alpha 1 and the Stage A centre (4e-3), one module's LR is multiplied by k in {1/4, 1/2, 2, 4}; k = 1 is Stage A
itself (seeds 0-1, same configuration and data order). Per (module, depth): seed-mean final loss against k, the best
k and the vertex of a parabola in log2 k through the best point and its neighbours. Per module: the shift
k*_16 / k*_4. For reference, the whole network's optimum moves by a factor of about 2.5 from depth 4 to 16
(x0.47 to x1.17-1.30 of 4e-3). A module that is right in depth has the same best k at both depths; the module(s)
carrying the drift prefer k < 1 at depth 4 and k > 1 at depth 16.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "seed_transfer" / "modlr"
MODULES = ("embedding", "attn", "mlp", "norms", "readout")
KS = (0.25, 0.5, 1.0, 2.0, 4.0)
DEPTHS = (4, 16)
SEEDS = (0, 1)
COLOR = dict(zip(MODULES, ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4")))  # dataviz categorical 1-5


def final_loss(run_dir):
    f = ROOT / run_dir / "metrics.jsonl"
    if not f.exists():
        return None
    ev = [json.loads(l) for l in f.read_text().splitlines() if '"eval"' in l]
    return ev[-1]["val_loss"] if ev and ev[-1]["step"] == 1525 and math.isfinite(ev[-1]["val_loss"]) else None


def load():
    loss = defaultdict(dict)  # (module, depth, k) -> {seed: loss}
    m = ROOT / "configs" / "seed_transfer" / "abl_modlr" / "manifest.json"
    if m.exists():
        for e in json.loads(m.read_text())["runs"]:
            v = final_loss(e["run_dir"])
            if v is not None:
                loss[(e["module"], e["depth"], e["module_mult"])][e["init_seed"]] = v
    for e in json.loads((ROOT / "configs" / "seed_transfer" / "stage_a" / "manifest.json").read_text())["runs"]:
        if 1.0 in e["alphas"] and e["depth"] in DEPTHS and math.isclose(e["lr_mult"], 1.0) and e["init_seed"] in SEEDS:
            v = final_loss(e["run_dir"])
            if v is not None:
                for mod in MODULES:
                    loss[(mod, e["depth"], 1.0)][e["init_seed"]] = v
    return loss


def best_k(mean):
    x = np.log2(KS)
    j = int(np.argmin(mean))
    if j in (0, len(KS) - 1):
        return float(KS[j]), True  # at the edge of the grid
    C = np.polyfit(x[j - 1:j + 2], mean[j - 1:j + 2], 2)
    return (float(2 ** (-C[1] / (2 * C[0]))) if C[0] > 0 else float(KS[j])), False


def main():
    loss = load()
    out = {}
    for mod in MODULES:
        r = {}
        for L in DEPTHS:
            if not all(all(s in loss.get((mod, L, k), {}) for s in SEEDS) for k in KS):
                continue
            mean = np.array([np.mean([loss[(mod, L, k)][s] for s in SEEDS]) for k in KS])
            k, edge = best_k(mean)
            r[L] = {"mean": mean.tolist(), "best_k": k, "edge": edge, "gain_vs_k1": float(mean[KS.index(1.0)] - mean.min())}
        if len(r) == 2:
            r["ratio_16_over_4"] = r[16]["best_k"] / r[4]["best_k"]
        out[mod] = r
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "analysis.json").write_text(json.dumps({str(k): v for k, v in out.items()}, indent=1, default=float) + "\n")
    for mod, r in out.items():
        if not r:
            print(f"{mod:10s} incomplete")
            continue
        cells = "  ".join(f"L{L}: best k {r[L]['best_k']:.2f}{' (edge)' if r[L]['edge'] else ''} gain {r[L]['gain_vs_k1']:.3f}"
                          for L in DEPTHS if L in r)
        print(f"{mod:10s} {cells}  best k at 16 / best k at 4: x{r.get('ratio_16_over_4', float('nan')):.2f}")
    if any(out.values()):
        figure(out, loss, OUT / "figM2_module_lr")


def figure(out, loss, path):
    """Complete^(d)P style (transfer_style): one panel per module, loss against that module's LR multiplier, depth 4
    (red) and 16 (blue), each seed's run a dot, the smooth curve through the seed means, a cross at the best k of the
    analysis (parabola vertex, or the grid edge)."""
    sys.path.insert(0, str(ROOT / "cluster"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator

    import transfer_style as ts

    ts.apply_rc()
    colors = dict(zip(DEPTHS, ts.size_colors(len(DEPTHS))))
    mods = [m for m in MODULES if out.get(m)]
    ys = [v for m in mods for L in DEPTHS if L in out[m] for k in KS for v in loss[(m, L, k)].values()]
    ymin, ymax = min(ys) - 0.06, max(ys) + 0.03  # room under the lowest run for the "Min:" note
    fig, axes = plt.subplots(1, len(mods), figsize=(2.3 * len(mods), 2.7), sharey=True)
    for ax, mod in zip(np.atleast_1d(axes), mods):
        r = out[mod]
        groups = [{"label": str(L), "color": colors[L], "x": [k for k in KS for _ in SEEDS],
                   "y": [loss[(mod, L, k)][s] for k in KS for s in SEEDS], "opt": r[L]["best_k"]}
                  for L in DEPTHS if L in r]
        ks = [f"{'≥' if r[L]['edge'] and r[L]['best_k'] == KS[-1] else '≤' if r[L]['edge'] else ''}{r[L]['best_k']:.2f}"
              for L in DEPTHS if L in r]
        title = mod + (f"\n$k^*$: {ks[0]} → {ks[1]} (×{r['ratio_16_over_4']:.2f})" if "ratio_16_over_4" in r else "")
        ts.transfer_panel(ax, groups, legend_title="Depth" if mod == mods[0] else None,
                          legend_loc="center right", ymin=ymin, ymax=ymax,
                          xlabel=f"LR multiplier of {mod}", title=title,
                          ylabel="final validation loss" if mod == mods[0] else None)
        ax.set_xticks(KS, ["¼", "½", "1", "2", "4"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.axvline(1.0, color=ts.MUTED, lw=0.5, alpha=0.4, zorder=0)
    ax0 = np.atleast_1d(axes)[0]
    ax0.text(0.03, 0.5, "$\\alpha = 1$, seeds 0-1,\nother modules\nat 4e-3", transform=ax0.transAxes, fontsize=6.5,
             color=ts.MUTED, va="center")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext))
    plt.close(fig)


if __name__ == "__main__":
    main()
