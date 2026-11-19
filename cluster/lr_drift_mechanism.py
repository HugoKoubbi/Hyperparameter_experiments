"""Early-training diagnostics of the LR drift with depth (Stage A shape: width 256, 4 heads, 5e7 tokens).

  .venv/bin/python cluster/lr_drift_mechanism.py      # -> results/seed_transfer/lr_drift/

Per run (stage_a, stage_a_ext, stage_a_lr), from metrics.jsonl: the first step at which the training loss, smoothed
over 5 logged points (50 steps), falls below 6 and below 5 ("escape" steps; every run starts on a plateau near 7).
Per (alpha, depth): the median escape step against LR and the threshold LR eta_c where the median step to loss 5
first crosses 300 above the best LR (log-linear interpolation), next to the vertex of the final-loss landscape
(depth_series/analysis.json). Within-cell correlation of the escape step with the final loss.
From the theory-check JSONs (LR x1): residual-stream RMS at initialization, embedding against the stream entering
the final norm, and the first block's increment.
"""

from __future__ import annotations

import glob
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "seed_transfer" / "lr_drift"
STAGES = ("stage_a", "stage_a_ext", "stage_a_lr", "stage_a_lr24", "var")  # var: its 256 x 64 runs only
THRESHOLDS = (6.0, 5.0)
CROSS = 300  # steps: "slow escape" when the median step to loss 5 exceeds this (fast runs: 230-260)


def escape_steps():
    res = defaultdict(list)
    for st in STAGES:
        p = ROOT / "configs" / "seed_transfer" / st / "manifest.json"
        if not p.exists():
            continue
        for e in json.loads(p.read_text())["runs"]:
            if st == "var" and ((e.get("width"), e.get("head_dim")) != (256, 64) or e.get("replicate", 0)):
                continue  # the Stage A configuration; overlapping runs are identical and counted once below
            d = ROOT / e["run_dir"]
            if not (d / "metrics.jsonl").exists():
                continue
            rows = [json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines()]
            tr = [r for r in rows if r.get("event") == "train"]
            ev = [r for r in rows if r.get("event") == "eval"]
            if not tr or not ev or ev[-1]["step"] != e["steps"]:
                continue
            steps = np.array([r["step"] for r in tr])
            sm = np.convolve([r["loss"] for r in tr], np.ones(5) / 5, mode="same")
            hit = {}
            for t in THRESHOLDS:
                k = np.where((sm < t) & (steps > 20))[0]
                hit[t] = int(steps[k[0]]) if len(k) else None
            for a in ((0.5, 0.75, 1.0) if e["depth"] == 8 else e["alphas"]):  # depth 8 = base: same run for every alpha
                cell = res[(a, e["depth"], round(e["lr_mult"], 4))]
                if any(r["seed"] == e["init_seed"] for r in cell):
                    continue  # the same run reached through two stages
                cell.append({"seed": e["init_seed"], "to6": hit[6.0], "to5": hit[5.0], "final": ev[-1]["val_loss"]})
    return res


def analyse(res):
    vfile = ROOT / "results" / "seed_transfer" / "depth_series" / "analysis.json"
    vert = {}
    if vfile.exists():
        for v in json.loads(vfile.read_text()).get("extras", {}).get("vertex", []):
            vert[(v["alpha"], v["depth"])] = v["vertex"]
    out = {"cells": [], "eta_c": [], "slopes": {}}
    for a in (0.5, 0.75, 1.0):
        pts = []
        for L in (4, 6, 8, 12, 16, 24):
            ms = sorted(m for (al, LL, m) in res if al == a and LL == L)
            if not ms:
                continue
            med5 = np.array([np.nanmedian([r["to5"] if r["to5"] is not None else np.nan for r in res[(a, L, m)]]) for m in ms])
            med6 = np.array([np.nanmedian([r["to6"] if r["to6"] is not None else np.nan for r in res[(a, L, m)]]) for m in ms])
            for m, s5, s6 in zip(ms, med5, med6):
                out["cells"].append({"alpha": a, "depth": L, "mult": m, "median_to5": float(s5), "median_to6": float(s6),
                                     "n": len(res[(a, L, m)])})
            k0, eta = int(np.argmin(med5)), None
            for j in range(k0, len(ms) - 1):
                if med5[j] < CROSS <= med5[j + 1]:
                    x0, x1 = math.log2(ms[j]), math.log2(ms[j + 1])
                    eta = 2 ** (x0 + (CROSS - med5[j]) / (med5[j + 1] - med5[j]) * (x1 - x0))
                    break
            out["eta_c"].append({"alpha": a, "depth": L, "eta_c": eta, "above_grid": eta is None, "grid_max": ms[-1],
                                 "vertex": vert.get((a, L))})
            if eta is not None and L <= 16:
                pts.append((L, eta))
        if len(pts) >= 3:
            out["slopes"][str(a)] = float(np.polyfit(np.log2([p[0] for p in pts]), np.log2([p[1] for p in pts]), 1)[0])
    dx, dy = [], []
    for v in res.values():
        s = np.array([r["to5"] if r["to5"] is not None else np.nan for r in v], float)
        f = np.array([r["final"] for r in v], float)
        ok = ~np.isnan(s)
        if ok.sum() > 3:
            dx += list(s[ok] - s[ok].mean())
            dy += list(f[ok] - f[ok].mean())
    out["within_cell_corr_to5_final"] = {"r": float(np.corrcoef(dx, dy)[0, 1]), "n": len(dx)}
    return out


def init_stream():
    rows = []
    for a in ("0.5", "0.75", "1"):
        for L in (4, 6, 8, 12, 16, 24):
            pat = f"L{L}_s*_x1.json" if L == 8 else f"a{a}_L{L}_s*_x1.json"
            fs = glob.glob(str(ROOT / "results" / "seed_transfer" / "theory_checks" / "stage_a*" / pat))
            if not fs:
                continue
            r = []
            for f in fs:
                b = json.loads(Path(f).read_text())["blocks"]
                emb = b[0]["init"]["stream_rms"]
                last = math.hypot(b[-1]["init"]["stream_rms"], b[-1]["init"]["increment_rms"])
                r.append((emb, b[0]["init"]["increment_rms"], last, b[0]["end"]["stream_rms"],
                          math.hypot(b[-1]["end"]["stream_rms"], b[-1]["end"]["increment_rms"])))
            r = np.array(r)
            rows.append({"alpha": float(a), "depth": L, "n": len(fs), "emb_rms": float(r[:, 0].mean()),
                         "block0_increment_rms": float(r[:, 1].mean()), "final_stream_rms_init": float(r[:, 2].mean()),
                         "final_over_emb_init": float((r[:, 2] / r[:, 0]).mean()),
                         "final_over_emb_end": float((r[:, 4] / r[:, 3]).mean())})
    return rows


def figure(out, path):
    import sys
    sys.path.insert(0, str(ROOT / "cluster"))
    import seed_transfer_analysis as sta
    import seed_transfer_stage_s as S
    plt = S._plt()
    ramp = ["#86b6ef", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, a in zip(axes[:2], (0.5, 1.0)):
        for i, L in enumerate((4, 6, 8, 12, 16, 24)):
            c = [x for x in out["cells"] if x["alpha"] == a and x["depth"] == L]
            if c:
                ax.plot([x["mult"] for x in c], [x["median_to5"] for x in c], "-o", ms=3.5, lw=1.4, color=ramp[i],
                        label=f"L = {L}")
        ax.axhline(CROSS, color=sta.MUTED, lw=0.8, ls=":")
        ax.set_xscale("log", base=2)
        ax.set_xlabel("LR multiplier (× 4e-3)")
        ax.set_title(f"α = {a:g}: median step at which the training loss reaches 5", fontsize=9)
        ax.grid(True, color=sta.GRID, linewidth=0.6)
    axes[0].set_ylabel("step")
    axes[0].legend(frameon=False, fontsize=7)
    ax = axes[2]
    for i, a in enumerate((0.5, 0.75, 1.0)):
        e = [x for x in out["eta_c"] if x["alpha"] == a]
        dx = 2 ** ((i - 1) * 0.04)
        ax.plot([x["depth"] * dx for x in e if x["eta_c"]], [x["eta_c"] for x in e if x["eta_c"]], "-o", ms=5, lw=1.5,
                color=sta.ALPHA_COLOR[a], label=f"α = {a:g}: threshold η_c")
        ax.plot([x["depth"] * dx for x in e if x["vertex"]], [x["vertex"] for x in e if x["vertex"]], "--s", ms=4,
                lw=1.0, color=sta.ALPHA_COLOR[a], alpha=0.7, label=f"α = {a:g}: optimum (vertex)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.set_xticks([4, 6, 8, 12, 16, 24], ["4", "6", "8", "12", "16", "24"])
    ax.set_xlabel("depth L")
    ax.set_ylabel("LR multiplier (× 4e-3)")
    ax.set_title("slow-escape threshold and optimum", fontsize=9)
    ax.legend(frameon=False, fontsize=6.5)
    ax.grid(True, color=sta.GRID, linewidth=0.6)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    out = analyse(escape_steps())
    out["init_stream"] = init_stream()
    (OUT / "analysis.json").write_text(json.dumps(out, indent=1) + "\n")
    for e in out["eta_c"]:
        print(f"a{e['alpha']} L{e['depth']:2d}: eta_c {'>' + str(e['grid_max']) if e['eta_c'] is None else round(e['eta_c'], 2)}"
              f"  vertex {e['vertex'] and round(e['vertex'], 2)}")
    print("slopes log2 eta_c vs log2 L (4-16):", {k: round(v, 2) for k, v in out["slopes"].items()})
    print("within-cell corr(step to loss 5, final):", out["within_cell_corr_to5_final"])
    for r in out["init_stream"]:
        print(f"init a{r['alpha']} L{r['depth']:2d}: final/emb {r['final_over_emb_init']:.1f}  block0 inc/emb "
              f"{r['block0_increment_rms'] / r['emb_rms']:.2f}  end final/emb {r['final_over_emb_end']:.0f}")
    figure(out, OUT / "figE1_escape_threshold")


if __name__ == "__main__":
    main()
