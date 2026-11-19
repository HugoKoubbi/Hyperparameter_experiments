"""Complete^(d)P match at a fixed token budget (cdpm_* stages): does the LR optimum still drift with depth?

  .venv/bin/python cluster/cdpm_analysis.py      # -> results/seed_transfer/cdpm/{analysis.json, figM1}

Arms (cluster/seed_transfer.py, CDPM_RECIPE, 49.8M tokens, alpha 1, depths 4/8/16, seeds 0-1, eta_base x0.25-x4):
base depth {8, 2} x batch {32,768, 262,144} tokens, the batch moved with Complete^(d)P's SDE rules (base 262,144).
Baseline: Stage A at alpha 1 (stage_a + stage_a_lr; our recipe, 32,768-token batch, depth 8 = base), seeds 0-1 and
all 8.
Per (arm, depth): seed-mean final-loss landscape, vertex (parabola in log2 LR within a factor 2 of the best point,
as depth_series_analysis), best point, the vertex of each seed alone, and the escape threshold eta_c (the LR at which
the median number of tokens to training loss 5 first exceeds 300 x 32,768 above the fastest LR). Per arm: drift
gamma = log2(vertex_16 / vertex_4) / 2, the exponent of vertex ~ L^gamma (the Stage A value at alpha 1 is +0.65), also per seed.
Gradient-noise scale B_simple = tr(Sigma) / |G|^2 (McCandlish et al. 2018) from the microbatch / full-batch gradient
norms, in tokens, at the best LR, early (first 10M tokens) and late (after 25M).
Missing stages are skipped.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cluster"))
from depth_series_analysis import vertex  # noqa: E402

OUT = ROOT / "results" / "seed_transfer" / "cdpm"
ARMS = {
    "base 8, batch 32k": "cdpm_b8_bs32k",
    "base 2, batch 32k": "cdpm_b2_bs32k",
    "base 8, batch 262k": "cdpm_b8_bs262k",
    "base 2, batch 262k": "cdpm_b2_bs262k",
}
BASELINE = ("stage_a", "stage_a_lr")
DEPTHS = (4, 8, 16)
CROSS_TOKENS = 300 * 32_768  # the escape criterion of lr_drift_mechanism, in tokens
ARM_COLOR = dict(zip(ARMS, ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")))  # dataviz categorical slots 1-4
DEPTH_COLOR = {4: "#86b6ef", 8: "#2a78d6", 16: "#104281"}  # one-hue ramp, light to dark with depth


def noise_scale(rows, lo, hi):
    """B_simple in tokens from the logged grad_sq_micro / grad_sq_full over lo < tokens <= hi (ratio of means)."""
    r = [x for x in rows if "grad_sq_micro" in x and lo < x["tokens"] <= hi]
    if not r:
        return None
    bs, bb = r[0]["micro_tokens"], r[0]["batch_tokens"]
    gs, gb = np.mean([x["grad_sq_micro"] for x in r]), np.mean([x["grad_sq_full"] for x in r])
    g2 = (bb * gb - bs * gs) / (bb - bs)
    tr = (gs - gb) / (1 / bs - 1 / bb)
    return float(tr / g2) if g2 > 0 else None


def load(stages, alpha=1.0):
    """{(depth, lr_mult): {seed: run}} with the final val loss, tokens to training loss 5 and the noise scales."""
    out = defaultdict(dict)
    for st in stages:
        p = ROOT / "configs" / "seed_transfer" / st / "manifest.json"
        if not p.exists():
            continue
        for e in json.loads(p.read_text())["runs"]:
            if alpha not in e["alphas"] or e["depth"] not in DEPTHS:
                continue
            f = ROOT / e["run_dir"] / "metrics.jsonl"
            if not f.exists():
                continue
            rows = [json.loads(l) for l in f.read_text().splitlines()]
            ev = [r for r in rows if r.get("event") == "eval"]
            tr = [r for r in rows if r.get("event") == "train"]
            if not ev or ev[-1]["step"] != e["steps"] or not math.isfinite(ev[-1]["val_loss"]):
                continue
            key = (e["depth"], round(e["lr_mult"], 4))
            if e["init_seed"] in out[key]:
                continue  # first stage wins
            tok = np.array([r["tokens"] for r in tr])
            sm = np.convolve([r["loss"] for r in tr], np.ones(5) / 5, mode="same")
            k = np.where((sm < 5.0) & (tok > 20 * 32_768))[0]
            out[key][e["init_seed"]] = {"final": ev[-1]["val_loss"], "lr": e["lr"],
                                        "to5_tokens": float(tok[k[0]]) if len(k) else math.nan,
                                        "noise_early": noise_scale(tr, 0, 10e6), "noise_late": noise_scale(tr, 25e6, 1e12)}
    return out


def eta_c(ms, med):
    k0 = int(np.nanargmin(med))
    for j in range(k0, len(ms) - 1):
        if med[j] < CROSS_TOKENS <= med[j + 1]:
            x0, x1 = math.log2(ms[j]), math.log2(ms[j + 1])
            return 2 ** (x0 + (CROSS_TOKENS - med[j]) / (med[j + 1] - med[j]) * (x1 - x0))
    return None


def analyse(runs, seeds):
    per = {}
    for L in DEPTHS:
        ms = sorted(m for (LL, m), v in runs.items() if LL == L and all(s in v for s in seeds))
        if len(ms) < 3:
            continue
        loss = np.array([[runs[(L, m)][s]["final"] for m in ms] for s in seeds])
        esc = np.array([[runs[(L, m)][s]["to5_tokens"] for m in ms] for s in seeds])
        mean = loss.mean(0)
        kb = int(np.argmin(mean))
        best = runs[(L, ms[kb])]
        per[L] = {"mults": ms, "mean": mean.tolist(), "per_seed": loss.tolist(), "best_mult": ms[kb],
                  "best_loss": float(mean[kb]), "seed_range_at_best": float(np.ptp(loss[:, kb])),
                  "vertex": vertex(ms, mean), "vertex_per_seed": [vertex(ms, l) for l in loss],
                  "eta_c": eta_c(ms, np.nanmedian(esc, 0)), "median_to5_tokens": np.nanmedian(esc, 0).tolist(),
                  "noise_early": float(np.nanmean([best[s]["noise_early"] or np.nan for s in seeds])),
                  "noise_late": float(np.nanmean([best[s]["noise_late"] or np.nan for s in seeds]))}
    res = {"seeds": list(seeds), "depths": per}

    def drift(v4, v16):
        return math.log2(v16 / v4) / 2 if v4 and v16 else None

    if 4 in per and 16 in per:
        res["drift"] = drift(per[4]["vertex"], per[16]["vertex"])
        res["drift_per_seed"] = [drift(a, b) for a, b in zip(per[4]["vertex_per_seed"], per[16]["vertex_per_seed"])]
        res["drift_eta_c"] = drift(per[4]["eta_c"], per[16]["eta_c"])
        res["drift_best_point"] = drift(per[4]["best_mult"], per[16]["best_mult"])
    return res


def figure(out, path):
    import seed_transfer_analysis as sta
    import seed_transfer_stage_s as S
    plt = S._plt()
    arms = [a for a in ARMS if out.get(a, {}).get("depths")]
    fig, axes = plt.subplots(1, len(arms) + 1, figsize=(3.1 * (len(arms) + 1), 3.2), squeeze=False)
    axes = axes[0]
    for ax, arm in zip(axes, arms):
        for L, d in out[arm]["depths"].items():
            ax.plot(d["mults"], d["mean"], "-o", ms=3.5, lw=1.4, color=DEPTH_COLOR[L], label=f"L = {L}")
            if d["vertex"]:
                ax.axvline(d["vertex"], color=DEPTH_COLOR[L], lw=0.8, ls=":")
        ax.set_xscale("log", base=2)
        ax.set_title(arm, fontsize=9)
        ax.set_xlabel("η_base multiplier (× 1e-2)")
        lo = min(min(d["mean"]) for d in out[arm]["depths"].values())
        ax.set_ylim(lo - 0.03, lo + 0.45)
        sta._style(ax)
    axes[0].set_ylabel("final val loss, seed mean")
    axes[0].legend(frameon=False, fontsize=7)
    ax = axes[-1]
    series = [(a, ARM_COLOR[a], "-o") for a in arms] + [("Stage A (ours), α = 1", sta.MUTED, "--s")]
    for name, color, style in series:
        d = (out["baseline_seeds01"] if name.startswith("Stage A") else out[name])["depths"]
        if 4 in d and d[4]["vertex"]:
            Ls = [L for L in DEPTHS if L in d and d[L]["vertex"]]
            ax.plot(Ls, [math.log2(d[L]["vertex"] / d[4]["vertex"]) for L in Ls], style, ms=4, lw=1.4, color=color,
                    label=name)
    ax.axhline(0, color=sta.MUTED, lw=0.8)
    ax.set_xscale("log", base=2)
    ax.set_xticks(list(DEPTHS), [str(L) for L in DEPTHS])
    ax.set_xlabel("depth L")
    ax.set_ylabel("log2(optimum / optimum at L = 4)")
    ax.set_title("shift of the optimum (0 = transfer)", fontsize=9)
    ax.legend(frameon=False, fontsize=6.5)
    sta._style(ax)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    out = {}
    for arm, stage in ARMS.items():
        runs = load((stage,))
        out[arm] = analyse(runs, (0, 1)) if runs else {}
    base = load(BASELINE)
    out["baseline_seeds01"] = analyse(base, (0, 1))
    out["baseline_8seeds"] = analyse(base, tuple(range(8)))
    (OUT / "analysis.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    fmt = lambda x: "-" if x is None else f"{x:.2f}"  # noqa: E731
    for arm, r in out.items():
        if not r.get("depths"):
            print(f"{arm:20s} no complete runs yet")
            continue
        print(f"{arm:20s} drift {fmt(r.get('drift'))} per seed {[fmt(x) for x in r.get('drift_per_seed', [])]}"
              f"  drift(eta_c) {fmt(r.get('drift_eta_c'))}")
        for L, d in r["depths"].items():
            print(f"   L{L:<3d} vertex {fmt(d['vertex'])}  best x{d['best_mult']:.3g} {d['best_loss']:.3f} "
                  f"(seed range {d['seed_range_at_best']:.3f})  eta_c {fmt(d['eta_c'])}  "
                  f"B_noise early {d['noise_early']:,.0f} late {d['noise_late']:,.0f} tokens")
    figure(out, OUT / "figM1_cdpm_landscapes")


if __name__ == "__main__":
    main()
