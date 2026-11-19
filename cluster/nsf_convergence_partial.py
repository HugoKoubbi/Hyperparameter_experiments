"""Partial evidence on the convergence of finite-depth networks towards their infinite-depth limit during training,
from runs that already exist (no new training). Reads Stage A, var and the init Monte-Carlo of the seed-transfer
campaign; writes results/nsf_convergence/partial.json, figures and LaTeX tables.

  .venv/bin/python cluster/nsf_convergence_partial.py

Estimator (no access to the limit). For an observable with seed mean E_L at depth L, the successive differences
D(L) = E_L - E_2L give the Richardson ratio R = D(L) / D(2L) and the apparent rate p = log2 R: if
E_L - E_inf ~ C L^-p then R = 2^p (p = 1: 1/L; p = 1/2: 1/sqrt(L)). R <= 1 means the gaps no longer shrink with
depth. Given p, E_L - E_inf is estimated as D(L) / (1 - 2^-p).

Stage A (W 256, d_head 64, 4 heads; L 4/8/16; alpha 0.5/0.75/1; 8 seeds; 5 LRs; one data order): validation
loss at 7 evaluations, and the training loss logged every 10 steps (the same batch for every run at a given step,
so depth differences carry no batch-sampling noise). Differences are pooled over the 5 LRs (the infinite-depth
limit exists at each fixed base LR); intervals resample the seeds of each depth independently (2,000 draws).
var (W 128/256/512 x d_head 16/64; L 8/16): E_8 - E_16 at each evaluation, per shape.
init_mc (W 512, d_head 32, 256 seeds, forward pass only): the t = 0 differences of the 9 November report.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import seed_transfer_analysis as sta  # noqa: E402  (figure style)
import seed_transfer_stage_s as S  # noqa: E402

ROOT = S.ROOT
OUT = ROOT / "results" / "nsf_convergence"
B = 2000
WINDOW = 50  # steps per window for the training-loss gaps
ALPHAS = (0.5, 0.75, 1.0)
DEPTH_RAMP = {4: "#86b6ef", 8: "#2a78d6", 16: "#0d366b"}


def stage_a() -> tuple[dict, dict, list[int], np.ndarray, list[float]]:
    manifest = json.loads((ROOT / "configs" / "seed_transfer" / "stage_a" / "manifest.json").read_text())
    ev, tr, steps = {}, {}, None
    for e in manifest["runs"]:
        recs = [json.loads(line) for line in (ROOT / e["run_dir"] / "metrics.jsonl").read_text().splitlines() if line.strip()]
        key = (tuple(e["alphas"]), e["depth"], e["init_seed"], e["lr_mult"])
        ev[key] = {r["step"]: r["val_loss"] for r in recs if r["event"] == "eval"}
        t = [r for r in recs if r["event"] == "train"]
        tr[key] = np.array([r["loss"] for r in t])
        steps = np.array([r["step"] for r in t])
    mults = sorted({k[3] for k in ev})
    return ev, tr, sorted(next(iter(ev.values()))), steps, mults


def key_a(a: float, L: int, s: int, m: float) -> tuple:
    return ((0.5, 0.75, 1.0) if L == 8 else (a,), L, s, m)


def richardson(E: dict, rng, n_boot: int = B) -> dict:
    """E[L]: array (seeds, LRs). Differences pooled over LRs; seeds of each depth resampled independently."""
    def stats(idx):
        mu = {L: E[L][idx[L]].mean(axis=0) for L in E}
        d1, d2 = float((mu[4] - mu[8]).mean()), float((mu[8] - mu[16]).mean())
        return d1, d2, d1 / d2 if d2 else math.nan
    n = {L: len(E[L]) for L in E}
    d1, d2, r = stats({L: np.arange(n[L]) for L in E})
    draws = np.array([stats({L: rng.integers(0, n[L], n[L]) for L in E}) for _ in range(n_boot)])
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    p = math.log2(r) if r > 0 else math.nan
    return {"d48": d1, "d816": d2, "R": r, "p": p, "d48_ci": ci(draws[:, 0]), "d816_ci": ci(draws[:, 1]),
            "R_ci": ci(draws[:, 2]), "p_ci": ci(np.log2(np.where(draws[:, 2] > 0, draws[:, 2], np.nan))[~np.isnan(
                np.log2(np.where(draws[:, 2] > 0, draws[:, 2], np.nan)))]) if (draws[:, 2] > 0).sum() > 0.9 * n_boot else None,
            "frac_R_le_1": float((draws[:, 2] <= 1).mean()),
            "e16_minus_limit": d2 / (2 ** p - 1) if p == p and p > 0 else None}


def stage_a_stats(rng) -> dict:
    ev, tr, eval_steps, steps, mults = stage_a()
    out = {"eval_steps": eval_steps, "mults": mults, "val": [], "train": []}
    for a in ALPHAS:
        for t in eval_steps:
            E = {L: np.array([[ev[key_a(a, L, s, m)][t] for m in mults] for s in range(8)]) for L in (4, 8, 16)}
            out["val"].append({"alpha": a, "step": t, **richardson(E, rng)})
        edges = list(range(0, int(steps.max()) + WINDOW, WINDOW))
        for lo, hi in zip(edges[:-1], edges[1:]):
            w = (steps > lo) & (steps <= hi)
            if not w.any():
                continue
            mean = {L: float(np.mean([[tr[key_a(a, L, s, m)][w].mean() for m in mults] for s in range(8)]))
                    for L in (4, 8, 16)}
            out["train"].append({"alpha": a, "step_mid": (lo + hi) / 2, "E4": mean[4], "E8": mean[8], "E16": mean[16],
                                 "d48": mean[4] - mean[8], "d816": mean[8] - mean[16]})
    return out


def var_gaps() -> list[dict]:
    manifest = json.loads((ROOT / "configs" / "seed_transfer" / "var" / "manifest.json").read_text())
    ev = {}
    for e in manifest["runs"]:
        p = ROOT / e["run_dir"] / "metrics.jsonl"
        if e["replicate"] or not p.exists():
            continue
        d = {r["step"]: r["val_loss"] for r in map(json.loads, filter(str.strip, p.read_text().splitlines()))
             if r.get("event") == "eval"}
        if e["steps"] in d:
            ev[(e["width"], e["head_dim"], e["depth"], tuple(e["alphas"]), e["init_seed"], round(e["lr_mult"], 4))] = d
    steps = sorted(next(iter(ev.values())))
    out = []
    for a in (0.5, 1.0):
        for W, hd in sorted({k[:2] for k in ev}):
            gaps = []
            for t in steps:
                per_lr = []
                for m in sorted({k[5] for k in ev}):
                    e8 = [v[t] for k, v in ev.items() if k[:4] == (W, hd, 8, (0.5, 1.0)) and k[5] == m]
                    e16 = [v[t] for k, v in ev.items() if k[:4] == (W, hd, 16, (a,)) and k[5] == m]
                    per_lr.append(np.mean(e8) - np.mean(e16))
                gaps.append(float(np.mean(per_lr)))
            out.append({"alpha": a, "width": W, "head_dim": hd, "heads": W // hd, "steps": steps, "d816": gaps})
    return out


def init_mc() -> list[dict]:
    s = json.loads((ROOT / "results" / "seed_transfer" / "init_mc_deep" / "summary.json").read_text())
    out = []
    for d in s["differences"]:
        if d["alpha"] not in (0.5, 1.0):
            continue
        out.append({"alpha": d["alpha"], "L": d["depth"], "next": d["next_depth"],
                    **{k: {"mean": d[k]["mean"], "se": d[k]["se"]} for k in ("inc_1", "token_cos") if k in d}})
    rates = []
    for a in (0.5, 1.0):
        rows = sorted((r for r in out if r["alpha"] == a), key=lambda r: r["L"])
        for obs in ("inc_1", "token_cos"):
            for r0, r1 in zip(rows[:-1], rows[1:]):
                ratio = r0[obs]["mean"] / r1[obs]["mean"]
                rates.append({"alpha": a, "observable": obs, "L": r0["L"], "R": ratio,
                              "p": math.log2(ratio) if ratio > 0 else None})
    return [{"differences": out, "rates": rates}]


def figure_stage_a(sa: dict, out: Path) -> list[Path]:
    plt = S._plt()
    fig, axes = plt.subplots(2, 3, figsize=(10.2, 6.0), sharex=True)
    for j, a in enumerate(ALPHAS):
        ax = axes[0, j]
        tr = [r for r in sa["train"] if r["alpha"] == a]
        x = [r["step_mid"] for r in tr]
        ax.plot(x, [r["d48"] for r in tr], "-", lw=1.2, color=DEPTH_RAMP[4], label="E₄ − E₈ (train loss, same batches)")
        ax.plot(x, [r["d816"] for r in tr], "-", lw=1.2, color=DEPTH_RAMP[16], label="E₈ − E₁₆ (train loss, same batches)")
        va = [r for r in sa["val"] if r["alpha"] == a]
        for field, c, lab in (("d48", DEPTH_RAMP[4], "E₄ − E₈ (val loss, 95% CI)"),
                              ("d816", DEPTH_RAMP[16], "E₈ − E₁₆ (val loss, 95% CI)")):
            y = np.array([r[field] for r in va])
            ci = np.array([r[field + "_ci"] for r in va])
            ax.errorbar([r["step"] for r in va], y, yerr=[y - ci[:, 0], ci[:, 1] - y], fmt="o", ms=4, capsize=2.5,
                        color=c, markeredgecolor="white", markeredgewidth=0.6, label=lab)
        ax.axhline(0, color=sta.MUTED, lw=0.7)
        ax.grid(True, color=sta.GRID, linewidth=0.6)
        ax.set_title(f"α = {a:g}", fontsize=9)
        if j == 0:
            ax.set_ylabel("depth gap (nats)")
        ax.set_ylim(-0.12, 0.32)
        ax = axes[1, j]
        va = [r for r in sa["val"] if r["alpha"] == a and r["p_ci"] is not None]
        y = np.array([r["p"] for r in va])
        ci = np.array([r["p_ci"] for r in va])
        ax.axhspan(0.5, 1.0, color=sta.GRID, alpha=0.6, lw=0)
        ax.axhline(0, color=sta.MUTED, lw=0.7)
        ax.errorbar([r["step"] for r in va], y, yerr=[y - ci[:, 0], ci[:, 1] - y], fmt="o-", ms=4, lw=1.2,
                    capsize=2.5, color=sta.INK)
        ax.text(0.98, 0.04, "band: p between ½ (1/√L) and 1 (1/L)", transform=ax.transAxes, ha="right", fontsize=7,
                color=sta.MUTED)
        ax.set_ylim(-0.6, 2.6)
        ax.grid(True, color=sta.GRID, linewidth=0.6)
        ax.set_xlabel("training step (1,525 = 50M tokens)")
        if j == 0:
            ax.set_ylabel("apparent rate p = log₂[(E₄−E₈)/(E₈−E₁₆)]")
    S._figure_legend(fig, axes[0], y=1.06)
    fig.tight_layout()
    paths = []
    for ext in ("png", "pdf"):
        p = out / f"figN1_stage_a_depth_gaps.{ext}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def figure_var(vg: list[dict], out: Path) -> list[Path]:
    plt = S._plt()
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.3), sharey=True)
    colors = {2: "#86b6ef", 4: "#5598e7", 8: "#2a78d6", 16: "#1c5cab", 32: "#0d366b"}  # ordinal: from step 250
    for ax, a in zip(axes, (0.5, 1.0)):
        for r in sorted((r for r in vg if r["alpha"] == a), key=lambda r: (r["heads"], r["width"])):
            ls = {128: ":", 256: "--", 512: "-"}[r["width"]]
            ax.plot(r["steps"], r["d816"], ls, marker="o", ms=3.5, lw=1.3, color=colors[r["heads"]],
                    label=f"W {r['width']}, d_head {r['head_dim']} ({r['heads']} heads)")
        ax.axhline(0, color=sta.MUTED, lw=0.7)
        ax.grid(True, color=sta.GRID, linewidth=0.6)
        ax.set_title(f"α = {a:g}", fontsize=9)
        ax.set_xlabel("training step (1,525 = 50M tokens)")
    axes[0].set_ylabel("E₈ − E₁₆, val loss (nats)")
    axes[1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    paths = []
    for ext in ("png", "pdf"):
        p = out / f"figN2_var_depth_gap.{ext}"
        fig.savefig(p, dpi=200, bbox_inches="tight")
        paths.append(p)
    plt.close(fig)
    return paths


def tables(res: dict, out: Path) -> list[Path]:
    def tab(name, spec, header, rows):
        p = out / f"tab_{name}.tex"
        p.write_text("\\begin{tabular}{" + spec + "}\n\\toprule\n" + header + " \\\\\n\\midrule\n" +
                     " \\\\\n".join(rows) + " \\\\\n\\bottomrule\n\\end{tabular}\n")
        return p
    rows = []
    for r in res["stage_a"]["val"]:
        pci = "---" if r["p_ci"] is None else f"[{r['p_ci'][0]:.2f}, {r['p_ci'][1]:.2f}]"
        lim = "---" if r["e16_minus_limit"] is None or not r["p_ci"] else f"{r['e16_minus_limit']:.3f}"
        rows.append(f"{r['alpha']:g} & {r['step']:,} & {r['d48']:.3f} & {r['d816']:.3f} & {r['R']:.2f} & "
                    f"{r['p']:.2f} & {pci} & {r['frac_R_le_1']:.2f} & {lim}")
    paths = [tab("stage_a_rates", "rrrrrrcrr", "$\\alpha$ & step & $E_4-E_8$ & $E_8-E_{16}$ & $R$ & $p$ & 95\\% "
                 "interval of $p$ & $P(R\\le1)$ & $E_{16}-E_\\infty$", rows)]
    steps = res["var"][0]["steps"]
    rows = [f"{r['alpha']:g} & {r['width']} & {r['head_dim']} & {r['heads']} & " + " & ".join(f"{g:+.3f}" for g in r["d816"])
            for r in res["var"]]
    paths.append(tab("var_gaps", "rrrr" + "r" * len(steps), "$\\alpha$ & $W$ & $d_\\text{head}$ & heads & " +
                     " & ".join(f"{s:,}" for s in steps), rows))
    rows = [f"{r['alpha']:g} & {r['observable'].replace('_', ' ')} & {r['L']}$\\to${2 * r['L']}$\\to${4 * r['L']} & "
            f"{r['R']:.2f} & {r['p']:.2f}" for r in res["init_mc"][0]["rates"] if r["p"] is not None]
    paths.append(tab("init_rates", "rlrrr", "$\\alpha$ & observable & depths & $R$ & $p$", rows))
    return paths


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    res = {"stage_a": stage_a_stats(rng), "var": var_gaps(), "init_mc": init_mc()}
    (OUT / "partial.json").write_text(json.dumps(res, indent=1, default=float) + "\n")
    for r in res["stage_a"]["val"]:
        print(f"a={r['alpha']:<4g} step {r['step']:5d}: d48 {r['d48']:.3f} d816 {r['d816']:.3f} R {r['R']:6.2f} "
              f"p {r['p']:+.2f} {r['p_ci']} P(R<=1) {r['frac_R_le_1']:.2f} E16-Einf {r['e16_minus_limit']}")
    for r in res["init_mc"][0]["rates"]:
        print("init", r)
    for p in figure_stage_a(res["stage_a"], OUT) + figure_var(res["var"], OUT) + tables(res, OUT):
        print("wrote", p)


if __name__ == "__main__":
    main()
