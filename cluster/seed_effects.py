"""The impact of the init seed, in figures (results/seed_effects/).

Runs: recipe 1 (runs/seed_transfer/{stage_a, stage_a_ext, stage_a_lr, stage_a_lr24, var, scale}: base depth 8,
BPE-4096, 5e7 tokens, init seeds 0-7, one data order) and recipe 2 (runs/hp_transfer/xfer100m_w512: base depth 2,
GPT-2 32k, 1e8 tokens, init seeds 0-2 at depths 2-8, one data order). Identical configurations that appear in several
stages are counted once (first stage wins); same-seed replicates (`_r1`) are kept apart for the noise floor.

A cell = (recipe, width, head dim, alpha, depth, LR); depth-8 runs of recipe 1 and depth-2 runs of recipe 2 serve every
alpha (m_L = 1). The deviation of a run is its final validation loss minus the mean over the seeds of its cell.

  fig_seed_landscapes   per-seed loss against LR (thin lines) and the seed mean (thick), selected cells
  fig_seed_size         (a) seed sd against the LR's position relative to the cell's best; (b) seed sd against
                        width and head dimension (var); (c) seed sd near the optimum against the LR effect and the
                        replicate floors
  fig_seed_identity     is the seed a property? (a) deviation at the first evaluation against the final one;
                        (b) same seed at adjacent LRs; (c) same seed at depth 8 and 16; (d) same seed at alpha 1/2
                        and 1; (e) each seed's best LR against depth
  seed_effects.json     the numbers behind the figures

  .venv/bin/python cluster/seed_effects.py
"""

from __future__ import annotations

import json
import math
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import transfer_style as ts  # noqa: E402  (cluster/, the house style of the transfer figures)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "seed_effects"
R1_STAGES = ("stage_a", "stage_a_ext", "stage_a_lr", "stage_a_lr24", "var", "scale")
R1_CENTER, R2_CENTER = 4e-3, 1e-2
# Colours shared by the figures of this script (categorical; the size ramp of transfer_style is for depth only).
RECIPE_COLOR = {1: "#2a78d6", 2: "#eb6834"}
HEAD_DIM_COLOR = {16: "#1baf7a", 64: "#7a4fc2"}
SEED_COLORS = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#7a4fc2", "#6b6b6b", "#17a2b8")


def read_run(d: Path) -> dict | None:
    m, c = d / "metrics.jsonl", d / "config.json"
    if not (m.exists() and c.exists()):
        return None
    cfg = json.loads(c.read_text())
    cfg = cfg.get("config", cfg)
    evals = {}
    for line in m.read_text().splitlines():
        e = json.loads(line)
        if e.get("event") == "eval":
            evals[e["step"]] = e["val_loss"]
    steps_total = cfg["train"]["train_tokens"] // (cfg["data"]["microbatch_sequences"]
                                                   * cfg["data"]["accumulation_steps"] * cfg["model"]["context_length"])
    if not evals or max(evals) < steps_total:
        return None
    return {"width": cfg["model"]["d_model"], "head_dim": cfg["model"]["head_dim"], "depth": cfg["model"]["depth"],
            "alpha": cfg["param"]["alpha"], "lr": cfg["optim"]["lr"], "seed": cfg["train"]["seed"],
            "base_depth": cfg["param"]["base_depth"], "final": evals[max(evals)], "first": evals[min(evals)],
            "first_step": min(evals), "evals": evals}


def collect() -> tuple[list[dict], list[tuple[dict, dict]]]:
    runs, seen, reps = [], {}, []
    for stage in R1_STAGES:
        for d in sorted((ROOT / "runs" / "seed_transfer" / stage).glob("*")):
            r = read_run(d)
            if r is None:
                continue
            r["recipe"] = 1
            r["shared_alpha"] = r["depth"] == r["base_depth"]
            key = (1, r["width"], r["head_dim"], None if r["shared_alpha"] else r["alpha"], r["depth"],
                   round(r["lr"] / R1_CENTER, 3), r["seed"])
            if d.name.endswith("_r1"):
                reps.append((key, r))
                continue
            if key not in seen:
                seen[key] = r
                runs.append(r)
    for d in sorted((ROOT / "runs" / "hp_transfer" / "xfer100m_w512").glob("p4_*")):  # one GPU type (P4, fp32)
        r = read_run(d)
        if r is None or "_hi" in d.name:
            continue
        r["recipe"] = 2
        r["shared_alpha"] = r["depth"] == r["base_depth"]
        key = (2, r["width"], r["head_dim"], None if r["shared_alpha"] else r["alpha"], r["depth"],
               round(r["lr"] / R2_CENTER, 3), r["seed"])
        if key not in seen and "wd" not in d.name:
            seen[key] = r
            runs.append(r)
    for r in runs:
        r["mult"] = round(r["lr"] / (R1_CENTER if r["recipe"] == 1 else R2_CENTER), 3)
        r["cell"] = (r["recipe"], r["width"], r["head_dim"], None if r["shared_alpha"] else r["alpha"], r["depth"])
    return runs, reps


def cells(runs: list[dict], min_seeds: int) -> dict:
    """cell -> {mult -> {seed -> run}}, keeping LRs with at least min_seeds seeds."""
    out = defaultdict(lambda: defaultdict(dict))
    for r in runs:
        out[r["cell"]][r["mult"]][r["seed"]] = r
    return {c: {m: s for m, s in v.items() if len(s) >= min_seeds} for c, v in out.items()}


def add_deviations(cs: dict) -> None:
    for v in cs.values():
        for s in v.values():
            mf = st.mean(r["final"] for r in s.values())
            m0 = st.mean(r["first"] for r in s.values())
            for r in s.values():
                r["dev"], r["dev_first"] = r["final"] - mf, r["first"] - m0


def corr(x, y) -> float:
    return float(np.corrcoef(x, y)[0, 1]) if len(x) > 2 else float("nan")


def cell_label(c) -> str:
    rec, W, h, a, L = c
    al = "all $\\alpha$" if a is None else f"$\\alpha$={a:g}"
    return f"R{rec}: W{W} d{h}, L={L}, {al}"


def fig_landscapes(cs: dict, cs1: dict, res: dict) -> None:
    sel = [(1, 256, 64, None, 8), (1, 256, 64, 0.5, 16), (1, 256, 64, 1.0, 16), (1, 256, 64, 1.0, 24),
           (2, 512, 64, None, 2), (2, 512, 64, 0.5, 8), (2, 512, 64, 1.0, 4), (2, 512, 64, 1.0, 8)]
    # Complete^(d)P style (transfer_style): one colour per depth on the size ramp, every run a dot, each seed a thin
    # faint line, the seed mean (LRs with >= 2 seeds) the thick smooth curve with a cross at its best LR.
    from matplotlib.lines import Line2D

    ts.apply_rc()
    depth_color = dict(zip(sorted({c[4] for c in sel}), ts.size_colors(len({c[4] for c in sel}))))
    fig, axes = plt.subplots(2, 4, figsize=(11, 6.2))
    for ax, c in zip(axes.flat, sel):
        v = cs1.get(c)  # every run, also LRs with one seed (recipe 2: seed 0 outside the 5 central LRs)
        if not v:
            ax.set_visible(False)
            continue
        mults = sorted(v)
        multi = [m for m in mults if len(v[m]) >= 2]
        seeds = sorted({s for m in mults for s in v[m]})
        center = R1_CENTER if c[0] == 1 else R2_CENTER
        color = depth_color[c[4]]
        for s in seeds:
            xs = [m for m in mults if s in v[m]]
            ax.plot([m * center for m in xs], [v[m][s]["final"] for m in xs], "-", lw=0.6, alpha=0.3, color=color,
                    zorder=1)
            ax.scatter([m * center for m in xs], [v[m][s]["final"] for m in xs], s=7, color=color, linewidths=0,
                       zorder=3)
        mean = [st.mean(r["final"] for r in v[m].values()) for m in multi]
        sds = [st.stdev([r["final"] for r in v[m].values()]) for m in multi]
        lo = min(mean)
        ts.transfer_panel(ax, [{"label": "seed mean", "color": color, "x": [m * center for m in multi for _ in v[m]],
                                "y": [r["final"] for m in multi for r in v[m].values()]}],
                          dots=False, ymin=lo - (0.08 if c[0] == 1 else 0.06), ymax=lo + (0.45 if c[0] == 1 else 0.14),
                          ylabel="final validation loss" if c == sel[0] or c == sel[4] else None,
                          title=_landscape_title(c) + f"\nseed sd {min(sds):.3f}-{max(sds):.3f}, "
                                f"LR effect {max(mean) - min(mean):.2f}")
        res.setdefault("landscapes", {})[cell_label(c)] = {"mults": multi, "mean": mean, "sd": sds}
    from matplotlib.ticker import NullFormatter

    for ax, c in zip(axes.flat, sel):
        ax.xaxis.set_minor_formatter(NullFormatter())  # less than a decade: minor labels would collide
        if c[0] == 2:
            ax.set_xticks([5e-3, 1e-2, 2e-2, 4e-2],
                          [r"$5{\times}10^{-3}$", r"$10^{-2}$", r"$2{\times}10^{-2}$", r"$4{\times}10^{-2}$"])
    for ax, rec, c in ((axes[0, 0], 1, sel[0]), (axes[1, 0], 2, sel[4])):
        col = depth_color[c[4]]
        handles = [Line2D([], [], color=col, lw=0.6, alpha=0.5, marker="o", ms=2.5, mew=0, label="one seed"),
                   Line2D([], [], color=col, lw=2.6, alpha=0.38, label="seed mean"),
                   Line2D([], [], color=ts.INK, marker="x", ms=4, mew=1.1, ls="none", label="best LR of the mean")]
        title = ("Recipe 1: base depth 8, 5e7 tokens,\n8 seeds" if rec == 1 else
                 "Recipe 2: base depth 2, 1e8 tokens,\nseeds 0-2 (seed 0 alone outside\nthe 5 central LRs)")
        ax.legend(handles=handles, title=title, loc="upper left", handletextpad=0.4, labelspacing=0.2,
                  borderaxespad=0.2, alignment="left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_seed_landscapes.{ext}")
    plt.close(fig)


def _landscape_title(c) -> str:
    """Panel title of fig_seed_landscapes: cell_label in the house notation (depth L, width D, head dim d)."""
    rec, W, h, a, L = c
    al = "all $\\alpha$" if a is None else f"$\\alpha = {'1/2' if a == 0.5 else f'{a:g}'}$"
    return f"R{rec}: $L = {L}$, {al}, $D = {W}$, $d = {h}$"


def fig_size(cs: dict, reps: list, runs_by_key: dict, res: dict) -> None:
    ts.apply_rc()
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    # (a) sd against grid steps from the cell's best LR
    for rec, color, label in ((1, RECIPE_COLOR[1], "recipe 1 (8 seeds)"), (2, RECIPE_COLOR[2], "recipe 2 (3 seeds)")):
        by = defaultdict(list)
        for c, v in cs.items():
            if c[0] != rec:
                continue
            full = {m: s for m, s in v.items() if len(s) >= (8 if rec == 1 else 3)}
            if len(full) < 3:
                continue
            means = {m: st.mean(r["final"] for r in s.values()) for m, s in full.items()}
            best = min(means, key=means.get)
            for m, s in full.items():
                k = round(2 * math.log2(m / best)) / 2  # half-octave steps
                by[k].append(st.stdev([r["final"] for r in s.values()]))
        ks = sorted(k for k in by if len(by[k]) >= 2)
        med = [float(np.median(by[k])) for k in ks]
        q1 = [float(np.percentile(by[k], 25)) for k in ks]
        q3 = [float(np.percentile(by[k], 75)) for k in ks]
        axes[0].plot(ks, med, marker="o", color=color, label=label)
        axes[0].fill_between(ks, q1, q3, color=color, alpha=0.2)
        res.setdefault("sd_vs_position", {})[label] = {"octaves": ks, "median": med, "q1": q1, "q3": q3,
                                                        "n": [len(by[k]) for k in ks]}
    axes[0].axvline(0, color=ts.MUTED, lw=0.8)
    axes[0].set(xlabel="octaves from the cell's best LR (seed mean)", ylabel="sd over seeds of the final loss",
                yscale="log", title="(a) the seed matters most just above the optimum\n(median and IQR over cells)")
    axes[0].legend(fontsize=8, frameon=False)

    # (b) var: sd against width and head dimension (LRs x0.71-x1.41, both depths and alphas)
    W_list, data = (128, 256, 512), {}
    for h, mk in ((16, "o"), (64, "s")):
        med, lo, hi = [], [], []
        for W in W_list:
            vals = [st.stdev([r["final"] for r in s.values()])
                    for c, v in cs.items() if c[0] == 1 and c[1] == W and c[2] == h
                    for m, s in v.items() if 0.7 <= m <= 1.42 and len(s) >= 7]
            data[(W, h)] = vals
            med.append(float(np.median(vals)) if vals else np.nan)
            lo.append(float(np.percentile(vals, 25)) if vals else np.nan)
            hi.append(float(np.percentile(vals, 75)) if vals else np.nan)
        axes[1].errorbar(W_list, med, yerr=[np.subtract(med, lo), np.subtract(hi, med)], marker=mk, capsize=3,
                         color=HEAD_DIM_COLOR[h], label=f"head dim {h} (heads = W/{h})")
        res.setdefault("sd_vs_width", {})[f"head_dim_{h}"] = {"widths": W_list, "median": med, "q1": lo, "q3": hi}
    rep_d = [abs(r["final"] - runs_by_key[k]["final"]) / math.sqrt(2) for k, r in reps if k in runs_by_key]
    if rep_d:
        axes[1].axhline(float(np.sqrt(np.mean(np.square(rep_d)))), color=ts.MUTED, ls=":", lw=1)
        axes[1].text(130, float(np.sqrt(np.mean(np.square(rep_d)))) * 1.08, "same-seed replicates (mixed GPUs)",
                     fontsize=7, color=ts.MUTED)
    axes[1].set_xscale("log", base=2)
    axes[1].set(xlabel="width", ylabel="sd over 8 seeds of the final loss", yscale="log",
                title="(b) recipe 1, width x head-dim factorial (var):\nthe seed spread does not fall with width or heads")
    axes[1].legend(fontsize=8, frameon=False)

    # (c) seed sd near the optimum vs LR effect, per cell
    for rec, color, label in ((1, RECIPE_COLOR[1], "recipe 1"), (2, RECIPE_COLOR[2], "recipe 2")):
        xs, ys = [], []
        for c, v in cs.items():
            if c[0] != rec:
                continue
            full = {m: s for m, s in v.items() if len(s) >= (8 if rec == 1 else 3)}
            if len(full) < 3:
                continue
            means = {m: st.mean(r["final"] for r in s.values()) for m, s in full.items()}
            best = min(means, key=means.get)
            xs.append(max(means.values()) - min(means.values()))
            ys.append(st.stdev([r["final"] for r in full[best].values()]))
        axes[2].scatter(xs, ys, color=color, s=18, label=f"{label}: median sd {np.median(ys):.3f}")
        res.setdefault("sd_vs_lr_effect", {})[label] = {"lr_effect": xs, "sd_at_best": ys}
    for y, t in ((0.0045, "same GPU model replicate sd (0.0045)"), (0.014, "different GPU models (0.014)")):
        axes[2].axhline(y, color=ts.MUTED, ls=":", lw=1)
        axes[2].text(0.005, y * 1.1, t, fontsize=7, color=ts.MUTED)
    axes[2].plot([0.005, 1], [0.005, 1], color=ts.MUTED, lw=0.6, alpha=0.5)
    axes[2].set(xscale="log", yscale="log", xlabel="LR effect: range of the seed-mean loss over the cell's LR grid",
                ylabel="sd over seeds at the cell's best LR",
                title="(c) seed effect against LR effect, one dot per cell")
    axes[2].legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_seed_size.{ext}", dpi=150)
    plt.close(fig)


def fig_identity(cs: dict, runs: list, res: dict) -> None:
    ts.apply_rc()
    fig, axes = plt.subplots(1, 5, figsize=(22, 4.6))
    # (a) first evaluation vs final deviation
    for rec, color in ((1, RECIPE_COLOR[1]),):  # recipe 2 has 3 seeds per cell: a deviation from a 3-run mean says little
        rr = [r for r in runs if r["recipe"] == rec and "dev" in r]
        x, y = [r["dev_first"] for r in rr], [r["dev"] for r in rr]
        axes[0].scatter(x, y, s=4, alpha=0.4, color=color,
                        label=f"recipe {rec} (step {rr[0]['first_step']}): r = {corr(x, y):.2f}, n = {len(rr)}")
        res.setdefault("first_vs_final", {})[f"recipe{rec}"] = {"r": corr(x, y), "n": len(rr)}
    axes[0].set(xlabel="deviation from the seed mean at the first evaluation", ylabel="final deviation",
                title="(a) the final gap is set early")
    axes[0].legend(fontsize=7, frameon=False)

    # (b) same seed, adjacent LRs; (c) same seed, depth 8 vs 16; (d) same seed, alpha 1/2 vs 1 (recipe 1)
    def pairs(match):
        x, y = [], []
        idx = {(r["cell"], r["mult"], r["seed"]): r for r in runs if "dev" in r and r["recipe"] == 1}
        for (cell, m, s), r in idx.items():
            other = match(cell, m)
            if other is None:
                continue
            o = idx.get((other[0], other[1], s))
            if o is not None:
                x.append(r["dev"])
                y.append(o["dev"])
        return x, y

    mults_by_cell = defaultdict(list)
    for r in runs:
        if r["recipe"] == 1:
            mults_by_cell[r["cell"]].append(r["mult"])
    nxt = {c: sorted(set(v)) for c, v in mults_by_cell.items()}
    panels = [
        ("(b) same seed, next LR up", "deviation at LR", "deviation at the next LR",
         lambda c, m: (c, nxt[c][nxt[c].index(m) + 1]) if nxt[c].index(m) + 1 < len(nxt[c]) else None),
        ("(c) same seed, depth 8 and 16\n(they share the embedding and blocks 0-7)", "deviation at depth 8",
         "deviation at depth 16, same LR, $\\alpha$ = 1/2 or 1",
         lambda c, m: (c[:3] + (0.5, 16), m) if c[4] == 8 else None),
        ("(d) same seed, $\\alpha$ = 1/2 and 1\n(identical initial weights)", "deviation at $\\alpha$ = 1/2",
         "deviation at $\\alpha$ = 1, same depth and LR",
         lambda c, m: (c[:3] + (1.0, c[4]), m) if c[3] == 0.5 else None),
    ]
    for ax, (title, xl, yl, match) in zip(axes[1:4], panels):
        x, y = pairs(match)
        ax.scatter(x, y, s=4, alpha=0.4, color=RECIPE_COLOR[1])
        lim = float(np.percentile(np.abs(x + y), 99)) if x else 0.1
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel=xl, ylabel=yl, title=f"{title}\nr = {corr(x, y):.2f}, "
               f"n = {len(x)} pairs (recipe 1)")
        ax.title.set_fontsize(9)
        ax.axhline(0, color=ts.MUTED, lw=0.5, alpha=0.5)
        ax.axvline(0, color=ts.MUTED, lw=0.5, alpha=0.5)
        res.setdefault("same_seed_correlations", {})[title.split("\n")[0]] = {"r": corr(x, y), "n": len(x)}

    # (e) each seed's best grid LR against depth, width 256, alpha 1/2 and 1 (recipe 1, 8 seeds)
    ax = axes[4]
    for a, ls in ((0.5, "--"), (1.0, "-")):
        for s in range(8):
            xs, ys = [], []
            for L in (4, 6, 8, 12, 16, 24):
                c = (1, 256, 64, None if L == 8 else a, L)
                v = cs.get(c)
                if not v:
                    continue
                own = {m: sd[s]["final"] for m, sd in v.items() if s in sd and len(sd) >= 7}
                if len(own) >= 5:
                    xs.append(L)
                    ys.append(min(own, key=own.get) * R1_CENTER)
            ax.plot(xs, ys, ls, color=SEED_COLORS[s], marker="o", ms=3, lw=1,
                    label=f"seed {s}" if a == 1.0 else None)
    ax.plot([], [], "--", color=ts.INK, label="$\\alpha$ = 1/2")
    ax.plot([], [], "-", color=ts.INK, label="$\\alpha$ = 1")
    ax.set(xscale="log", yscale="log", xlabel="depth", ylabel="the seed's own best grid LR",
           title="(e) each seed's best LR against depth\n(recipe 1, width 256): seeds cross")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log", base=2)
    ax.legend(fontsize=6, frameon=False, ncol=2)
    fig.suptitle("Is the seed a property of the run? Deviations from the seed mean of the cell", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"fig_seed_identity.{ext}", dpi=150)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runs, reps = collect()
    cs = cells(runs, 2)
    add_deviations(cs)
    runs_by_key = {(1, r["width"], r["head_dim"], None if r["shared_alpha"] else r["alpha"], r["depth"],
                    r["mult"], r["seed"]): r for r in runs if r["recipe"] == 1}
    res = {"n_runs": {"recipe1": sum(r["recipe"] == 1 for r in runs), "recipe2": sum(r["recipe"] == 2 for r in runs),
                      "replicates": len(reps)}}
    fig_landscapes(cs, cells(runs, 1), res)
    fig_size(cs, reps, runs_by_key, res)
    fig_identity(cs, runs, res)
    (OUT / "seed_effects.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k in ("n_runs", "first_vs_final", "same_seed_correlations")},
                     indent=1))
    for k, v in res.get("sd_vs_position", {}).items():
        print(k, [(o, round(m, 3), n) for o, m, n in zip(v["octaves"], v["median"], v["n"])])
    for k, v in res.get("sd_vs_width", {}).items():
        print(k, [round(x, 3) for x in v["median"]])
    for k, v in res.get("sd_vs_lr_effect", {}).items():
        print(k, "median sd at best", round(float(np.median(v["sd_at_best"])), 4), "median LR effect",
              round(float(np.median(v["lr_effect"])), 3), "cells", len(v["sd_at_best"]))


if __name__ == "__main__":
    main()
