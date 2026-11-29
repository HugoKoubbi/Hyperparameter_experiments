"""Every final loss of the Ceremade seed arms with its spread over seeds, and the runs that diverged (29 Nov.).

  final_losses.pdf  per (alpha, GPU, depth): each seed's final validation loss at each LR (red x: a run with a loss
                    spike), mean +- sd over seeds (black), median (white bar); below, the sd over seeds per LR, with and
                    without the spiking runs. Points above the panel are drawn at its top edge with their value.
  divergence.pdf    top: which (depth, LR) cells had a spiking seed (count / seeds, colour = largest training-loss
                    jump); bottom: training loss and gradient norm of every alpha = 1 run at eta >= 2e-2.
  divergence.json   every spike: run, step, jump, peak gradient norm, time at the unigram plateau (loss > 7).

A spike is seed_depth_report.spike: a training-loss jump > 0.4 nats over the median of the previous 10 logs, or a
gradient norm > 10x its median, after 10% of training.

  .venv/bin/python cluster/seed_divergence.py   # -> results/seed_xfer/report_sx_depth/
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cluster"))
import seed_depth_report as R  # noqa: E402
import transfer_style as ts  # noqa: E402

OUT = R.OUT
RED = "#d03030"
COLUMNS = [("P4", 4), ("P4", 8), ("A6000", 8), ("A6000", 16), ("A6000", 32), ("A6000", 64)]
PLATEAU = 7.0  # the unigram plateau of the 32k vocabulary sits near 7.6


def spike_table(cells) -> dict:
    out = {}
    for (gpu, a, L), c in cells.items():
        for (s, j), r in c["runs"].items():
            sp = R.spike(r)
            if sp:
                st, loss, gn = R.train_log(r)
                k = len(loss) // 10
                out[(gpu, a, L, s, j)] = {
                    **sp, "lr": float(2 ** c["x"][j]), "final": float(c["Y"][c["seeds"].index(s), j]),
                    "peak_grad_norm": float(np.nanmax(gn[k:])),
                    "steps_on_plateau": int(10 * np.sum(loss[k:] > PLATEAU)),  # logs are every 10 steps
                    "run": r["name"]}
    return out


def fig_final(cells, spikes, plt):
    fig = plt.figure(figsize=(15.5, 9.2))
    gs = fig.add_gridspec(5, len(COLUMNS), height_ratios=[3, 1, 0.55, 3, 1], hspace=0.12, wspace=0.28)
    rows_of = {0: (0, 1), 1: (3, 4)}  # (main, sd) rows of each alpha; row 2 is a spacer
    for row, a in enumerate((0.5, 1.0)):
        for col, key in enumerate(COLUMNS):
            c = cells.get((key[0], a, key[1]))
            ax = fig.add_subplot(gs[rows_of[row][0], col])
            axs = fig.add_subplot(gs[rows_of[row][1], col], sharex=ax)
            if c is None:
                ax.set_visible(False)
                axs.set_visible(False)
                continue
            lr, Y, seeds = 2 ** c["x"], c["Y"], c["seeds"]
            mean, sd, med = Y.mean(0), Y.std(0, ddof=1), np.median(Y, 0)
            lo = float(Y.min()) - 0.01
            hi = max(float(np.percentile(Y, 90)), float((mean + sd).max())) + 0.012
            jit = np.exp(np.linspace(-0.05, 0.05, len(seeds)))
            for i, s in enumerate(seeds):
                for j in range(len(lr)):
                    y, bad = Y[i, j], (key[0], a, key[1], s, j) in spikes
                    x = lr[j] * jit[i]
                    if y > hi:
                        ax.plot(x, hi, "^", ms=6, color=RED if bad else "0.45", clip_on=False, zorder=4)
                        ax.annotate(f"{y:.2f}", (x, hi), xytext=(0, -9), textcoords="offset points", fontsize=6,
                                    ha="center", color=RED if bad else "0.3")
                    else:
                        ax.plot(x, y, "x" if bad else "o", ms=5 if bad else 3.2, mew=1.5 if bad else 0,
                                color=RED if bad else ts.ALPHA_COLOR[a], alpha=1 if bad else 0.55, zorder=3)
            ax.errorbar(lr, mean, sd, fmt="-", color=ts.INK, lw=1.1, capsize=3, zorder=5)
            ax.plot(lr, med, "_", ms=11, mew=2.2, color="white", zorder=6)
            ax.plot(lr, med, "_", ms=13, mew=0.8, color=ts.INK, zorder=5.5)
            ax.set_ylim(lo, hi)
            ax.set_xscale("log")
            ax.set_title(f"{key[0]}, depth {key[1]} ({len(seeds)} seeds)", fontsize=9)
            plt.setp(ax.get_xticklabels(), visible=False)
            # sd per LR, with and without spiking runs
            keep_sd = []
            for j in range(len(lr)):
                keep = [i for i, s in enumerate(seeds) if (key[0], a, key[1], s, j) not in spikes]
                keep_sd.append(Y[keep, j].std(ddof=1) if len(keep) > 2 else np.nan)
            w = np.diff(np.log(lr)).mean() * 0.35
            axs.bar(lr * np.exp(-w / 2), sd, width=lr * (np.exp(w / 2) - np.exp(-w / 2)), color=ts.ALPHA_COLOR[a],
                    alpha=0.7, align="center")
            changed = [j for j in range(len(lr)) if not math.isclose(keep_sd[j], sd[j], rel_tol=1e-9)]
            for j in changed:
                axs.plot([lr[j] * np.exp(-w), lr[j]], [keep_sd[j]] * 2, color=RED, lw=1.6)
            axs.set_ylim(0, max(0.03, float(np.nanmax(sd)) * 1.1))
            axs.set_xscale("log")
            axs.set_xticks([5e-3, 1e-2, 2e-2], ["5e-3", "1e-2", "2e-2"])
            axs.minorticks_off()
            if col == 0:
                ax.set_ylabel(f"$\\alpha={'1/2' if a == 0.5 else '1'}$\nfinal validation loss")
                axs.set_ylabel("sd", fontsize=8)
            if row == 1:
                axs.set_xlabel(r"learning rate $\eta_{base}$")
    h = [plt.Line2D([], [], marker="o", ls="", color="0.5", alpha=0.6, label="one seed"),
         plt.Line2D([], [], marker="x", ls="", color=RED, mew=1.5, label="seed with a loss spike"),
         plt.Line2D([], [], color=ts.INK, marker="|", label="mean $\\pm$ sd"),
         plt.Line2D([], [], marker="_", ls="", color=ts.INK, ms=12, label="median"),
         plt.Line2D([], [], marker="^", ls="", color="0.45", label="above the panel (value)"),
         plt.Line2D([], [], color=RED, lw=1.6, label="sd without the spiking seed")]
    fig.legend(handles=h, loc="lower center", ncol=6, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(bottom=0.09, top=0.95, left=0.06, right=0.99)
    return fig


def fig_divergence(cells, spikes, plt):
    import matplotlib.colors as mcolors

    fig = plt.figure(figsize=(15.5, 8.8))
    gs = fig.add_gridspec(3, 5, height_ratios=[1.25, 1.2, 0.8], hspace=0.30, wspace=0.28)
    lrs = 2 ** cells[("A6000", 1.0, 8)]["x"]
    norm = mcolors.LogNorm(0.4, 4.0)
    cmap = plt.get_cmap("Reds")
    for k, a in enumerate((0.5, 1.0)):
        ax = fig.add_subplot(gs[0, 0:2]) if k == 0 else fig.add_subplot(gs[0, 2:4])
        for r, key in enumerate(COLUMNS):
            c = cells.get((key[0], a, key[1]))
            for j in range(len(lrs)):
                if c is None:
                    continue
                hits = [spikes[(key[0], a, key[1], s, j)] for s in c["seeds"] if (key[0], a, key[1], s, j) in spikes]
                jump = max((h["jump"] for h in hits), default=0.0)
                color = cmap(norm(max(jump, 0.4))) if hits else "#f2f2f2"
                ax.add_patch(plt.Rectangle((j - 0.5, r - 0.5), 1, 1, color=color, ec="white", lw=1.5))
                ax.text(j, r, f"{len(hits)}/{len(c['seeds'])}", ha="center", va="center", fontsize=8,
                        color="white" if hits and jump > 1.5 else ts.INK)
        ax.set_xlim(-0.5, len(lrs) - 0.5)
        ax.set_ylim(len(COLUMNS) - 0.5, -0.5)
        ax.set_xticks(range(len(lrs)), [f"{v:.3g}" for v in lrs], fontsize=7.5)
        ax.set_yticks(range(len(COLUMNS)), [f"{g} L{L}" for g, L in COLUMNS], fontsize=8)
        ax.set_xlabel(r"$\eta_{base}$", fontsize=8)
        ax.set_title(f"$\\alpha={'1/2' if a == 0.5 else '1'}$: seeds with a loss spike", fontsize=9.5)
        for sp in ax.spines.values():
            sp.set_visible(False)
    heat = ax  # the alpha = 1 heatmap: its colorbar is placed once the layout is final (end of this function)
    # alpha = 1, high LRs: training loss and gradient norm per depth
    panels = [("P4", 8), ("A6000", 8), ("A6000", 16), ("A6000", 32), ("A6000", 64)]
    shade = {4: "#7fc9a5", 5: "#1b7a52"}
    for i, key in enumerate(panels):
        c = cells[(key[0], 1.0, key[1])]
        ax = fig.add_subplot(gs[1, i])
        axg = fig.add_subplot(gs[2, i], sharex=ax)
        for j in (4, 5):
            for s in c["seeds"]:
                st, loss, gn = R.train_log(c["runs"][(s, j)])
                f = st / st[-1]
                bad = (key[0], 1.0, key[1], s, j) in spikes
                kw = dict(color=RED if bad else shade[j], lw=1.0 if bad else 0.7, alpha=1.0 if bad else 0.6,
                          zorder=3 if bad else 2)
                ax.plot(f, loss, **kw)
                axg.plot(f, gn, **kw)
        ax.set_ylim(3.9, 8.2)
        ax.axhline(7.6, color="0.6", lw=0.7, ls=":")
        ax.set_title(f"{key[0]}, depth {key[1]}, $\\alpha=1$", fontsize=9)
        plt.setp(ax.get_xticklabels(), visible=False)
        axg.set_yscale("log")
        axg.set_ylim(0.05, 500)
        axg.axhline(1.0, color="0.4", lw=0.8, ls="--")
        axg.set_xlabel("fraction of training", fontsize=8)
        if i == 0:
            ax.set_ylabel("training loss")
            axg.set_ylabel("gradient norm")
            ax.text(0.02, 7.68, "unigram plateau", fontsize=6.5, color="0.45")
            axg.text(0.02, 1.15, "clip at 1.0", fontsize=6.5, color="0.35")
    h = [plt.Line2D([], [], color=shade[4], label=r"$\eta=2\cdot10^{-2}$"),
         plt.Line2D([], [], color=shade[5], label=r"$\eta=2.83\cdot10^{-2}$"),
         plt.Line2D([], [], color=RED, label="run with a spike")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(bottom=0.08, top=0.95, left=0.06, right=0.99)
    pos = heat.get_position()
    cax = fig.add_axes([pos.x1 + 0.015, pos.y0, 0.01, pos.height])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax)
    cb.set_label("largest training-loss jump (nats)", fontsize=8)
    return fig


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ts.apply_rc()
    cells = R.load_all()
    spikes = spike_table(cells)
    (OUT / "divergence.json").write_text(json.dumps(
        [{"gpu": k[0], "alpha": k[1], "depth": k[2], "seed": k[3], **v} for k, v in sorted(spikes.items())], indent=1))
    for name, fig in (("final_losses", fig_final(cells, spikes, plt)), ("divergence", fig_divergence(cells, spikes, plt))):
        fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(OUT / f"{name}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)
    print("wrote", OUT.relative_to(ROOT), f"({len(spikes)} spiking runs)")


if __name__ == "__main__":
    main()
