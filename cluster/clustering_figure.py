"""Figures of the clustering probe (cluster/clustering_probe.py), in results/clustering/.

clustering_heatmaps.{png,pdf}, after Geshkovski et al. (arXiv 2312.10794, Fig. 1): histogram of the pairwise cosines of
the token directions at every layer of the depth-64 networks, as a heat map (cosine against layer). Rows: alpha = 1/2,
alpha = 1. Columns: at initialization, trained on validation text, trained on never-seen tokens.

clustering_curves.{png,pdf}:
  (a) mean pairwise cosine against the relative layer l/L, alpha = 1/2, every depth (trained solid, init dashed,
      fresh untrained networks dotted)
  (b) the same at alpha = 1
  (c) mean cosine of the final stream against depth, both alphas, trained and at initialization (fresh networks to 1024)
  (d) Var = 1 - |mean theta|^2 (Karagodin et al., arXiv 2510.22026) at initialization against l/L, log-log: at
      alpha = 1/2 the curves converge to one limit as L grows (the stream is a random walk with steps L^-1/2)
  (e) effective number of clusters T^2 / sum <theta_i, theta_j>^2 of the final stream against depth, per input set
  (f) token RMS against the relative layer: Pre-LN divides the angular speed by it

  PYTHONPATH=. .venv/bin/python cluster/clustering_figure.py [--set val]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SET_LABEL = {"val": "validation text", "rare_natural": "rarest natural windows", "rare_iid": "rare tokens i.i.d.",
             "unseen_iid": "never-seen tokens i.i.d."}


def pick(runs: dict, alpha: float, which: str, fresh: bool | None = None) -> dict[int, dict]:
    """depth -> result for one alpha (depth 2, m_L = 1, serves both)."""
    out = {}
    for v in runs.values():
        m = v["meta"]
        if m["which"] != which or not (abs(m["alpha"] - alpha) < 1e-9 or m["depth"] == 2):
            continue
        if fresh is not None and bool(m.get("fresh")) != fresh:
            continue
        out.setdefault(m["depth"], v)
    return dict(sorted(out.items()))


def heat(ax, res: dict, title: str):
    H = np.array(res["hist"])  # (L+1, 50) on [-1, 1]
    H = np.where(H > 0, H, np.nan)
    im = ax.imshow(H, aspect="auto", origin="lower", extent=(-1, 1, -0.5, len(H) - 0.5), cmap="magma",
                   norm=LogNorm(vmin=1e-4, vmax=1), interpolation="nearest")
    ax.plot(res["cos_mean"], np.arange(len(H)), color="c", lw=1.2, ls="--")
    ax.set(xlabel="pairwise cosine $\\langle\\theta_i,\\theta_j\\rangle$", ylabel="layer $l$ (input of block $l$)",
           title=title)
    return im


def heatmaps(r: dict, S: str, out: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(16, 10), constrained_layout=True)
    for row, a in enumerate((0.5, 1.0)):
        tr, ini = pick(r, a, "final"), pick(r, a, "init", fresh=False)
        L = max(L for L in tr if L in ini)
        lr = tr[L]["meta"]["lr"]
        other = "unseen_iid" if "unseen_iid" in tr[L] else "rare_iid"
        im = heat(axes[row, 0], ini[L][S], f"$\\alpha$ = {a:g}, $L$ = {L}: init, {SET_LABEL[S]}")
        heat(axes[row, 1], tr[L][S], f"$\\alpha$ = {a:g}, $L$ = {L}: trained, {SET_LABEL[S]}")
        heat(axes[row, 2], tr[L][other], f"$\\alpha$ = {a:g}, $L$ = {L}: trained, {SET_LABEL[other]}")
    fig.colorbar(im, ax=axes, fraction=0.015, pad=0.01, label="share of token pairs (log scale)")
    fig.suptitle("Pairwise cosines of the token directions $\\theta_i = h_i/|h_i|$ at every layer (after Geshkovski "
                 "et al., Fig. 1); dashed: their mean. 32 sequences of 256 tokens, position 0 excluded", fontsize=10)
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def depth_axis(ax, depths) -> None:
    ax.set_xscale("log")
    ax.set_xticks(depths)
    ax.set_xticklabels([str(L) for L in depths], fontsize=7)
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def curves(r: dict, S: str, out: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    allL = sorted({v["meta"]["depth"] for v in r.values()})
    cmap = plt.get_cmap("viridis")
    col = {L: cmap(i / max(1, len(allL) - 1)) for i, L in enumerate(allL)}

    for ax, a in ((axes[0, 0], 0.5), (axes[0, 1], 1.0)):
        tr, ini, fr = pick(r, a, "final"), pick(r, a, "init", False), pick(r, a, "init", True)
        for L, v in tr.items():
            ax.plot(np.arange(L + 1) / L, v[S]["cos_mean"], color=col[L], marker="o", ms=2, label=f"L = {L}")
        for L, v in ini.items():
            ax.plot(np.arange(L + 1) / L, v[S]["cos_mean"], color=col[L], ls="--", lw=1)
        for L, v in fr.items():
            ax.plot(np.arange(L + 1) / L, v[S]["cos_mean"], color=col[L], ls=":", lw=1.8, label=f"L = {L} (fresh)")
        ax.plot([], [], "k--", lw=1, label="at initialization")
        ax.set(xlabel="relative layer $l/L$", ylabel="mean pairwise cosine", ylim=(0, 1),
               title=f"({'a' if a == 0.5 else 'b'}) $\\alpha$ = {a:g}, {SET_LABEL[S]}: clustering through the network")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=6.5, frameon=False, ncol=2, loc="upper left")

    ax = axes[0, 2]
    for a, c in ((0.5, "C0"), (1.0, "C3")):
        tr, ini = pick(r, a, "final"), pick(r, a, "init")
        ax.plot(list(tr), [v[S]["cos_mean"][-1] for v in tr.values()], color=c, marker="o",
                label=f"$\\alpha$ = {a:g}, trained")
        ax.plot(list(ini), [v[S]["cos_mean"][-1] for v in ini.values()], color=c, marker="x", ls="--",
                label=f"$\\alpha$ = {a:g}, initialization")
    depth_axis(ax, allL)
    ax.set(xlabel="depth $L$", ylabel="mean pairwise cosine of the final stream", ylim=(0, 1),
           title=f"(c) final layer against depth, {SET_LABEL[S]}")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, frameon=False)

    ax = axes[1, 0]
    for a, ls in ((0.5, "-"), (1.0, "--")):
        for L, v in pick(r, a, "init").items():
            ax.plot(np.arange(1, L + 1) / L, v[S]["var"][1:], color=col[L], ls=ls, lw=1.3)
    ll = np.array([0.25, 1.0])
    ax.plot(ll, 0.1 * ll ** -0.63, color="k", lw=0.8, ls=":")
    ax.text(0.27, 0.32, "$(l/L)^{-0.63}$", fontsize=7)
    ax.plot([], [], "k-", label="$\\alpha$ = 1/2")
    ax.plot([], [], "k--", label="$\\alpha$ = 1")
    ax.set(xscale="log", yscale="log", xlabel="relative layer $l/L$ (the diffusive time at initialization)",
           ylabel="Var $= 1 - |\\bar\\theta|^2$", ylim=(5e-2, 1.2),
           title=f"(d) initialization: intra-cluster variance ({SET_LABEL[S]})")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, frameon=False, loc="lower left")

    ax = axes[1, 1]
    sets = [s for s in SET_LABEL if any(s in v for v in r.values())]
    for i, s in enumerate(sets):
        for a, ls, mk in ((0.5, "-", "o"), (1.0, "--", "s")):
            tr = pick(r, a, "final")
            Ls = [L for L in tr if s in tr[L]]
            ax.plot(Ls, [tr[L][s]["n_eff"][-1] for L in Ls], color=f"C{i}", ls=ls, marker=mk, ms=4,
                    label=SET_LABEL[s] if a == 0.5 else None)
    ax.plot([], [], "k-", marker="o", label="$\\alpha$ = 1/2")
    ax.plot([], [], "k--", marker="s", label="$\\alpha$ = 1")
    depth_axis(ax, [L for L in allL if L <= 64])
    ax.set(xlabel="depth $L$", ylabel="effective number of clusters (final stream)",
           title="(e) trained: effective number of clusters per input set")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, frameon=False, ncol=2)

    ax = axes[1, 2]
    for a, ls in ((0.5, "-"), (1.0, "--")):
        for which in ("final", "init"):
            for L, v in pick(r, a, which, False if which == "init" else None).items():
                ax.plot(np.arange(L + 1) / L, v[S]["r_mean"], color=col[L], ls=ls, lw=1.3 if which == "final" else 0.8)
    ax.plot([], [], "k-", label="$\\alpha$ = 1/2")
    ax.plot([], [], "k--", label="$\\alpha$ = 1")
    ax.text(0.55, 0.3, "trained (upper bundle)", fontsize=8)
    ax.text(0.02, 0.03, "initialization", fontsize=8)
    ax.set(yscale="log", xlabel="relative layer $l/L$", ylabel="token RMS $|h_i|/\\sqrt{W}$",
           title="(f) size of the stream (Pre-LN divides the angular speed by it)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, frameon=False, loc="center right")
    fig.suptitle("Token clustering in the Pre-LN (RMSNorm) networks of recipe 2: seed 0, LR 1e-2 (depth 64 at "
                 "alpha = 1/2: 1.41e-2), 32 sequences of 256 tokens", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=140)
    plt.close(fig)
    print(f"wrote {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="val")
    ap.add_argument("--probe", type=Path, default=ROOT / "results" / "clustering" / "clustering.json")
    args = ap.parse_args()
    r = json.loads(args.probe.read_text())["runs"]
    heatmaps(r, args.set, args.probe.parent / "clustering_heatmaps.png")
    curves(r, args.set, args.probe.parent / "clustering_curves.png")


if __name__ == "__main__":
    main()
