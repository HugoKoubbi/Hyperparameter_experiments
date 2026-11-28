"""Collapse probe against depth at one alpha (default 1/2): results/collapse_probe/collapse_alpha<a>.{png,pdf}.

Reads a probe file written by cluster/collapse_probe.py over a depth series trained at one LR (default
results/collapse_probe/probe_depth_series.json: recipe 2, eta = 1e-2, seed 0, depths 2-64). Runs of the other alpha in
the file are drawn thin, for reference. Depth 2 has m_L = 1 and serves both alphas.

  (a) next-token entropy against depth, per input set, trained (init: uniform, ln V, for every set)
  (b) KL(prediction || unigram) against depth: how close the prediction is to the unigram fallback
  (c) common-mode share of the final residual stream against depth, trained (solid) and at init (dashed); the init
      curve continues past the trained depths with fresh networks (probe --fresh-depths, hollow markers)
  (d) next-token entropy against position in the sequence, deepest trained model

  PYTHONPATH=. .venv/bin/python cluster/collapse_alpha_figure.py [--alpha 0.5] [--probe FILE]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SETS = ("val", "rare_natural", "rare_iid", "unseen_iid", "unigram_iid", "repeat_rare")
LABEL = {"val": "validation text", "rare_natural": "rarest natural windows", "rare_iid": "rare tokens i.i.d.",
         "unseen_iid": "never-seen tokens i.i.d.", "unigram_iid": "frequent tokens i.i.d.",
         "repeat_rare": "one rare token repeated"}


def series(runs: dict, alpha: float, which: str) -> dict[int, dict]:
    """depth -> probe result, for one alpha (depth-2 runs, m_L = 1, count for both alphas)."""
    out = {}
    for k, v in runs.items():
        m = v["meta"]
        if m["which"] == which and (abs(m["alpha"] - alpha) < 1e-9 or m["depth"] == 2):
            out.setdefault(m["depth"], v)
    return dict(sorted(out.items()))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--probe", type=Path, default=ROOT / "results" / "collapse_probe" / "probe_depth_series.json")
    args = ap.parse_args()
    r = json.loads(args.probe.read_text())
    other = 1.0 if args.alpha == 0.5 else 0.5
    tr, ini, ref = (series(r["runs"], args.alpha, "final"), series(r["runs"], args.alpha, "init"),
                    series(r["runs"], other, "final"))
    ref = {L: v for L, v in ref.items() if L != 2}
    colors = {s: plt.get_cmap("tab10")(i) for i, s in enumerate(SETS)}
    fig, axes = plt.subplots(2, 2, figsize=(14, 9.5))
    a_txt = f"$\\alpha$ = {args.alpha:g}"
    lr = min(v["meta"]["lr"] for v in tr.values())
    off_lr = [L for L in tr if abs(tr[L]["meta"]["lr"] - lr) > 1e-12]  # depths only available at another LR
    o_txt = f"$\\alpha$ = {other:g}"

    for ax, key, ylab, title in ((axes[0, 0], "entropy", "next-token entropy (nats)",
                                  f"(a) trained, {a_txt}: prediction entropy against depth"),
                                 (axes[0, 1], "kl_unigram", "KL(prediction $\\|$ unigram) (nats)",
                                  f"(b) trained, {a_txt}: distance to the unigram fallback")):
        for s in SETS:
            Ls = [L for L in tr if s in tr[L]]
            ax.plot(Ls, [tr[L][s][key] for L in Ls], marker="o", color=colors[s], label=LABEL[s])
            Lr = [L for L in ref if s in ref[L]]
            if Lr:
                ax.plot(Lr, [ref[L][s][key] for L in Lr], ls=":", marker=".", color=colors[s], alpha=0.6)
        ax.plot([], [], "k:", marker=".", alpha=0.6, label=f"{o_txt}, for reference")
        for L in off_lr:
            ax.annotate(f"LR {tr[L]['meta']['lr']:.3g}", (L, 0), xycoords=("data", "axes fraction"), xytext=(0, 4),
                        textcoords="offset points", ha="center", fontsize=7, color="0.3")
        ax.set_xscale("log", base=2)
        ax.set(xlabel="depth", ylabel=ylab, title=title)
        ax.grid(alpha=0.3)
    axes[0, 0].axhline(r["data"]["unigram_entropy"], color="C3", lw=0.8, ls="--")
    axes[0, 0].text(2, r["data"]["unigram_entropy"] + 0.12, "unigram entropy", color="C3", fontsize=7)
    axes[0, 0].axhline(np.log(32768), color="0.5", lw=0.8, ls="--")
    axes[0, 0].text(2, np.log(32768) - 0.35, "uniform: every model at initialization", color="0.4", fontsize=7)
    axes[0, 0].set_ylim(3.5, 11)
    axes[0, 0].legend(fontsize=7, frameon=False, loc="upper right", bbox_to_anchor=(1, 0.9), ncol=2)

    ax = axes[1, 0]
    for s in SETS:
        if s == "repeat_rare":
            continue  # 1 by construction: identical inputs give identical streams under causal attention
        Ls = [L for L in tr if s in tr[L]]
        ax.plot(Ls, [tr[L][s]["common_share_final"] for L in Ls], marker="o", color=colors[s], label=LABEL[s])
        Li = [L for L in ini if s in ini[L]]
        ax.plot(Li, [ini[L][s]["common_share_final"] for L in Li], ls="--", color=colors[s], alpha=0.7)
        for fresh, mk in ((False, "x"), (True, "o")):
            Lf = [L for L in Li if bool(ini[L]["meta"].get("fresh")) == fresh]
            ax.scatter(Lf, [ini[L][s]["common_share_final"] for L in Lf], marker=mk, color=colors[s], alpha=0.7,
                       facecolors="none" if fresh else None, s=22)
    ax.plot([], [], "k--", marker="x", label="at initialization (the trained runs' init)")
    ax.scatter([], [], marker="o", facecolors="none", color="k", label="at initialization, fresh network (no run)")
    fresh_L = [L for L in ini if ini[L]["meta"].get("fresh")]
    if fresh_L:
        ax.axvspan(min(fresh_L) / 1.3, max(fresh_L) * 1.3, color="0.92", zorder=0)
    ax.set_xscale("log", base=2)
    ax.set(xlabel="depth", ylabel="common-mode share of the final stream", ylim=(0, 1),
           title=f"(c) {a_txt}: one vector shared by all positions? trained (solid), init (dashed)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, frameon=False)

    ax = axes[1, 1]
    Lmax = max(tr)
    k = 9
    for s in SETS:
        if s not in tr[Lmax] or "entropy_by_position" not in tr[Lmax][s]:
            continue
        e = np.array(tr[Lmax][s]["entropy_by_position"])
        sm = np.convolve(e, np.ones(k) / k, mode="valid")
        ax.plot(np.arange(len(sm)) + k // 2 + 1, sm, color=colors[s], label=LABEL[s])
    ax.axhline(r["data"]["unigram_entropy"], color="C3", lw=0.8, ls="--")
    ax.set_xscale("log")
    ax.set(xlabel="position in the sequence (tokens of context)", ylabel="next-token entropy (nats)",
           title=f"(d) trained, {a_txt}, depth {Lmax} (LR {tr[Lmax]['meta']['lr']:.3g}): entropy against context")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, frameon=False)
    lr_note = "".join(f"; depth {L} at LR {tr[L]['meta']['lr']:.3g}" for L in off_lr)
    fig.suptitle(f"Collapse probe, {a_txt}, recipe 2 at LR {lr:g}{lr_note} (seed 0, 1e8 tokens): familiar against "
                 f"unfamiliar inputs as depth grows (32 sequences of 256 tokens per set)", fontsize=10)
    fig.tight_layout()
    out = args.probe.parent / f"collapse_alpha{args.alpha:g}.png"
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=160)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
