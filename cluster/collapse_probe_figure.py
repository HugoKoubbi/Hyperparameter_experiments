"""Figure of the collapse probe (cluster/collapse_probe.py): results/collapse_probe/collapse_probe.{png,pdf}.

Panels: (a) common-mode share of the final residual stream by input set, initial vs trained weights; (b) next-token
entropy and KL to the unigram distribution by input set, trained weights; (c) common-mode share against relative
depth for one trained model; (d) RMS of the embedding rows by token frequency, initial vs trained (read from the
checkpoints). `repeat_rare` has share 1 by construction (identical inputs give identical streams under causal
attention) and is left out of (a) and (c).

  PYTHONPATH=. .venv/bin/python cluster/collapse_probe_figure.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from depthlab.init_state import load_init  # noqa: E402  (snapshot, or rebuilt from config + seed)

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "collapse_probe"
RUNS = ROOT / "runs" / "hp_transfer" / "xfer100m_w512"
SETS = ("val", "rare_natural", "rare_iid", "unseen_iid", "unigram_iid", "repeat_rare")
LABEL = {"val": "validation\ntext", "rare_natural": "rarest natural\nwindows", "rare_iid": "rare tokens\ni.i.d.",
         "unseen_iid": "never-seen\ntokens i.i.d.", "unigram_iid": "frequent tokens\ni.i.d.",
         "repeat_rare": "one rare token\nrepeated"}


def run_label(key: str, meta: dict) -> str:
    return f"$\\alpha$={meta['alpha']:g}, L={meta['depth']}"


def main() -> None:
    r = json.loads((RES / "probe.json").read_text())
    runs = r["runs"]
    finals = sorted((k for k in runs if k.endswith(":final")), key=lambda k: (runs[k]["meta"]["depth"],
                                                                               runs[k]["meta"]["alpha"]))
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    colors = plt.get_cmap("tab10")

    # (a) common share of the final stream, init vs final
    ax = axes[0, 0]
    sets_a = [s for s in SETS if s != "repeat_rare" and s in runs[finals[0]]]
    w = 0.8 / len(finals)
    for i, k in enumerate(finals):
        meta = runs[k]["meta"]
        init = runs.get(k.replace(":final", ":init"))
        x = np.arange(len(sets_a)) + i * w
        ax.bar(x, [runs[k][s]["common_share_final"] for s in sets_a], w, color=colors(i), label=run_label(k, meta))
        if init:
            ax.scatter(x, [init[s]["common_share_final"] for s in sets_a], marker="_", s=200, color="k", zorder=3)
    ax.scatter([], [], marker="_", s=200, color="k", label="same model at initialization")
    ax.set_xticks(np.arange(len(sets_a)) + 0.4 - w / 2, [LABEL[s] for s in sets_a], fontsize=8)
    ax.set(ylabel="common-mode share of the final stream", ylim=(0, 1),
           title="(a) how much of the stream is one vector shared by all positions")
    ax.legend(fontsize=7, frameon=False)

    # (b) entropy and KL to unigram, trained
    ax = axes[0, 1]
    sets_b = [s for s in SETS if s in runs[finals[0]]]
    for i, k in enumerate(finals):
        x = np.arange(len(sets_b)) + i * w
        ax.bar(x, [runs[k][s]["entropy"] for s in sets_b], w, color=colors(i), alpha=0.85,
               label=run_label(k, runs[k]["meta"]))
        ax.scatter(x, [runs[k][s]["kl_unigram"] for s in sets_b], marker="D", s=14, color="k", zorder=3)
    ax.axhline(r["data"]["unigram_entropy"], color="C3", lw=1, ls="--")
    ax.text(len(sets_b) - 0.5, r["data"]["unigram_entropy"] + 0.15, "unigram entropy", color="C3", fontsize=7,
            ha="right")
    ax.axhline(np.log(32768), color="0.5", lw=0.8, ls=":")
    ax.text(len(sets_b) - 0.5, np.log(32768) + 0.15, "uniform (= every model at init)", color="0.4", fontsize=7,
            ha="right")
    ax.scatter([], [], marker="D", s=14, color="k", label="KL(prediction $\\|$ unigram)")
    ax.set_xticks(np.arange(len(sets_b)) + 0.4 - w / 2, [LABEL[s] for s in sets_b], fontsize=8)
    ax.set(ylabel="nats", ylim=(0, 11.2), title="(b) trained: next-token entropy (bars), distance to unigram (dots)")
    ax.legend(fontsize=7, frameon=False, loc="upper left")

    # (c) share against depth, deepest trained model
    ax = axes[1, 0]
    k = max(finals, key=lambda k: (runs[k]["meta"]["depth"], runs[k]["meta"]["alpha"]))
    init = runs.get(k.replace(":final", ":init"))
    for j, s in enumerate(sets_a):
        y = runs[k][s]["common_share_by_depth"][:-1]  # embedding output, after each block (last = final stream)
        ax.plot(np.linspace(0, 1, len(y)), y, marker="o", ms=3, color=colors(j), label=LABEL[s].replace("\n", " "))
        if init and s == "val":
            yi = init[s]["common_share_by_depth"][:-1]
            ax.plot(np.linspace(0, 1, len(yi)), yi, ls="--", color=colors(j), label="validation text, at init")
    ax.set(xlabel="relative depth (0 = embedding output, 1 = last block)", ylabel="common-mode share", ylim=(0, 1),
           title=f"(c) through the network: {run_label(k, runs[k]['meta'])}, trained")
    ax.legend(fontsize=7, frameon=False)

    # (d) embedding row RMS by token frequency
    ax = axes[1, 1]
    val = np.memmap(ROOT / "data" / "fineweb_2b_gpt2_32k" / "val.bin", dtype=np.uint16, mode="r")
    c = np.bincount(np.asarray(val), minlength=32768)
    groups = {"never seen": c == 0, "seen 1-53 times": (c >= 1) & (c <= 53),
              "middle": (c > 53) & (c < np.quantile(c, 0.9)), "top 10%": c >= np.quantile(c, 0.9)}
    rows = []
    for k in finals:
        run = RUNS / k.split(":")[0]
        for which, path in (("init", None), ("trained", run / json.loads((run / "latest.json").read_text())["path"])):
            E = (load_init(run) if path is None else torch.load(path / "state.pt", map_location="cpu",
                                                                weights_only=False))["model"]["embedding.weight"]
            rms = E.float().pow(2).mean(1).sqrt().numpy()
            rows.append((run_label(k, runs[k]["meta"]), which, {g: float(rms[m].mean()) for g, m in groups.items()}))
        break  # every model shows the same pattern (checked on all probed runs); one keeps the panel readable
    xg = np.arange(len(groups))
    for i, (lab, which, v) in enumerate(rows):
        ax.bar(xg + i * 0.38, list(v.values()), 0.38, color="0.75" if which == "init" else "C0",
               label=f"{lab}, {which}")
    ax.set_xticks(xg + 0.19, list(groups), fontsize=8)
    ax.set(ylabel="RMS of the embedding row", title="(d) embedding rows by token frequency in the corpus")
    ax.legend(fontsize=7, frameon=False)
    fig.suptitle("Collapse probe: recipe-2 networks at initialization and after 1e8 tokens, on familiar and "
                 "unfamiliar inputs (32 sequences of 256 tokens per set)", fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(RES / f"collapse_probe.{ext}", dpi=160)
    print(f"wrote {RES / 'collapse_probe.png'}")


if __name__ == "__main__":
    main()
