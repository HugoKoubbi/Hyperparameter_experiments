"""Attention-logit size on the finished recipe-2 runs (stage xfer100m_w512, seed 0): is there logit growth that
QK-norm would cap? For depths 8, 16, 32, 64, both alphas, LRs from the optimum to past the stability edge, at the
initialization and at the end: depthlab.probe.attention_sinks on the fixed probe windows, i.e. per block the
largest |q.k * scale|, the logit sd and the attention entropy (depthlab.model.attention_logit_stats), and the sink.

  # Ceremade, CPU, from a separate copy of depthlab (the running arrays keep theirs):
  PYTHONPATH=<copy> .venv/bin/python cluster/attn_logit_check.py      # -> results/hp_transfer/xfer100m_w512/attn_logits.json
  .venv/bin/python cluster/attn_logit_check.py --figure               # laptop
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cluster"))
from depthlab.init_state import load_init  # noqa: E402
STAGE = "xfer100m_w512"
OUT = ROOT / "results" / "hp_transfer" / STAGE / "attn_logits.json"
DEPTHS = (8, 16, 32, 64)
MULTS = {0.5: (1.0, 2.83, 4.0, 8.0, 11.3), 1.0: (1.0, 2.83, 4.0)}


def measure() -> None:
    import torch

    from depthlab import checkpoint as ckpt
    from depthlab.config import from_dict, validate
    from depthlab.probe import _model, attention_sinks

    torch.set_num_threads(4)
    manifest = json.loads((ROOT / "configs" / "hp_transfer" / STAGE / "manifest.json").read_text())
    rows = json.loads(OUT.read_text())["runs"] if OUT.exists() else []
    done = {r["name"] for r in rows}
    for e in manifest["runs"]:
        a = e["alphas"][0]
        if (e["variant"] != "base" or e["seed"] != 0 or len(e["alphas"]) != 1 or e["depth"] not in DEPTHS
                or not any(abs(e["lr_mult"] - m) / m < 0.01 for m in MULTS[a]) or e["name"] in done):
            continue
        d = ROOT / e["run_dir"]
        if not (d / "status.json").exists() or json.loads((d / "status.json").read_text())["status"] != "completed":
            continue
        payload = ckpt.load(ckpt.latest_full(d), "full")
        cfg = from_dict(payload["config"])
        validate(cfg)
        cfg.train.device = "cpu"
        row = {"name": e["name"], "gpu": e["gpu"], "alpha": a, "depth": e["depth"], "lr": e["lr"],
               "lr_mult": e["lr_mult"]}
        for tag, state in (("init", load_init(d)["model"]), ("final", payload["model"])):
            s = attention_sinks(_model(cfg, state), cfg)
            row[tag] = {k: v for k, v in s.items() if "/" not in k}
            row[tag]["per_block_max"] = [s[k] for k in sorted((k for k in s if k.startswith("attn_logit_max/")),
                                                             key=lambda k: int(k.split("block")[-1]))]
            row[tag]["per_block_entropy"] = [s[k] for k in sorted((k for k in s if k.startswith("attn_entropy/")),
                                                                 key=lambda k: int(k.split("block")[-1]))]
        rows.append(row)
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps({"stage": STAGE, "runs": rows}, indent=1) + "\n")
        print(f"{e['name']}: logit max {row['init']['attn_logit_max']:.2f} -> {row['final']['attn_logit_max']:.2f}, "
              f"entropy {row['init']['attn_entropy']:.2f} -> {row['final']['attn_entropy']:.2f}, "
              f"sink {row['final']['attn_sink']:.3f}", flush=True)


def figure() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import transfer_style as ts

    import hp_transfer as hx

    rows = [r for r in json.loads(OUT.read_text())["runs"] if r["gpu"] == hx.PRIMARY[r["depth"]]]  # one GPU per depth
    ts.apply_rc()
    colors = dict(zip(DEPTHS, ts.size_colors(len(DEPTHS))))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for a, ls in ((0.5, "--"), (1.0, "-")):
        for L in DEPTHS:
            r = sorted((x for x in rows if x["alpha"] == a and x["depth"] == L), key=lambda x: x["lr"])
            if not r:
                continue
            lab = f"$L={L}$" if a == 1.0 else None
            axes[0].plot([x["lr"] for x in r], [x["final"]["attn_logit_max"] for x in r], ls, marker="o", ms=3.5,
                         color=colors[L], label=lab)
            axes[1].plot([x["lr"] for x in r], [x["final"]["attn_entropy"] for x in r], ls, marker="o", ms=3.5,
                         color=colors[L], label=lab)
            opt = min(r, key=lambda x: abs(np.log(x["lr_mult"])))
            prof = opt["final"]["per_block_max"]
            axes[2].plot(np.linspace(0, 1, len(prof)), prof, ls, color=colors[L], lw=1.2, label=lab)
    init_max = np.median([x["init"]["attn_logit_max"] for x in rows])
    for ax in axes[:2]:
        ax.set_xscale("log")
    axes[0].axhline(init_max, color=ts.MUTED, lw=0.8, ls=":")
    axes[0].set(ylabel="largest |attention logit|, end of training", xlabel=r"learning rate $\eta_{base}$",
                title="Logit size (dotted: at initialization)", yscale="log")
    axes[1].set(ylabel="mean attention entropy (nats)", xlabel=r"learning rate $\eta_{base}$",
                title="Attention entropy (solid $\\alpha=1$, dashed $\\alpha=1/2$)")
    axes[2].set(ylabel="largest |attention logit| per block", xlabel="relative depth of the block",
                title=r"Profile at $\eta_{base} = 10^{-2}$", yscale="log")
    for ax in axes:
        ax.legend(fontsize=6.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT.parent / f"attn_logits.{ext}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figure", action="store_true")
    (figure if ap.parse_args().figure else measure)()
