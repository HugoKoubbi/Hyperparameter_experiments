"""Seed spread of the validation loss against training step, from the evaluations logged during the runs.

Recipe 1 (Stage A, width 256, base depth 8, 5e7 tokens, 8 init seeds, one data order): runs/seed_transfer/stage_a.
Recipe 2 (xfer100m_w512, width 512, base depth 2, 1e8 tokens, seeds 0-2 = E1 extension, one data order):
runs/hp_transfer/xfer100m_w512. The spread at a step is the standard deviation over seeds of the validation loss of
runs that differ only in their init seed. Writes results/seed_spread/seed_spread_time.{png,pdf,json}.

  .venv/bin/python cluster/seed_spread_time.py
"""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "seed_spread"


def evals(run: Path) -> dict[int, float]:
    out = {}
    f = run / "metrics.jsonl"
    if not f.exists():
        return out
    for line in f.read_text().splitlines():
        e = json.loads(line)
        if e.get("event") == "eval":
            out[e["step"]] = e["val_loss"]
    return out


def spread(runs: list[Path]) -> tuple[list[int], list[float]] | None:
    curves = [c for c in (evals(r) for r in runs) if c]
    if len(curves) < 3:
        return None
    steps = sorted(set.intersection(*(set(c) for c in curves)))
    return steps, [st.stdev([c[s] for c in curves]) for s in steps]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"recipe1": {}, "recipe2": {}}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True)

    # recipe 1: Stage A
    A = ROOT / "runs" / "seed_transfer" / "stage_a"
    cmap = plt.get_cmap("viridis")
    mults = ("0.5", "0.75", "1", "1.5", "2")
    cells = [("L8", "depth 8 (all $\\alpha$)", "-"), ("a0.5_L16", "depth 16, $\\alpha$ = 1/2", "--"),
             ("a1_L16", "depth 16, $\\alpha$ = 1", ":")]
    for cell, lab, ls in cells:
        for i, m in enumerate(mults):
            r = spread([A / f"{cell}_s{s}_x{m}" for s in range(8)])
            if r is None:
                continue
            res["recipe1"][f"{cell}_x{m}"] = {"steps": r[0], "sd": r[1]}
            axes[0].plot(r[0], r[1], ls, color=cmap(i / (len(mults) - 1)), marker="o", ms=2.5, lw=1.2,
                         label=f"$\\times${m}" if cell == "L8" else None)
    for _, lab, ls in cells:
        axes[0].plot([], [], ls, color="0.3", label=lab)
    axes[0].set(xlabel="step (1,525 = end; LR decays linearly to 0.1$\\times$ after a 152-step warmup)",
                ylabel="sd over seeds of the validation loss (nats)", yscale="log",
                title="Recipe 1 (base depth 8, 5e7 tokens): 8 init seeds, LR $\\times$ 4e-3")
    axes[0].legend(fontsize=7, frameon=False, ncol=2)

    # recipe 2: E1 seeds 0-2
    B = ROOT / "runs" / "hp_transfer" / "xfer100m_w512"
    mults2 = ("0.707", "1", "1.41")
    cells2 = [("p4_L2", "depth 2", "-"), ("p4_a0.5_L4", "depth 4, $\\alpha$ = 1/2", "--"),
              ("p4_a1_L4", "depth 4, $\\alpha$ = 1", "-."), ("p4_a0.5_L8", "depth 8, $\\alpha$ = 1/2", ":"),
              ("p4_a1_L8", "depth 8, $\\alpha$ = 1", (0, (1, 3)))]
    for cell, lab, ls in cells2:
        for i, m in enumerate(mults2):
            r = spread([B / f"{cell}_s{s}_x{m}" for s in range(3)])
            if r is None:
                continue
            res["recipe2"][f"{cell}_x{m}"] = {"steps": r[0], "sd": r[1]}
            axes[1].plot(r[0], r[1], ls=ls, color=cmap(i / (len(mults2) - 1)), marker="o", ms=2.5, lw=1.2,
                         label=f"$\\times${m} (1e-2)" if cell == "p4_L2" else None)
    for _, lab, ls in cells2:
        axes[1].plot([], [], ls=ls, color="0.3", label=lab)
    axes[1].axhline(0.0045, color="0.6", lw=0.8)
    axes[1].text(3000, 0.0047, "replicate sd, same GPU model (recipe 1)", fontsize=7, ha="right", color="0.4")
    axes[1].set(xlabel="step (3,051 = end; LR decays linearly to 0 after a 305-step warmup)",
                title="Recipe 2 (base depth 2, 1e8 tokens): 3 init seeds (sd from 3 runs: $\\pm$50%)")
    axes[1].legend(fontsize=7, frameon=False, ncol=2)
    for ax in axes:
        ax.grid(alpha=0.3, which="both")
    fig.suptitle("Does the seed effect disappear with training time? Spread over init seeds of the validation loss",
                 fontsize=10)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"seed_spread_time.{ext}", dpi=160)
    (OUT / "seed_spread_time.json").write_text(json.dumps(res) + "\n")
    print(f"wrote {OUT / 'seed_spread_time.png'} ({len(res['recipe1'])} + {len(res['recipe2'])} cells)")


if __name__ == "__main__":
    main()
