"""Is the displacement W_T - W_0 a random walk or a coherent drift? Its spectrum, per module and block (recipe 2,
stage xfer100m_w512, seed 0, eta_base in {5e-3, 1e-2, 2e-2}, depths 2-64, both alphas).

A sum of many updates in varying directions (random walk) spreads over many singular directions: high stable rank
||dW||_F^2 / sigma_1^2, close to that of a Gaussian matrix of the same shape (n m / (sqrt n + sqrt m)^2, about 128
for 512 x 512). Updates that keep pushing the same way (e.g. Q and K growing until the attention logits are large
enough) pile up in a few directions: low stable rank, large share of the top singular values.
Per module and block: stable rank of dW, share of ||dW||_F^2 in the top 1 and top 8 singular values, the same
for W_0 (reference) and W_T, and the Gaussian reference stable rank.

  # Ceremade, CPU:  sbatch -p debug -c 4 --time=06:00:00 --wrap ".venv/bin/python cluster/displacement_spectra.py"
  .venv/bin/python cluster/displacement_spectra.py --figure    # laptop
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cluster"))
from depthlab.init_state import load_init  # noqa: E402
STAGE = "xfer100m_w512"
OUT = ROOT / "results" / "hp_transfer" / STAGE / "displacement_spectra.json"
LRS = (5e-3, 1e-2, 2e-2)
MATS = ("attn_q", "attn_k", "attn_v", "attn_out", "mlp_gate", "mlp_up", "mlp_down")


def spec(m):
    import torch

    s = torch.linalg.svdvals(m.double())
    e = s.pow(2)
    tot = float(e.sum())
    return {"stable_rank": tot / float(e[0]), "top1": float(e[0]) / tot, "top8": float(e[:8].sum()) / tot}


def measure() -> None:
    import torch

    import displacement_modules as dm
    import hp_transfer as hx
    from depthlab import checkpoint as ckpt

    torch.set_num_threads(4)
    manifest = json.loads((ROOT / "configs" / "hp_transfer" / STAGE / "manifest.json").read_text())
    rows = json.loads(OUT.read_text())["runs"] if OUT.exists() else []
    done = {r["name"] for r in rows}
    for e in manifest["runs"]:
        if (e["variant"] != "base" or e["seed"] != 0 or e["gpu"] != hx.PRIMARY[e["depth"]] or e["name"] in done
                or not any(abs(e["lr"] - x) / x < 1e-6 for x in LRS)):
            continue
        d = ROOT / e["run_dir"]
        if not (d / "status.json").exists() or json.loads((d / "status.json").read_text())["status"] != "completed":
            continue
        w0 = load_init(d)["model"]
        wt = ckpt.load(ckpt.latest_full(d), "full")["model"]
        out = {}
        for name in w0:
            for (mod, b, a), (_, _, t) in zip(dm.split(name, w0[name]), dm.split(name, wt[name])):
                if mod not in MATS:
                    continue
                n, m = a.shape
                out.setdefault(mod, []).append({"block": b, "dW": spec(t - a), "W0": spec(a), "WT": spec(t),
                                                "gauss_stable_rank": n * m / (math.sqrt(n) + math.sqrt(m)) ** 2})
        rows.append({"name": e["name"], "alphas": e["alphas"], "depth": e["depth"], "lr": e["lr"], "modules": out})
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps({"stage": STAGE, "runs": rows}) + "\n")
        med = {k: sorted(x["dW"]["stable_rank"] for x in v)[len(v) // 2] for k, v in out.items()}
        print(e["name"], " ".join(f"{k}:{v:.1f}" for k, v in med.items()), flush=True)


def figure() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import transfer_style as ts

    rows = json.loads(OUT.read_text())["runs"]
    ts.apply_rc()
    cols = dict(zip(MATS, ["#2a78d6", "#5b9be6", "#9cc0ef", "#1a4f99", "#1baf7a", "#6fd0a8", "#0d6b48"]))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7))
    summary = {}
    for k, a in enumerate((0.5, 1.0)):
        ax = axes[k]
        for m in MATS:
            pts = []
            for r in sorted(rows, key=lambda r: r["depth"]):
                if a in r["alphas"] and abs(r["lr"] - 1e-2) < 1e-9 and m in r["modules"]:
                    pts.append((r["depth"], float(np.median([x["dW"]["stable_rank"] for x in r["modules"][m]]))))
            if pts:
                summary[f"{a:g}|{m}"] = pts
                ax.plot(*zip(*pts), "o-", ms=3.5, lw=1.2, color=cols[m], label=m)
        g = rows[0]["modules"]["attn_q"][0]["gauss_stable_rank"]
        ax.axhline(g, color=ts.MUTED, lw=0.8, ls=":")
        ax.text(2, g * 1.05, "Gaussian 512 x 512", color=ts.MUTED, fontsize=6.5)
        ax.set(xscale="log", yscale="log", xlabel="depth $L$", ylabel=r"stable rank of $W_T - W_0$ (median over blocks)",
               title=f"$\\alpha = {'1/2' if a == 0.5 else '1'}$, $\\eta_{{base}} = 10^{{-2}}$")
        ax.set_xticks([2, 4, 8, 16, 32, 64], ["2", "4", "8", "16", "32", "64"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.legend(ncol=2, fontsize=6, loc="upper right", bbox_to_anchor=(1.0, 0.92))
    ax = axes[2]  # profile over blocks at depth 32, alpha 1/2
    r = next((r for r in rows if 0.5 in r["alphas"] and r["depth"] == 32 and abs(r["lr"] - 1e-2) < 1e-9), None)
    if r:
        for m in MATS:
            x = sorted(r["modules"][m], key=lambda x: x["block"])
            ax.plot([v["block"] / 31 for v in x], [v["dW"]["top8"] for v in x], lw=1.2, color=cols[m], label=m)
        ax.set(xlabel="relative depth of the block", ylabel=r"share of $\|W_T-W_0\|^2$ in the top 8 directions",
               title=r"Depth 32, $\alpha = 1/2$: concentration per block", ylim=(0, 1))
        ax.legend(ncol=2, fontsize=6)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT.parent / f"displacement_spectra.{ext}")
    for k, v in summary.items():
        print(k, [(L, round(s, 1)) for L, s in v])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--figure", action="store_true")
    (figure if ap.parse_args().figure else measure)()
