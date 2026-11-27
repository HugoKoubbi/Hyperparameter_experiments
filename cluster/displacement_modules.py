"""Displacement from the initialization per module and per learning rate (recipe 2, stage xfer100m_w512, seed 0).

Every finished seed-0 run on the base grid (x0.35 .. x4) of its depth's primary GPU type. Modules: attention Q, K, V
(the row blocks q | k | v of w_qkv), attention output (w_out), MLP gate and up (the row blocks gate | up of w_gate_up),
MLP down (w_down), embedding, readout, block-norm gains, final-norm gain. Per module:
  rel   ||W_T - W_0|| / ||W_0||     (summed over blocks for the per-block modules)
  norm  ||W_T|| / ||W_0||
  perp  part of W_T - W_0 orthogonal to W_0, over ||W_0||
and, for the per-block modules, `rel` of every block (depth profile).
Prediction (protocol B10): hidden matrices, at a fixed eta_base, rel ~ L^(alpha-1); times the branch multiplier
m_L^-alpha, ~ L^-1. Embedding and readout have no depth factor in their LR: rel ~ L^0.

  # Ceremade (CPU, next to the checkpoints): -> results/hp_transfer/xfer100m_w512/displacement_modules.json
  sbatch -p debug -c 4 --time=04:00:00 --exclude=clust1,clust2 --wrap ".venv/bin/python cluster/displacement_modules.py"
  .venv/bin/python cluster/displacement_modules.py --fit      # laptop: exponents and figure
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cluster"))
from depthlab.init_state import load_init  # noqa: E402
STAGE = "xfer100m_w512"
OUT = ROOT / "results" / "hp_transfer" / STAGE / "displacement_modules.json"
MODULES = ("attn_q", "attn_k", "attn_v", "attn_out", "mlp_gate", "mlp_up", "mlp_down", "embedding", "readout",
           "block_norm", "final_norm")
HIDDEN = MODULES[:7]


def split(name: str, w):
    """(module, block, tensor) pieces of one parameter."""
    m = re.fullmatch(r"blocks\.(\d+)\.(attn\.w_qkv|attn\.w_out|mlp\.w_gate_up|mlp\.w_down|attn_norm\.weight|mlp_norm\.weight)", name)
    if m:
        b, kind = int(m.group(1)), m.group(2)
        if kind == "attn.w_qkv":
            return [(mod, b, t) for mod, t in zip(("attn_q", "attn_k", "attn_v"), w.chunk(3, dim=0))]
        if kind == "mlp.w_gate_up":
            return [(mod, b, t) for mod, t in zip(("mlp_gate", "mlp_up"), w.chunk(2, dim=0))]
        return [({"attn.w_out": "attn_out", "mlp.w_down": "mlp_down"}.get(kind, "block_norm"), b, w)]
    if name == "embedding.weight":
        return [("embedding", None, w)]
    if name == "readout.weight":
        return [("readout", None, w)]
    if name.startswith("final_norm.weight"):
        return [("final_norm", None, w)]
    return []


def measure() -> None:
    import torch

    from depthlab import checkpoint as ckpt

    torch.set_num_threads(4)
    sys.path.insert(0, str(ROOT / "cluster"))
    import hp_transfer as hx

    manifest = json.loads((ROOT / "configs" / "hp_transfer" / STAGE / "manifest.json").read_text())
    rows = json.loads(OUT.read_text())["runs"] if OUT.exists() else []
    done = {r["name"] for r in rows}
    central = {round(m, 6) for m in hx.MULTS}
    for e in manifest["runs"]:
        if (e["variant"] != "base" or e["seed"] != 0 or round(e["lr_mult"], 6) not in central
                or e["gpu"] != hx.PRIMARY[e["depth"]] or e["name"] in done):
            continue
        d = ROOT / e["run_dir"]
        if not (d / "status.json").exists() or json.loads((d / "status.json").read_text())["status"] != "completed":
            continue
        w0 = load_init(d)["model"]
        wt = ckpt.load(ckpt.latest_full(d), "full")["model"]
        acc, prof = {}, {}
        for name in w0:
            for (mod, b, a), (_, _, t) in zip(split(name, w0[name]), split(name, wt[name])):
                a, t = a.double(), t.double()
                dw = t - a
                par = (dw * a).sum() / (a * a).sum()
                s = {"d2": float(dw.pow(2).sum()), "i2": float(a.pow(2).sum()), "t2": float(t.pow(2).sum()),
                     "p2": float((dw - par * a).pow(2).sum())}
                for k, v in s.items():
                    acc.setdefault(mod, dict.fromkeys(s, 0.0))[k] += v
                if b is not None and mod != "block_norm":
                    prof.setdefault(mod, {})[b] = math.sqrt(s["d2"] / s["i2"])
        mods = {m: {"rel": math.sqrt(t["d2"] / t["i2"]), "norm": math.sqrt(t["t2"] / t["i2"]),
                    "perp": math.sqrt(t["p2"] / t["i2"])} for m, t in acc.items()}
        for m, p in prof.items():
            mods[m]["profile"] = [p[b] for b in sorted(p)]
        rows.append({"name": e["name"], "gpu": e["gpu"], "alphas": e["alphas"], "depth": e["depth"], "lr": e["lr"],
                     "lr_mult": e["lr_mult"], "modules": mods})
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps({"stage": STAGE, "runs": rows}) + "\n")
        print(e["name"], " ".join(f"{m}:{mods[m]['rel']:.2f}" for m in MODULES if m in mods), flush=True)


def fit() -> None:
    import hp_transfer as hx
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import transfer_style as ts

    rows = json.loads(OUT.read_text())["runs"]
    lrs = sorted({r["lr"] for r in rows})
    res = []
    for a in (0.5, 1.0):
        for lr in lrs:
            for m in MODULES:
                pts = sorted((r["depth"], r["modules"][m]["rel"]) for r in rows
                             if a in r["alphas"] and abs(r["lr"] - lr) < 1e-12 and m in r["modules"] and r["depth"] >= 4)
                if len(pts) < 5:
                    continue
                L, y = np.array(pts, float).T
                (b, _), cov = np.polyfit(np.log(L), np.log(y), 1, cov=True)
                res.append({"alpha": a, "lr": lr, "module": m, "exponent": float(b),
                            "ci95": float(1.96 * cov[0, 0] ** 0.5), "n_depths": len(pts),
                            "predicted": (a - 1) if m in HIDDEN else 0.0})
    (OUT.parent / "displacement_modules_fit.json").write_text(json.dumps(res, indent=1) + "\n")

    ts.apply_rc()
    cols = dict(zip(MODULES, ["#2a78d6", "#5b9be6", "#9cc0ef", "#1a4f99", "#1baf7a", "#6fd0a8", "#0d6b48",
                              "#eb6834", "#b8452a", "#8a8a8a", "#4a4a4a"]))
    mk = {m: ("o" if m in HIDDEN else "s") for m in MODULES}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4))
    for i, a in enumerate((0.5, 1.0)):
        al = "1/2" if a == 0.5 else "1"
        ax = axes[i, 0]  # exponent against the LR, per module
        for m in MODULES:
            f = sorted((x for x in res if x["alpha"] == a and x["module"] == m), key=lambda x: x["lr"])
            if f:
                ax.errorbar([x["lr"] for x in f], [x["exponent"] for x in f], yerr=[x["ci95"] for x in f],
                            marker=mk[m], ms=3.5, lw=1.1, capsize=1.5, color=cols[m], label=m)
        ax.axhline(a - 1, color=ts.MUTED, lw=0.8, ls=":")
        ax.text(lrs[0], a - 1 + 0.03, f"hidden prediction $L^{{{a - 1:+.1f}}}$", color=ts.MUTED, fontsize=6.5)
        ax.axhline(0, color=ts.MUTED, lw=0.6)
        ax.set(xscale="log", xlabel=r"learning rate $\eta_{base}$",
               ylabel=r"exponent $p$ in $\|W_T-W_0\|/\|W_0\| \propto L^{p}$ (depths 4-64)",
               title=f"Depth exponent of the displacement, $\\alpha = {al}$")
        ax = axes[i, 1]  # displacement against depth at 1e-2
        for m in MODULES:
            pts = sorted((r["depth"], r["modules"][m]["rel"]) for r in rows
                         if a in r["alphas"] and abs(r["lr"] - 1e-2) < 1e-12 and m in r["modules"])
            if pts:
                ax.plot(*zip(*pts), marker=mk[m], ms=3.5, lw=1.1, color=cols[m], label=m)
        ax.set(xscale="log", yscale="log", xlabel="depth $L$", ylabel=r"$\|W_T - W_0\| / \|W_0\|$",
               title=f"Per module at $\\eta_{{base}} = 10^{{-2}}$, $\\alpha = {al}$")
        ax.set_xticks([2, 4, 8, 16, 32, 64], ["2", "4", "8", "16", "32", "64"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes[0, 0].legend(ncol=2, fontsize=6)
    axes[0, 1].legend(ncol=2, fontsize=6)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT.parent / f"displacement_modules.{ext}")
    for a in (0.5, 1.0):
        f = [x for x in res if x["alpha"] == a and abs(x["lr"] - 1e-2) < 1e-12]
        print(f"alpha {a:g}, eta 1e-2: " + "  ".join(f"{x['module']} {x['exponent']:+.2f}±{x['ci95']:.2f}" for x in f))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", action="store_true")
    (fit if ap.parse_args().fit else measure)()
