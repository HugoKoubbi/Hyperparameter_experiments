"""How far the weights move from their initialization, against depth (recipe 2, stage xfer100m_w512, seed 0).

For every finished run in the LR window x0.5..x2 (and every run at the fixed LR 1e-2), per parameter group
(depthlab.monitor.group_of: attn_qkv, attn_out, mlp_in, mlp_out, embedding, readout):
  rel     ||W_T - W_0||_F / ||W_0||_F         total relative displacement
  norm    ||W_T||_F / ||W_0||_F               weight-norm ratio (weight decay shrinks it)
  perp    ||(W_T - W_0)_perp||_F / ||W_0||_F  the part of the displacement orthogonal to W_0 (what decay cannot cause:
                                              decay only rescales, i.e. moves along W_0)
summed over the blocks for the hidden kinds, plus the median over blocks of the per-block ratio.
Theory (protocol B10): Adam's update of a hidden matrix scales as its LR, eta m_N^-1 m_L^(alpha-1), so at a fixed
eta the relative displacement goes as L^(alpha-1): L^-1/2 at alpha = 1/2, L^0 at alpha = 1. What the block adds to the
residual stream carries the branch multiplier m_L^-alpha too: L^-1 at alpha = 1/2, L^-1 at alpha = 1.

  # on the cluster (CPU, the checkpoints are there); writes results/hp_transfer/xfer100m_w512/displacement.json
  sbatch -p debug -c 4 --time=02:00:00 --exclude=clust1,clust2 --wrap ".venv/bin/python cluster/weight_displacement.py"
  # laptop, after fetching that JSON: fits and figure
  .venv/bin/python cluster/weight_displacement.py --fit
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
OUT = ROOT / "results" / "hp_transfer" / STAGE / "displacement.json"
WINDOW = (0.49, 2.01)  # LR multipliers kept besides 1e-2 itself
HIDDEN = ("attn_qkv", "attn_out", "mlp_in", "mlp_out")


def measure() -> None:
    import torch

    from depthlab import checkpoint as ckpt
    from depthlab.monitor import group_of

    torch.set_num_threads(4)
    manifest = json.loads((ROOT / "configs" / "hp_transfer" / STAGE / "manifest.json").read_text())
    rows = json.loads(OUT.read_text())["runs"] if OUT.exists() else []
    done = {r["name"] for r in rows}
    for e in manifest["runs"]:
        if e["variant"] != "base" or e["seed"] != 0 or not (WINDOW[0] <= e["lr_mult"] <= WINDOW[1]) or e["name"] in done:
            continue
        d = ROOT / e["run_dir"]
        status = json.loads((d / "status.json").read_text())["status"] if (d / "status.json").exists() else None
        if status != "completed":
            continue
        w0 = load_init(d)["model"]
        wt = ckpt.load(ckpt.latest_full(d), "full")["model"]
        acc, per_block = {}, {}
        for name, a in w0.items():
            g, b = group_of(name)
            if g not in (*HIDDEN, "embedding", "readout"):
                continue
            a, t = a.double(), wt[name].double()
            dw = t - a
            par = (dw * a).sum() / (a * a).sum()
            s = {"d2": float(dw.pow(2).sum()), "i2": float(a.pow(2).sum()), "t2": float(t.pow(2).sum()),
                 "p2": float((dw - par * a).pow(2).sum())}
            for k, v in s.items():
                acc.setdefault(g, dict.fromkeys(s, 0.0))[k] += v
            if b is not None:
                per_block.setdefault(g, []).append(math.sqrt(s["d2"] / s["i2"]))
        groups = {g: {"rel": math.sqrt(t["d2"] / t["i2"]), "norm": math.sqrt(t["t2"] / t["i2"]),
                      "perp": math.sqrt(t["p2"] / t["i2"])} for g, t in acc.items()}
        hid = {k: sum(acc[g][k] for g in HIDDEN) for k in ("d2", "i2", "t2", "p2")}
        groups["hidden"] = {"rel": math.sqrt(hid["d2"] / hid["i2"]), "norm": math.sqrt(hid["t2"] / hid["i2"]),
                            "perp": math.sqrt(hid["p2"] / hid["i2"])}
        for g, v in per_block.items():
            groups[g]["rel_block_median"] = sorted(v)[len(v) // 2]
        rows.append({"name": e["name"], "gpu": e["gpu"], "alphas": e["alphas"], "depth": e["depth"], "lr": e["lr"],
                     "lr_mult": e["lr_mult"], "groups": groups})
        OUT.parent.mkdir(parents=True, exist_ok=True)
        OUT.write_text(json.dumps({"stage": STAGE, "runs": rows}, indent=1) + "\n")  # resumable
        print(f"{e['name']}: hidden rel {groups['hidden']['rel']:.3f} perp {groups['hidden']['perp']:.3f} "
              f"norm {groups['hidden']['norm']:.3f}", flush=True)


def fit() -> None:
    import hp_transfer as hx
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import transfer_style as ts

    rows = json.loads(OUT.read_text())["runs"]
    best = {(c["alpha"], c["depth"]): c["best_lr"]
            for c in json.loads((OUT.parent / "summary.json").read_text())["curves"] if c["gpu"] == hx.PRIMARY[c["depth"]]}
    res = {"fits": []}
    ts.apply_rc()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for a in (0.5, 1.0):
        for sel, tag in (("fixed", r"$\eta_{base} = 10^{-2}$"), ("best", "best LR of each depth")):
            pts = []
            for r in rows:
                if a not in r["alphas"] or r["gpu"] != hx.PRIMARY[r["depth"]]:
                    continue
                if (sel == "fixed" and abs(r["lr"] - 1e-2) < 1e-9) or (sel == "best" and abs(r["lr"] - best.get((a, r["depth"]), -1)) < 1e-9):
                    pts.append((r["depth"], r["groups"]["hidden"]))
            pts.sort()
            if len(pts) < 4:
                continue
            L = np.array([p[0] for p in pts], float)
            mL = L / hx.BASE_DEPTH
            for q in ("rel", "perp"):
                y = np.array([p[1][q] for p in pts])
                for lo, name in ((4, "L>=4"), (2, "all")):
                    m = L >= lo
                    slope, icpt = np.polyfit(np.log(L[m]), np.log(y[m]), 1)
                    br = np.polyfit(np.log(L[m]), np.log(y[m] * mL[m] ** (-a)), 1)[0]
                    res["fits"].append({"alpha": a, "lr": sel, "quantity": q, "depths": name, "exponent": float(slope),
                                        "branch_scaled_exponent": float(br), "predicted": a - 1,
                                        "predicted_branch_scaled": -1.0})
            if sel == "fixed":
                c = ts.ALPHA_COLOR[a]
                y = np.array([p[1]["rel"] for p in pts])
                yp = np.array([p[1]["perp"] for p in pts])
                m = L >= 4
                (b, _), cov = np.polyfit(np.log(L[m]), np.log(y[m]), 1, cov=True)
                (bb, _), covb = np.polyfit(np.log(L[m]), np.log((y * mL ** (-a))[m]), 1, cov=True)
                al = "1/2" if a == 0.5 else "1"
                axes[0].loglog(L, y, "o-", color=c, ms=4,
                               label=f"$\\alpha = {al}$: $L^{{{b:+.2f} \\pm {1.96 * cov[0, 0] ** 0.5:.2f}}}$ (pred. $L^{{{a - 1:+.1f}}}$)")
                axes[0].loglog(L, yp, "s--", color=c, ms=3, alpha=0.6, label="  part orthogonal to $W_0$")
                axes[1].loglog(L, y * mL ** (-a), "o-", color=c, ms=4,
                               label=f"$\\alpha = {al}$: $L^{{{bb:+.2f} \\pm {1.96 * covb[0, 0] ** 0.5:.2f}}}$ (pred. $L^{{-1}}$)")
                axes[2].semilogx(L, [p[1]["norm"] for p in pts], "o-", color=c, ms=4,
                                 label=f"$\\alpha = {'1/2' if a == 0.5 else '1'}$")
    for ax, (ref, txt) in zip(axes[:2], ((-0.5, r"$L^{-1/2}$"), (-1.0, r"$L^{-1}$"))):
        L = np.array([4, 64.0])
        y0 = ax.get_lines()[0].get_ydata()[1] if ax.get_lines() else 1
        ax.loglog(L, y0 * (L / 4) ** ref, color=ts.MUTED, lw=0.8, ls=":")
        ax.text(64, y0 * 16 ** ref, txt, color=ts.MUTED, fontsize=7, va="center")
    axes[0].set(xlabel="depth $L$", ylabel=r"$\|W_T - W_0\| / \|W_0\|$", title="Hidden matrices: displacement")
    axes[1].set(xlabel="depth $L$", ylabel=r"$m_L^{-\alpha}\,\|W_T - W_0\| / \|W_0\|$",
                title="Times the branch multiplier")
    axes[2].set(xlabel="depth $L$", ylabel=r"$\|W_T\| / \|W_0\|$", title="Weight-norm ratio: growth from the initialization")
    for ax in axes:
        ax.legend(fontsize=6.5)
        ax.set_xscale("log")
        ax.set_xticks([2, 4, 8, 16, 32, 64], ["2", "4", "8", "16", "32", "64"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes[0].set_title(r"Hidden matrices, $\eta_{base} = 10^{-2}$ (fit: depths 4-64)")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT.parent / f"displacement.{ext}")
    (OUT.parent / "displacement_fit.json").write_text(json.dumps(res, indent=1) + "\n")
    for f in res["fits"]:
        print(f"alpha {f['alpha']:g} {f['lr']:5s} {f['quantity']:4s} {f['depths']:4s}: exponent {f['exponent']:+.3f} "
              f"(predicted {f['predicted']:+.1f}); x branch {f['branch_scaled_exponent']:+.3f} (predicted -1)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", action="store_true")
    (fit if ap.parse_args().fit else measure)()
