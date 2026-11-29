"""Does alpha 1/2 with the independent decay rule become alpha 1 at the decay equilibrium?

AdamW symmetry: W' = cW, eta' = c eta, lambda' = lambda / c, branch multiplier s' = s / c leaves the function and the
(normalized) step unchanged. Complete(d)P at alpha 1/2 with the independent rule against alpha 1 (same eta_base, lambda):
hidden LR x m_L^(-1/2), hidden lambda x m_L^(1/2), branch multiplier (on w_out, w_down only) x m_L^(1/2). So
c = m_L^(-1/2), and once the init is forgotten:
  * every hidden matrix: rms ratio (alpha 1/2 ind / alpha 1) -> m_L^(-1/2); update ratio -> 1 (same eta lambda);
  * w_out, w_down: s * rms(W) equal in both (exact symmetry: the multiplier absorbs c);
  * w_qkv, w_gate_up: nothing absorbs c, except the undecayed pre-norm gains, which would have to grow by m_L^(1/2);
  * attention logits (Q.K, both c): ratio m_L^(-1) x (gain ratio)^2 if the gains do not compensate.

Runs (A100, seed 0, width 512, eta_base 1e-2 and 1.41e-2, lambda 0.1, eps 1e-8, no QK-norm):
  alpha 1/2 independent: sx_wd/*_wdind;  coupled: sx_wd/*_wdcoup;  relative: sx_epsqk/*_base;  alpha 1: sx_epsqk/a100_a1_*_base.
Values: geometric mean over a window of the monitor (every 50 steps) and eval logs.

  .venv/bin/python cluster/kosson_symmetry.py     # -> results/kosson_symmetry/{summary.json, kosson_symmetry.png/.pdf}
"""

from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs" / "seed_xfer"
OUT = ROOT / "results" / "kosson_symmetry"
BASE_DEPTH = 2
WINDOWS = {"early": (0.05, 0.15), "mid": (0.35, 0.65), "late": (0.85, 1.0)}
GROUPS = ("attn_qkv", "attn_out", "mlp_in", "mlp_out", "block_norm", "embedding", "readout")
ARMS = {"ind": ("sx_wd", "wdind"), "coup": ("sx_wd", "wdcoup"), "rel": ("sx_epsqk", "base")}


def load(d: Path) -> dict | None:
    try:
        if json.loads((d / "status.json").read_text()).get("status") != "completed":
            return None
    except (OSError, ValueError):
        return None
    cfg = json.loads((d / "config.json").read_text())["config"]
    mon, ev = [], []
    for line in (d / "metrics.jsonl").read_text().splitlines():
        if line.startswith('{"event": "monitor"'):
            mon.append(json.loads(line))
        elif line.startswith('{"event": "eval"'):
            ev.append(json.loads(line))
    if not mon or not ev:
        return None
    rep = (d / "param_report.txt").read_text()
    s = float(re.search(r"residual branch multiplier=([0-9.e-]+)", rep).group(1))
    T = max(m["step"] for m in mon)
    L = cfg["model"]["depth"]
    return {"L": L, "lr": cfg["optim"]["lr"], "alpha": cfg["param"]["alpha"], "s": s, "T": T, "mon": mon, "ev": ev}


def gm(rows, key, T, win) -> float:
    a, b = win
    v = [r[key] for r in rows if a * T <= r["step"] <= b * T and key in r and r[key] is not None and r[key] > 0]
    return float(np.exp(np.mean(np.log(v)))) if v else float("nan")


def logit_std(rows, T, win, L) -> float:
    """Mean over blocks of the per-block attention-logit std (geometric mean over the window)."""
    vals = [gm(rows, f"attn_logit_std/block{b}", T, win) for b in range(L)]
    return float(np.exp(np.nanmean(np.log(vals))))


def entropy(rows, T, win) -> float:
    a, b = win
    v = [r["attn_entropy"] for r in rows if a * T <= r["step"] <= b * T]
    return float(np.mean(v))


def summarize(run: dict) -> dict:
    T, L = run["T"], run["L"]
    out = {}
    for w, win in WINDOWS.items():
        o = {}
        for g in GROUPS:
            o[f"w_{g}"] = gm(run["mon"], f"mon/{g}/w_rms", T, win)
            o[f"u_{g}"] = gm(run["mon"], f"mon/{g}/upd_ratio", T, win)
        o["sw_attn_out"] = run["s"] * o["w_attn_out"]
        o["sw_mlp_out"] = run["s"] * o["w_mlp_out"]
        o["logit_std"] = logit_std(run["ev"], T, win, L)
        o["entropy"] = entropy(run["ev"], T, win)
        out[w] = o
    last = [r for r in run["ev"] if "val_loss" in r][-1]
    out["final_val_loss"] = last["val_loss"]
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    runs = defaultdict(dict)  # (L, lr) -> arm -> summary
    for arm, (stage, tag) in ARMS.items():
        for d in sorted((RUNS / stage).glob(f"a100_a0.5_L*_s0_x*_{tag}")):
            r = load(d)
            if r:
                runs[(r["L"], round(r["lr"], 6))][arm] = summarize(r)
    for d in sorted((RUNS / "sx_epsqk").glob("a100_a1_L*_s0_x*_base")):
        r = load(d)
        if r:
            runs[(r["L"], round(r["lr"], 6))]["a1"] = summarize(r)

    keys = sorted(k for k, v in runs.items() if "a1" in v and "ind" in v)
    table = []
    for L, lr in keys:
        mL = L / BASE_DEPTH
        row = {"L": L, "lr": lr, "m_L": mL, "pred_w": mL ** -0.5, "pred_gain_comp": mL ** 0.5,
               "pred_logit_nocomp": mL ** -1.0, "ratios": {}, "loss": {}}
        for arm in ("ind", "coup", "rel"):
            if arm not in runs[(L, lr)]:
                continue
            a, b = runs[(L, lr)][arm], runs[(L, lr)]["a1"]
            row["ratios"][arm] = {w: {k: a[w][k] / b[w][k] for k in a[w] if k != "entropy"}
                                  | {"d_entropy": a[w]["entropy"] - b[w]["entropy"]} for w in WINDOWS}
            row["loss"][arm] = a["final_val_loss"]
        row["loss"]["a1"] = runs[(L, lr)]["a1"]["final_val_loss"]
        row["abs"] = {arm: runs[(L, lr)][arm] for arm in runs[(L, lr)]}
        table.append(row)
    (OUT / "summary.json").write_text(json.dumps(table, indent=1))

    # console table
    hdr = ("L", "x", "pred", "qkv", "out", "mlp_in", "mlp_out", "gain", "s*w_out", "s*w_down", "u_hid", "logit", "pred",
           "dH", "loss1/2", "loss1")
    for w in ("early", "mid", "late"):
        print(f"\n== alpha 1/2 independent / alpha 1, window {w} {WINDOWS[w]} ==")
        print(" ".join(f"{h:>8}" for h in hdr))
        for row in table:
            r = row["ratios"]["ind"][w]
            uh = math.exp(np.mean([math.log(r[f"u_{g}"]) for g in ("attn_qkv", "attn_out", "mlp_in", "mlp_out")]))
            vals = (row["L"], row["lr"] / 1e-2, row["pred_w"], r["w_attn_qkv"], r["w_attn_out"], r["w_mlp_in"],
                    r["w_mlp_out"], r["w_block_norm"], r["sw_attn_out"], r["sw_mlp_out"], uh, r["logit_std"],
                    row["pred_logit_nocomp"], r["d_entropy"], row["loss"]["ind"], row["loss"]["a1"])
            print(" ".join(f"{v:8.3f}" if isinstance(v, float) else f"{v:8d}" for v in vals))

    # depth exponents of the ratios (mid and late), per LR
    print("\n== depth exponent of the ratio (fit over L), alpha 1/2 arm / alpha 1 ==")
    ex = {}
    for arm in ("ind", "coup", "rel"):
        for lr in sorted({r["lr"] for r in table}):
            rows = [r for r in table if r["lr"] == lr and arm in r["ratios"]]
            if len(rows) < 3:
                continue
            mL = np.log([r["m_L"] for r in rows])
            for w in ("mid", "late"):
                e = {}
                for k in ("w_attn_qkv", "w_attn_out", "w_mlp_in", "w_mlp_out", "w_block_norm", "sw_attn_out",
                          "sw_mlp_out", "logit_std", "u_attn_out", "u_mlp_in"):
                    e[k] = float(np.polyfit(mL, np.log([r["ratios"][arm][w][k] for r in rows]), 1)[0])
                ex[f"{arm}_x{lr / 1e-2:.2f}_{w}"] = e
                print(f"{arm:5s} x{lr / 1e-2:.2f} {w:5s} " + " ".join(f"{k}={v:+.2f}" for k, v in e.items()))
    (OUT / "exponents.json").write_text(json.dumps(ex, indent=1))

    figure(table)


def figure(table) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    lrs = sorted({r["lr"] for r in table})
    mk = {lrs[0]: "o", lrs[-1]: "s"}
    panels = [
        ("hidden weight rms ratio", [("w_attn_qkv", "QKV"), ("w_attn_out", "attn out"), ("w_mlp_in", "MLP in"),
                                     ("w_mlp_out", "MLP out")], -0.5, r"$m_L^{-1/2}$"),
        ("gain rms and s$\\cdot$rms(W) ratio", [("w_block_norm", "pre-norm gain"), ("sw_attn_out", "s·attn out"),
                                               ("sw_mlp_out", "s·MLP out")], 0.0, "symmetry: 1"),
        ("attention logit std ratio", [("logit_std", "logit std")], -1.0, r"no compensation: $m_L^{-1}$"),
    ]
    colors = ["C0", "C1", "C2", "C3"]
    for ax, (title, ks, p, plab) in zip(axes, panels):
        mL = np.array(sorted({r["m_L"] for r in table}))
        ax.plot(mL, mL ** p, "k--", lw=1, label=plab)
        if title.startswith("gain"):
            ax.plot(mL, mL ** 0.5, "k:", lw=1, label=r"gain compensates: $m_L^{1/2}$")
        for (k, lab), col in zip(ks, colors):
            for lr in lrs:
                rows = [r for r in table if r["lr"] == lr]
                ax.plot([r["m_L"] for r in rows], [r["ratios"]["ind"]["mid"][k] for r in rows], marker=mk[lr],
                        color=col, ls="-", lw=1, ms=4, label=lab if lr == lrs[0] else None)
                ax.plot([r["m_L"] for r in rows], [r["ratios"]["ind"]["late"][k] for r in rows], marker=mk[lr],
                        color=col, ls=":", lw=1, ms=3, alpha=0.6)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.set_xlabel(r"$m_L = L/2$")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=7, frameon=False)
    axes[0].set_ylabel(r"$\alpha=1/2$ independent / $\alpha=1$")
    fig.text(0.5, -0.04, "solid: mid-training [0.35, 0.65]T; dotted: late [0.85, 1]T; circles x1, squares x1.41",
             ha="center", fontsize=8)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"kosson_symmetry.{ext}", bbox_inches="tight", dpi=150)


if __name__ == "__main__":
    main()
