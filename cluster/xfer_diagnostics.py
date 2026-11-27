"""Two diagnostic figures for recipe 2 (stage xfer100m_w512), from the fetched metrics and the parametrization code.

wd_timescale.png   Weight-decay strength of the hidden matrices against depth, eta*lambda*T averaged over the
                   schedule, for the three depth rules (relative = ours, coupled = CompleteP, independent = Kosson),
                   at alpha 1/2 and 1; and the factor exp(-eta*lambda*T) by which decay alone would shrink a weight over
                   the run. Computed from depthlab.parameterization (the real multipliers), at eta_base = 1e-2.
grad_norm.png      The logged total gradient norm: its trajectory at eta_base = 1e-2 for several depths, and its late
                   value (mean over the last 10% of steps) against depth and against the LR. Why it is nearly the same
                   at every depth, and why that does not show that the hidden layers are well tuned, is in the report.

  .venv/bin/python cluster/xfer_diagnostics.py
"""

from __future__ import annotations

import copy
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cluster"))
import hp_transfer as hx  # noqa: E402
import transfer_style as ts  # noqa: E402
from depthlab.config import from_dict, validate  # noqa: E402
from depthlab.parameterization import scaling_for  # noqa: E402

OUT = ROOT / "results" / "hp_transfer" / hx.STAGE
DEPTHS = (2, 4, 8, 12, 16, 20, 24, 32, 48, 64)
RULES = {"relative": "relative (ours)", "coupled": "coupled (CompleteP)", "independent": "independent (Kosson)"}
COMPLETEP = 0.5 / 0.1407  # CompleteP's tau_EMA = 0.1407 at the peak LR, schedule mean 1/2 as ours


def schedule_mean(raw: dict) -> float:
    """Mean LR factor over the run: linear warmup then linear decay to 0."""
    w = raw["optim"]["warmup_tokens"] / raw["train"]["train_tokens"]
    return w / 2 + (1 - w) / 2


def wd_strength(alpha: float, depth: int, rule: str, eta: float = 1e-2) -> float:
    raw = hx.make_config("x", "a6000", alpha, depth, eta, overrides={"param.depth_weight_decay": rule})
    cfg = from_dict(copy.deepcopy(raw))
    validate(cfg)
    h = scaling_for(cfg).rules["hidden_matrix"]
    return eta * h.lr_mult * h.weight_decay * cfg.total_steps * schedule_mean(raw)


def fig_wd(plt) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.5))
    styles = {"relative": "-", "coupled": "--", "independent": ":"}
    for a in (0.5, 1.0):
        for rule in RULES:
            if a == 1.0 and rule != "relative":
                continue  # the three rules coincide at alpha = 1
            v = np.array([wd_strength(a, L, rule) for L in DEPTHS])
            lab = (f"$\\alpha = 1/2$, {RULES[rule]}" if a == 0.5 else r"$\alpha = 1$, every rule")
            axes[0].plot(DEPTHS, v, styles[rule], marker="o", ms=3.5, color=ts.ALPHA_COLOR[a], label=lab)
            axes[1].plot(DEPTHS, np.exp(-v), styles[rule], marker="o", ms=3.5, color=ts.ALPHA_COLOR[a], label=lab)
    axes[0].axhline(COMPLETEP, color=ts.MUTED, lw=0.8)
    axes[0].text(2.1, COMPLETEP * 1.08, f"CompleteP's choice ({COMPLETEP:.2f})", color=ts.MUTED, fontsize=7)
    axes[0].axhspan(1e-3, 1, color="0.93", zorder=0)
    axes[0].text(2.1, 0.035, "decay acts on less than one\ntimescale: no equilibrium", color=ts.MUTED, fontsize=7)
    axes[0].set(xscale="log", yscale="log", ylim=(0.02, 8), xlabel="depth $L$",
                ylabel=r"$\eta\lambda T$ of the hidden matrices", title="Weight-decay strength over a run")
    axes[1].set(xscale="log", ylim=(0, 1.02), xlabel="depth $L$",
                ylabel=r"$e^{-\eta\lambda T}$", title="Shrink factor from decay alone")
    for ax in axes:
        ax.set_xticks(DEPTHS[::2] + (64,), [str(d) for d in DEPTHS[::2] + (64,)])
        ax.minorticks_off()
    axes[1].legend(loc="center right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"wd_timescale.{ext}")
    plt.close(fig)


def traces() -> dict:
    manifest = json.loads((ROOT / "configs" / "hp_transfer" / hx.STAGE / "manifest.json").read_text())
    out = {}
    for e in manifest["runs"]:
        if e["variant"] != "base" or e["seed"] != 0 or e["gpu"] != hx.PRIMARY[e["depth"]]:
            continue
        f = ROOT / e["run_dir"] / "metrics.jsonl"
        if not f.exists():
            continue
        rec = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        tr = [(r["step"], r["grad_norm"]) for r in rec if r.get("event") == "train" and "grad_norm" in r]
        if tr and tr[-1][0] == e["steps"]:
            for a in e["alphas"]:
                out[(a, e["depth"], e["lr"])] = np.array(tr, float)
    return out


def fig_grad(plt) -> dict:
    tr = traces()
    colors = dict(zip(DEPTHS, ts.size_colors(len(DEPTHS))))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    summary = {}
    for a, ls in ((0.5, "--"), (1.0, "-")):
        for L in (8, 16, 32, 64):
            t = tr.get((a, L, 1e-2))
            if t is not None:
                s, g = t[:, 0], t[:, 1]
                k = np.ones(15) / 15
                axes[0].plot(s[7:-7], np.convolve(g, k, mode="same")[7:-7], ls, color=colors[L], lw=1.2,
                             label=f"$L={L}$" if a == 1.0 else None)
        for lr, mk in ((hx.CENTER_LR * 0.5, "v"), (hx.CENTER_LR, "o"), (hx.CENTER_LR * 2, "^")):
            pts = []
            for L in DEPTHS:
                t = tr.get((a, L, round(lr, 10)) if False else (a, L, lr))
                if t is None:
                    t = next((v for (aa, LL, ll), v in tr.items() if aa == a and LL == L and abs(ll - lr) < 1e-12), None)
                if t is not None:
                    n = len(t)
                    pts.append((L, float(t[int(0.9 * n):, 1].mean())))
            if pts:
                summary[f"{a:g}|{lr:.4g}"] = pts
                axes[1].plot(*zip(*pts), ls, marker=mk, ms=3.5, color=ts.ALPHA_COLOR[a],
                             label=f"$\\alpha = {'1/2' if a == 0.5 else '1'}$, $\\eta = {lr:.3g}$")
        for L in (8, 32, 64):
            pts = sorted((lr, float(v[int(0.9 * len(v)):, 1].mean())) for (aa, LL, lr), v in tr.items()
                         if aa == a and LL == L)
            if pts:
                axes[2].plot(*zip(*pts), ls, marker="o", ms=3, color=colors[L],
                             label=f"$L={L}$" if a == 1.0 else None)
    axes[0].set(xlabel="step", ylabel="total gradient norm (15-step mean)", yscale="log", ylim=(0.12, 1.2),
                title=r"At $\eta_{base} = 10^{-2}$ (solid $\alpha = 1$, dashed $\alpha = 1/2$)")
    axes[1].set(xscale="log", xlabel="depth $L$", ylabel="gradient norm, last 10% of steps",
                title="Late gradient norm against depth")
    axes[2].set(xscale="log", yscale="log", xlabel=r"learning rate $\eta_{base}$",
                ylabel="gradient norm, last 10% of steps", title="Late gradient norm against the LR")
    axes[1].set_xticks((2, 4, 8, 16, 32, 64), ["2", "4", "8", "16", "32", "64"])
    axes[1].minorticks_off()
    for ax in axes:
        ax.legend(fontsize=6.5)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"grad_norm.{ext}")
    plt.close(fig)
    return summary


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ts.apply_rc()
    fig_wd(plt)
    summary = fig_grad(plt)
    table = {r: {f"{a:g}": [round(wd_strength(a, L, r), 3) for L in DEPTHS] for a in (0.5, 1.0)} for r in RULES}
    (OUT / "diagnostics.json").write_text(json.dumps({"depths": DEPTHS, "eta_lambda_T": table,
                                                      "late_grad_norm": summary}, indent=1) + "\n")
    for r, v in table.items():
        print(r, v)
    for k, v in summary.items():
        print("late grad norm", k, [(L, round(g, 3)) for L, g in v])


if __name__ == "__main__":
    main()
