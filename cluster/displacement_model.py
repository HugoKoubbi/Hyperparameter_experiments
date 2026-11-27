"""Why the displacement exponent is not the per-step one: a random walk of Adam steps, capped by weight decay.

Model (no fitted parameter). Each step W <- W (1 - eta_t lambda) + eta_t u_t, where u_t is Adam's update, of RMS about
1 per entry and nearly uncorrelated from one step to the next (for noisy gradients, momentum's correlation and its
smaller per-step size cancel: the diffusion is that of independent unit steps). Then, per entry,
    Var(W_T - W_0 D) = sum_t eta_t^2 prod_{s>t} (1 - eta_s lambda)^2,   D = prod_t (1 - eta_t lambda),
    rel = ||W_T - W_0|| / ||W_0|| ~ sqrt(Var + (1 - D)^2 sigma_0^2) / sigma_0.
Two limits:
  free walk (eta lambda T << 1):    rel ~ eta sqrt(T) / sigma_0      -> depth exponent of eta: alpha - 1;
  decay-capped (eta lambda T >> 1): rel ~ sqrt(eta / 2 lambda) / sigma_0 -> exponent of sqrt(eta / lambda): set by
                                    the weight-decay depth rule (relative: 0, coupled: (alpha-1)/2, independent: alpha-1).
The measured exponent is a mix, depth by depth, according to eta lambda T.

  .venv/bin/python cluster/displacement_model.py     # -> results/hp_transfer/xfer100m_w512/displacement_model.{png,json}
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
from depthlab.optim import lr_scale  # noqa: E402
from depthlab.parameterization import scaling_for  # noqa: E402

OUT = ROOT / "results" / "hp_transfer" / hx.STAGE
DEPTHS = (2, 4, 8, 12, 16, 20, 24, 32, 48, 64)


def model(alpha: float, depth: int, eta: float = 1e-2, rule: str = "relative", tokens: int | None = None) -> dict:
    over = {"param.depth_weight_decay": rule}
    if tokens:
        tokens = tokens // 32768 * 32768
        over.update({"train.train_tokens": tokens, "optim.warmup_tokens": tokens // 10})
    cfg = from_dict(copy.deepcopy(hx.make_config("x", "a6000", alpha, depth, eta, overrides=over)))
    validate(cfg)
    h = scaling_for(cfg).rules["hidden_matrix"]
    T, s0, lam = cfg.total_steps, h.init_std, h.weight_decay
    e = eta * h.lr_mult * np.array([lr_scale(t * cfg.global_batch_tokens, cfg) for t in range(T)])
    keep = np.cumprod((1 - e * lam)[::-1])[::-1]
    var = np.sum((e * np.append(keep[1:], 1.0)) ** 2)
    return {"rel": math.sqrt(var + (1 - keep[0]) ** 2 * s0**2) / s0, "aligned": e.sum() / s0,
            "eta_lambda_T": float(e.sum() * lam), "steps": T}


def slope(L, y, lo=4):
    L, y = np.asarray(L, float), np.asarray(y, float)
    m = L >= lo
    return float(np.polyfit(np.log(L[m]), np.log(y[m]), 1)[0])


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = json.loads((OUT / "displacement.json").read_text())["runs"]
    meas = {(a, r["depth"]): r["groups"]["hidden"]["rel"] for r in rows for a in r["alphas"]
            if abs(r["lr"] - 1e-2) < 1e-12 and r["gpu"] == hx.PRIMARY[r["depth"]]}
    res = {"measured": {}, "model": {}, "rules": {}, "horizons": {}}
    ts.apply_rc()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.7))
    for a in (0.5, 1.0):
        c, al = ts.ALPHA_COLOR[a], "1/2" if a == 0.5 else "1"
        mod = [model(a, L)["rel"] for L in DEPTHS]
        Lm = [L for L in DEPTHS if (a, L) in meas]
        me = [meas[(a, L)] for L in Lm]
        res["model"][f"{a:g}"] = {"depths": DEPTHS, "rel": mod, "exponent": slope(DEPTHS, mod)}
        res["measured"][f"{a:g}"] = {"depths": Lm, "rel": me, "exponent": slope(Lm, me)}
        axes[0].plot(Lm, me, "o", color=c, ms=4.5, label=f"measured, $\\alpha = {al}$: $L^{{{slope(Lm, me):+.2f}}}$")
        axes[0].plot(DEPTHS, mod, "-", color=c, lw=1.6, alpha=0.7,
                     label=f"model, $\\alpha = {al}$: $L^{{{slope(DEPTHS, mod):+.2f}}}$")
    axes[0].set(xscale="log", yscale="log", xlabel="depth $L$", ylabel=r"$\|W_T - W_0\| / \|W_0\|$, hidden",
                title=r"Measured vs random walk + decay ($\eta_{base} = 10^{-2}$)")
    for rule, ls in (("relative", "-"), ("coupled", "--"), ("independent", ":")):
        v = [model(0.5, L, rule=rule)["rel"] for L in DEPTHS]
        res["rules"][rule] = {"rel": v, "exponent": slope(DEPTHS, v)}
        axes[1].plot(DEPTHS, v, ls, color=ts.ALPHA_COLOR[0.5], lw=1.6,
                     label=f"{rule}: $L^{{{slope(DEPTHS, v):+.2f}}}$" + (" (ours)" if rule == "relative" else ""))
    axes[1].set(xscale="log", yscale="log", xlabel="depth $L$", ylabel="model displacement",
                title=r"$\alpha = 1/2$: the decay rule sets the exponent")
    hor = (25_000_000, 50_000_000, 100_000_000, 200_000_000, 400_000_000)
    for a in (0.5, 1.0):
        ex = [slope(DEPTHS, [model(a, L, eta=1e-2 * math.sqrt(1e8 / T), tokens=T)["rel"] for L in DEPTHS]) for T in hor]
        res["horizons"][f"{a:g}"] = dict(zip(map(str, hor), ex))
        axes[2].plot(np.array(hor) / 1e6, ex, "o-", color=ts.ALPHA_COLOR[a], ms=4,
                     label=f"$\\alpha = {'1/2' if a == 0.5 else '1'}$")
    axes[2].axhline(-0.5, color=ts.MUTED, lw=0.8, ls=":")
    axes[2].text(25, -0.48, "per-step theory, $\\alpha = 1/2$", color=ts.MUTED, fontsize=6.5)
    axes[2].set(xscale="log", xlabel="training tokens (M), LR centred by the duration rule",
                ylabel="model depth exponent (depths 4-64)", title="Prediction for the horizon ladder")
    for ax in axes:
        ax.legend(fontsize=6.5)
        if ax is not axes[2]:
            ax.set_xticks([2, 4, 8, 16, 32, 64], ["2", "4", "8", "16", "32", "64"])
            ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    axes[2].set_xticks([25, 50, 100, 200, 400], ["25", "50", "100", "200", "400"])
    axes[2].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"displacement_model.{ext}")
    (OUT / "displacement_model.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: ({kk: round(vv["exponent"], 3) for kk, vv in v.items()} if k != "horizons" else
                          {kk: {t: round(x, 3) for t, x in vv.items()} for kk, vv in v.items()}) for k, v in res.items()},
                     indent=1))


if __name__ == "__main__":
    main()
