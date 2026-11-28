"""Figures and tables for docs/weight_decay_theory.tex.

1. Data collapse. For every run of both recipes, the free-walk scale S = sqrt(sum_t eta_t^2) / sigma_0 (the displacement
   of a random walk without decay) and the decay strength x = lambda sum_t eta_t (eta lambda T). Theory: the displacement
   divided by S is a universal function of x for a given schedule shape; for a constant LR it is
   sqrt((1 - e^{-2x}) / 2x) when W_0's own decay is negligible. Measured points of both recipes against the model curves.
2. Table of configurations: recipe 1, recipe 2 and the sx_wd arms, plus CompleteP's strength (tau = 0.14) with its
   coupled rule, at depths 8 and 64: eta*lambda*T, Wang-Aitchison tau at the peak LR, equilibrium relative update
   sqrt(2 eta lambda) at the peak LR, model displacement, and the regime.

  .venv/bin/python cluster/wd_theory.py     # -> results/hp_transfer/xfer100m_w512/wd_theory.{png,json}
"""

from __future__ import annotations

import copy
import csv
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


def quantities(cfg) -> dict:
    h = scaling_for(cfg).rules["hidden_matrix"]
    T = cfg.total_steps
    e = cfg.optim.lr * h.lr_mult * np.array([lr_scale(t * cfg.global_batch_tokens, cfg) for t in range(T)])
    lam, s0 = h.weight_decay, h.init_std
    keep = np.cumprod((1 - e * lam)[::-1])[::-1]
    var = np.sum((e * np.append(keep[1:], 1.0)) ** 2)
    peak = e.max()
    return {"S": math.sqrt(np.sum(e**2)) / s0, "x": float(e.sum() * lam),
            "model": math.sqrt(var + (1 - keep[0]) ** 2 * s0**2) / s0, "tau_peak": 1 / (peak * lam * T) if lam else math.inf,
            "eq_update_peak": math.sqrt(2 * peak * lam), "eta_h_peak": peak, "lam_h": lam, "sigma0": s0, "steps": T,
            "sched": [float(v) for v in e / peak]}


def curve(sched: np.ndarray, xs: np.ndarray, s_over_eta: float) -> np.ndarray:
    """Model displacement / S for a schedule shape, as a function of x = lambda sum eta_t (W_0 term included,
    with sigma_0 fixed by s_over_eta = sigma_0 / eta_peak)."""
    out = []
    for x in xs:
        lam_eta = x / sched.sum()  # lambda * eta_peak
        e = sched  # in units of eta_peak
        keep = np.cumprod((1 - e * lam_eta)[::-1])[::-1]
        var = np.sum((e * np.append(keep[1:], 1.0)) ** 2)
        rel = math.sqrt(var + (1 - keep[0]) ** 2 * s_over_eta**2) / s_over_eta
        out.append(rel / (math.sqrt(np.sum(e**2)) / s_over_eta))
    return np.array(out)


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    pts = []
    with open(ROOT / "results" / "seed_transfer" / "theory_checks" / "runs_summary.csv") as f:
        for row in csv.DictReader(f):
            p = ROOT / "configs" / "seed_transfer" / row["source"] / f"{row['name']}.json"
            if p.exists():
                raw = json.loads(p.read_text())
                cfg = from_dict(raw.get("config", raw))
                validate(cfg)
                q = quantities(cfg)
                pts.append({"recipe": 1, "alpha": float(row["alpha"]), "measured": float(row["drift"]), **q})
    for r in json.loads((OUT / "displacement.json").read_text())["runs"]:
        for a in r["alphas"]:
            cfg = from_dict(copy.deepcopy(hx.make_config("x", "a6000", a, r["depth"], r["lr"])))
            validate(cfg)
            pts.append({"recipe": 2, "alpha": a, "measured": r["groups"]["hidden"]["rel"], **quantities(cfg)})
    ts.apply_rc()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    ax = axes[0]
    xs = np.logspace(-2, 1.2, 80)
    for rec, mk, c in ((1, "o", "#8a8a8a"), (2, "s", ts.INK)):
        sel = [p for p in pts if p["recipe"] == rec]
        for a in (0.5, 0.75, 1.0):
            s = [p for p in sel if p["alpha"] == a]
            if s:
                ax.scatter([p["x"] for p in s], [p["measured"] / p["S"] for p in s], s=7 if rec == 1 else 18, marker=mk,
                           color=ts.ALPHA_COLOR[a], alpha=0.35 if rec == 1 else 0.9, linewidths=0,
                           label=f"recipe {rec}, $\\alpha = {a:g}$")
        sched = np.array(sel[0]["sched"])
        so = np.median([p["sigma0"] / p["eta_h_peak"] for p in sel])
        ax.plot(xs, curve(sched, xs, so), color=c, lw=1.4, label=f"model, recipe-{rec} schedule")
    ax.plot(xs, np.sqrt((1 - np.exp(-2 * xs)) / (2 * xs)), ":", color=ts.MUTED, lw=1, label=r"constant LR: $\sqrt{(1-e^{-2x})/2x}$")
    ax.set(xscale="log", yscale="log", xlabel=r"decay strength $x = \lambda\sum_t\eta_t$ ($\eta\lambda T$)",
           ylabel=r"$\|W_T-W_0\|/\|W_0\|$ divided by $S = \sqrt{\sum_t \eta_t^2}/\sigma_0$",
           title="Data collapse: one curve for both recipes")
    ax.legend(fontsize=5.8, loc="lower left")
    ax = axes[1]  # schematic of the regimes against depth for each rule, alpha 1/2, recipe 2
    for rule, ls in (("relative", "-"), ("coupled", "--"), ("independent", ":")):
        xv, rv = [], []
        for L in (2, 4, 8, 16, 32, 64):
            cfg = from_dict(copy.deepcopy(hx.make_config("x", "a6000", 0.5, L, 1e-2,
                                                         overrides={"param.depth_weight_decay": rule})))
            validate(cfg)
            q = quantities(cfg)
            xv.append(q["x"])
            rv.append(q["model"] / q["S"])
        ax.plot(xv, rv, ls, marker="o", ms=3.5, color=ts.ALPHA_COLOR[0.5], label=f"$\\alpha = 1/2$, {rule}")
        for L, xx, yy in zip((2, 64), (xv[0], xv[-1]), (rv[0], rv[-1])):
            if rule != "independent":
                ax.annotate(f"L{L}", (xx, yy), textcoords="offset points", xytext=(3, 3), fontsize=6, color=ts.MUTED)
    ax.plot(xs, curve(np.array(pts[-1]["sched"]), xs, np.median([p["sigma0"] / p["eta_h_peak"] for p in pts if p["recipe"] == 2])),
            color=ts.INK, lw=1, alpha=0.5)
    ax.axvspan(1e-2, 0.3, color="0.94", zorder=0)
    ax.text(0.012, 0.32, "free walk", fontsize=7, color=ts.MUTED)
    ax.axvspan(3, 16, color="0.94", zorder=0)
    ax.text(3.2, 0.32, "capped", fontsize=7, color=ts.MUTED)
    ax.set(xscale="log", yscale="log", xlabel=r"$\eta\lambda T$", ylabel="displacement / $S$ (model)",
           title=r"Where each depth sits, $\alpha = 1/2$, by decay rule")
    ax.legend(fontsize=6.5, loc="lower left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"wd_theory.{ext}")
    # configuration table
    rows = []
    def add(name, a, L, over=None, raw=None):
        if raw is None:
            raw = hx.make_config("x", "a6000", a, L, 1e-2, overrides=over or {})
        cfg = from_dict(copy.deepcopy(raw))
        validate(cfg)
        q = quantities(cfg)
        rows.append({"config": name, "alpha": a, "depth": L, **{k: q[k] for k in ("x", "tau_peak", "eq_update_peak", "model", "lam_h", "eta_h_peak")}})
    r1 = json.loads((ROOT / "configs" / "seed_transfer" / "stage_a" / "L8_s0_x1.json").read_text())
    for a in (0.5, 1.0):
        for L in (8, 64):
            raw = copy.deepcopy(r1)
            raw["model"]["depth"], raw["param"]["alpha"] = L, a
            add("recipe 1 (coupled, lambda 0.1, hidden only)", a, L, raw=raw)
            add("recipe 2 (relative, lambda 0.1)", a, L)
            if a == 0.5:
                add("sx_wd: coupled (CompleteP / Complete(d)P rule)", a, L, {"param.depth_weight_decay": "coupled"})
                add("sx_wd: independent (Kosson; Wang-Aitchison in depth)", a, L, {"param.depth_weight_decay": "independent"})
            add("sx_wd: relative, lambda 0.25", a, L, {"optim.weight_decay": 0.25, "optim.embedding_weight_decay": 0.25,
                                                      "optim.readout_weight_decay": 0.25})
            add("CompleteP strength (coupled, lambda 0.233: tau 0.14)", a, L,
                {"param.depth_weight_decay": "coupled", "optim.weight_decay": 0.233, "optim.embedding_weight_decay": 0.233,
                 "optim.readout_weight_decay": 0.233})
    (OUT / "wd_theory.json").write_text(json.dumps({"configs": rows}, indent=1) + "\n")
    for r in rows:
        print(f"{r['config'][:52]:52s} a{r['alpha']:g} L{r['depth']:2d}: x {r['x']:.2f} tau {r['tau_peak']:.2f} "
              f"eq_upd {r['eq_update_peak']:.4f} model {r['model']:.2f}")


if __name__ == "__main__":
    main()
