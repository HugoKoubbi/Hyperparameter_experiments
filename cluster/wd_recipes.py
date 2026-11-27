"""Weight decay in recipes 1 and 2, and the random-walk + decay model of the displacement tested on both.

Recipe 1 (seed-transfer stages, 7-20 Nov.): decay 0.1 on the hidden matrices only, depth rule "coupled", base depth 8,
1,525 steps, linear decay to 0.1x. Recipe 2 (xfer100m_w512): decay 0.1 on embedding, hidden and readout, depth rule
"relative", base depth 2, 3,051 steps, linear decay to 0. For every recipe-1 run with a theory-check record (median over
hidden tensors of ||W_T - W_0|| / ||W_0||, cluster/theory_checks.py) and every recipe-2 run of displacement.json, the
model of cluster/displacement_model.py (no fitted parameter) is computed from the run's own config.

  .venv/bin/python cluster/wd_recipes.py     # -> results/hp_transfer/xfer100m_w512/wd_recipes.{png,json}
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


def model_from_cfg(cfg) -> dict:
    h = scaling_for(cfg).rules["hidden_matrix"]
    T = cfg.total_steps
    e = cfg.optim.lr * h.lr_mult * np.array([lr_scale(t * cfg.global_batch_tokens, cfg) for t in range(T)])
    lam = h.weight_decay
    keep = np.cumprod((1 - e * lam)[::-1])[::-1]
    var = np.sum((e * np.append(keep[1:], 1.0)) ** 2)
    return {"rel": math.sqrt(var + (1 - keep[0]) ** 2 * h.init_std**2) / h.init_std,
            "eta_lambda_T": float(e.sum() * lam), "lam_h": lam, "eta_h_peak": cfg.optim.lr * h.lr_mult, "steps": T}


def load_cfg(path: Path):
    raw = json.loads(path.read_text())
    cfg = from_dict(raw.get("config", raw))
    validate(cfg)
    return cfg


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r1 = []
    with open(ROOT / "results" / "seed_transfer" / "theory_checks" / "runs_summary.csv") as f:
        for row in csv.DictReader(f):
            p = ROOT / "configs" / "seed_transfer" / row["source"] / f"{row['name']}.json"
            if not p.exists():
                continue
            m = model_from_cfg(load_cfg(p))
            r1.append({"stage": row["stage"], "name": row["name"], "width": int(row["width"]), "depth": int(row["depth"]),
                       "alpha": float(row["alpha"]), "mult": float(row["mult"]), "measured": float(row["drift"]), **m})
    r2 = []
    for r in json.loads((OUT / "displacement.json").read_text())["runs"]:
        cfg = from_dict(copy.deepcopy(hx.make_config("x", r["gpu"] if r["gpu"] in hx.ALL_CLASSES else "a6000",
                                                    r["alphas"][0], r["depth"], r["lr"])))
        validate(cfg)
        for a in r["alphas"]:
            if a != r["alphas"][0]:
                cfg = from_dict(copy.deepcopy(hx.make_config("x", "a6000", a, r["depth"], r["lr"])))
                validate(cfg)
            m = model_from_cfg(cfg)
            r2.append({"depth": r["depth"], "alpha": a, "lr": r["lr"], "measured": r["groups"]["hidden"]["rel"], **m})

    def err(rows):
        x = np.array([r["measured"] for r in rows])
        y = np.array([r["rel"] for r in rows])
        lr = np.log(y / x)
        return {"n": len(rows), "median_ratio_model_over_measured": float(np.exp(np.median(lr))),
                "iqr_ratio": [float(np.exp(np.percentile(lr, 25))), float(np.exp(np.percentile(lr, 75)))],
                "corr_log": float(np.corrcoef(np.log(x), np.log(y))[0, 1])}

    res = {"recipe1": err(r1), "recipe2": err(r2)}
    # depth exponents at the centre LR, width 256 (recipe 1: stage_a + stage_a_ext, x1) and recipe 2 at 1e-2
    res["exponents"] = {}
    for a in (0.5, 0.75, 1.0):
        sel = [r for r in r1 if r["alpha"] == a and r["width"] == 256 and abs(r["mult"] - 1) < 1e-6
               and r["stage"] in ("stage_a", "stage_a_ext")]
        by = {}
        for r in sel:
            by.setdefault(r["depth"], []).append(r)
        if len(by) >= 3:
            L = np.array(sorted(by), float)
            meas = [np.median([r["measured"] for r in by[d]]) for d in sorted(by)]
            mod = [np.median([r["rel"] for r in by[d]]) for d in sorted(by)]
            res["exponents"][f"recipe1_a{a:g}"] = {"depths": L.tolist(), "measured": float(np.polyfit(np.log(L), np.log(meas), 1)[0]),
                                                   "model": float(np.polyfit(np.log(L), np.log(mod), 1)[0]),
                                                   "eta_lambda_T": [float(np.median([r["eta_lambda_T"] for r in by[d]])) for d in sorted(by)]}
    ts.apply_rc()
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    ax = axes[0]
    for rows, mk, lab in ((r1, "o", "recipe 1 (1,525 steps, coupled, hidden only)"), (r2, "s", "recipe 2 (3,051 steps, relative, all matrices)")):
        for a in (0.5, 0.75, 1.0):
            s = [r for r in rows if r["alpha"] == a]
            if s:
                ax.scatter([r["measured"] for r in s], [r["rel"] for r in s], s=7 if rows is r1 else 16, marker=mk,
                           color=ts.ALPHA_COLOR[a], alpha=0.35 if rows is r1 else 0.9, linewidths=0,
                           label=f"{lab.split(' (')[0]}, $\\alpha = {a:g}$")
    lim = [0.3, 30]
    ax.plot(lim, lim, color=ts.MUTED, lw=0.8)
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim, xlabel=r"measured $\|W_T-W_0\|/\|W_0\|$ (hidden)",
           ylabel="model (no fitted parameter)", title="Random walk + decay on both recipes")
    ax.legend(fontsize=5.8, loc="upper left")
    ax = axes[1]  # eta lambda T against depth, both recipes, centre LRs
    for a, ls in ((0.5, "--"), (1.0, "-")):
        for rows, mk, lab, cond in ((r1, "o", "recipe 1", lambda r: r["width"] == 256 and abs(r["mult"] - 1) < 1e-6),
                                    (r2, "s", "recipe 2", lambda r: abs(r["lr"] - 1e-2) < 1e-12)):
            pts = sorted({(r["depth"], round(r["eta_lambda_T"], 4)) for r in rows if r["alpha"] == a and cond(r)})
            if pts:
                ax.plot(*zip(*pts), ls, marker=mk, ms=3.5, color=ts.ALPHA_COLOR[a],
                        label=f"{lab}, $\\alpha = {'1/2' if a == 0.5 else '1'}$")
    ax.axhline(0.5 / 0.1407, color=ts.MUTED, lw=0.8)
    ax.text(4.2, 0.5 / 0.1407 * 1.1, "CompleteP's $\\tau = 0.14$", color=ts.MUTED, fontsize=6.5)
    ax.set(xscale="log", yscale="log", xlabel="depth $L$", ylabel=r"$\eta\lambda T$ of the hidden matrices",
           title="Decay strength at the centre LR")
    ax.legend(fontsize=6)
    ax = axes[2]
    for a in (0.5, 1.0):
        for rows, mk, cond in ((r1, "o", lambda r: r["width"] == 256 and abs(r["mult"] - 1) < 1e-6 and r["stage"] in ("stage_a", "stage_a_ext")),
                               (r2, "s", lambda r: abs(r["lr"] - 1e-2) < 1e-12)):
            by = {}
            for r in rows:
                if r["alpha"] == a and cond(r):
                    by.setdefault(r["depth"], []).append(r)
            L = sorted(by)
            if not L:
                continue
            ax.plot(L, [np.median([r["measured"] for r in by[d]]) for d in L], mk, color=ts.ALPHA_COLOR[a], ms=4.5)
            ax.plot(L, [np.median([r["rel"] for r in by[d]]) for d in L], "-", color=ts.ALPHA_COLOR[a], lw=1.2, alpha=0.7)
    ax.set(xscale="log", yscale="log", xlabel="depth $L$", ylabel=r"$\|W_T-W_0\|/\|W_0\|$ (hidden)",
           title="Against depth (circles recipe 1, squares recipe 2; lines: model)")
    for ax in axes[1:]:
        ax.set_xticks([2, 4, 8, 16, 32, 64], ["2", "4", "8", "16", "32", "64"])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"wd_recipes.{ext}")
    (OUT / "wd_recipes.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
