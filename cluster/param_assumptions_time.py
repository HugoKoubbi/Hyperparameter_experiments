"""When during a run do the per-step scaling rules of muP / depth-muP hold? From the run-time monitor (A100 stages).

muP and depth-muP set the size of one Adam step of a hidden matrix, eta_h = eta m_N^-1 m_L^(alpha-1), relative to
an initialization of rms sigma_0 ~ m_N^-1/2. While the weights are dominated by that initialization, the per-step
relative update (mon/<g>/upd_ratio = |dW| / |W|) and the weight rms scale as
    depth:  upd_ratio ~ L^(alpha - 1),  rms(W) ~ L^0            width:  upd_ratio ~ W^-1/2,  rms(W) ~ W^-1/2
(Frobenius; the spectral version of the muP condition is Theta(1) only for the aligned, low-rank part of the step).
Once the accumulated updates dominate (rms(W) ~ c eta_h sqrt(sum lr^2), or the decay equilibrium
sqrt(eta_h / 2 lambda_h)), rms(W) ~ eta_h-like and the exponents move: depth rms ~ L^(alpha-1)/2..., width ~ W^-1.
This script fits the exponents in four windows of training and the fraction of rms(W)^2 that is still the init,
p^2 sigma_0^2 / rms(W)^2 (p = the decay factor so far).

  .venv/bin/python cluster/param_assumptions_time.py  -> results/param_assumptions/time.json, time.png
"""

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cluster"))
import transfer_style as ts  # noqa: E402

OUT = ROOT / "results" / "param_assumptions"
WINDOWS = ((0.03, 0.08), (0.10, 0.20), (0.35, 0.65), (0.85, 0.95))
WNAMES = ("3-8% (warmup)", "10-20%", "35-65%", "85-95%")
KINDS = ("attn_qkv", "attn_out", "mlp_in", "mlp_out")


def load(d: Path):
    import wd_shrinkage as ws
    from depthlab.optim import lr_scale
    from depthlab.parameterization import scaling_for

    try:
        if json.loads((d / "status.json").read_text()).get("status") != "completed":
            return None
    except (OSError, ValueError):
        return None
    mon = [json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines() if l.startswith('{"event": "monitor"')]
    if not mon:
        return None
    cfg = ws.load_cfg(d)
    raw = json.loads((d / "config.json").read_text())["config"]
    r = scaling_for(cfg).rules["hidden_matrix"]
    T = cfg.total_steps
    sc = np.array([lr_scale(s * cfg.global_batch_tokens, cfg) for s in range(T + 1)])
    eta = cfg.optim.lr * r.lr_mult * sc
    p = np.concatenate([[1.0], np.cumprod(1 - eta[:-1] * r.weight_decay)])
    st = np.array([m["step"] for m in mon])
    upd = np.exp(np.mean([np.log([m[f"mon/{g}/upd_ratio"] for m in mon]) for g in KINDS], axis=0))
    w = np.exp(np.mean([np.log([m[f"mon/{g}/w_rms"] for m in mon]) for g in KINDS], axis=0))
    init_share = (p[st] * r.init_std) ** 2 / w ** 2
    out = {"stage": d.parent.name, "alpha": raw["param"]["alpha"], "L": raw["model"]["depth"], "W": raw["model"]["d_model"],
           "lr": raw["optim"]["lr"], "wd": raw["optim"]["weight_decay"], "rule": raw["param"]["depth_weight_decay"],
           "seed": raw["train"]["seed"], "qk": raw["model"]["qk_norm"], "eps": raw["optim"]["eps"]}
    for k, (a, b) in enumerate(WINDOWS):
        m = (st >= a * T) & (st <= b * T)
        out[k] = {"upd_per_lr": float(np.exp(np.mean(np.log(upd[m] / sc[st[m]])))), "w": float(np.exp(np.mean(np.log(w[m])))),
                  "init_share": float(np.mean(init_share[m]))}
    return out


def slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    recs = [r for d in sorted((ROOT / "runs" / "seed_xfer").glob("*/*")) if (r := load(d))]
    recs = [r for r in recs if not r["qk"] and r["eps"] == 1e-8]
    res = {"windows": WNAMES, "depth": [], "width": []}
    # depth: A100 depth arms, seed 0, every LR with >= 3 depths
    arms = defaultdict(dict)
    for r in recs:
        if r["stage"] in ("sx_epsqk", "sx_wd") and r["seed"] == 0:
            arms[(r["alpha"], r["rule"], r["wd"], round(r["lr"], 5))][r["L"]] = r
    for (a, rule, wd, lr), rs in sorted(arms.items()):
        Ls = sorted(rs)
        if len(Ls) < 3:
            continue
        row = {"alpha": a, "rule": rule, "lambda": wd, "eta": lr, "depths": Ls,
               "predicted_upd": a - 1, "predicted_w": 0.0, "windows": []}
        for k in range(len(WINDOWS)):
            row["windows"].append({"p_upd": slope(Ls, [rs[L][k]["upd_per_lr"] for L in Ls]),
                                   "p_w": slope(Ls, [rs[L][k]["w"] for L in Ls]),
                                   "init_share": [rs[L][k]["init_share"] for L in Ls]})
        res["depth"].append(row)
    # width: sx_w0 per (alpha, L, lr), seeds averaged
    cells = defaultdict(lambda: defaultdict(list))
    for r in recs:
        if r["stage"] == "sx_w0":
            cells[(r["alpha"], r["L"], round(r["lr"], 6))][r["W"]].append(r)
    for (a, L, lr), byw in sorted(cells.items()):
        Ws = sorted(byw)
        if len(Ws) < 3:
            continue
        row = {"alpha": a, "L": L, "eta": lr, "widths": Ws, "predicted_upd": -0.5, "predicted_w": -0.5, "windows": []}
        for k in range(len(WINDOWS)):
            u = [np.exp(np.mean([np.log(r[k]["upd_per_lr"]) for r in byw[W]])) for W in Ws]
            w = [np.exp(np.mean([np.log(r[k]["w"]) for r in byw[W]])) for W in Ws]
            row["windows"].append({"p_upd": slope(Ws, u), "p_w": slope(Ws, w),
                                   "init_share": [float(np.mean([r[k]["init_share"] for r in byw[W]])) for W in Ws]})
        res["width"].append(row)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "time.json").write_text(json.dumps(res, indent=1) + "\n")

    ts.apply_rc()
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    x = np.arange(len(WINDOWS))
    for row in res["depth"]:
        if row["eta"] != 0.01:
            continue
        lab = f"$\\alpha$={'1/2' if row['alpha'] == 0.5 else '1'} {row['rule']}" + (
            f", $\\lambda$ {row['lambda']:g}" if row["lambda"] != 0.1 else "")
        col = ts.ALPHA_COLOR[row["alpha"]]
        ls = {"relative": "-", "coupled": "--", "independent": ":"}[row["rule"]]
        ax[0].plot(x, [w["p_upd"] for w in row["windows"]], ls, marker="o", ms=3, color=col, lw=1.2,
                   alpha=1 if row["lambda"] == 0.1 else 0.5, label=lab)
    for a in (0.5, 1.0):
        ax[0].axhline(a - 1, color=ts.ALPHA_COLOR[a], lw=0.6, ls=(0, (1, 2)))
    for row in res["width"]:
        if abs(row["eta"] - 0.01) > 1e-9:
            continue
        col = ts.ALPHA_COLOR[row["alpha"]]
        ls = "-" if row["L"] == 8 else "--"
        lab = f"$\\alpha$={'1/2' if row['alpha'] == 0.5 else '1'} L{row['L']}"
        ax[1].plot(x, [w["p_upd"] for w in row["windows"]], ls, marker="o", ms=3, color=col, lw=1.2, label=lab + " update")
        ax[1].plot(x, [w["p_w"] for w in row["windows"]], ls, marker="s", ms=3, color=col, lw=0.8, alpha=0.5,
                   label=lab + " rms(W)")
    ax[1].axhline(-0.5, color=ts.INK, lw=0.6, ls=(0, (1, 2)))
    ax[1].axhline(-1.0, color=ts.MUTED, lw=0.6, ls=(0, (1, 2)))
    for row in res["depth"]:
        if row["eta"] != 0.01 or row["lambda"] != 0.1:
            continue
        col = ts.ALPHA_COLOR[row["alpha"]]
        ls = {"relative": "-", "coupled": "--", "independent": ":"}[row["rule"]]
        for j, L in enumerate(row["depths"]):
            if L not in (8, 64):
                continue
            ax[2].plot(x, [w["init_share"][j] for w in row["windows"]], ls, marker="o" if L == 8 else "^", ms=3,
                       color=col, lw=1.0, label=f"$\\alpha$={'1/2' if row['alpha'] == 0.5 else '1'} {row['rule']} L{L}")
    for a, (t, yl) in zip(ax, (("Depth exponent of the per-step update (dotted: $\\alpha-1$)", "exponent in $L$"),
                               ("Width exponents (sx_w0; dotted: $-1/2$ init regime, $-1$)", "exponent in width"),
                               ("Share of rms$(W)^2$ still the initialization", "$p^2\\sigma_0^2/$rms$(W)^2$"))):
        a.set_xticks(x, WNAMES, fontsize=7)
        a.set_title(t, fontsize=8.5)
        a.set_ylabel(yl)
        a.legend(fontsize=5.6)
    ax[2].set_yscale("log")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"time.{ext}")
    for row in res["depth"]:
        print(f"depth a={row['alpha']:g} {row['rule']:11s} lam={row['lambda']:g} eta={row['eta']:.4g}: p_upd "
              + " ".join(f"{w['p_upd']:+.2f}" for w in row["windows"]) + f" (pred {row['predicted_upd']:+.1f}) | p_w "
              + " ".join(f"{w['p_w']:+.2f}" for w in row["windows"]) + " | init share L-min/L-max "
              + " ".join(f"{w['init_share'][0]:.2f}/{w['init_share'][-1]:.2f}" for w in row["windows"]))
    for row in res["width"]:
        print(f"width a={row['alpha']:g} L{row['L']} eta={row['eta']:.4g}: p_upd "
              + " ".join(f"{w['p_upd']:+.2f}" for w in row["windows"]) + " | p_w "
              + " ".join(f"{w['p_w']:+.2f}" for w in row["windows"]) + " | init share W128/W1024 "
              + " ".join(f"{w['init_share'][0]:.2f}/{w['init_share'][-1]:.2f}" for w in row["windows"]))


if __name__ == "__main__":
    main()
