"""Gradient norm at the weight-decay equilibrium against depth, compared with the rule that follows from Kosson et al.

Theory (Kosson et al., arXiv:2510.19093, Section 2.3 and Appendix D; van Laarhoven 2017). AdamW drives the rms of a
decayed tensor to an equilibrium w_eq = c * sqrt(eta_h / (2 lambda_h)) (c = rms of Adam's walk, 0.92 measured in
cluster/wd_shrinkage.py). The paper states no gradient law; the one that follows assumes scale invariance (a norm after
the weight): the gradient is orthogonal to W and ||g|| = ||g~|| / ||W||, with g~ the gradient with respect to the
direction of W, set by the function only. With depth-muP's per-block sensitivity ||g~_l|| ~ m_L^-alpha and L blocks,
the group's Frobenius norm at equilibrium is
    G_eq  ~  sqrt(L) m_L^-alpha sqrt(lambda_h / eta_h)  ~  L^p,
    p = 1/2 - alpha + (1/2) dlog(lambda_h / eta_h) / dlog L:
        relative rule (ours) 1/2 - alpha        (alpha 1/2: 0,    alpha 1: -1/2)
        coupled (CompleteP)  (1 - alpha)/2 + 1/2 - alpha   (alpha 1/2: +1/4)
        independent (Kosson) 1 - alpha + 1/2 - alpha       (alpha 1/2: +1/2)
and at fixed depth G ~ eta^-1/2 lambda^+1/2 and dlog G = -dlog w (the two halves of the argument, tested separately).

Measured on every completed recipe-2 run with logged metrics:
  total gradient norm (every 10 steps): xfer100m_w512 (P4 depths 2-12, A6000 8-64), sx_depth_* (seeds), sx_epsqk,
  sx_wd (A100, depths 8-64);
  per-module grad_norm and w_rms (every 50 steps): the A100 stages sx_epsqk (base arms, relative rule, lambda 0.1)
  and sx_wd (coupled and independent rules at alpha 1/2; lambda 0.25 at both alpha).
"Equilibrium value" = geometric mean over the window [0.35, 0.65] T. The schedule is warmup then linear decay to 0
(no constant phase), so this is a quasi-static value; the walk model below uses the exact schedule.

  .venv/bin/python cluster/grad_norm_equilibrium.py   # -> results/grad_norm_equilibrium/{summary.json, *.png, *.pdf}
"""

from __future__ import annotations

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

OUT = ROOT / "results" / "grad_norm_equilibrium"
WINDOW = (0.35, 0.65)
WALK_C = 0.92  # rms(U) * sqrt((1 + beta1) / (1 - beta1)), measured (cluster/wd_shrinkage.py)
KINDS = ("attn_qkv", "attn_out", "mlp_in", "mlp_out")
A100_STAGES = ("sx_epsqk", "sx_wd")


def kosson_p(alpha: float, rule: str) -> float:
    k = {"relative": 0.0, "coupled": (1 - alpha) / 2, "independent": 1 - alpha}[rule]
    return 0.5 - alpha + k


# ---------------------------------------------------------------------------------------------------- loading
def load() -> list[dict]:
    rows = []
    dirs = sorted((ROOT / "runs" / "hp_transfer" / "xfer100m_w512").glob("*")) + \
        sorted((ROOT / "runs" / "seed_xfer").glob("*/*"))
    for d in dirs:
        try:
            if json.loads((d / "status.json").read_text()).get("status") != "completed":
                continue
            c = json.loads((d / "config.json").read_text())["config"]
        except (OSError, ValueError):
            continue
        tr, mon = [], []
        for line in (d / "metrics.jsonl").read_text().splitlines():
            if line.startswith('{"event": "train"'):
                r = json.loads(line)
                tr.append((r["step"], r["grad_norm"], r["lr_scale"]))
            elif line.startswith('{"event": "monitor"'):
                mon.append(json.loads(line))
        tr = np.array(tr, float)
        T = int(tr[-1, 0])
        m = (tr[:, 0] >= WINDOW[0] * T) & (tr[:, 0] <= WINDOW[1] * T)
        row = {"dir": str(d.relative_to(ROOT)), "stage": d.parent.name, "gpu": d.name.split("_")[0],
               "alpha": c["param"]["alpha"], "L": c["model"]["depth"], "W": c["model"]["d_model"],
               "lr": c["optim"]["lr"], "wd": c["optim"]["weight_decay"], "rule": c["param"]["depth_weight_decay"],
               "seed": c["train"]["seed"], "eps": c["optim"]["eps"], "qk": c["model"]["qk_norm"], "T": T,
               "G": float(np.exp(np.log(tr[m, 1]).mean())), "trace": tr}
        if mon:
            win = [r for r in mon if WINDOW[0] * T <= r["step"] <= WINDOW[1] * T]
            row["mon"] = {k: float(np.exp(np.mean([math.log(r[k]) for r in win])))
                          for k in win[0] if k.startswith("mon/") and k.endswith(("grad_norm", "w_rms"))}
            row["mon"]["mon/hidden/w_rms"] = float(np.exp(np.mean([math.log(row["mon"][f"mon/{k}/w_rms"])
                                                                   for k in KINDS])))
            row["monitor_trace"] = mon
        rows.append(row)
    return rows


def walk_w_rms(row: dict) -> dict:
    """Zero-parameter model at the window centre: rms(W)^2 = p^2 sigma0^2 + (c * walk)^2, and Kosson's quasi-static
    equilibrium c * sqrt(eta_h(t) / 2 lambda_h)."""
    import wd_shrinkage as ws

    cfg = ws.load_cfg(ROOT / row["dir"])
    K = int(round(0.5 * (WINDOW[0] + WINDOW[1]) * cfg.total_steps))
    s = ws.schedule(cfg, K)["hidden_matrix"]
    from depthlab.optim import lr_scale
    from depthlab.parameterization import scaling_for

    r = scaling_for(cfg).rules["hidden_matrix"]
    eta_t = cfg.optim.lr * r.lr_mult * lr_scale(K * cfg.global_batch_tokens, cfg)
    return {"walk": s["sigma0"] * math.sqrt(s["p"] ** 2 + (WALK_C * s["walk"]) ** 2),
            "eq": WALK_C * math.sqrt(eta_t / (2 * s["lambda"])), "S": s["S"]}


# ---------------------------------------------------------------------------------------------------- fits
def slope(x, y) -> tuple[float, float]:
    x, y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    p = np.polyfit(x, y, 1)
    if len(x) < 3:
        return float(p[0]), float("nan")
    res = y - np.polyval(p, x)
    return float(p[0]), float(math.sqrt(res @ res / (len(x) - 2) / ((x - x.mean()) @ (x - x.mean()))))


def a100_arms(rows) -> dict:
    arms = defaultdict(dict)
    for r in rows:
        if r["stage"] in A100_STAGES and "mon" in r and r["eps"] == 1e-8 and not r["qk"] and r["seed"] == 0:
            arms[(r["alpha"], r["rule"], r["wd"], round(r["lr"], 5))][r["L"]] = r
    return {k: v for k, v in arms.items() if len(v) >= 3}


def depth_table(arms) -> list[dict]:
    out = []
    for (a, rule, wd, lr), rs in sorted(arms.items()):
        Ls = sorted(rs)
        rec = {"alpha": a, "rule": rule, "lambda": wd, "eta": lr, "depths": Ls,
               "kosson_p": kosson_p(a, rule), "mup_p_Gw": 0.5 - a}
        for g in (*KINDS, "hidden", "embedding", "readout"):
            G = [rs[L]["mon"][f"mon/{g}/grad_norm"] for L in Ls]
            w = [rs[L]["mon"][f"mon/{g}/w_rms"] for L in Ls]
            rec[g] = {"G": G, "w_rms": w, "p_G": slope(Ls, G)[0], "p_w": slope(Ls, w)[0],
                      "p_Gw": slope(Ls, np.multiply(G, w))[0]}
        rec["total"] = {"G": [rs[L]["G"] for L in Ls], "p_G": slope(Ls, [rs[L]["G"] for L in Ls])[0]}
        models = [walk_w_rms(rs[L]) for L in Ls]
        rec["hidden"]["w_walk_model"] = [m["walk"] for m in models]
        rec["hidden"]["w_kosson_eq"] = [m["eq"] for m in models]
        rec["hidden"]["S_hidden_window"] = [m["S"] for m in models]
        rec["hidden"]["p_w_walk_model"] = slope(Ls, rec["hidden"]["w_walk_model"])[0]
        rec["hidden"]["p_w_kosson_eq"] = slope(Ls, rec["hidden"]["w_kosson_eq"])[0]
        out.append(rec)
    return out


def fixed_depth_pairs(arms) -> list[dict]:
    """Same depth, same eta, one decay setting changed (rule or lambda): dlog G against dlog w, per group."""
    out = []
    for (a, rule, wd, lr), rs in arms.items():
        if (rule, wd) == ("relative", 0.1):
            continue
        ref = arms.get((a, "relative", 0.1, lr))
        if ref is None:
            continue
        for L, r in rs.items():
            if L not in ref:
                continue
            for g in (*KINDS, "embedding", "readout"):
                dG = math.log(r["mon"][f"mon/{g}/grad_norm"] / ref[L]["mon"][f"mon/{g}/grad_norm"])
                dw = math.log(r["mon"][f"mon/{g}/w_rms"] / ref[L]["mon"][f"mon/{g}/w_rms"])
                out.append({"alpha": a, "change": f"{rule}, lambda {wd:g}", "L": L, "eta": lr, "group": g,
                            "dlogG": dG, "dlogw": dw})
    return out


def total_series(rows) -> dict:
    """Total gradient norm: depth exponent at fixed eta (per GPU series), LR exponent at fixed depth."""
    base = [r for r in rows if r["rule"] == "relative" and r["wd"] == 0.1 and r["W"] == 512 and r["eps"] == 1e-8
            and not r["qk"] and r["stage"] in ("xfer100m_w512", "sx_depth_cm", "sx_depth_cm_deep", "sx_depth_p4",
                                                "sx_epsqk")]
    byd = defaultdict(list)
    for r in base:
        byd[(r["alpha"], r["gpu"], round(r["lr"], 6), r["L"])].append(r["G"])
    depth, lr = defaultdict(list), defaultdict(list)
    for (a, gpu, eta, L), g in byd.items():
        G = float(np.exp(np.mean(np.log(g))))
        depth[(a, gpu, eta)].append((L, G, len(g)))
        lr[(a, gpu, L)].append((eta, G))
    dep = []
    for (a, gpu, eta), v in sorted(depth.items()):
        v = sorted(v)
        if len(v) >= 3:
            dep.append({"alpha": a, "gpu": gpu, "eta": eta, "depths": [x[0] for x in v], "G": [x[1] for x in v],
                        "n_runs": [x[2] for x in v], "p": slope([x[0] for x in v], [x[1] for x in v])})
    lrs = []
    for (a, gpu, L), v in sorted(lr.items()):
        v = sorted(x for x in v if 3.4e-3 < x[0] < 2.9e-2)  # below every stability edge
        if len(v) >= 5:
            lrs.append({"alpha": a, "gpu": gpu, "L": L, "eta": [x[0] for x in v], "G": [x[1] for x in v],
                        "q": slope([x[0] for x in v], [x[1] for x in v])})
    return {"depth": dep, "lr": lrs}


def lambda_exponents(arms) -> list[dict]:
    out = []
    for (a, rule, wd, lr), rs in sorted(arms.items()):
        if (rule, wd) != ("relative", 0.25):
            continue
        ref = arms[(a, "relative", 0.1, lr)]
        for L in sorted(rs):
            e = {g: math.log(rs[L]["mon"][f"mon/{g}/grad_norm"] / ref[L]["mon"][f"mon/{g}/grad_norm"]) / math.log(2.5)
                 for g in ("hidden", "embedding", "readout")}
            e["total"] = math.log(rs[L]["G"] / ref[L]["G"]) / math.log(2.5)
            e["hidden_w"] = math.log(rs[L]["mon"]["mon/hidden/w_rms"] / ref[L]["mon"]["mon/hidden/w_rms"]) / math.log(2.5)
            out.append({"alpha": a, "eta": lr, "L": L, **e})
    return out


# ---------------------------------------------------------------------------------------------------- figure
ARM_STYLE = {  # (alpha, rule, lambda) -> colour, marker, label
    (0.5, "relative", 0.1): ("#2a78d6", "o", r"$\alpha=1/2$ relative"),
    (0.5, "coupled", 0.1): ("#7a5bd0", "s", r"$\alpha=1/2$ coupled"),
    (0.5, "independent", 0.1): ("#c8413c", "D", r"$\alpha=1/2$ independent"),
    (0.5, "relative", 0.25): ("#8fb7ec", "v", r"$\alpha=1/2$ relative, $\lambda$ 0.25"),
    (1.0, "relative", 0.1): ("#1baf7a", "o", r"$\alpha=1$"),
    (1.0, "relative", 0.25): ("#86d8b6", "v", r"$\alpha=1$, $\lambda$ 0.25"),
}


def figure(table, pairs, tot, plt) -> None:
    fig, ax = plt.subplots(2, 3, figsize=(13.5, 7.4))
    eta0 = 0.01
    for rec in table:
        if rec["eta"] != eta0:
            continue
        col, mk, lab = ARM_STYLE[(rec["alpha"], rec["rule"], rec["lambda"])]
        Ls = np.array(rec["depths"], float)
        h = rec["hidden"]
        # (a) hidden G with Kosson's slope anchored at the first depth
        ax[0, 0].plot(Ls, h["G"], "-", marker=mk, ms=4, color=col, lw=1.2,
                      label=f"{lab}: {h['p_G']:+.2f} (Kosson {rec['kosson_p']:+.2f})")
        ax[0, 0].plot(Ls, h["G"][0] * (Ls / Ls[0]) ** rec["kosson_p"], "--", color=col, lw=0.8, alpha=0.7)
        # (b) hidden w_rms, measured and the walk model
        ax[0, 1].plot(Ls, h["w_rms"], "-", marker=mk, ms=4, color=col, lw=1.2,
                      label=f"{lab}: {h['p_w']:+.2f} (walk {h['p_w_walk_model']:+.2f}, eq. {h['p_w_kosson_eq']:+.2f})")
        ax[0, 1].plot(Ls, h["w_walk_model"], ":", marker=mk, ms=3, mfc="none", color=col, lw=0.9)
        # (c) angular gradient G * w per hidden kind, averaged in log
        gw = np.exp(np.mean([np.log(np.multiply(rec[k]["G"], rec[k]["w_rms"])) for k in KINDS], axis=0))
        ax[0, 2].plot(Ls, gw, "-", marker=mk, ms=4, color=col, lw=1.2,
                      label=f"{lab}: {slope(Ls, gw)[0]:+.2f} (muP {rec['mup_p_Gw']:+.2f})")
    for p, txt in ((0.0, r"$L^0$"), (-0.5, r"$L^{-1/2}$")):
        Ls = np.array([8, 64.0])
        ax[0, 2].plot(Ls, 2.2e-3 * (Ls / 8) ** p, color=ts.MUTED, lw=0.7, ls=(0, (1, 2)))
        ax[0, 2].text(66, 2.2e-3 * 8 ** p, txt, color=ts.MUTED, fontsize=7, va="center")
    # (d) fixed depth: dlog G against dlog w
    cmap = {"coupled, lambda 0.1": "#7a5bd0", "independent, lambda 0.1": "#c8413c", "relative, lambda 0.25": "#1f8a5c"}
    for ch, col in cmap.items():
        pts = [(p["dlogw"], p["dlogG"]) for p in pairs if p["change"] == ch]
        if pts:
            x, y = zip(*pts)
            ax[1, 0].scatter(x, y, s=9, color=col, alpha=0.75, lw=0,
                             label=ch.replace("lambda", r"$\lambda$") + f" ({len(pts)} pairs)")
    allp = np.array([(p["dlogw"], p["dlogG"]) for p in pairs])
    xs = np.linspace(allp[:, 0].min() - 0.05, allp[:, 0].max() + 0.05, 2)
    fit = np.polyfit(allp[:, 0], allp[:, 1], 1)
    ax[1, 0].plot(xs, -xs, color=ts.INK, lw=0.9, label=r"Kosson: $\Delta\log G = -\Delta\log w$")
    ax[1, 0].plot(xs, np.polyval(fit, xs), "--", color=ts.MUTED, lw=0.9, label=f"fit: slope {fit[0]:.2f}")
    ax[1, 0].axhline(0, color=ts.MUTED, lw=0.4)
    ax[1, 0].axvline(0, color=ts.MUTED, lw=0.4)
    # (e) total G against eta (A6000), with eta^-1/2
    dcol = dict(zip((8, 16, 32, 64), ts.size_colors(4)))
    for s in tot["lr"]:
        if s["gpu"] == "a6000" and s["L"] in dcol:
            ls = "--" if s["alpha"] == 0.5 else "-"
            ax[1, 1].plot(s["eta"], s["G"], ls, marker="o", ms=3, color=dcol[s["L"]], lw=1.1,
                          label=f"$L={s['L']}$, $\\alpha={'1/2' if s['alpha'] == 0.5 else '1'}$: {s['q'][0]:+.2f}")
    e = np.array([3.5e-3, 2.83e-2])
    ax[1, 1].plot(e, 0.18 * (e / 1e-2) ** -0.5, color=ts.INK, lw=0.8, ls=(0, (1, 2)), label=r"Kosson $\eta^{-1/2}$")
    # (f) total G against depth (P4 + A6000), several eta
    ecol = dict(zip((5e-3, 1e-2, 2e-2), ts.size_colors(3)))
    for s in tot["depth"]:
        e0 = next((k for k in ecol if abs(k - s["eta"]) < 1e-9), None)
        if e0 is None or s["gpu"] == "a100":
            continue
        ls = "--" if s["alpha"] == 0.5 else "-"
        mk = "s" if s["gpu"] == "p4" else "o"
        ax[1, 2].plot(s["depths"], s["G"], ls, marker=mk, ms=3, color=ecol[e0], lw=1.1,
                      label=(f"$\\eta={e0:g}$, $\\alpha={'1/2' if s['alpha'] == 0.5 else '1'}$ {s['gpu'].upper()}: "
                             f"{s['p'][0]:+.2f}"))
    titles = [("Hidden gradient norm against depth ($\\eta_{base}=10^{-2}$)", "depth $L$", "$G_\\mathrm{hidden}$"),
              ("Hidden weight rms: measured (solid), walk model (dotted)", "depth $L$", "rms$(W)$, hidden"),
              ("Angular gradient $G\\cdot$rms$(W)$, mean of the 4 kinds", "depth $L$", "$G\\cdot w$"),
              ("Same depth and LR, one decay setting changed", r"$\Delta\log$ rms$(W)$ vs. relative, $\lambda$ 0.1",
               r"$\Delta\log G$"),
              ("Total gradient norm against the LR (A6000)", r"learning rate $\eta_{base}$", "total $G$"),
              ("Total gradient norm against depth", "depth $L$", "total $G$")]
    for a, (t, xl, yl) in zip(ax.flat, titles):
        a.set_title(t)
        a.set_xlabel(xl)
        a.set_ylabel(yl)
        if a is not ax[1, 2]:
            a.legend(fontsize=5.8, loc="best")
    for a in (ax[0, 0], ax[0, 1], ax[0, 2], ax[1, 2]):
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xticks((2, 4, 8, 16, 32, 64), ["2", "4", "8", "16", "32", "64"])
        a.minorticks_off()
    for a in ax[0]:
        a.set_xlim(7, 80)
    ax[1, 2].set_ylim(0.045, 0.42)
    ax[1, 2].legend(fontsize=5.4, loc="lower left", ncol=2)
    ax[1, 1].set_xscale("log")
    ax[1, 1].set_yscale("log")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"grad_norm_equilibrium.{ext}")
    plt.close(fig)


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    rows = load()
    arms = a100_arms(rows)
    table = depth_table(arms)
    pairs = fixed_depth_pairs(arms)
    tot = total_series(rows)
    lam = lambda_exponents(arms)
    allp = np.array([(p["dlogw"], p["dlogG"]) for p in pairs])
    hid = np.array([(p["dlogw"], p["dlogG"]) for p in pairs if p["group"] in KINDS])
    summary = {"window": WINDOW, "n_runs": len(rows), "depth_table": table,
               "fixed_depth_slope_all": float(np.polyfit(allp[:, 0], allp[:, 1], 1)[0]),
               "fixed_depth_slope_hidden": float(np.polyfit(hid[:, 0], hid[:, 1], 1)[0]),
               "fixed_depth_pairs": pairs, "lambda_exponents": lam, "total": tot}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    ts.apply_rc()
    figure(table, pairs, tot, plt)
    print(f"{len(rows)} runs; fixed-depth slope dlogG/dlogw: all {summary['fixed_depth_slope_all']:.2f}, "
          f"hidden {summary['fixed_depth_slope_hidden']:.2f}")
    for rec in table:
        h = rec["hidden"]
        print(f"a={rec['alpha']:g} {rec['rule']:11s} lam={rec['lambda']:g} eta={rec['eta']:.4g}: "
              f"p_G hidden {h['p_G']:+.2f} (Kosson {rec['kosson_p']:+.2f}) total {rec['total']['p_G']:+.2f} | "
              f"p_w {h['p_w']:+.2f} walk {h['p_w_walk_model']:+.2f} eq {h['p_w_kosson_eq']:+.2f} | "
              f"w/walk {np.mean(np.divide(h['w_rms'], h['w_walk_model'])):.2f} | "
              f"S {h['S_hidden_window'][0]:.2f}..{h['S_hidden_window'][-1]:.2f}")
    for s in tot["lr"]:
        print(f"eta exponent a={s['alpha']:g} {s['gpu']} L{s['L']}: {s['q'][0]:+.2f}")


if __name__ == "__main__":
    main()
