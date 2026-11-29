"""The weight-decay equilibrium measured directly: weight rms and per-step update ratio against Kosson et al.

Kosson et al. (arXiv:2510.19093, Section 2.3, Eq. 3; Appendix D) for AdamW with unit-rms, uncorrelated, orthogonal steps:
    rms(W)_eq = sqrt(eta / 2 lambda),        ||Delta W|| / ||W||  ->  sqrt(2 eta lambda),
reached after about 1 / (2 eta lambda) steps. With Adam's momentum the steps are small (rms(U) = 0.21, noise-dominated)
but correlated over (1 + beta1)/(1 - beta1) = 19 steps, so the walk diffuses like steps of c = 0.21 sqrt(19) = 0.92:
    rms(W)_eq = c sqrt(eta / 2 lambda),      ||Delta W|| / ||W|| = rms(U) eta / rms(W)  ->  (rms(U) / c) sqrt(2 eta lambda).

Measured from the run-time monitor (mon/<group>/{w_rms, upd_ratio}, every 50 steps) of every A100 run that logs it:
sx_epsqk (base arms: relative depth rule, lambda 0.1; also eps/QK-norm variants, kept apart), sx_wd (coupled and
independent rules at alpha 1/2, lambda 0.25 at both alpha), sx_w0 (widths 128-1024 at depths 4 and 8). Per group:
  R_w(t)  = rms(W) / sqrt(eta_t / 2 lambda)       1 at Kosson's equilibrium (c at ours)
  R_u(t)  = upd_ratio / sqrt(2 eta_t lambda)      1 at Kosson's, rms(U)/c = 0.23 at ours
  rms(U)  = upd_ratio * rms(W) / eta_t            Adam's per-step update size
  c       effective step from the norm balance, integrated over a window:
            w^2(t1) - w^2(t0) = sum_t [ -(2 eta_t lambda - eta_t^2 lambda^2) w_t^2 + c^2 eta_t^2 ]
          c = 1: Kosson's assumptions; c = 0.92: the measured random walk; c > 1: updates with a component along W.
  x(t)    = sum_{s<t} eta_s lambda: equilibration number (the equilibrium is approached once x is of order 1).
The schedule is warmup then linear decay to 0, so the target sqrt(eta_t / 2 lambda) moves; "window" = [0.35, 0.65] T.

  .venv/bin/python cluster/weight_equilibrium.py     # -> results/weight_equilibrium/{summary.json, *.png, *.pdf}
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

OUT = ROOT / "results" / "weight_equilibrium"
WINDOW = (0.35, 0.65)
C_WALK, RMS_U = 0.92, 0.21
GROUPS = {"attn_qkv": "hidden_matrix", "attn_out": "hidden_matrix", "mlp_in": "hidden_matrix",
          "mlp_out": "hidden_matrix", "embedding": "embedding", "readout": "readout"}
KINDS = ("attn_qkv", "attn_out", "mlp_in", "mlp_out")
BALANCE_WINDOWS = ((0.15, 0.35), (0.35, 0.65), (0.65, 0.85))


def kosson_depth_exponent(alpha: float, rule: str) -> float:
    """Depth exponent of sqrt(eta_h lambda_h) (the equilibrium update ratio) under depth-muP's eta_h ~ m_L^(alpha-1)."""
    lam = {"relative": alpha - 1, "coupled": 0.0, "independent": 1 - alpha}[rule]
    return 0.5 * ((alpha - 1) + lam)


def measure(d: Path) -> dict | None:
    import wd_shrinkage as ws
    from depthlab.optim import lr_scale
    from depthlab.parameterization import scaling_for

    try:
        if json.loads((d / "status.json").read_text()).get("status") != "completed":
            return None
    except (OSError, ValueError):
        return None
    mon = [json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines()
           if l.startswith('{"event": "monitor"')]
    if not mon:
        return None
    cfg = ws.load_cfg(d)
    raw = json.loads((d / "config.json").read_text())["config"]
    rules = scaling_for(cfg).rules
    T = cfg.total_steps
    ls = np.array([lr_scale(s * cfg.global_batch_tokens, cfg) for s in range(T + 1)])
    st = np.array([m["step"] for m in mon])
    rec = {"dir": str(d.relative_to(ROOT)), "stage": d.parent.name, "alpha": raw["param"]["alpha"],
           "L": raw["model"]["depth"], "W": raw["model"]["d_model"], "lr": raw["optim"]["lr"],
           "wd": raw["optim"]["weight_decay"], "rule": raw["param"]["depth_weight_decay"], "seed": raw["train"]["seed"],
           "eps": raw["optim"]["eps"], "qk": raw["model"]["qk_norm"], "T": T, "steps": st.tolist(), "groups": {}}
    win = (st >= WINDOW[0] * T) & (st <= WINDOW[1] * T)
    for g, role in GROUPS.items():
        r = rules[role]
        eta = cfg.optim.lr * r.lr_mult * ls
        lam = r.weight_decay
        w = np.array([m[f"mon/{g}/w_rms"] for m in mon])
        u = np.array([m[f"mon/{g}/upd_ratio"] for m in mon])
        e = eta[st]
        R_w = w / np.sqrt(e / (2 * lam))
        R_u = u / np.sqrt(2 * e * lam)
        rms_u = u * w / e
        x = np.concatenate([[0.0], np.cumsum(eta[:-1] * lam)])[st]
        cs = []
        for a, b in BALANCE_WINDOWS:
            i, j = np.searchsorted(st, a * T), np.searchsorted(st, b * T)
            tt = np.arange(st[i], st[j])
            wt2 = np.interp(tt, st, w ** 2)
            et = eta[tt]
            c2 = (w[j] ** 2 - w[i] ** 2 + np.sum((2 * et * lam - (et * lam) ** 2) * wt2)) / np.sum(et ** 2)
            cs.append(math.sqrt(c2) if c2 > 0 else float("nan"))
        # zero-parameter walk at the window centre
        K = int(round(0.5 * T))
        sch = ws.schedule(cfg, K)[role]
        w_walk = sch["sigma0"] * math.sqrt(sch["p"] ** 2 + (C_WALK * sch["walk"]) ** 2)
        gm = lambda a: float(np.exp(np.mean(np.log(a[win]))))  # noqa: E731
        rec["groups"][g] = {
            "lambda": lam, "sigma0": r.init_std, "eta_peak": float(eta.max()),
            "w": gm(w), "upd": gm(u), "R_w": gm(R_w), "R_u": gm(R_u), "rms_u": gm(rms_u), "x_mid": float(x[win].mean()),
            "c": cs, "w_walk": w_walk, "upd_walk": RMS_U * float(eta[K]) / w_walk,
            "w_eq_kosson": math.sqrt(float(eta[K]) / (2 * lam)), "upd_eq_kosson": math.sqrt(2 * float(eta[K]) * lam),
            "trace": {"R_w": R_w.tolist(), "R_u": R_u.tolist(), "rms_u": rms_u.tolist(), "x": x.tolist()},
        }
    rec["groups"]["hidden"] = {k: float(np.exp(np.mean([math.log(rec["groups"][g][k]) for g in KINDS])))
                               for k in ("w", "upd", "R_w", "R_u", "rms_u", "w_walk", "upd_walk", "w_eq_kosson",
                                         "upd_eq_kosson", "x_mid")}
    return rec


def slope(x, y) -> float:
    return float(np.polyfit(np.log(np.asarray(x, float)), np.log(np.asarray(y, float)), 1)[0])


def depth_table(recs) -> list[dict]:
    arms = defaultdict(dict)
    for r in recs:
        if r["stage"] in ("sx_epsqk", "sx_wd") and r["eps"] == 1e-8 and not r["qk"] and r["seed"] == 0:
            arms[(r["alpha"], r["rule"], r["wd"], round(r["lr"], 5))][r["L"]] = r
    out = []
    for (a, rule, wd, lr), rs in sorted(arms.items()):
        Ls = sorted(rs)
        if len(Ls) < 3:
            continue
        h = [rs[L]["groups"]["hidden"] for L in Ls]
        out.append({"alpha": a, "rule": rule, "lambda": wd, "eta": lr, "depths": Ls,
                    "upd": [x["upd"] for x in h], "upd_walk": [x["upd_walk"] for x in h],
                    "upd_eq": [x["upd_eq_kosson"] for x in h], "w": [x["w"] for x in h],
                    "R_w": [x["R_w"] for x in h], "R_u": [x["R_u"] for x in h], "x_mid": [x["x_mid"] for x in h],
                    "p_upd": slope(Ls, [x["upd"] for x in h]), "p_upd_walk": slope(Ls, [x["upd_walk"] for x in h]),
                    "p_upd_kosson": kosson_depth_exponent(a, rule)})
    return out


def width_table(recs) -> list[dict]:
    cells = defaultdict(lambda: defaultdict(list))
    for r in recs:
        if r["stage"] == "sx_w0":
            cells[(r["alpha"], r["L"], round(r["lr"], 6))][r["W"]].append(r)
    out = []
    for (a, L, lr), byw in sorted(cells.items()):
        Ws = sorted(byw)
        if len(Ws) < 3:
            continue
        row = {"alpha": a, "L": L, "eta": lr, "widths": Ws}
        for g in ("hidden", "embedding", "readout"):
            upd = [float(np.exp(np.mean([math.log(r["groups"][g]["upd"]) for r in byw[W]]))) for W in Ws]
            w = [float(np.exp(np.mean([math.log(r["groups"][g]["w"]) for r in byw[W]]))) for W in Ws]
            row[g] = {"upd": upd, "w": w, "p_upd": slope(Ws, upd), "p_w": slope(Ws, w),
                      "R_u": [float(np.mean([r["groups"][g]["R_u"] for r in byw[W]])) for W in Ws]}
        out.append(row)
    return out


ARM_STYLE = {
    (0.5, "relative", 0.1): ("#2a78d6", "o", r"$\alpha$=1/2 relative"),
    (0.5, "coupled", 0.1): ("#7a5bd0", "s", r"$\alpha$=1/2 coupled"),
    (0.5, "independent", 0.1): ("#c8413c", "D", r"$\alpha$=1/2 independent"),
    (0.5, "relative", 0.25): ("#8fb7ec", "v", r"$\alpha$=1/2 relative, $\lambda$ 0.25"),
    (1.0, "relative", 0.1): ("#1baf7a", "o", r"$\alpha$=1"),
    (1.0, "relative", 0.25): ("#86d8b6", "v", r"$\alpha$=1, $\lambda$ 0.25"),
}


def figure(recs, dtab, wtab, plt) -> None:
    from matplotlib.ticker import LogFormatterSciNotation, NullLocator

    fig, ax = plt.subplots(2, 3, figsize=(13.5, 7.6))
    pick = {}
    for r in recs:
        if r["stage"] in ("sx_epsqk", "sx_wd") and abs(r["lr"] - 1e-2) < 1e-9 and r["seed"] == 0 and not r["qk"] \
                and r["eps"] == 1e-8 and r["L"] in (8, 64):
            key = (r["alpha"], r["rule"], r["wd"])
            if key in ((0.5, "relative", 0.1), (0.5, "independent", 0.1), (1.0, "relative", 0.1), (1.0, "relative", 0.25)):
                pick[(key, r["L"])] = r
    for (key, L), r in sorted(pick.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        col, _, lab = ARM_STYLE[key]
        s = np.array(r["steps"]) / r["T"]
        tr = r["groups"]["mlp_in"]["trace"]
        m = (s > 0.02) & (s < 0.97)
        ls = "-" if L == 64 else "--"
        ax[0, 0].plot(s[m], np.array(tr["R_w"])[m], ls, color=col, lw=1.2, label=f"{lab}, L{L}")
        ax[0, 1].plot(s[m], np.array(tr["R_u"])[m], ls, color=col, lw=1.2, label=f"{lab}, L{L}")
    for a, lines in ((ax[0, 0], ((1.0, "Kosson"), (C_WALK, "c = 0.92"))),
                     (ax[0, 1], ((1.0, "Kosson"), (RMS_U / C_WALK, "0.21 / 0.92")))):
        for y, t in lines:
            a.axhline(y, color=ts.INK if t == "Kosson" else ts.MUTED, lw=0.8, ls=":")
            a.text(0.98, y * 1.06, t, color=ts.MUTED, fontsize=6.5, ha="right", transform=a.get_yaxis_transform())
    # (c) effective step per module, middle balance window, all A100 runs below the edges
    names = list(GROUPS)
    for i, g in enumerate(names):
        for a, dx in ((0.5, -0.15), (1.0, 0.15)):
            v = [r["groups"][g]["c"][1] for r in recs if r["stage"] in ("sx_epsqk", "sx_wd", "sx_w0")
                 and r["alpha"] == a and not r["qk"] and r["eps"] == 1e-8 and r["lr"] <= 2.9e-2
                 and np.isfinite(r["groups"][g]["c"][1])]
            ax[0, 2].scatter(i + dx + np.random.default_rng(i).uniform(-0.08, 0.08, len(v)), v, s=4, alpha=0.35,
                             color=ts.ALPHA_COLOR[a], lw=0, label=(f"$\\alpha$={'1/2' if a == 0.5 else '1'}"
                                                                   if i == 0 else None))
            ax[0, 2].plot([i + dx - 0.12, i + dx + 0.12], [np.median(v)] * 2, color=ts.INK, lw=1.4)
    ax[0, 2].axhline(1.0, color=ts.INK, lw=0.8, ls=":")
    ax[0, 2].axhline(C_WALK, color=ts.MUTED, lw=0.8, ls=":")
    ax[0, 2].set_xticks(range(len(names)), [n.replace("_", " ") for n in names])
    ax[0, 2].set_ylim(0.4, 2.0)
    # (d) hidden update ratio against depth
    for rec in dtab:
        if rec["eta"] != 0.01:
            continue
        col, mk, lab = ARM_STYLE[(rec["alpha"], rec["rule"], rec["lambda"])]
        Ls = np.array(rec["depths"], float)
        ax[1, 0].plot(Ls, rec["upd"], "-", marker=mk, ms=4, color=col, lw=1.2,
                      label=f"{lab}: {rec['p_upd']:+.2f} (walk {rec['p_upd_walk']:+.2f}, Kosson {rec['p_upd_kosson']:+.2f})")
        ax[1, 0].plot(Ls, rec["upd_walk"], ":", marker=mk, ms=3, mfc="none", color=col, lw=0.9)
    # (e, f) width
    wcol = {(0.5, 4): "#8fb7ec", (0.5, 8): "#2a78d6", (1.0, 4): "#86d8b6", (1.0, 8): "#1baf7a"}
    for row in wtab:
        if abs(row["eta"] - 0.01) > 1e-9:
            continue
        col = wcol[(row["alpha"], row["L"])]
        lab = f"$\\alpha$={'1/2' if row['alpha'] == 0.5 else '1'}, L{row['L']}"
        ax[1, 1].plot(row["widths"], row["hidden"]["upd"], "-o", ms=3.5, color=col, lw=1.2,
                      label=f"{lab}: {row['hidden']['p_upd']:+.2f}")
        ax[1, 2].plot(row["widths"], row["hidden"]["w"], "-o", ms=3.5, color=col, lw=1.2,
                      label=f"{lab}: {row['hidden']['p_w']:+.2f}")
    Wx = np.array([128, 1024.0])
    ax[1, 2].plot(Wx, 0.32 * (Wx / 128) ** -1.0, color=ts.INK, lw=0.8, ls=":", label="equilibrium $W^{-1}$")
    ax[1, 2].plot(Wx, 0.32 * (Wx / 128) ** -0.5, color=ts.MUTED, lw=0.8, ls=":", label="init $W^{-1/2}$")
    titles = [("mlp_in: rms$(W)$ / $\\sqrt{\\eta_t/2\\lambda}$ ($\\eta_{base}=10^{-2}$; L8 dashed, L64 solid)",
               "fraction of training", "$R_w$"),
              ("mlp_in: update ratio / $\\sqrt{2\\eta_t\\lambda}$", "fraction of training", "$R_u$"),
              ("Effective step $c$ from the norm balance, 35-65% of training", "", "$c$"),
              ("Hidden update ratio against depth (mid-training, $\\eta_{base}=10^{-2}$)", "depth $L$",
               r"$\|\Delta W\|/\|W\|$ per step"),
              ("Hidden update ratio against width (sx_w0, $\\eta_{base}=10^{-2}$)", "width", r"$\|\Delta W\|/\|W\|$"),
              ("Hidden weight rms against width", "width", "rms$(W)$")]
    for a, (t, xl, yl) in zip(ax.flat, titles):
        a.set_title(t, fontsize=8)
        a.set_xlabel(xl)
        a.set_ylabel(yl)
        a.legend(fontsize=5.6, loc="best")
    ax[0, 0].set_yscale("log")
    ax[0, 1].set_yscale("log")
    for a in (ax[1, 0],):
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xticks((8, 16, 32, 64), ["8", "16", "32", "64"])
        a.xaxis.set_minor_locator(NullLocator())
        a.yaxis.set_minor_formatter(LogFormatterSciNotation(minor_thresholds=(2, 0.5)))
    for a in (ax[1, 1], ax[1, 2]):
        a.set_xscale("log")
        a.set_yscale("log")
        a.set_xticks((128, 256, 512, 1024), ["128", "256", "512", "1024"])
        a.xaxis.set_minor_locator(NullLocator())
        a.yaxis.set_minor_formatter(LogFormatterSciNotation(minor_thresholds=(2, 0.5)))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"weight_equilibrium.{ext}")
    plt.close(fig)


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(parents=True, exist_ok=True)
    recs = [r for d in sorted((ROOT / "runs" / "seed_xfer").glob("*/*")) if (r := measure(d))]
    dtab, wtab = depth_table(recs), width_table(recs)
    base = [r for r in recs if not r["qk"] and r["eps"] == 1e-8 and r["lr"] <= 2.9e-2]
    cstat = {g: {w: [float(np.nanpercentile([r["groups"][g]["c"][k] for r in base], q)) for q in (10, 50, 90)]
                 for k, w in enumerate(("early", "mid", "late"))} for g in GROUPS}
    rms_u = {g: [float(np.percentile([r["groups"][g]["rms_u"] for r in base], q)) for q in (10, 50, 90)] for g in GROUPS}
    slim = [{k: v for k, v in r.items() if k not in ("steps",)} | {"groups": {g: {k: v for k, v in x.items() if k != "trace"}
                                                                              for g, x in r["groups"].items()}}
            for r in recs]
    (OUT / "summary.json").write_text(json.dumps({"window": WINDOW, "n_runs": len(recs), "c_percentiles_10_50_90": cstat,
                                                  "rms_u_percentiles": rms_u, "depth_table": dtab, "width_table": wtab,
                                                  "runs": slim}, indent=1) + "\n")
    ts.apply_rc()
    figure(recs, dtab, wtab, plt)
    print(f"{len(recs)} runs")
    print("effective step c (10/50/90%), windows early/mid/late:")
    for g, v in cstat.items():
        print(f"  {g:9s}", "  ".join(f"{w}: " + "/".join(f"{x:.2f}" for x in q) for w, q in v.items()),
              f"  rms(U) {'/'.join(f'{x:.3f}' for x in rms_u[g])}")
    for rec in dtab:
        print(f"a={rec['alpha']:g} {rec['rule']:11s} lam={rec['lambda']:g} eta={rec['eta']:.4g}: p_upd {rec['p_upd']:+.2f} "
              f"walk {rec['p_upd_walk']:+.2f} Kosson {rec['p_upd_kosson']:+.2f} | R_w "
              + " ".join(f"{x:.2f}" for x in rec["R_w"]) + " | R_u " + " ".join(f"{x:.3f}" for x in rec["R_u"])
              + " | x_mid " + " ".join(f"{x:.2f}" for x in rec["x_mid"])
              + " | upd/walk " + " ".join(f"{a / b:.2f}" for a, b in zip(rec["upd"], rec["upd_walk"])))
    for row in wtab:
        h = row["hidden"]
        print(f"width a={row['alpha']:g} L{row['L']} eta={row['eta']:.4g}: hidden p_upd {h['p_upd']:+.2f} p_w {h['p_w']:+.2f}"
              f" | emb p_upd {row['embedding']['p_upd']:+.2f} | readout p_upd {row['readout']['p_upd']:+.2f} p_w "
              f"{row['readout']['p_w']:+.2f} | R_u hidden " + " ".join(f"{x:.3f}" for x in h["R_u"]))


if __name__ == "__main__":
    main()
