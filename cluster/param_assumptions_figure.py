"""Figure and exponent table for the parametrization-assumption checks (results/param_assumptions/*.json).

  .venv/bin/python cluster/param_assumptions_figure.py  -> results/param_assumptions/assumptions.{png,pdf}, table.json
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cluster"))
import transfer_style as ts  # noqa: E402

IN = ROOT / "results" / "param_assumptions"
KIND = {"w_qkv": "Q/K/V", "w_out": "attn out", "w_gate_up": "MLP in", "w_down": "MLP out"}


def mean_blocks(r, br, key):
    return float(np.mean([b[br][key] for b in r["blocks"]]))


def slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


def load_finals():
    out = {0.5: [], 1.0: []}
    for f in sorted(IN.glob("*_step*.json")):
        if f.name.startswith("step_"):
            continue
        r = json.loads(f.read_text())
        # depth series: seed 0 finals of xfer100m_w512 at eta_base 1e-2 (alpha 1/2 L64: 1.41e-2, the 1e-2 file is
        # truncated); depth 2 is the base (both alpha)
        if r["step"] != r["T"] or "s0_" not in r["run"]:
            continue
        x = r["run"].split("_x")[-1]
        if x == "1" or (r["L"] == 64 and r["alpha"] == 0.5 and x == "1.41"):
            for a in ((0.5, 1.0) if r["L"] == 2 else (r["alpha"],)):
                out[a].append(r)
    return {a: sorted(v, key=lambda r: r["L"]) for a, v in out.items()}


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fin = load_finals()
    table = {}
    ts.apply_rc()
    fig, ax = plt.subplots(3, 3, figsize=(13.5, 11.2))
    for a, rs in fin.items():
        if not rs:
            continue
        col = ts.ALPHA_COLOR[a]
        L = np.array([r["L"] for r in rs], float)
        sh0 = [np.mean([b["mlp"] for b in r["branch_share_init"]]) for r in rs]
        sht = [mean_blocks(r, "mlp", "branch_share_t") for r in rs]
        disp = [0.5 * (mean_blocks(r, "attn", "disp") + mean_blocks(r, "mlp", "disp")) for r in rs]
        nla = [mean_blocks(r, "attn", "nonlin_mid") for r in rs]
        nlm = [mean_blocks(r, "mlp", "nonlin_mid") for r in rs]
        kap = [r["coherence"]["kappa"] for r in rs]
        gb = [np.mean(r["backward"]["grad_block"]) for r in rs]
        dh = [r["backward"]["delta_times_h"][0] / r["backward"]["delta_times_h"][-1] for r in rs]
        aname = "1/2" if a == 0.5 else "1"
        m = L >= 4
        table[aname] = {"depths": L.tolist(), "share_init": sh0, "share_trained": sht, "disp": disp, "nonlin_attn": nla,
                        "nonlin_mlp": nlm, "kappa": kap, "grad_block": gb, "delta_h_first_over_last": dh,
                        "p_share_init": slope(L[m], np.array(sh0)[m]), "p_share_trained": slope(L[m], np.array(sht)[m]),
                        "p_disp": slope(L[m], np.array(disp)[m]), "p_kappa": slope(L[m], np.array(kap)[m]),
                        "p_grad_block": slope(L[m], np.array(gb)[m]),
                        "align": {k: {t: float(np.mean([r["align"][k][t] for r in rs])) for t in ("a_W0", "a_dW", "a_Wt")}
                                  for k in KIND}}
        T = table[aname]
        ax[0, 0].plot(L, sh0, "-o", ms=3, color=col, label=f"$\\alpha$={aname} init: $L^{{{T['p_share_init']:+.2f}}}$")
        ax[0, 0].plot(L, sht, "--s", ms=3, color=col, label=f"$\\alpha$={aname} trained: $L^{{{T['p_share_trained']:+.2f}}}$")
        ax[0, 0].plot(L, sh0[0] * (L / L[0]) ** -a, ":", color=col, lw=0.8)
        ax[0, 1].plot(L, disp, "-o", ms=3, color=col, label=f"$\\alpha$={aname} $|\\Delta W|/|W_0|$: $L^{{{T['p_disp']:+.2f}}}$")
        ax[0, 1].plot(L, nla, "--^", ms=3, color=col, label=f"$\\alpha$={aname} nonlinearity, attention")
        ax[0, 1].plot(L, nlm, ":v", ms=3, color=col, label=f"$\\alpha$={aname} nonlinearity, MLP")
        ax[0, 2].plot(L, kap, "-o", ms=3, color=col, label=f"$\\alpha$={aname}: $\\kappa\\propto L^{{{T['p_kappa']:+.2f}}}$")
        ax[1, 1].plot(L, gb, "-o", ms=3, color=col, label=f"$\\alpha$={aname} per block: $L^{{{T['p_grad_block']:+.2f}}}$")
        ax[1, 1].plot(L, gb[0] * (L / L[0]) ** -a, ":", color=col, lw=0.8)
        ax[1, 1].plot(L, np.array(dh) * gb[0], "--x", ms=3, color=col, lw=0.7, alpha=0.6,
                      label=f"$\\alpha$={aname} $\\delta h$ first/last (scaled)")
    Lr = np.array([2, 64.0])
    ax[0, 2].plot(Lr, 2 * Lr, color=ts.INK, lw=0.7, ls=(0, (1, 2)), label="coherent: $2L$")
    ax[0, 2].axhline(1, color=ts.MUTED, lw=0.7, ls=(0, (1, 2)))
    ax[0, 1].axhline(1, color=ts.MUTED, lw=0.6)
    # alignment bars: init, accumulated, actual step, mean step (alpha 1/2 and 1 finals, step files)
    steps = [json.loads(f.read_text()) for f in sorted(IN.glob("step_*.json"))]
    x = np.arange(len(KIND))
    series = [("$W_0$", [np.mean([table[a]["align"][k]["a_W0"] for a in table]) for k in KIND], "#bbbbbb"),
              ("accumulated $\\Delta W$ (end)", [np.mean([table[a]["align"][k]["a_dW"] for a in table]) for k in KIND], "#7a5bd0")]
    mid = [s_ for s_ in steps if s_["step"] >= 1000]  # the bars show mid/late training; early steps are in row 3
    if mid:
        series.append(("actual step $\\hat m/\\sqrt{\\hat v}$", [np.mean([s["kinds"][k]["a_step"] for s in mid]) for k in KIND],
                       "#2a78d6"))
        series.append(("mean step $\\bar u$", [np.mean([s["kinds"][k]["a_mean"] for s in mid]) for k in KIND], "#c8413c"))
    w = 0.8 / len(series)
    for j, (lab, v, c) in enumerate(series):
        ax[1, 0].bar(x + j * w - 0.4 + w / 2, v, w * 0.9, color=c, label=lab)
    ax[1, 0].axhline(1.0, color=ts.INK, lw=0.8, ls=":")
    ax[1, 0].axhline(0.5, color=ts.MUTED, lw=0.6, ls=":")
    ax[1, 0].set_xticks(x, list(KIND.values()))
    ax[1, 0].set_ylim(0.4, 1.05)
    ax[1, 0].text(3.45, 1.01, "muP: 1", ha="right", fontsize=6.5, color=ts.INK)
    ax[1, 0].text(3.45, 0.51, "random: 1/2", ha="right", fontsize=6.5, color=ts.MUTED)
    # time panel
    tj = json.loads((IN / "time.json").read_text())
    xw = np.arange(len(tj["windows"]))
    for row in tj["depth"]:
        if row["eta"] != 0.01 or row["lambda"] != 0.1 or row["rule"] != "relative":
            continue
        col = ts.ALPHA_COLOR[row["alpha"]]
        ax[1, 2].plot(xw, [w_["p_upd"] for w_ in row["windows"]], "-o", ms=3, color=col,
                      label=f"depth, $\\alpha$={'1/2' if row['alpha'] == 0.5 else '1'} (rule {row['predicted_upd']:+.1f})")
    for row in tj["width"]:
        if abs(row["eta"] - 0.01) > 1e-9 or row["L"] != 8:
            continue
        col = ts.ALPHA_COLOR[row["alpha"]]
        ax[1, 2].plot(xw, [w_["p_upd"] for w_ in row["windows"]], "--s", ms=3, color=col,
                      label=f"width, $\\alpha$={'1/2' if row['alpha'] == 0.5 else '1'} L8 (rule $-0.5$)")
        ax[1, 2].plot(xw, [w_["p_w"] for w_ in row["windows"]], ":^", ms=3, color=col, alpha=0.6,
                      label=f"width, rms$(W)$ (init $-0.5$, update-dominated $-1$)")
    for y in (-0.5, 0.0, -1.0):
        ax[1, 2].axhline(y, color=ts.MUTED, lw=0.5, ls=":")
    ax[1, 2].set_xticks(xw, tj["windows"], fontsize=7)
    titles = [("One block's share of the stream (dotted: $L^{-\\alpha}$)", "depth $L$", r"rms$(m_L^{-\alpha}F)$/rms$(h)$"),
              ("Block weight displacement and nonlinearity of its change", "depth $L$", "ratio"),
              ("Coherence of the blocks' contributions", "depth $L$", r"$\kappa = |\sum c_l|^2/\sum|c_l|^2$"),
              ("Alignment of matrices with their input (end; steps at mid)", "", "alignment exponent $a$"),
              ("Per-block hidden gradient (dotted: $m_L^{-\\alpha}$)", "depth $L$", "$|g_l|$"),
              ("Per-step rule over training (exponents)", "", "fitted exponent")]
    for a_, (t, xl, yl) in zip(ax.flat, titles):
        a_.set_title(t, fontsize=8.5)
        a_.set_xlabel(xl)
        a_.set_ylabel(yl)
        a_.legend(fontsize=5.6)
    # third row: the same checks along training, depth 8 (replayed early steps, mid checkpoints, finals)
    traj = {}
    for f in sorted(IN.glob("*_step*.json")):
        if f.name.startswith("step_"):
            continue
        r = json.loads(f.read_text())
        if r["L"] != 8:
            continue
        x = r["run"].split("_x")[-1].split("_")[0]
        key = (r["alpha"], x)
        if "s0_" not in r["run"] and x == "1":
            continue
        traj.setdefault(key, []).append(r)
    stepj = {}
    for s_ in steps:
        stepj[(s_["run"], s_["step"])] = s_
    for (a, x), rs in sorted(traj.items()):
        rs = sorted(rs, key=lambda r: r["step"])
        col = ts.ALPHA_COLOR[a]
        ls = "-" if x == "1" else "--"
        lab = f"$\\alpha$={'1/2' if a == 0.5 else '1'}, $\\eta_{{base}}$={float(x) * 1e-2:g}"
        st = [r["step"] for r in rs]
        ax[2, 0].plot(st, [0.5 * (mean_blocks(r, "attn", "disp") + mean_blocks(r, "mlp", "disp")) for r in rs], ls,
                      marker="o", ms=3, color=col, label=lab + " displacement")
        ax[2, 0].plot(st, [mean_blocks(r, "attn", "nonlin_mid") for r in rs], ls, marker="^", ms=3, color=col, alpha=0.5,
                      label=lab + " nonlin. attention")
        ax[2, 0].plot(st, [mean_blocks(r, "mlp", "nonlin_mid") for r in rs], ls, marker="v", ms=3, color=col, alpha=0.5,
                      label=lab + " nonlin. MLP")
        ax[2, 1].plot(st, [np.mean([r["align"][k]["a_dW"] for k in KIND]) for r in rs], ls, marker="o", ms=3, color=col,
                      label=lab + " accumulated $\\Delta W$")
        sa = [(r["step"], stepj.get((r["run"], r["step"]))) for r in rs]
        sa = [(t, v) for t, v in sa if v]
        if sa:
            ax[2, 1].plot([t for t, _ in sa], [np.mean([v["kinds"][k]["a_step"] for k in KIND]) for _, v in sa], ls,
                          marker="s", ms=3, color=col, alpha=0.6, label=lab + " actual step")
            ax[2, 1].plot([t for t, _ in sa], [np.mean([v["kinds"][k]["a_mean"] for k in KIND]) for _, v in sa], ls,
                          marker="D", ms=3, color=col, alpha=0.35, label=lab + " mean step")
        ax[2, 2].plot(st, [r["coherence"]["kappa"] for r in rs], ls, marker="o", ms=3, color=col, label=lab)
    ax[2, 1].axhline(0.5, color=ts.MUTED, lw=0.6, ls=":")
    ax[2, 1].axhline(1.0, color=ts.INK, lw=0.6, ls=":")
    ax[2, 2].axhline(16, color=ts.INK, lw=0.6, ls=":")
    ax[2, 2].axhline(1, color=ts.MUTED, lw=0.6, ls=":")
    for a_, t in zip(ax[2], ("Depth 8 along training: displacement, nonlinearity", "Alignment along training",
                             "Coherence along training (dotted: 1 random, 16 coherent)")):
        a_.set_title(t, fontsize=8.5)
        a_.set_xscale("log")
        a_.set_xlabel("training step")
        a_.legend(fontsize=5.2)
    ax[2, 0].set_yscale("log")
    for a_ in (ax[0, 0], ax[0, 1], ax[0, 2], ax[1, 1]):
        a_.set_xscale("log")
        a_.set_yscale("log")
        a_.set_xticks((2, 4, 8, 16, 32, 64), ["2", "4", "8", "16", "32", "64"])
        a_.minorticks_off()
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(IN / f"assumptions.{ext}")
    (IN / "table.json").write_text(json.dumps({"finals": table, "steps": steps}, indent=1) + "\n")
    for a, T in table.items():
        print(f"alpha {a}: depths {T['depths']}")
        for k in ("p_share_init", "p_share_trained", "p_disp", "p_kappa", "p_grad_block"):
            print(f"   {k} {T[k]:+.2f}")
        print("   nonlin attn", [round(v, 2) for v in T["nonlin_attn"]], "mlp", [round(v, 2) for v in T["nonlin_mlp"]])
        print("   kappa", [round(v, 2) for v in T["kappa"]], " disp", [round(v, 2) for v in T["disp"]])
        print("   delta*h first/last", [round(v, 2) for v in T["delta_h_first_over_last"]])
        print("   align", {k: {t: round(v, 2) for t, v in d.items()} for k, d in T["align"].items()})


if __name__ == "__main__":
    main()
