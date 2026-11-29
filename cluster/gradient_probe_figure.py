"""Figure of the gradient probes (results/gradient_probe/*.json): where the weight walk comes from.

  (a) persistence of the mean step: corr(u_0, u_k) against the number of training steps k (gradient_persistence.py)
  (b) displacement over k steps against independent unit steps, with the pure-noise expectation (momentum-correlated
      steps of rms 0.215) and the 500-step pairs (walk_decomposition.py)
  (readout left out of (a) and (c): its Adam-unit statistics are dominated by rare-token rows)
  (c) restoring fraction: how much of the last k steps' displacement the mean step at k undoes per k steps
  (d) per-coordinate SNR of the mean gradient in Adam units, at fixed weights (gradient_probe.py), and the share of the
      mean step in the top-8 singular directions of each matrix
  (e) the norm growth over ~500 steps split into the increment's own size (walk) and its radial part, against the
      effective step c^2 the A100 monitor measures (weight_equilibrium.py, medians)
  (f) the mean step's radial pull relative to decay (gamma)

  .venv/bin/python cluster/gradient_probe_figure.py
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cluster"))
import transfer_style as ts  # noqa: E402
from walk_decomposition import noise_walk  # noqa: E402

IN = ROOT / "results" / "gradient_probe"
HID = ("attn_qkv", "attn_out", "mlp_in", "mlp_out")
ALL = (*HID, "embedding", "readout")
GCOL = {"attn_qkv": "#c8413c", "attn_out": "#eb6834", "mlp_in": "#2a78d6", "mlp_out": "#7a5bd0",
        "embedding": "#1baf7a", "readout": "#6b6b6b"}


def label(run: str, step) -> str:
    a = "1/2" if "a0.5" in run else "1"
    L = run.split("_L")[1].split("_")[0]
    return f"$\\alpha$={a} L{L} @{step}"


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ts.apply_rc()
    fig, ax = plt.subplots(2, 3, figsize=(13.5, 7.6))
    pers = sorted(IN.glob("persistence_*.json"))
    styles = ["-", "--", ":"]
    for i, f in enumerate(pers):
        r = json.loads(f.read_text())
        ks = sorted(int(k) for k in r["lags"])
        for g in HID:  # readout left out: in Adam units its rare-token rows (tiny v, persistent push) dominate
            corr = [r["lags"][str(k)][g]["corr"] for k in ks]
            lab = f"{g}" if i == 0 else None
            ax[0, 0].plot([max(k, 0.5) for k in ks], corr, styles[i % 3], marker="o", ms=2.5, color=GCOL[g], lw=1.1,
                          label=lab)
            kk = [k for k in ks if k > 0]
            ax[0, 1].plot(kk, [r["lags"][str(k)][g]["walk"] for k in kk], styles[i % 3], marker="o", ms=2.5,
                          color=GCOL[g], lw=1.1)
            ax[0, 2].plot(kk, [r["lags"][str(k)][g]["restore"] for k in kk], styles[i % 3], marker="o", ms=2.5,
                          color=GCOL[g], lw=1.1, label=lab)
        ax[0, 0].plot([], [], styles[i % 3], color=ts.INK, label=label(r["run"], r["step"]))
    for f in sorted(IN.glob("walk_*.json")):
        r = json.loads(f.read_text())
        k = r["steps"][1] - r["steps"][0]
        for g in HID + ("readout",):
            ax[0, 1].scatter([k * (1 + 0.04 * HID.index(g)) if g in HID else k], [r["groups"][g]["walk"]], s=14,
                             color=GCOL[g], marker="s", zorder=3)
    k = np.unique(np.logspace(0, np.log10(600), 60).astype(int))
    ax[0, 1].plot(k, [noise_walk(int(x)) for x in k], color=ts.INK, lw=1.0, ls=":", label="pure momentum noise")
    ax[0, 1].scatter([], [], marker="s", color=ts.MUTED, label="checkpoint pairs (~500 steps)")
    # (d) per-coordinate SNR and top-8 share
    probes = [json.loads(f.read_text()) for f in sorted(IN.glob("*_step*.json"))
              if not f.name.startswith(("persistence", "pair", "walk"))]
    probes = [p for p in probes if p.get("has_moments")]
    x = np.arange(len(HID))
    w = 0.8 / max(len(probes), 1)
    for j, p in enumerate(probes):
        r = [np.sqrt(max(p["groups"][g]["r2"], 0)) for g in HID]
        t8 = [p["groups"][g].get("top8_share", np.nan) for g in HID]
        ax[1, 0].bar(x + j * w - 0.4 + w / 2, r, w * 0.9, color=ts.size_colors(len(probes))[j],
                     label=label(p["run"], p["step"]))
        ax[1, 0].scatter(x + j * w - 0.4 + w / 2, t8, marker="_", s=60, color=ts.INK, zorder=3)
    ax[1, 0].scatter([], [], marker="_", color=ts.INK, label="top-8 share of the mean step")
    ax[1, 0].axhline(8 / 512, color=ts.MUTED, lw=0.6, ls=":")
    ax[1, 0].set_xticks(x, [g.replace("_", " ") for g in HID])
    # (e) decomposition of c^2
    walks = [json.loads(f.read_text()) for f in sorted(IN.glob("walk_*.json"))]
    x = np.arange(len(ALL))
    w = 0.8 / max(len(walks), 1)
    for j, r in enumerate(walks):
        xs = x + j * w - 0.4 + w / 2
        wk = [r["groups"][g]["walk"] for g in ALL]
        rd = [r["groups"][g]["radial"] for g in ALL]
        col = ts.size_colors(len(walks))[j]
        ax[1, 1].bar(xs, wk, w * 0.9, color=col, alpha=0.55)
        ax[1, 1].bar(xs, rd, w * 0.9, bottom=wk, color=col, alpha=1.0,
                     label=f"{label(r['run'], r['steps'][0])}$\\to${r['steps'][1]}")
    try:
        we = json.loads((ROOT / "results" / "weight_equilibrium" / "summary.json").read_text())
        c2 = [we["c_percentiles_10_50_90"][g]["mid"][1] ** 2 for g in ALL]
        ax[1, 1].scatter(x, c2, marker="*", s=60, color=ts.INK, zorder=4, label="$c^2$, A100 monitor (median)")
    except (OSError, KeyError):
        pass
    ax[1, 1].axhline(noise_walk(500), color=ts.MUTED, lw=0.7, ls=":")
    ax[1, 1].set_xticks(x, [g.replace("_", " ") for g in ALL])
    # (f) radial pull of the mean step
    x = np.arange(len(HID))
    w = 0.8 / max(len(probes), 1)
    for j, p in enumerate(probes):
        ax[1, 2].bar(x + j * w - 0.4 + w / 2, [p["groups"][g]["gamma"] for g in HID], w * 0.9,
                     yerr=[p["groups"][g]["gamma_se"] for g in HID], color=ts.size_colors(len(probes))[j],
                     error_kw={"lw": 0.7}, label=label(p["run"], p["step"]))
    ax[1, 2].axhline(0, color=ts.INK, lw=0.6)
    ax[1, 2].set_xticks(x, [g.replace("_", " ") for g in HID])
    titles = [("Persistence of the mean step", "training steps $k$ (0 drawn at 0.5)", r"corr$(\bar u_0, \bar u_k)$"),
              ("Displacement over $k$ steps / independent unit steps", "steps $k$", r"$|\Delta W|^2 / (C\sum\eta^2)$"),
              ("Restoring: share of the last $k$ steps undone per $k$ steps", "steps $k$", "restore"),
              ("Mean gradient at fixed weights (Adam units)", "", "per-coordinate SNR $r$ / top-8 share"),
              ("Norm growth over ~500 steps: walk (light) + radial (dark)", "", "$c^2$"),
              ("Radial pull of the mean step / decay's", "", r"$\gamma = \langle W,\bar u\rangle / \lambda|W|^2$")]
    for a, (t, xl, yl) in zip(ax.flat, titles):
        a.set_title(t, fontsize=8.5)
        a.set_xlabel(xl)
        a.set_ylabel(yl)
        a.legend(fontsize=5.6, loc="best")
    for a in (ax[0, 0], ax[0, 1], ax[0, 2]):
        a.set_xscale("log")
    ax[0, 0].axhline(0, color=ts.MUTED, lw=0.5)
    ax[0, 1].set_yscale("log")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(IN / f"gradient_probe.{ext}")
    plt.close(fig)


if __name__ == "__main__":
    main()
