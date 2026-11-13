"""Figures from the saved `layers`, `weights` and `speculate` reports (needs matplotlib; no model is run).

Style, palette and the Figure 2 bar layout follow Transformers_experiments/Norm_evolution (prenorm-probe).
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import numpy as np

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
BLUE_RAMP = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
        "axes.edgecolor": GRID, "axes.labelcolor": INK_2, "xtick.color": INK_2, "ytick.color": INK_2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
        "axes.spines.right": False, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold",
        "text.color": INK, "legend.frameon": False, "lines.linewidth": 2.0, "pdf.fonttype": 42,
    })
    return plt


def _save(plt, fig, out: Path, name: str, caption: str) -> None:
    fig.text(0.01, -0.01, textwrap.fill(caption, 170), fontsize=6.5, color=INK_2, ha="left", va="top")
    fig.savefig(out / f"{name}.png", dpi=170, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out / name}.png")


def latest(run_dir: Path, kind: str) -> dict | None:
    files = sorted((Path(run_dir) / "analysis").glob(f"{kind}_step_*.json"))
    return json.loads(files[-1].read_text()) if files else None


def _label(r: dict) -> str:
    loops = f"×{r['loop_count']} loops" if r.get("loop_count", 1) > 1 else ""
    return f"{r['preset']} {r['width']}×{r['depth']}{loops}"


def _rel_depth(n: int) -> np.ndarray:
    return np.arange(n) / max(n - 1, 1)


# -- Figure 2 of Csordás et al. and the activation norms (layers report) --------------------------------------------

def _bars(ax, x, series, colors, labels):
    """Bars from 0, not stacked, as in the paper; at every layer the shortest bar is drawn in front."""
    vals = np.vstack(series)
    rank = np.argsort(np.argsort(-np.abs(vals), axis=0), axis=0)
    for v, col, lab, rk in zip(vals, colors, labels, rank):
        for b, r in zip(ax.bar(x, v, width=0.9, color=col, label=lab, linewidth=0), rk):
            b.set_zorder(2 + r)


def _fig2(ax_a, ax_b, stats: dict, title: str):
    blocks = stats["blocks"]
    L, x = len(blocks), np.arange(len(blocks))
    get = lambda k: np.array([b[k] for b in blocks])
    cols = SERIES[:3]
    _bars(ax_a, x, [get("rel_attn"), get("rel_mlp"), get("rel_both")], cols,
          [r"Attention: $\|a_l\|_2/\|h_l\|_2$", r"MLP: $\|m_l\|_2/\|h_l+a_l\|_2$", r"Attention + MLP: $\|a_l+m_l\|_2/\|h_l\|_2$"])
    top = 1.15 * max(float(np.nanmax(get(k)[1:] if L > 1 else get(k))) for k in ("rel_attn", "rel_mlp", "rel_both"))
    ax_a.set_ylim(0, top)
    for l in range(L):
        v = max(get("rel_attn")[l], get("rel_mlp")[l], get("rel_both")[l])
        if v > top:
            ax_a.text(l, top * 0.98, f"{v:.1f}", ha="center", va="top", fontsize=6, color=INK, rotation=90, zorder=30)
    ax_a.set_ylabel("Mean Relative Contribution")
    _bars(ax_b, x, [get("cos_attn"), get("cos_mlp"), get("cos_both")], cols,
          [r"Attention: cossim$(a_l, h_l)$", r"MLP: cossim$(m_l, h_l+a_l)$", r"Attention + MLP: cossim$(a_l+m_l, h_l)$"])
    lo = min(-0.3, float(np.nanmin([get("cos_attn"), get("cos_mlp"), get("cos_both")])) - 0.05)
    hi = max(0.3, float(np.nanmax([get("cos_attn"), get("cos_mlp"), get("cos_both")])) + 0.05)
    ax_b.set_ylim(lo, hi)
    ax_b.axhline(0, color=INK_2, lw=0.6, zorder=40)
    ax_b.set_ylabel("Cosine similarity")
    for ax in (ax_a, ax_b):
        ax.set_xlim(-0.8, L - 0.2)
        ax.set_xlabel(r"Applied layer index ($l$)")
        ax.grid(axis="x", visible=False)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=7, frameon=False)
    ax_a.set_title(f"{title}: (a) relative norm of contributions", fontsize=9.5)
    ax_b.set_title(f"{title}: (b) cosine with the residual", fontsize=9.5)


FIG2_CAPTION = ("Figure 2 of Csordás et al. (2025) on the probe windows (all tokens, position 0 included). (a) Norm of the "
                "attention (blue), MLP (orange) and whole-layer (green) updates relative to the residual they are added to, "
                "after the branch multiplier, mean over tokens. (b) Cosine between each update and that residual: negative "
                "erases, positive strengthens what is already there. Bars start from 0 and are not stacked; the shortest "
                "bar is drawn in front; bars taller than the axis are clipped and labelled. Top: trained; bottom: the init "
                "snapshot of the same run.")


def fig2(r: dict, out: Path, slug: str):
    plt = _plt()
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.8))
    fig.subplots_adjust(wspace=0.22, hspace=0.75)
    _fig2(*axes[0], r["trained"], f"{_label(r)} step {r['step']}")
    _fig2(*axes[1], r["init"], f"{_label(r)} at init")
    _save(plt, fig, out, f"fig2_{slug}", FIG2_CAPTION)


def norms(r: dict, out: Path, slug: str):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for state, style, alpha in (("trained", "-", 0.14), ("init", ":", 0.0)):
        stats = r[state]
        L = len(stats["blocks"])
        for site, offset, color in (("pre_attn", 0.0, SERIES[0]), ("pre_mlp", 0.5, SERIES[1])):
            q = lambda k: np.array([b[site][k] for b in stats["blocks"]])
            xs = np.arange(L) + offset
            if alpha:
                ax.fill_between(xs, q("p05"), q("p95"), color=color, alpha=alpha, lw=0)
                ax.plot(xs, q("mean"), color=color, ls="--", lw=1.2, label=f"{site} mean")
            ax.plot(xs, q("median"), color=color, ls=style, lw=2.0 if alpha else 1.4,
                    label=f"{site} median" + ("" if alpha else " (init)"))
        f = stats["pre_final"]
        ax.errorbar([L], [f["median"]], yerr=[[f["median"] - f["p05"]], [f["p95"] - f["median"]]] if alpha else None,
                    fmt="o" if alpha else "x", ms=7, color=SERIES[2], capsize=3,
                    label="pre_final median" + (" (bar: p05–p95)" if alpha else " (init)"))
    ax.axvline(L, color=INK_2, lw=0.8, ls=":")
    ax.set_yscale("log")
    ax.set_xlabel("applied layer index ℓ (pre_mlp drawn at ℓ + 0.5)")
    ax.set_ylabel("token L2 norm ‖h‖")
    ax.set_title(f"token L2 norm ‖h‖ before normalization vs depth — {_label(r)}")
    ax.legend(fontsize=7, ncol=2, loc="upper left")
    _save(plt, fig, out, f"norms_{slug}",
          f"{r['name']} step {r['step']} ({r['tokens']:,} tokens), residual multiplier {r['residual_multiplier']:g}. "
          "pre_attn = input of block ℓ's first norm, pre_mlp = input of its second norm, pre_final = input of the final "
          "norm. Solid: trained (band p05–p95 of the tokens, dashed: mean); dotted: the init snapshot.")


def compare_layers(reports: list[dict], out: Path):
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for i, r in enumerate(reports):
        b = r["trained"]["blocks"]
        s = _rel_depth(len(b))
        c = SERIES[i % len(SERIES)]
        axes[0].plot(s, [x["pre_attn"]["median"] for x in b], color=c, label=_label(r))
        axes[0].plot(s, [x["pre_attn"]["median"] for x in r["init"]["blocks"]], color=c, ls=":", lw=1.2)
        axes[1].plot(s, [x["rel_both"] for x in b], color=c, label=_label(r))
        axes[2].plot(s, [x["cos_both"] for x in b], color=c, label=_label(r))
    axes[0].set(yscale="log", ylabel="median ‖h_l‖", title="activations")
    axes[1].set(yscale="log", ylabel="‖a_l + m_l‖ / ‖h_l‖", title="relative contribution of each layer")
    axes[2].set(ylabel="cos(a_l + m_l, h_l)", title="cosine with the residual")
    axes[2].axhline(0, color=INK_2, lw=0.6)
    for ax in axes:
        ax.set_xlabel("relative depth l / (L − 1)")
        ax.legend(fontsize=7)
    _save(plt, fig, out, "compare_layers",
          "Trained runs on their probe windows, mean over tokens; dotted (left): the same run at init. "
          "x = position in the applied stack (loops unrolled).")


# -- cross-layer similarity (weights report) --------------------------------------------------------------------------

KIND_TITLE = {"mlp": "MLP units (gate, up, down)", "attn_qk": "heads: W_qᵀW_k", "attn_ov": "heads: W_o W_v"}
LAWS_CAPTION = ("Particles: MLP unit j = (gate_j, up_j, down_j), head h = W_qʰᵀW_kʰ or W_oʰW_vʰ, pre-norm gains folded into "
                "the input weights. Energy coefficient (2E|X−Y| − E|X−X'| − E|Y−Y'|)/(2E|X−Y|) between the empirical laws "
                "of two blocks, unbiased (mean 0 for equal laws); at init the blocks are i.i.d., so the init values are "
                "sampling noise. Drift: trained law of a block vs its own init law.")


def weights(r: dict, out: Path, slug: str):
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("seq_blue", BLUE_RAMP)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8.4))
    for j, kind in enumerate(KIND_TITLE):
        s = r["laws"][kind]
        top = max(max(map(max, s["energy"])), 1e-6)
        for i, key in enumerate(("energy", "energy_init")):
            ax = axes[i, j]
            im = ax.imshow(np.array(s[key]), vmin=0, vmax=top, cmap=cmap)
            ax.set(title=f"{KIND_TITLE[kind]} — {'trained' if i == 0 else 'init'}", xlabel="block k", ylabel="block l")
            ax.grid(False)
            fig.colorbar(im, ax=ax, shrink=0.8)
    _save(plt, fig, out, f"laws_{slug}",
          f"{_label(r)} step {r['step']}: energy coefficient between the unit laws of every pair of distinct blocks; "
          "each column shares its colour scale between trained (top) and init (bottom). " + LAWS_CAPTION)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for i, state in enumerate(("trained", "init")):
        f = r["functions"][state]
        im = axes[i].imshow(np.array(f["cos"]), vmin=-1, vmax=1, cmap="RdBu_r", aspect="auto")
        axes[i].set(title=f"cos(u_k(h_l), u_l(h_l)) — {state}", xlabel="block k", ylabel="applied position l")
        axes[i].grid(False)
    fig.colorbar(im, ax=axes, shrink=0.8)
    _save(plt, fig, out, f"functions_{slug}",
          f"{_label(r)}: update u_k(h) = block_k(h) − h of every distinct block k on the input h_l of applied position l, "
          "cosine with the block that actually runs there, mean over tokens of the probe windows.")


def compare_weights(reports: list[dict], out: Path):
    plt = _plt()
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.2))
    for j, kind in enumerate(KIND_TITLE):
        for i, r in enumerate(reports):
            s, c = r["laws"][kind], SERIES[i % len(SERIES)]
            if not s["energy_by_gap"]:
                continue
            g = np.arange(1, len(s["energy_by_gap"]) + 1)
            axes[0, j].plot(g, s["energy_by_gap"], color=c, marker="o", ms=3, label=_label(r))
            axes[0, j].plot(g, s["energy_init_by_gap"], color=c, ls=":", lw=1.2)
            adjacent = [s["energy"][l][l + 1] for l in range(len(s["energy"]) - 1)]
            depth = _rel_depth(len(s["energy"]))  # block l at l / (L - 1) in both curves
            axes[1, j].plot(depth[:-1], adjacent, color=c, marker="o", ms=3, label=f"{_label(r)}: l vs l+1")
            axes[1, j].plot(depth, s["energy_drift"], color=c, ls="--", lw=1.4,
                            label=f"{_label(r)}: l vs its init")
        axes[0, j].set(title=KIND_TITLE[kind], xlabel="block gap g", ylabel="energy coefficient, mean over l")
        axes[1, j].set(xlabel="relative depth of block l", ylabel="energy coefficient")
        for ax in axes[:, j]:
            ax.axhline(0, color=INK_2, lw=0.6)
            ax.legend(fontsize=6.5)
    _save(plt, fig, out, "compare_weights",
          "Top: distance between the unit laws of blocks l and l + g, mean over l (solid: trained; dotted: init, i.e. "
          "noise). A law continuous in depth gives small values at g = 1 that grow with g. Bottom: per block, distance "
          "to the next block (solid) and drift from its own init law (dashed): neighbours stay close in a non-trivial "
          "way when the solid line is far below the dashed one. " + LAWS_CAPTION)

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    for i, r in enumerate(reports):
        for state, ls in (("trained", "-"), ("init", ":")):
            f = r["functions"][state]
            cos, own = np.array(f["cos"]), f["own_block"]
            n = cos.shape[1]
            gaps = range(1, n)
            vals = [np.mean([cos[l, own[l] + g] for l in range(len(own)) if own[l] + g < n]) for g in gaps]
            ax.plot(list(gaps), vals, color=SERIES[i % len(SERIES)], ls=ls, marker="o" if ls == "-" else None, ms=3,
                    label=f"{_label(r)}" + ("" if state == "trained" else " (init)"))
    ax.axhline(0, color=INK_2, lw=0.6)
    ax.set(xlabel="block gap g", ylabel="mean cos(u_(l+g)(h_l), u_l(h_l))", title="are consecutive blocks the same function?")
    ax.legend(fontsize=7)
    _save(plt, fig, out, "compare_functions",
          "Block l + g applied to the input of block l, cosine of its update with block l's own update, mean over tokens "
          "and l. Solid: trained; dotted: init.")


# -- self-speculative decoding (speculate reports) ------------------------------------------------------------------

FAMILY_MARKER = {"stride": "o", "stride_after": "v", "first": "s", "skip": "^", "list": "D"}


def _family(spec: str) -> str:
    kind = spec.partition(":")[0]
    if spec == "all":
        return "all"
    if kind == "stride" and "@" in spec:
        return "stride_after"
    return kind if kind in FAMILY_MARKER else "list"


def compare_speculative(reports: list[dict], out: Path, name: str = "compare_speculative"):
    plt = _plt()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.4))
    runs = list(dict.fromkeys(r["run_id"] for r in reports))  # one colour per run; rescaled drafts dashed, unlabelled
    for r in reports:
        c = SERIES[runs.index(r["run_id"]) % len(SERIES)]
        ls, label = ("--", None) if r["rescale"] else ("-", _label(r))
        for family in sorted({_family(d["draft"]) for d in r["drafts"]} - {"all"}):
            rows = sorted((d for d in r["drafts"] if _family(d["draft"]) in (family, "all")), key=lambda d: d["kept_fraction"])
            kf = [d["kept_fraction"] for d in rows]
            m = FAMILY_MARKER[family]
            axes[0].plot(kf, [d["decoding"]["acceptance"] for d in rows], color=c, ls=ls, marker=m, ms=4,
                         label=label and f"{label} · {family}")
            axes[0].plot(kf, [d["teacher_forced"]["accept"] for d in rows], color=c, ls="none", marker=m, ms=6,
                         mfc="none", mew=1.0)
            axes[1].plot(kf, [d["decoding"]["speedup_estimate"] for d in rows], color=c, ls=ls, marker=m, ms=4,
                         label=label and f"{label} · {family}")
        if r["skip_one"]:
            s = _rel_depth(len(r["skip_one"]))
            axes[2].plot(s, [1 - d["accept"] for d in r["skip_one"]], color=c, ls=ls, marker="o", ms=3, label=label)
    axes[0].set(xlabel="fraction of applied layers kept by the draft", ylabel="acceptance per verified draft token",
                title="draft acceptance", ylim=(0, 1.02))
    axes[1].axhline(1, color=INK_2, lw=0.6)
    axes[1].set(xlabel="fraction of applied layers kept by the draft", ylabel="estimated speedup (cost model)",
                title="speculative decoding")
    axes[2].set(xlabel="relative depth of the skipped layer", ylabel="1 − acceptance (= TV distance)",
                title="effect of skipping one layer", yscale="log")
    for ax in axes:
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=6.5)
    r0 = reports[0]
    _save(plt, fig, out, name,
          f"{r0['prompts']} val prompts of {r0['prompt_length']} tokens, {r0['new_tokens']} new tokens, {r0['n_draft']} "
          f"drafted tokens per cycle, temperature {r0['temperature']:g}. Draft families: stride:S keeps every S-th applied "
          "layer (circles), stride:S@K keeps the first K layers then every S-th (down triangles), first:K exits after K "
          "layers (squares), skip:… drops listed layers (up triangles). Left: measured "
          "acceptance (filled) and teacher-forced expectation 1 − TV(p, q) on the probe windows (hollow). Middle: generated tokens per cost, "
          "a draft step costing the kept fraction of a full step and a verification one step (KV-cache assumption; "
          "no wall-clock measured). Right: teacher-forced 1 − acceptance when only that layer is skipped. "
          "Dashed: draft branches rescaled by applied / kept.")


def plot_runs(run_dirs: list[Path], out: Path) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    layer_reports, weight_reports, spec_reports = [], [], []
    for run_dir in run_dirs:
        slug = Path(run_dir).name
        if (r := latest(run_dir, "layers")) is not None:
            fig2(r, out, slug)
            norms(r, out, slug)
            layer_reports.append(r)
        if (r := latest(run_dir, "weights")) is not None:
            weights(r, out, slug)
            weight_reports.append(r)
        latest_per_setting = {}  # speculate_step_<step>_<setting>.json: keep the latest step of each setting
        for path in sorted((Path(run_dir) / "analysis").glob("speculate_step_*.json")):
            latest_per_setting["_".join(path.stem.split("_")[3:])] = path
        for path in latest_per_setting.values():
            spec_reports.append({**json.loads(path.read_text()), **_shape(run_dir)})
    if layer_reports:
        compare_layers(layer_reports, out)
    if weight_reports:
        compare_weights(weight_reports, out)
    settings = sorted({(r["n_draft"], r["temperature"]) for r in spec_reports})
    for n_draft, temperature in settings:  # one figure per decoding setting; rescaled drafts share it (dashed)
        group = [r for r in spec_reports if (r["n_draft"], r["temperature"]) == (n_draft, temperature)]
        compare_speculative(group, out, f"compare_speculative_n{n_draft}_t{temperature:g}")


def _shape(run_dir: Path) -> dict:
    config = json.loads((Path(run_dir) / "config.json").read_text())["config"]["model"]
    return {"width": config["width"], "depth": config["depth"], "loop_count": config.get("loop_count", 1)}
