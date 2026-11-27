"""House style for hyperparameter-transfer figures, after Complete^(d)P (Mlodozeniec, Ablin et al., arXiv:2512.22382,
Figures 2-5): final loss against the hyperparameter on a log axis, one colour per model size on a red (small) -> blue
(large) ramp, every run a small dot, a thick translucent smooth curve through the per-setting means, a black cross at
each curve's optimum, the legend inside the panel with a title ("Depth", "Width"), a small grey "Min:" note at the best
loss, serif type, no grid, left and bottom spines only, the y-range clipped just above the interesting region.

  import transfer_style as ts
  ts.apply_rc()
  ts.transfer_panel(ax, [{"label": "8", "color": c, "x": lrs, "y": losses, "opt": 1.2e-2}, ...], legend_title="Depth")
"""

from __future__ import annotations

import math

import numpy as np

# Small -> large: brick red, mauve, cornflower blue (the paper's ramp). Ordinal: a legend always names the sizes.
SIZE_RAMP = ("#c8413c", "#a4628f", "#3f6fc9")
ALPHA_COLOR = {0.5: "#2a78d6", 0.75: "#eb6834", 1.0: "#1baf7a"}  # categorical, as in seed_transfer_analysis
INK, MUTED = "#1a1a1a", "#6b6b6b"


def apply_rc() -> None:
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
        "legend.fontsize": 6.5, "legend.title_fontsize": 7, "legend.frameon": False,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "axes.edgecolor": INK, "axes.linewidth": 0.8, "xtick.direction": "out", "ytick.direction": "out",
        "xtick.major.size": 3, "xtick.minor.size": 1.6, "ytick.major.size": 3,
        "savefig.bbox": "tight", "savefig.dpi": 200, "figure.dpi": 110,
    })


def size_colors(n: int) -> list:
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("size", SIZE_RAMP)
    return [cmap(t) for t in (np.linspace(0, 1, n) if n > 1 else [0.0])]


def pchip(x: np.ndarray, y: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """Monotone piecewise-cubic (Fritsch-Carlson) interpolation: smooth, no overshoot between the points."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3:
        return np.interp(xs, x, y)
    h, d = np.diff(x), np.diff(y) / np.diff(x)
    m = np.zeros_like(y)
    for i in range(1, len(x) - 1):
        if d[i - 1] * d[i] > 0:
            w1, w2 = 2 * h[i] + h[i - 1], h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    m[0], m[-1] = d[0], d[-1]
    k = np.clip(np.searchsorted(x, xs) - 1, 0, len(x) - 2)
    t = (xs - x[k]) / h[k]
    h00, h10, h01, h11 = 2 * t**3 - 3 * t**2 + 1, t**3 - 2 * t**2 + t, -2 * t**3 + 3 * t**2, t**3 - t**2
    return h00 * y[k] + h10 * h[k] * m[k] + h01 * y[k + 1] + h11 * h[k] * m[k + 1]


def smooth(x: np.ndarray, y: np.ndarray, xs: np.ndarray, bandwidth: float = 0.75) -> np.ndarray:
    """Local quadratic regression (tricube weights, half-width `bandwidth` in x units, widened to cover at least 4
    points): a smooth curve through noisy means that still follows the steep walls of a loss landscape."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 4:
        return pchip(x, y, xs) if len(x) >= 2 else np.full_like(xs, y[0])
    out = np.empty_like(xs, dtype=float)
    for i, x0 in enumerate(xs):
        d = np.abs(x - x0)
        h = max(bandwidth, np.sort(d)[min(4, len(d) - 1)] * 1.01)
        w = np.clip(1 - (d / h) ** 3, 0, None) ** 3
        sw = np.sqrt(w)
        A = np.column_stack([np.ones_like(x), x - x0, (x - x0) ** 2]) * sw[:, None]
        coef, *_ = np.linalg.lstsq(A, y * sw, rcond=None)
        out[i] = coef[0]
    return out


def spline(x: np.ndarray, y: np.ndarray, xs: np.ndarray, lam: float = 3e-4) -> np.ndarray:
    """Penalised smoothing spline on the grid xs (Whittaker smoother): minimises sum (y_i - f(x_i))^2 + lam * sum of
    squared second differences of f per unit x^2. Smooth through noisy means, bends gradually at the walls instead of
    overshooting them. xs must cover x; lam is in (x units)^4, so it does not depend on the grid density."""
    x, y, xs = np.asarray(x, float), np.asarray(y, float), np.asarray(xs, float)
    if len(x) < 3:
        return pchip(x, y, xs) if len(x) >= 2 else np.full_like(xs, y[0])
    n, h = len(xs), xs[1] - xs[0]
    # linear interpolation weights of each data point on the grid
    k = np.clip(np.searchsorted(xs, x) - 1, 0, n - 2)
    t = (x - xs[k]) / h
    B = np.zeros((len(x), n))
    B[np.arange(len(x)), k] = 1 - t
    B[np.arange(len(x)), k + 1] = t
    D = np.diff(np.eye(n), 2, axis=0) / h**2
    A = B.T @ B + lam * h * (D.T @ D)
    return np.linalg.solve(A, B.T @ y)


def transfer_panel(ax, groups: list[dict], *, legend_title: str | None = None, ymax: float | None = None,
                   ymin: float | None = None, span: float = 0.45, xlabel: str = r"learning rate $\eta_{base}$",
                   ylabel: str | None = "final validation loss", title: str | None = None, min_note: bool = True,
                   legend_loc: str = "upper right", logx: bool = True, dots: bool = True) -> dict:
    """groups: {"label", "color", "x", "y"} with one entry per run (repeated x = seeds), optional "opt" (the optimum's
    x, e.g. a parabola vertex; default: the best mean) and "ls". Non-finite y are dropped. Returns {label: (x*, y*)}."""
    from matplotlib.lines import Line2D

    bw = math.log(2) if logx else None  # one octave on a log axis
    clean = []
    for g in groups:
        x, y = np.asarray(g["x"], float), np.asarray(g["y"], float)
        ok = np.isfinite(y) & np.isfinite(x)
        clean.append((x[ok], y[ok]))
    means = [min(y[x == v].mean() for v in np.unique(x)) for x, y in clean if len(x)]
    best = min(means) if means else math.inf
    lo = ymin if ymin is not None else best - 0.06 * span
    hi = ymax if ymax is not None else best + span
    cap = hi + 0.25 * (hi - lo)  # runs far off the top (blown up) would bend the smoother: cap them just above view

    def curve(a, b, c):
        b = np.minimum(b, cap)
        grid = np.linspace(a.min(), a.max(), 240)
        f = spline(a, b, grid, lam=(bw if bw else np.ptp(a) / 8) ** 4 * 4e-2)
        return np.interp(c, grid, f)

    handles, out = [], {}
    for g, (x, y) in zip(groups, clean):
        if not len(x):
            continue
        ux = np.unique(x)
        my = np.array([y[x == v].mean() for v in ux])
        lx = np.log(ux) if logx else ux
        if dots:
            ax.scatter(x, y, s=9, color=g["color"], linewidths=0, zorder=3)
        if len(ux) >= 2:
            xs = np.linspace(lx.min(), lx.max(), 200)
            ax.plot(np.exp(xs) if logx else xs, curve(lx, my, xs), color=g["color"], lw=2.6, alpha=0.38,
                    ls=g.get("ls", "-"), solid_capstyle="round", zorder=2)
        xo = g.get("opt")
        if xo is None or not (ux.min() <= xo <= ux.max()):
            xo = ux[int(np.argmin(my))]
        yo = float(curve(lx, my, np.array([math.log(xo) if logx else xo]))[0]) if len(ux) >= 2 else float(my[0])
        ax.plot([xo], [yo], marker="x", color=INK, ms=4, mew=1.1, zorder=4, ls="none")
        out[g["label"]] = (float(xo), yo)
        handles.append(Line2D([], [], marker="o", ls="none", ms=3.5, color=g["color"], label=g["label"]))
    if logx:
        from matplotlib.ticker import LogLocator, NullFormatter

        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10))
        ax.xaxis.set_minor_formatter(NullFormatter())  # labels at powers of ten only, as in the paper
    if math.isfinite(best):
        ax.set_ylim(lo, hi)
        if min_note:
            ax.text(0.98, 0.02, f"Min: {best:.3f}", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5,
                    color=MUTED)
    if handles and legend_title is not None:
        ax.legend(handles=handles, title=legend_title, loc=legend_loc, handletextpad=0.1, labelspacing=0.25,
                  borderaxespad=0.2, alignment="left")
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    return out
