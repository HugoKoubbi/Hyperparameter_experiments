"""Monte-Carlo summaries over initialization seeds (pure functions of per-seed samples).

- `mean_ci`: mean, standard deviation, standard error and a Student-t confidence interval.
- `paired_difference`: E[f_a - f_b] over the seeds both groups share (same seed integer = paired samples).
- `loglog_slope`: exponent p of stat(L) ~ L^p (stat = mean or sd over seeds), with a seed-bootstrap interval.
  When every depth has the same seed set, seeds are resampled jointly (paired bootstrap); otherwise per depth.
"""

from __future__ import annotations

import math

import numpy as np

# two-sided 95% Student-t quantiles t_{0.975, df}, df = 1..30; normal beyond
_T975 = (12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
         2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042)


def t975(df: int) -> float:
    return _T975[df - 1] if 1 <= df <= len(_T975) else 1.96


def mean_ci(values) -> dict:
    """Mean with a 95% Student-t interval; non-finite samples are counted, not averaged."""
    x = np.asarray([v for v in values if v is not None], dtype=float)
    finite = x[np.isfinite(x)]
    n = len(finite)
    out = {"n": n, "n_nonfinite": int(len(x) - n), "mean": None, "sd": None, "se": None, "lo": None, "hi": None}
    if n == 0:
        return out
    mean = float(finite.mean())
    out["mean"] = mean
    if n > 1:
        sd = float(finite.std(ddof=1))
        se = sd / math.sqrt(n)
        half = t975(n - 1) * se
        out.update(sd=sd, se=se, lo=mean - half, hi=mean + half)
    return out


def paired_difference(a: dict, b: dict) -> dict:
    """mean_ci of a[seed] - b[seed] over the seeds present (and finite) in both."""
    common = sorted(set(a) & set(b))
    diffs = [a[s] - b[s] for s in common if a[s] is not None and b[s] is not None
             and math.isfinite(a[s]) and math.isfinite(b[s])]
    return mean_ci(diffs)


def _stat(values: np.ndarray, stat: str) -> float:
    if stat == "mean":
        return float(values.mean())
    if stat == "sd":
        return float(values.std(ddof=1))
    if stat == "rms":
        return float(np.sqrt((values**2).mean()))
    raise ValueError(f"unknown stat {stat!r}")


def _slope(xs: np.ndarray, ys: np.ndarray) -> float:
    lx, ly = np.log(xs), np.log(ys)
    lx = lx - lx.mean()
    return float((lx * (ly - ly.mean())).sum() / (lx**2).sum())


def loglog_slope(samples: dict, stat: str = "mean", n_boot: int = 2000, seed: int = 0) -> dict:
    """Least-squares exponent of stat(L) against L in log-log, from samples = {L: {seed: value}}.

    Returns the point estimate, a 95% percentile bootstrap interval over seeds and the per-L statistic.
    Needs at least two depths, two finite samples per depth, and a positive statistic at every depth.
    """
    depths = sorted(samples)
    clean = {L: {s: v for s, v in samples[L].items() if v is not None and math.isfinite(v)} for L in depths}
    if len(depths) < 2 or any(len(clean[L]) < 2 for L in depths):
        return {"slope": None, "lo": None, "hi": None, "per_depth": {}}
    xs = np.asarray(depths, dtype=float)
    stats = np.asarray([_stat(np.asarray(list(clean[L].values())), stat) for L in depths])
    if (stats <= 0).any():
        return {"slope": None, "lo": None, "hi": None, "per_depth": dict(zip(depths, stats.tolist()))}
    rng = np.random.default_rng(seed)
    seed_sets = [sorted(clean[L]) for L in depths]
    paired = all(s == seed_sets[0] for s in seed_sets)
    boots = []
    for _ in range(n_boot):
        if paired:
            pick = rng.integers(0, len(seed_sets[0]), len(seed_sets[0]))
            draws = [np.asarray([clean[L][seed_sets[0][i]] for i in pick]) for L in depths]
        else:
            draws = [np.asarray(list(clean[L].values()))[rng.integers(0, len(clean[L]), len(clean[L]))] for L in depths]
        b = np.asarray([_stat(d, stat) for d in draws])
        if (b > 0).all():
            boots.append(_slope(xs, b))
    lo, hi = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))) if boots else (None, None)
    return {"slope": _slope(xs, stats), "lo": lo, "hi": hi, "paired": paired,
            "per_depth": dict(zip(depths, stats.tolist()))}
