"""Predict the hidden-matrix displacement |W_K - W_0| / |W_0| over training, with no fitted parameter, and compare.

Three references per run (exact LR schedule, decay, init of the run's config):
  noise   Adam fed pure Gaussian gradient noise (bias correction and momentum included), decoupled decay; simulated
          per coordinate.  This is the walk model with its early ballistic phase: for k << (1+b1)/(1-b1) = 19 steps
          the momentum-correlated steps add linearly, after that they diffuse (unit steps in sqrt(k)).
  walk    the closed form sqrt(sum eta_k^2 keep_k^2) / sigma_0 (rms(U) = 1 diffusion, cluster/wd_shrinkage.py).
  aligned sum eta_k keep_k / sigma_0: every step in the same direction with rms 1 (upper bound).
Measured: per-block, per-branch |dW|/|W0| from cluster/param_assumptions.py (early replays at steps 10/50/150, the
intermediate checkpoints at 1500-2500, the finals at 3051).

  .venv/bin/python cluster/displacement_time_model.py    # -> results/param_assumptions/displacement_time.{json,txt}
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cluster"))
from wd_shrinkage import load_cfg  # noqa: E402

RES = ROOT / "results" / "param_assumptions"
CK = ROOT / "runs" / "probe_ckpts"

# (label, config dir, measured json, step)
POINTS = []
for a in ("0.5", "1"):
    for s in (10, 50, 150):
        POINTS.append((f"a{a} L8 x1", CK / f"early_p4_a{a}_L8_s0_x1_step{s}",
                       RES / f"early_p4_a{a}_L8_s0_x1_step{s}_step{s}.json", s))
    POINTS.append((f"a{a} L8 x1", CK / f"early_p4_a{a}_L8_s0_x1_step50", RES / f"p4_a{a}_L8_s0_x1_step3051.json", 3051))
POINTS += [
    ("a1 L8 x0.5 s5", CK / "p4_a1_L8_s5_x0.5", RES / "p4_a1_L8_s5_x0.5_step1500.json", 1500),
    ("a1 L8 x0.5 s5", CK / "p4_a1_L8_s5_x0.5", RES / "p4_a1_L8_s5_x0.5_step2000_step2000.json", 2000),
    ("a1 L8 x0.5 s4", CK / "p4_a1_L8_s4_x0.5", RES / "p4_a1_L8_s4_x0.5_step2000.json", 2000),
    ("a0.5 L8 x0.5 s6", CK / "p4_a0.5_L8_s6_x0.5", RES / "p4_a0.5_L8_s6_x0.5_step2500.json", 2500),
    ("a0.5 L8 x0.5 s6", CK / "p4_a0.5_L8_s6_x0.5", RES / "p4_a0.5_L8_s6_x0.5_final_step3051.json", 3051),
]


def hidden_schedule(cfg):
    from depthlab.optim import lr_scale
    from depthlab.parameterization import scaling_for

    sp = scaling_for(cfg)
    r = sp.rules["hidden_matrix"]
    T = cfg.total_steps
    e = cfg.optim.lr * r.lr_mult * np.array([lr_scale(t * cfg.global_batch_tokens, cfg) for t in range(T)])
    return e, r.weight_decay, r.init_std, sp.betas


def adam_noise(e, lam, sigma0, betas, n=20000, seed=0):
    """|W_k - W_0|/|W_0| for k = 0..T of Adam on pure N(0,1) gradient noise (eps negligible), decoupled decay."""
    rng = np.random.default_rng(seed)
    b1, b2 = betas
    w0 = rng.standard_normal(n) * sigma0
    w = w0.copy()
    m = np.zeros(n)
    v = np.zeros(n)
    out = [0.0]
    for t, eta in enumerate(e, start=1):
        g = rng.standard_normal(n)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        u = (m / (1 - b1**t)) / np.sqrt(v / (1 - b2**t))
        w = (1 - eta * lam) * w - eta * u
        out.append(float(np.linalg.norm(w - w0) / np.linalg.norm(w0)))
    return np.array(out)


def closed_forms(e, lam, sigma0, K):
    ek = e[:K]
    f = 1 - ek * lam
    keep = np.append(np.cumprod(f[::-1])[::-1][1:], 1.0)
    p = float(np.prod(f))
    walk = math.sqrt(np.sum((ek * keep) ** 2) + (1 - p) ** 2 * sigma0**2) / sigma0
    aligned = float(np.sum(ek * keep)) / sigma0
    return walk, aligned, float(np.sum(ek) * lam)


def measured(path):
    d = json.loads(Path(path).read_text())
    att = [b["attn"]["disp"] for b in d["blocks"]]
    mlp = [b["mlp"]["disp"] for b in d["blocks"]]
    return float(np.median(att)), float(np.median(mlp)), float(min(att + mlp)), float(max(att + mlp))


def main():
    sims, rows = {}, []
    for label, cdir, mpath, K in POINTS:
        if not mpath.exists():
            print("missing", mpath)
            continue
        cfg = load_cfg(cdir)
        e, lam, s0, betas = hidden_schedule(cfg)
        key = (round(float(e.max()), 8), lam)
        if key not in sims:
            sims[key] = adam_noise(e, lam, s0, betas)
        noise = float(sims[key][K])
        walk, aligned, S = closed_forms(e, lam, s0, K)
        att, mlp, lo, hi = measured(mpath)
        rows.append(dict(run=label, step=K, S=S, eta_h_peak=float(e.max()), noise=noise, walk=walk, aligned=aligned,
                         attn=att, mlp=mlp, lo=lo, hi=hi, attn_over_noise=att / noise, mlp_over_noise=mlp / noise))
    RES.joinpath("displacement_time.json").write_text(json.dumps(rows, indent=1))
    hdr = f"{'run':16s} {'step':>5s} {'S':>6s} {'noise':>7s} {'walk':>7s} {'aligned':>8s} {'attn':>6s} {'mlp':>6s} " \
          f"{'range':>12s} {'att/n':>6s} {'mlp/n':>6s}"
    lines = [hdr]
    for r in rows:
        lines.append(f"{r['run']:16s} {r['step']:5d} {r['S']:6.3f} {r['noise']:7.3f} {r['walk']:7.3f} {r['aligned']:8.2f} "
                     f"{r['attn']:6.3f} {r['mlp']:6.3f} {r['lo']:5.2f}-{r['hi']:<6.2f} {r['attn_over_noise']:6.2f} "
                     f"{r['mlp_over_noise']:6.2f}")
    txt = "\n".join(lines)
    RES.joinpath("displacement_time.txt").write_text(txt + "\n")
    print(txt)


if __name__ == "__main__":
    main()
