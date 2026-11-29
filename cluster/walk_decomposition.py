"""Decompose the weight motion between two checkpoints of one run into confined increment, radial growth and drift.

For each group, between steps s0 < s1 (weights W0 at s0, W1 at s1, decay factor k = prod (1 - eta_t lambda)):
  d          = W1 - k W0: the increment net of decay
  walk       = |d|^2 / (C sum eta_t^2): against independent unit steps (pure momentum noise with rms(U) 0.215: 0.86
               over 500 steps, cluster/adam_walk_sim.py); below it = confined
  radial     = 2 k <W0, d> / (C sum eta_t^2): the increment's share of the norm growth
  dnorm      = (|W1|^2 - k^2 |W0|^2) / (C sum eta_t^2) = walk + radial: the c^2 the norm balance measures
  cos_prev   = cos(d, W0 - p W_init): does the increment continue the displacement accumulated before s0 (a drift)?
  disp/walk  = |W - p W_init|^2 against the zero-parameter walk model, at s0 and s1
Pure noise expectation of `walk` for k steps: rms^2 (1 + 2 sum_{l<k} (1 - l/k) beta1^l).

  .venv/bin/python cluster/walk_decomposition.py RUN_DIR_AT_S0 RUN_DIR_AT_S1
  -> results/gradient_probe/walk_<run>_<s0>_<s1>.json
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from depthlab import checkpoint as ckpt  # noqa: E402
from depthlab.config import from_dict  # noqa: E402
from depthlab.init_state import load_init  # noqa: E402
from depthlab.monitor import group_of  # noqa: E402
from depthlab.optim import lr_scale  # noqa: E402

GROUPS = ("attn_qkv", "attn_out", "mlp_in", "mlp_out", "embedding", "readout")
OUT = ROOT / "results" / "gradient_probe"


def noise_walk(k: int, rms: float = 0.215, b1: float = 0.9) -> float:
    return rms ** 2 * (1 + 2 * sum((1 - l / k) * b1 ** l for l in range(1, k)))


def main() -> None:
    da, db = (ROOT / sys.argv[1]).resolve(), (ROOT / sys.argv[2]).resolve()
    a = ckpt.load(ckpt.latest_full(da), "full")
    b = ckpt.load(ckpt.latest_full(db), "full")
    s0, s1 = a["step"], b["step"]
    init = load_init(da)["model"]
    cfg = from_dict(a["config"])
    groups = a["optimizer"]["param_groups"]
    mult = {n: g["lr_mult"] for g in groups for n in g["tensor_names"]}
    lam = {n: g["weight_decay"] for g in groups for n in g["tensor_names"]}
    sc = np.array([lr_scale(t * cfg.global_batch_tokens, cfg) for t in range(s1)])
    agg = defaultdict(lambda: defaultdict(float))
    for n, W1 in b["model"].items():
        g, _ = group_of(n)
        if g not in GROUPS:
            continue
        Wi, W0, W1 = init[n].float(), a["model"][n].float(), W1.float()
        e = cfg.optim.lr * mult[n] * sc
        f = 1 - e * lam[n]
        k = float(np.prod(f[s0:s1]))
        d = W1 - k * W0
        C = W0.numel()
        A = agg[g]
        ee = float((e[s0:s1] ** 2).sum()) * C
        A["ee"] += ee
        A["dd"] += float((d * d).sum())
        A["radial"] += 2 * k * float((W0 * d).sum())
        A["dnorm"] += float((W1 * W1).sum() - k * k * (W0 * W0).sum())
        D0 = W0 - float(np.prod(f[:s0])) * Wi
        A["d_D0"] += float((d * D0).sum())
        A["D0D0"] += float((D0 * D0).sum())
        for K, W in ((s0, W0), (s1, W1)):
            keep = np.append(np.cumprod(f[:K][::-1])[::-1][1:], 1.0)
            D = W - float(np.prod(f[:K])) * Wi
            A[f"disp{K}"] += float((D * D).sum())
            A[f"walk{K}"] += float(np.sum((e[:K] * keep) ** 2)) * C
    res = {"run": da.name, "steps": [s0, s1], "noise_walk": noise_walk(s1 - s0), "groups": {}}
    print(f"{da.name}: steps {s0} -> {s1}; pure-noise walk over {s1 - s0} steps = {res['noise_walk']:.2f}")
    for g in GROUPS:
        A = agg[g]
        r = {"walk": A["dd"] / A["ee"], "radial": A["radial"] / A["ee"], "dnorm": A["dnorm"] / A["ee"],
             "cos_prev": A["d_D0"] / np.sqrt(A["dd"] * A["D0D0"]),
             "disp_over_walk_model": [A[f"disp{s0}"] / A[f"walk{s0}"], A[f"disp{s1}"] / A[f"walk{s1}"]]}
        res["groups"][g] = r
        print(f"  {g:9s} walk {r['walk']:.2f}  radial {r['radial']:+.2f}  dnorm (c^2) {r['dnorm']:.2f}  "
              f"cos(d, prior displacement) {r['cos_prev']:+.3f}  displacement/walk model {r['disp_over_walk_model'][0]:.2f}"
              f" -> {r['disp_over_walk_model'][1]:.2f}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"walk_{da.name}_{s0}_{s1}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
