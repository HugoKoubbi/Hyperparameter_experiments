"""Mean gradient of one run at two of its checkpoints (e.g. steps 1500 and 2000): persistence over hundreds of steps,
and whether the mean step at the later one pulls back the displacement in between. Same quantities as
cluster/gradient_persistence.py (cross-half inner products, Adam units with v from separate windows at the earlier checkpoint).

  .venv/bin/python cluster/gradient_lag_pair.py RUN_DIR_EARLY RUN_DIR_LATE
"""
import json
import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cluster"))
from depthlab import checkpoint as ckpt  # noqa: E402
from depthlab.config import from_dict, validate  # noqa: E402
from depthlab.data import fixed_windows  # noqa: E402
from depthlab.monitor import group_of  # noqa: E402
from depthlab.optim import lr_scale  # noqa: E402
from gradient_persistence import GROUPS, OUT, adam_v, mean_grads  # noqa: E402


def load(run_dir, dev):
    from depthlab.train import build

    raw = json.loads((run_dir / "config.json").read_text())
    cfg = from_dict(raw.get("config", raw))
    validate(cfg)
    payload = ckpt.load(ckpt.latest_full(run_dir), "full")
    model, _, optimizer = build(cfg, dev)
    model.load_state_dict(payload["model"], strict=True)
    model.train()
    lam = {n: g["weight_decay"] for g in optimizer.param_groups for n in g["tensor_names"]}
    mult = {n: g["lr_mult"] for g in optimizer.param_groups for n in g["tensor_names"]}
    return cfg, payload["step"], model, lam, mult


def main():
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    a, b = (ROOT / sys.argv[1]).resolve(), (ROOT / sys.argv[2]).resolve()
    cfg, s0, m0, lam, mult = load(a, dev)
    _, s1, m1, _, _ = load(b, dev)
    micro, half = 8, 24
    xa, ya, _ = fixed_windows(cfg.data.manifest, "val", 4 * half * micro, cfg.model.context_length)
    xs, ys = xa[:2 * half * micro].to(dev), ya[:2 * half * micro].to(dev)
    xn, yn = xa[2 * half * micro:].to(dev), ya[2 * half * micro:].to(dev)
    B = cfg.data.microbatch_sequences * cfg.data.accumulation_steps
    t0 = {n: p for n, p in m0.named_parameters() if group_of(n)[0] in GROUPS}
    t1 = {n: p for n, p in m1.named_parameters() if group_of(n)[0] in GROUPS}
    h0, sq, nmb = mean_grads(m0, t0, xs, ys, micro)
    h1, _, _ = mean_grads(m1, t1, xs, ys, micro)
    v = adam_v(m0, t0, xn, yn, micro, B)
    norm = {n: torch.where(v[n] > 0, v[n].rsqrt(), torch.zeros_like(v[n])) for n in t0}
    u0 = [{n: h[n] * norm[n] for n in t0} for h in h0]
    u1 = [{n: h[n] * norm[n] for n in t0} for h in h1]
    # sum of scheduled LRs between the checkpoints, per tensor
    steps = range(s0, s1)
    lrsum = sum(lr_scale(t * cfg.global_batch_tokens, cfg) for t in steps) * cfg.optim.lr
    res = {"early": str(a.relative_to(ROOT)), "late": str(b.relative_to(ROOT)), "steps": [s0, s1], "groups": {}}
    for g in GROUPS:
        names = [n for n in t0 if group_of(n)[0] == g]
        dot = lambda x, y: sum(float((x[n] * y[n]).sum()) for n in names)  # noqa: E731
        e00, e11 = dot(u0[0], u0[1]), dot(u1[0], u1[1])
        e01 = (dot(u0[0], u1[1]) + dot(u0[1], u1[0])) / 2
        delta = {n: t1[n].detach() - t0[n].detach() for n in names}
        dd = sum(float((delta[n] ** 2).sum()) for n in names)
        ub = {n: (u1[0][n] + u1[1][n]) / 2 for n in names}
        du = sum(lrsum * mult[n] * float((delta[n] * ub[n]).sum()) for n in names)
        # the same for the decay: how much of delta the decay would undo over the interval (radial, for scale)
        dec = sum(lrsum * mult[n] * lam[n] * float((delta[n] * t1[n].detach()).sum()) for n in names)
        res["groups"][g] = {"corr": e01 / math.sqrt(e00 * e11) if e00 > 0 and e11 > 0 else float("nan"),
                            "energy_ratio": e11 / e00 if e00 > 0 else float("nan"),
                            "restore": du / dd, "decay_restore": dec / dd}
        r = res["groups"][g]
        print(f"{g:9s} corr(u_{s0}, u_{s1}) {r['corr']:+.3f}  restore over interval {r['restore']:+.3f} "
              f"(decay {r['decay_restore']:+.3f})  |u|^2 ratio {r['energy_ratio']:.2f}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"pair_{a.name}_{s0}_{s1}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
