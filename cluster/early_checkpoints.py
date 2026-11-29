"""Replay the first steps of a recipe-2 run from its exact initialization and save early checkpoints with Adam state.

The finished runs kept only their final checkpoint, so the early phase cannot be probed from them. This rebuilds the
run's model and optimizer (same seed, same init, same AdamW settings and LR schedule) and trains its first steps on
held-out windows of the same corpus (the training shards are not on the laptop), saving each requested step as a
run directory that cluster/param_assumptions.py and cluster/step_alignment.py read like any other:
runs/probe_ckpts/early_<run>_step<k>/{config.json, latest.json, checkpoints/step_<k>/state.pt}.

  .venv/bin/python cluster/early_checkpoints.py runs/hp_transfer/xfer100m_w512/p4_a1_L8_s0_x1 --steps 10,50,200
"""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from depthlab import checkpoint as ckpt  # noqa: E402
from depthlab.config import from_dict, validate  # noqa: E402
from depthlab.data import fixed_windows  # noqa: E402
from depthlab.model import lm_loss  # noqa: E402
from depthlab.optim import lr_scale, set_lr  # noqa: E402


def main():
    from depthlab.train import build

    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--steps", default="10,50,200")
    ap.add_argument("--micro", type=int, default=8)
    args = ap.parse_args()
    steps = sorted(int(s) for s in args.steps.split(","))
    src = (ROOT / args.run).resolve()
    raw = json.loads((src / "config.json").read_text())
    cfg = from_dict(raw.get("config", raw))
    validate(cfg)
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    model, scaling, optimizer = build(cfg, "cpu")  # init drawn on the CPU exactly as in training
    model.to(dev)
    from depthlab.optim import build_optimizer

    optimizer = build_optimizer(model, scaling, cfg, dev)  # on the device parameters
    model.train()
    B = cfg.data.microbatch_sequences * cfg.data.accumulation_steps
    L = cfg.model.context_length
    # skip the first 1000 windows (used by the probes as their fixed sets)
    xs, ys, _ = fixed_windows(cfg.data.manifest, "val", 1000 + max(steps) * B, L)
    xs, ys = xs[1000:], ys[1000:]
    t0 = time.perf_counter()
    tokens = 0
    for k in range(1, max(steps) + 1):
        set_lr(optimizer, cfg.optim.lr, lr_scale(tokens, cfg))
        optimizer.zero_grad(set_to_none=True)
        for i in range(0, B, args.micro):
            j = (k - 1) * B + i
            (lm_loss(model(xs[j:j + args.micro].to(dev)), ys[j:j + args.micro].to(dev)) * (args.micro / B)).backward()
        optimizer.step()
        tokens += cfg.global_batch_tokens
        if k in steps:
            dst = ROOT / "runs" / "probe_ckpts" / f"early_{src.name}_step{k}"
            (dst / "checkpoints").mkdir(parents=True, exist_ok=True)
            shutil.copy(src / "config.json", dst / "config.json")
            payload = {"schema_version": ckpt.SCHEMA_VERSION, "kind": "full", "step": k, "tokens": tokens,
                       "model": {n: t.detach().cpu() for n, t in model.state_dict().items()},
                       "config": raw.get("config", raw), "replay": True}
            sd = optimizer.state_dict()  # its per-parameter dicts are the live state: copy, never modify
            payload["optimizer"] = {"param_groups": sd["param_groups"],
                                    "state": {i: {k: (v.detach().cpu().clone() if torch.is_tensor(v) else v)
                                                  for k, v in st.items()} for i, st in sd["state"].items()}}
            cdir = dst / "checkpoints" / f"step_{k:08d}"
            cdir.mkdir(parents=True, exist_ok=True)
            torch.save(payload, cdir / "state.pt")
            (dst / "latest.json").write_text(json.dumps({"step": k, "path": f"checkpoints/step_{k:08d}"}))
            print(f"saved step {k} ({time.perf_counter() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
