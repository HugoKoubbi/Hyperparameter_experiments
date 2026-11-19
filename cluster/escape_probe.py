"""Short local runs of the Stage A shape that measure the early escape from the loss-7 plateau.

  .venv/bin/python cluster/escape_probe.py --device mps --steps 400 --arm base --alpha 1 --depth 4 --mult 1 --seed 0

Same configuration as Stage A (width 256, 4 heads, batch 64 x 512 tokens, AdamW, warmup 152 steps then linear decay
scheduled for the full 1,525-step run), but on the local 4,096-token FineWeb sample and stopped after --steps.
Arms change one thing: base_depth2 (param.base_depth = 2), attn_inv_width (attention logits x 1/width),
wd0 (no weight decay), clip1 (gradient clipping at 1). Prints and appends to
results/seed_transfer/lr_drift/escape_probe.jsonl: the step at which the 50-step-smoothed training loss falls below
6 and 5, and the mean training loss over the last 50 steps.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from depthlab.config import from_dict, validate  # noqa: E402
from depthlab.data import TokenStream  # noqa: E402
from depthlab.model import lm_loss  # noqa: E402
from depthlab.optim import lr_scale, set_lr  # noqa: E402
from depthlab.train import build  # noqa: E402

ARMS = {
    "base": {},
    "base_depth2": {"param.base_depth": 2},
    "attn_inv_width": {"model.attn_scale": "inv_width"},
    "wd0": {"optim.weight_decay": 0.0},
    "clip1": {"optim.grad_clip": 1.0},
}


def make_cfg(arm, alpha, depth, mult, seed, device):
    tpl = json.loads(next((ROOT / "runs/seed_transfer/stage_a").glob("L8_s0_x1/config.json")).read_text())["config"]
    c = copy.deepcopy(tpl)
    c["model"]["depth"] = depth
    c["param"]["alpha"] = alpha
    c["optim"]["lr"] = 4e-3 * mult
    c["optim"]["impl"] = "standard"
    c["data"]["manifest"] = "data/fineweb_30k/manifest.json"
    c["train"].update(seed=seed, device=device, precision="fp32", compile=False)
    c["logging"].update(wandb=False, mode="disabled")
    for key, value in ARMS[arm].items():
        sec, field = key.split(".")
        c[sec][field] = value
    cfg = from_dict(c)
    validate(cfg)
    return cfg


def run(cfg, steps):
    device = cfg.train.device
    model, _, opt = build(cfg, device)
    stream = TokenStream(cfg.data.manifest, cfg.model.context_length, cfg.data.data_seed)
    mb, accum, gbt = cfg.data.microbatch_sequences, cfg.data.accumulation_steps, cfg.global_batch_tokens
    params = [p for p in model.parameters() if p.requires_grad]
    cursor, tokens, losses, norms = 0, 0, [], []
    for _ in range(steps):
        set_lr(opt, cfg.optim.lr, lr_scale(tokens, cfg))
        tot = 0.0
        for _ in range(accum):
            x, y = stream.batch(cursor, mb)
            cursor += mb
            loss = lm_loss(model(x.to(device)), y.to(device))
            (loss / accum).backward()
            tot += loss.item() / accum
        clip = cfg.optim.grad_clip
        norms.append(float(torch.nn.utils.clip_grad_norm_(params, clip if clip is not None else float("inf"))))
        opt.step()
        opt.zero_grad(set_to_none=True)
        tokens += gbt
        losses.append(tot)
    sm = np.convolve(losses, np.ones(50) / 50, mode="valid")  # sm[i] = mean of steps i+1 .. i+50
    hit = {t: next((i + 50 for i, v in enumerate(sm) if v < t), None) for t in (6.0, 5.0)}
    return {"to6": hit[6.0], "to5": hit[5.0], "loss_last50": float(np.mean(losses[-50:])),
            "loss_at": {s: float(np.mean(losses[s - 25:s])) for s in (100, 200, 300, 400) if s <= steps},
            "grad_norm_median": float(np.median(norms))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="mps")
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--arm", default="base", choices=sorted(ARMS))
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--mult", type=float, nargs="+", default=[1.0])
    ap.add_argument("--seed", type=int, nargs="+", default=[0])
    args = ap.parse_args()
    dest = ROOT / "results/seed_transfer/lr_drift/escape_probe.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    for m in args.mult:
        for s in args.seed:
            t0 = time.time()
            r = run(make_cfg(args.arm, args.alpha, args.depth, m, s, args.device), args.steps)
            rec = {"arm": args.arm, "alpha": args.alpha, "depth": args.depth, "mult": m, "seed": s,
                   "steps": args.steps, "seconds": round(time.time() - t0), **r}
            print(json.dumps(rec), flush=True)
            with open(dest, "a") as f:
                f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
