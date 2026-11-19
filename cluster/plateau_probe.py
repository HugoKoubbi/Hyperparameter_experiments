"""Instrumented first steps of a Stage A run: what happens on the loss-7 plateau.

Usage: PYTHONPATH=. .venv/bin/python cluster/plateau_probe.py OUT.json STEPS override [override ...]
Runs on MPS on the local 27M-token FineWeb sample (data/fineweb_30k, 4,096-token BPE), Stage A shape, alpha 1.
Every 10 steps, on a fixed probe batch:
  loss, direct-path loss (embedding -> final norm -> readout, no blocks),
  common-mode share of the final residual stream and of the embedding rows,
  token dependence of the normalized final stream.
"""
import json, sys, time
import torch
from depthlab.config import load
from depthlab.data import TokenStream
from depthlab.model import lm_loss
from depthlab.optim import lr_scale, set_lr
from depthlab.train import build

out, steps, overrides = sys.argv[1], int(sys.argv[2]), sys.argv[3:]
cfg = load("configs/seed_transfer/stage_a/a0.5_L4_s2_x0.75.json",
           ["data.manifest=data/fineweb_30k/manifest.json", "train.device=mps", "logging.wandb=false",
            "param.alpha=1.0", "train.seed=0", *overrides])
dev = "mps"
model, scaling, opt = build(cfg, dev)
stream = TokenStream(cfg.data.manifest, cfg.model.context_length, cfg.data.data_seed)
px, py = stream.batch(10**6, 8)  # fixed probe batch, outside the windows trained on in 300 steps
px, py = px.to(dev), py.to(dev)


def share(v):
    """|mean over rows|^2 / mean |row|^2: 1 = every row identical, ~0 = no shared component."""
    m = v.mean(0)
    return float(m.pow(2).sum() / v.pow(2).sum(-1).mean())


@torch.no_grad()
def probe(step):
    tr = {}
    loss = float(lm_loss(model(px, trace=tr), py))
    direct = float(lm_loss(model(px, layers=[]), py))
    h = tr["resid_final"].reshape(-1, cfg.model.width).float()
    xo = tr["final_norm_out"].reshape(-1, cfg.model.width).float()
    used = torch.unique(px)
    E = model.embedding.weight[used].float()
    e_tok = model.embedding(px).reshape(-1, cfg.model.width).float()
    return dict(step=step, loss=loss, direct_loss=direct,
                resid_common=share(h), normout_common=share(xo), emb_rows_common=share(E),
                emb_tokens_common=share(e_tok),
                resid_rms_over_emb=float(h.pow(2).mean().sqrt() / e_tok.pow(2).mean().sqrt()))


rows, tokens, mb, accum = [], 0, cfg.data.microbatch_sequences, cfg.data.accumulation_steps
cursor, t0 = 0, time.time()
for step in range(steps + 1):
    if step % 10 == 0:
        r = probe(step); r["lr"] = cfg.optim.lr * lr_scale(tokens, cfg); rows.append(r)
        print(json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}), flush=True)
    if step == steps:
        break
    set_lr(opt, cfg.optim.lr, lr_scale(tokens, cfg))
    for _ in range(accum):
        x, y = stream.batch(cursor, mb); cursor += mb
        (lm_loss(model(x.to(dev)), y.to(dev)) / accum).backward()
    if cfg.optim.grad_clip:
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.optim.grad_clip)
    opt.step(); opt.zero_grad(set_to_none=True)
    tokens += cfg.global_batch_tokens
json.dump({"overrides": overrides, "rows": rows, "seconds": time.time() - t0}, open(out, "w"), indent=1)
