"""How long does the mean gradient keep its direction, and does it pull the walk back? Measured by continuing training.

From a checkpoint that kept its Adam moments, train k more AdamW steps exactly as the run would (same optimizer
state, the scheduled LR at that step; batches of held-out windows, same distribution as training), and at lags
k = 0, 1, 2, 4, ..., measure the mean gradient mu_k on a fixed probe set split in two disjoint halves A, B. In Adam
units u = mu / sqrt(v) (v = Adam's second moment at the training batch, from separate lag-0 windows, held fixed):

  corr(k)   <u_0, u_k> / (|u_0| |u_k|), with every inner product taken across the halves (A with B), so the probe noise
            cancels: the autocorrelation of the MEAN step. Its decay time is the persistence P of the mean.
  restore(k) = k eta <u_k, delta_k> / |delta_k|^2, delta_k = W_k - W_0: the fraction of the last k steps' displacement
            that the mean step at k undoes per k steps (> 0: pulls the walk back; ~1: fully confined)
  walk(k)   |delta_k|^2 / (k eta^2 C): the displacement against independent unit steps (pure momentum noise: c^2 -> 1
            once k >> 19, less below)
Expectation from cluster/adam_walk_sim.py: per-coordinate r ~ 0.25 at fixed weights (cluster/gradient_probe.py) is
compatible with the measured update correlation length N_eff 16-24 only if P is below about 8 steps.

  .venv/bin/python cluster/gradient_persistence.py runs/probe_ckpts/p4_a1_L8_s5_x0.5 [--lags 0,1,2,4,8,16,32,64]
  -> results/gradient_probe/persistence_<run>_step<step>.json
"""

from __future__ import annotations

import argparse
import json
import math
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
from depthlab.monitor import group_of  # noqa: E402
from depthlab.optim import lr_scale, set_lr  # noqa: E402

OUT = ROOT / "results" / "gradient_probe"
GROUPS = ("attn_qkv", "attn_out", "mlp_in", "mlp_out", "embedding", "readout")


def mean_grads(model, tracked, xs, ys, micro):
    """Per-tensor mean gradient over each half of the probe set, and the sum of squares (for the noise)."""
    half = xs.shape[0] // 2
    out = []
    sq = {n: torch.zeros_like(p) for n, p in tracked.items()}
    for h in range(2):
        acc = {n: torch.zeros_like(p) for n, p in tracked.items()}
        nb = 0
        for i in range(h * half, (h + 1) * half, micro):
            model.zero_grad(set_to_none=True)
            lm_loss(model(xs[i:i + micro]), ys[i:i + micro]).backward()
            nb += 1
            with torch.no_grad():
                for n, p in tracked.items():
                    acc[n] += p.grad
                    sq[n] += p.grad * p.grad
        out.append({n: a / nb for n, a in acc.items()})
    return out, sq, 2 * nb


def adam_v(model, tracked, xs, ys, micro, B):
    """Adam's second moment at the training batch, E[g_B^2] = mu^2 + sigma_micro^2 * micro / B, estimated from
    microbatches that are NOT used for the mean gradients it normalizes (sharing them biases the cross products)."""
    s1 = {n: torch.zeros_like(p) for n, p in tracked.items()}
    s2 = {n: torch.zeros_like(p) for n, p in tracked.items()}
    K = 0
    for i in range(0, xs.shape[0], micro):
        model.zero_grad(set_to_none=True)
        lm_loss(model(xs[i:i + micro]), ys[i:i + micro]).backward()
        K += 1
        with torch.no_grad():
            for n, p in tracked.items():
                s1[n] += p.grad
                s2[n] += p.grad * p.grad
    v = {}
    for n in tracked:
        mu = s1[n] / K
        var = (s2[n] / K - mu * mu) * K / (K - 1)
        v[n] = (mu * mu - var / K).clamp_min(0) + var * micro / B
    return v


def main() -> None:
    from depthlab.train import build

    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--lags", default="0,1,2,4,8,16,32,64")
    ap.add_argument("--probe", type=int, default=24, help="probe microbatches per half")
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()
    lags = [int(x) for x in args.lags.split(",")]
    run_dir = (ROOT / args.run).resolve()
    raw = json.loads((run_dir / "config.json").read_text())
    cfg = from_dict(raw.get("config", raw))
    validate(cfg)
    payload = ckpt.load(ckpt.latest_full(run_dir), "full")
    if payload.get("optimizer_state_removed"):
        raise SystemExit("this checkpoint has no optimizer state")
    dev = args.device
    model, scaling, optimizer = build(cfg, dev)
    model.load_state_dict(payload["model"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    model.train()
    step0, tokens = payload["step"], payload["tokens"]
    scale = lr_scale(tokens, cfg)
    set_lr(optimizer, cfg.optim.lr, scale)
    eta = {n: g["lr"] for g in optimizer.param_groups for n in g["tensor_names"]}
    tracked = {n: p for n, p in model.named_parameters() if group_of(n)[0] in GROUPS}
    B = cfg.data.microbatch_sequences * cfg.data.accumulation_steps
    L = cfg.model.context_length
    n_probe = 2 * args.probe * args.micro
    n_train = max(lags) * B
    x_all, y_all, _ = fixed_windows(cfg.data.manifest, "val", 2 * n_probe + n_train, L)
    xp, yp = x_all[:n_probe].to(dev), y_all[:n_probe].to(dev)
    xn, yn = x_all[n_probe:2 * n_probe].to(dev), y_all[n_probe:2 * n_probe].to(dev)  # normalization only
    xt, yt = x_all[2 * n_probe:], y_all[2 * n_probe:]

    W0 = {n: p.detach().clone() for n, p in tracked.items()}
    res = {"run": run_dir.name, "step": step0, "lr_scale": scale, "B": B, "probe_seqs": n_probe, "lags": {}}
    done = 0
    t0 = time.perf_counter()
    base = None
    for k in lags:
        while done < k:  # one exact optimizer step on a fresh batch
            optimizer.zero_grad(set_to_none=True)
            for i in range(0, B, args.micro):
                x = xt[done * B + i: done * B + i + args.micro].to(dev)
                y = yt[done * B + i: done * B + i + args.micro].to(dev)
                (lm_loss(model(x), y) * (args.micro / B)).backward()
            optimizer.step()
            done += 1
        halves, sq, nmb = mean_grads(model, tracked, xp, yp, args.micro)
        if base is None:  # fixed normalization at lag 0, from independent windows
            v = adam_v(model, tracked, xn, yn, args.micro, B)
            norm = {n: torch.where(v[n] > 0, v[n].rsqrt(), torch.zeros_like(v[n])) for n in tracked}
            base = [{n: h[n] * norm[n] for n in tracked} for h in halves]
        cur = [{n: h[n] * norm[n] for n in tracked} for h in halves]
        rec = {}
        for g in GROUPS:
            names = [n for n in tracked if group_of(n)[0] == g]
            dot = lambda a, b: sum(float((a[n] * b[n]).sum()) for n in names)  # noqa: E731
            e00 = dot(base[0], base[1])
            ekk = dot(cur[0], cur[1])
            e0k = (dot(base[0], cur[1]) + dot(base[1], cur[0])) / 2
            r = {"corr": e0k / math.sqrt(e00 * ekk) if e00 > 0 and ekk > 0 else float("nan"),
                 "mean_energy_ratio": ekk / e00 if e00 > 0 else float("nan")}
            if k > 0:
                delta = {n: tracked[n].detach() - W0[n] for n in names}
                dd = sum(float((delta[n] ** 2).sum()) for n in names)
                ubar = {n: (cur[0][n] + cur[1][n]) / 2 for n in names}
                du = sum(eta[n] * float((delta[n] * ubar[n]).sum()) for n in names)
                C = sum(delta[n].numel() for n in names)
                e2 = sum(eta[n] ** 2 * delta[n].numel() for n in names) / C
                r.update({"restore": k * du / dd, "walk": dd / (k * e2 * C)})
            rec[g] = r
        res["lags"][k] = rec
        print(f"lag {k:3d} ({time.perf_counter() - t0:5.0f} s): " + "  ".join(
            f"{g} corr {rec[g]['corr']:+.2f}" + (f" rest {rec[g]['restore']:+.2f} walk {rec[g]['walk']:.2f}"
                                                 if "restore" in rec[g] else "") for g in GROUPS), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"persistence_{run_dir.name}_step{step0}.json").write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
