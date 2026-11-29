"""Gradient probe on a checkpoint: per-coordinate signal-to-noise, radial pull, and restoring force of the mean step.

Question (weight-equilibrium analysis, 27 Nov): the weights random-walk like pure noise (update correlation length
N_eff = 16-24 steps, pure momentum noise 19), so the persistent mean gradient per coordinate must be tiny, while the
global gradient SNR is 0.3-1; and some groups (attention output, early MLP) have N_eff < 19, which needs mean
reversion. This probe measures, at fixed weights, from K independent microbatch gradients on held-out data:

  per group (attn_qkv, attn_out, mlp_in, mlp_out, embedding, readout):
  (Adam units use the checkpoint's v_hat when it kept moments, else v = mu^2 + sigma_B^2 estimated on K/2 separate
  microbatches, floored at 1% of the tensor median; the checkpoint's v_hat is compared with it, vhat_over_v)
  snr_B     |mu|^2 / tr(Sigma_B): mean gradient energy over the noise energy of one TRAINING batch (B sequences);
            |mu|^2 unbiased from cross products of three independent split means, Sigma_B = Sigma_micro * b / B
  r2        mean over coordinates of mu_i^2 / v_i: the per-coordinate SNR^2 Adam sees (v_i = Adam's second moment:
            the checkpoint's v_hat when it has optimizer state, else mu_i^2 + sigma_B,i^2); compare with
            cluster/adam_walk_sim.py (a PERSISTENT r of 0.03 already gives N_eff 65-100)
  top8      share of the Adam-unit mean step u = mu / sqrt(v) in the top-8 singular directions of each matrix
            (directions from split A, energy from the cross product of splits B and C: unbiased); a noise-like
            spread signal gives ~ 8 / min(m, n)
  gamma     <W, u> / (lambda ||W||^2): the mean step's pull on ||W||^2 relative to decay's (both times 2 eta per
            step); > 0 inward (adds to decay), < 0 outward
  kappa     <D, u> / (lambda ||D||^2), D = W - W_0: the restoring rate of the displacement from the initialization,
            relative to decay; > 0 means the mean step pulls the walk back (a confining force)
  cos_rad   <W, mu> / (|W| |mu|)
Each of gamma, kappa is computed on the three splits separately (standard error from their spread). With the
checkpoint's Adam moments, the same projections of the ACTUAL current step m_hat / sqrt(v_hat) are reported too.

  .venv/bin/python cluster/gradient_probe.py RUN_DIR [RUN_DIR ...] [--K 48 --micro 8 --device mps]
  -> results/gradient_probe/<run>_step<step>.json, printed table
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from depthlab import checkpoint as ckpt  # noqa: E402
from depthlab.config import from_dict, validate  # noqa: E402
from depthlab.data import fixed_windows  # noqa: E402
from depthlab.init_state import load_init  # noqa: E402
from depthlab.model import lm_loss  # noqa: E402
from depthlab.monitor import group_of  # noqa: E402

OUT = ROOT / "results" / "gradient_probe"
GROUPS = ("attn_qkv", "attn_out", "mlp_in", "mlp_out", "embedding", "readout")
TOPK = 8


def probe(run_dir: Path, K: int, micro: int, device: str, offset: int) -> dict:
    from depthlab.train import build

    raw = json.loads((run_dir / "config.json").read_text())
    cfg = from_dict(raw.get("config", raw))
    validate(cfg)
    payload = ckpt.load(ckpt.latest_full(run_dir), "full")
    model, scaling, optimizer = build(cfg, "cpu")
    model.load_state_dict(payload["model"], strict=True)
    names = dict(model.named_parameters())
    # decay per tensor, and Adam moments when the checkpoint kept them
    lam, vhat, mhat = {}, {}, {}
    pg = payload["optimizer"]["param_groups"] if payload.get("optimizer") else []
    for g in optimizer.param_groups:
        for n in g["tensor_names"]:
            lam[n] = g["weight_decay"]
    has_moments = not payload.get("optimizer_state_removed") and bool(payload.get("optimizer", {}).get("state"))
    if has_moments:
        order = [n for g in pg for n in g["tensor_names"]]
        b1, b2 = scaling.betas
        for i, st in payload["optimizer"]["state"].items():
            n = order[int(i)]
            t = float(st["step"])
            vhat[n] = st["exp_avg_sq"].float() / (1 - b2 ** t)
            mhat[n] = st["exp_avg"].float() / (1 - b1 ** t)
    init = load_init(run_dir)["model"]
    tracked = {n: p for n, p in names.items() if group_of(n)[0] in GROUPS}

    model.to(device).train()
    acc = {n: torch.zeros((3, *p.shape), device=device) for n, p in tracked.items()}
    sq = {n: torch.zeros_like(p, device=device) for n, p in tracked.items()}
    L = cfg.model.context_length
    Kn = max(K // 2, 6)  # independent microbatches for Adam's v (sharing samples biases the cross products)
    x_all, y_all, _ = fixed_windows(cfg.data.manifest, "val", offset + (K + Kn) * micro, L)
    x_all, y_all = x_all[offset:], y_all[offset:]
    sys.path.insert(0, str(ROOT / "cluster"))
    from gradient_persistence import adam_v

    B = cfg.data.microbatch_sequences * cfg.data.accumulation_steps * cfg.train.world_size
    v_ind = adam_v(model.to(device), tracked, x_all[K * micro:].to(device), y_all[K * micro:].to(device), micro, B)
    t0 = time.perf_counter()
    losses = []
    for k in range(K):
        model.zero_grad(set_to_none=True)
        x = x_all[k * micro:(k + 1) * micro].to(device)
        y = y_all[k * micro:(k + 1) * micro].to(device)
        loss = lm_loss(model(x), y)
        loss.backward()
        losses.append(loss.item())
        with torch.no_grad():
            for n, p in tracked.items():
                acc[n][k % 3] += p.grad
                sq[n] += p.grad * p.grad
    elapsed = time.perf_counter() - t0
    nk = torch.tensor([len(range(s, K, 3)) for s in range(3)], device=device, dtype=torch.float32)

    agg = defaultdict(lambda: defaultdict(float))
    with torch.no_grad():
        for n, p in tracked.items():
            g, _ = group_of(n)
            a = agg[g]
            W = p.detach().float()
            W0 = init[n].to(device).float()
            D = W - W0
            means = acc[n] / nk.view(3, *([1] * W.ndim))  # split means
            mu = acc[n].sum(0) / K
            var_micro = (sq[n] / K - mu * mu) * K / (K - 1)
            sB = var_micro * micro / B
            cross = (means[0] * means[1] + means[0] * means[2] + means[1] * means[2]) / 3  # unbiased mu^2
            # Adam's second moment at the training batch, from the samples (the checkpoint's v_hat is ~0 on rare-token
            # rows not seen in its last ~20 batches); coordinates with no gradient in any probe microbatch are dropped
            # Adam's v: the checkpoint's own v_hat when it kept moments (an EMA over ~20 batches, independent of the
            # probe), else the separate-sample estimate; floored at 1% of the tensor's median (rare-token rows)
            v = vhat[n].to(device) if n in vhat else v_ind[n]
            floor = 0.01 * float(v.median())
            a["floored"] += float((v < floor).sum())
            v = v.clamp_min(floor)
            live = v > 0
            v = torch.where(live, v, torch.ones_like(v))
            sv = v.sqrt()
            cross = cross * live
            sB = sB * live
            lam_n = lam[n]
            a["numel"] += float(live.sum())
            if n in vhat:
                vi = v_ind[n]
                ok = live & (vi > 0)
                a["vhat_over_v"] += float((v[ok] / vi[ok]).sum())
                a["n_vhat"] += float(ok.sum())
            a["sig"] += float(cross.sum())
            a["noise_B"] += float(sB.sum())
            a["r2_sum"] += float((cross / v).sum())
            a["sB_over_v"] += float((sB / v).sum())
            a["WW"] += float((W * W).sum())
            a["DD"] += float((D * D).sum())
            a["W_mu"] += float((W * mu).sum())
            a["lam_WW"] += lam_n * float((W * W).sum())
            a["lam_DD"] += lam_n * float((D * D).sum())
            us = [m / sv for m in means]
            for s in range(3):
                a[f"W_u{s}"] += float((W * us[s]).sum())
                a[f"D_u{s}"] += float((D * us[s]).sum())
            if n in mhat:
                ua = mhat[n].to(device) / (vhat[n].to(device).sqrt() + 1e-12)
                a["W_uact"] += float((W * ua).sum())
                a["D_uact"] += float((D * ua).sum())
                a["uact2"] += float((ua * ua).sum())
            # concentration of the Adam-unit mean step in the top singular directions (directions from split 0)
            if W.ndim == 2:
                U, S, Vh = torch.linalg.svd(us[0].cpu(), full_matrices=False)
                Uk, Vk = U[:, :TOPK], Vh[:TOPK].T
                pb = Uk.T @ us[1].cpu() @ Vk
                pc = Uk.T @ us[2].cpu() @ Vk
                a["top_cross"] += float((pb * pc).sum())
                a["all_cross"] += float((us[1] * us[2]).sum())
                a["top_noise_share"] += TOPK * W.numel() / min(W.shape)  # numel-weighted 8/min(m,n)
    out = {"run": run_dir.name, "dir": str(run_dir.relative_to(ROOT)), "step": payload["step"],
           "total_steps": cfg.total_steps, "alpha": cfg.param.alpha, "L": cfg.model.depth, "W": cfg.model.d_model,
           "lr": cfg.optim.lr, "rule": cfg.param.depth_weight_decay, "seed": cfg.train.seed, "K": K, "micro": micro,
           "B": B, "has_moments": has_moments, "probe_loss": sum(losses) / K, "seconds": elapsed, "groups": {}}
    for g, a in agg.items():
        gam = [a[f"W_u{s}"] / a["lam_WW"] for s in range(3)]
        kap = [a[f"D_u{s}"] / a["lam_DD"] for s in range(3)]
        mean = lambda xs: sum(xs) / len(xs)  # noqa: E731
        se = lambda xs: (sum((x - mean(xs)) ** 2 for x in xs) / 2 / 3) ** 0.5  # noqa: E731
        rec = {"snr_B": a["sig"] / a["noise_B"], "r2": a["r2_sum"] / a["numel"], "sB_over_v": a["sB_over_v"] / a["numel"],
               "gamma": mean(gam), "gamma_se": se(gam), "kappa": mean(kap), "kappa_se": se(kap),
               "cos_rad": a["W_mu"] / math.sqrt(a["WW"] * max(a["sig"], 1e-300)) if a["sig"] > 0 else float("nan"),
               "D_over_W": math.sqrt(a["DD"] / a["WW"])}
        if a["all_cross"]:
            rec["top8_share"] = a["top_cross"] / a["all_cross"]
            rec["top8_noise_share"] = a["top_noise_share"] / a["numel"]
        rec["floored_share"] = a["floored"] / a["numel"]
        if a["n_vhat"]:
            rec["vhat_over_v"] = a["vhat_over_v"] / a["n_vhat"]
        if a["uact2"]:
            rec["gamma_actual"] = a["W_uact"] / a["lam_WW"]
            rec["kappa_actual"] = a["D_uact"] / a["lam_DD"]
            rec["rms_u_actual"] = math.sqrt(a["uact2"] / a["numel"])
        out["groups"][g] = rec
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--K", type=int, default=48)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--offset", type=int, default=0, help="first val window (disjoint data for a repeat)")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for r in args.runs:
        res = probe((ROOT / r).resolve() if not Path(r).is_absolute() else Path(r), args.K, args.micro, args.device,
                    args.offset)
        name = f"{res['run']}_step{res['step']}" + (f"_off{args.offset}" if args.offset else "")
        (OUT / f"{name}.json").write_text(json.dumps(res, indent=1) + "\n")
        print(f"== {res['dir']} step {res['step']}/{res['total_steps']} moments={res['has_moments']} "
              f"loss {res['probe_loss']:.3f} ({res['seconds']:.0f} s)")
        for g in GROUPS:
            x = res["groups"].get(g)
            if not x:
                continue
            extra = (f" | actual: gamma {x['gamma_actual']:+.2f} kappa {x['kappa_actual']:+.2f} rms(u) {x['rms_u_actual']:.3f}"
                     if "gamma_actual" in x else "")
            top = f" top8 {x['top8_share']:.2f} (noise {x['top8_noise_share']:.3f})" if "top8_share" in x else ""
            if "vhat_over_v" in x:
                extra += f" vhat/v {x['vhat_over_v']:.2f}"
            print(f"  {g:9s} snr_B {x['snr_B']:.3f}  r {math.sqrt(max(x['r2'], 0)):.3f}  sB/v {x['sB_over_v']:.2f}"
                  f"  gamma {x['gamma']:+.2f}±{x['gamma_se']:.2f}  kappa {x['kappa']:+.2f}±{x['kappa_se']:.2f}"
                  f"  cos_rad {x['cos_rad']:+.3f}{top}{extra}")


if __name__ == "__main__":
    main()
