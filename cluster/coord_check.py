"""Depth coordinate check of depthlab against CompleteP's recipe (Dey et al. 2505.01618v4, Fig. 7 / Table 4:
sigma 0.06, eta 2e-3, batch 4, 10 steps, no weight decay, constant LR), on the local 4,096-token FineWeb sample.

  .venv/bin/python cluster/coord_check.py [--device mps] [--depths 2 4 8 16 32 64] [--seeds 0 1]

For each (alpha, base depth, depth, seed): train 10 AdamW steps from the Stage A configuration with the recipe's
overrides, then compare with the initial network on a fixed probe batch:
  - dh_final: mean |h_L(t) - h_L(0)| of the residual stream entering the final norm (CompleteP's coordinate size);
  - dlogit:   mean |logits(t) - logits(0)|;
  - dblock:   mean over blocks of |Delta_l(t) - Delta_l(0)|, Delta_l = block l's increment (branch outputs after the
              multiplier), evaluated on each network's own stream; Desideratum 2 wants it O(1/L) and the sum O(1).
CompleteP's claim: at alpha = 1 dh_final and dlogit are flat in depth (alpha = 1/2 too, after its LN/bias fixes).
Writes results/seed_transfer/lr_drift/coord_check.json.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from depthlab.config import from_dict, validate  # noqa: E402
from depthlab.data import TokenStream, fixed_windows  # noqa: E402
from depthlab.model import lm_loss  # noqa: E402
from depthlab.optim import set_lr  # noqa: E402
from depthlab.train import build  # noqa: E402

TEMPLATE = ROOT / "runs/seed_transfer/stage_a/L8_s0_x1/config.json"  # any Stage A run: its config is the base
MANIFEST = "data/fineweb_30k/manifest.json"


def base_config():
    p = TEMPLATE if TEMPLATE.exists() else next((ROOT / "runs/seed_transfer/stage_a").glob("*/config.json"))
    return json.loads(p.read_text())["config"]


def make_cfg(alpha, base_depth, depth, seed, device, overrides=None, context=256, batch=4, steps=10):
    c = copy.deepcopy(base_config())
    c["model"].update(depth=depth, context_length=context)
    c["param"].update(alpha=alpha, base_depth=base_depth, init_std=0.06)
    c["optim"].update(lr=2e-3, weight_decay=0.0, warmup_tokens=0, decay="constant", grad_clip=None, impl="standard")
    c["data"].update(manifest=MANIFEST, microbatch_sequences=batch, accumulation_steps=1, data_seed=0,
                     val_sequences=8, probe_sequences=4, probe_length=context)
    c["train"].update(seed=seed, train_tokens=steps * batch * context, device=device, precision="fp32", compile=False)
    c["logging"].update(wandb=False, mode="disabled")
    for key, value in (overrides or {}).items():
        sec, field = key.split(".")
        c[sec][field] = value
    cfg = from_dict(c)
    validate(cfg)
    return cfg


@torch.no_grad()
def snapshot(model, x):
    trace = {}
    logits = model(x, trace)
    incs = [trace[f"block{i}.attn_branch_scaled"] + trace[f"block{i}.mlp_branch_scaled"] for i in range(len(model.blocks))]
    return {"h": trace["resid_final"].clone(), "logits": logits.clone(), "incs": [d.clone() for d in incs]}


def check(cfg, steps=10):
    device = cfg.train.device
    model, scaling, opt = build(cfg, device)
    stream = TokenStream(cfg.data.manifest, cfg.model.context_length, cfg.data.data_seed)
    x, _, _ = fixed_windows(cfg.data.manifest, "val", 4, cfg.model.context_length)
    x = x.to(device)
    s0 = snapshot(model, x)
    cursor, mb = 0, cfg.data.microbatch_sequences
    for _ in range(steps):
        set_lr(opt, cfg.optim.lr, 1.0)
        xb, yb = stream.batch(cursor, mb)
        cursor += mb
        lm_loss(model(xb.to(device)), yb.to(device)).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    s1 = snapshot(model, x)
    dblock = torch.stack([(a - b).abs().mean() for a, b in zip(s1["incs"], s0["incs"])])
    return {"dh_final": float((s1["h"] - s0["h"]).abs().mean()), "h0": float(s0["h"].abs().mean()),
            "dlogit": float((s1["logits"] - s0["logits"]).abs().mean()),
            "dblock_mean": float(dblock.mean()), "dblock_sum": float(dblock.sum()),
            "dblock_first": float(dblock[0]), "dblock_last": float(dblock[-1])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--depths", type=int, nargs="+", default=[2, 4, 8, 16, 32, 64])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--base-depths", type=int, nargs="+", default=[2, 8])
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    if args.plot_only:
        return plot()
    out = []
    for bd in args.base_depths:
        for a in (0.5, 1.0):
            for L in args.depths:
                for s in args.seeds:
                    r = check(make_cfg(a, bd, L, s, args.device))
                    out.append({"alpha": a, "base_depth": bd, "depth": L, "seed": s, **r})
                    print(f"base {bd} a{a} L{L:3d} s{s}: dh_final {r['dh_final']:.4f} (|h0| {r['h0']:.3f}) dlogit "
                          f"{r['dlogit']:.4f} dblock mean {r['dblock_mean']:.5f} sum {r['dblock_sum']:.4f}", flush=True)
    dest = ROOT / "results/seed_transfer/lr_drift/coord_check.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1) + "\n")
    plot()



def plot(path=ROOT / "results/seed_transfer/lr_drift/figE2_coord_check"):
    """Per-block change x depth and logit change against depth (mean of seeds), per base depth and alpha."""
    from collections import defaultdict
    import numpy as np
    sys.path.insert(0, str(ROOT / "cluster"))
    import seed_transfer_analysis as sta
    import seed_transfer_stage_s as S
    plt = S._plt()
    rows = json.loads((ROOT / "results/seed_transfer/lr_drift/coord_check.json").read_text())
    g = defaultdict(list)
    for r in rows:
        g[(r["base_depth"], r["alpha"], r["depth"])].append(r)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for a in (0.5, 1.0):
        for bd, ls in ((2, "--"), (8, "-")):
            Ls = sorted(L for (b, al, L) in g if b == bd and al == a)
            y = [np.mean([r["dblock_mean"] * L for r in g[(bd, a, L)]]) for L in Ls]
            axes[0].plot(Ls, np.array(y) / y[-1], ls, marker="o", ms=4, lw=1.5, color=sta.ALPHA_COLOR[a],
                         label=f"α = {a:g}, base depth {bd}")
            z = [np.mean([r["dlogit"] for r in g[(bd, a, L)]]) for L in Ls]
            axes[1].plot(Ls, z, ls, marker="o", ms=4, lw=1.5, color=sta.ALPHA_COLOR[a], label=f"α = {a:g}, base {bd}")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("depth L")
        ax.grid(True, color=sta.GRID, linewidth=0.6)
    axes[0].set_ylabel("L × mean per-block change / its depth-64 value")
    axes[0].set_title("per-block change after 10 steps, × L", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7)
    axes[1].set_ylabel("mean |Δ logits|")
    axes[1].set_title("logit change after 10 steps", fontsize=9)
    axes[1].set_ylim(0, 2.2)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
