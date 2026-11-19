"""Per-module scale audit of depthlab in the Stage A recipe: is one part of the network badly scaled in width or depth?

  .venv/bin/python cluster/scale_audit.py --device mps            # both sweeps -> results/seed_transfer/scale_audit/
  .venv/bin/python cluster/scale_audit.py --plot-only

Recipe: the Stage A configuration (RMSNorm, SwiGLU 11N/4, heads of 64, sigma 0.02, AdamW (0.9, 0.95), eps 1e-8,
weight decay 0.1 on hidden matrices), eta_base 4e-3 (the Stage A centre), constant LR without warmup, batch 8 x 256
tokens of the local FineWeb sample, 10 steps. On a fixed probe batch (4 validation windows) and per module:
  - forward RMS at initialization and after 1 and 10 steps: embedding output, each block's attention and MLP branch
    after the residual multiplier, the stream entering the final norm, the final-norm output, the logits;
  - change RMS against initialization (each network on its own stream): the coordinate check;
  - relative weight change ||W_t - W_0|| / ||W_0|| per group (embedding, readout, attention and MLP matrices, norms);
  - gradient RMS per group at the first step.
Sweeps: width 128-1024 at depth 8 (the base depth: no depth factor), 3 seeds; depth 4-64 at width 256, alpha 1/2 and 1,
2 seeds. muP + CompleteP predict: every change RMS flat in width; logits at init ~ 1/sqrt(width) (readout multiplier
1/m_N); at alpha = 1 each block's change ~ 1/L and the stream and logit changes flat in depth.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cluster"))
from depthlab.config import from_dict, validate  # noqa: E402
from depthlab.data import TokenStream, fixed_windows  # noqa: E402
from depthlab.model import lm_loss  # noqa: E402
from depthlab.optim import set_lr  # noqa: E402
from depthlab.train import build  # noqa: E402
from coord_check import base_config, MANIFEST  # noqa: E402

OUT = ROOT / "results" / "seed_transfer" / "scale_audit"
RECORD = (1, 10)
GROUPS = ("embedding", "attn", "mlp", "norms", "readout")


def make_cfg(width, depth, alpha, seed, device, lr=4e-3, overrides=None, context=256, batch=8, steps=10):
    c = copy.deepcopy(base_config())
    c["model"].pop("d_model", None)
    c["model"].update(width=width, head_dim=64, ffn_dim=11 * width // 4, depth=depth, context_length=context)
    c["param"].update(alpha=alpha, base_depth=8, base_width=256)
    c["optim"].update(lr=lr, warmup_tokens=0, decay="constant", grad_clip=None, impl="standard")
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


def group_of(name):
    if name.startswith("embedding"):
        return "embedding"
    if name.startswith("readout"):
        return "readout"
    if "norm" in name:
        return "norms"
    return "attn" if ".attn." in name else "mlp"


def rms(t):
    return float(t.float().pow(2).mean().sqrt())


@torch.no_grad()
def snapshot(model, x):
    tr = {}
    logits = model(x, tr)
    n = len(model.blocks)
    return {"emb": tr["block0.resid_in"].clone(), "final": tr["resid_final"].clone(),
            "normed": tr["final_norm_out"].clone(), "logits": logits.clone(),
            "attn": [tr[f"block{i}.attn_branch_scaled"].clone() for i in range(n)],
            "mlp": [tr[f"block{i}.mlp_branch_scaled"].clone() for i in range(n)]}


def measures(s, s0=None):
    """Forward RMS of each module (or, with s0, RMS of the change against s0)."""
    d = (lambda a, b: a - b) if s0 is not None else (lambda a, b: a)
    z = s0 or {k: (v if not isinstance(v, list) else [None] * len(v)) for k, v in s.items()}
    att = [rms(d(a, b)) for a, b in zip(s["attn"], z["attn"])]
    mlp = [rms(d(a, b)) for a, b in zip(s["mlp"], z["mlp"])]
    out = {k: rms(d(s[k], z[k])) for k in ("emb", "final", "normed", "logits")}
    out.update(attn_first=att[0], mlp_first=mlp[0], attn_mean=float(np.mean(att)), mlp_mean=float(np.mean(mlp)),
               block_mean=float(np.mean([math.hypot(a, m) for a, m in zip(att, mlp)])))
    if s0 is None:
        f = s["final"].float()
        out["final_maxabs_over_rms"] = float(f.abs().max() / f.pow(2).mean().sqrt())
    return out


def audit(cfg, steps=10):
    device = cfg.train.device
    model, scaling, opt = build(cfg, device)
    stream = TokenStream(cfg.data.manifest, cfg.model.context_length, cfg.data.data_seed)
    x, _, _ = fixed_windows(cfg.data.manifest, "val", 4, cfg.model.context_length)
    x = x.to(device)
    w0 = {n: p.detach().clone() for n, p in model.named_parameters()}
    s0 = snapshot(model, x)
    res = {"init": measures(s0)}
    cursor, mb = 0, cfg.data.microbatch_sequences
    for t in range(1, steps + 1):
        set_lr(opt, cfg.optim.lr, 1.0)
        xb, yb = stream.batch(cursor, mb)
        cursor += mb
        loss = lm_loss(model(xb.to(device)), yb.to(device))
        loss.backward()
        if t == 1:
            g = defaultdict(list)
            for n, p in model.named_parameters():
                g[group_of(n)].append(p.grad.float().pow(2).sum().item() / p.numel())
            res["grad_rms"] = {k: math.sqrt(np.mean(v)) for k, v in g.items()}
            res["loss0"] = float(loss.detach())
        opt.step()
        opt.zero_grad(set_to_none=True)
        if t in RECORD:
            st = snapshot(model, x)
            num, den = defaultdict(float), defaultdict(float)
            for n, p in model.named_parameters():
                num[group_of(n)] += (p.detach() - w0[n]).float().pow(2).sum().item()
                den[group_of(n)] += w0[n].float().pow(2).sum().item()
            res[f"t{t}"] = {"value": measures(st), "change": measures(st, s0),
                            "weight_rel_change": {k: math.sqrt(num[k] / den[k]) for k in num}, "loss": float(loss.detach())}
    return res


def run(args):
    rows = []
    jobs = [("width", W, 8, 1.0, s) for W in (128, 256, 512, 1024) for s in range(3)]
    jobs += [("depth", 256, L, a, s) for a in (0.5, 1.0) for L in (4, 8, 16, 32, 64) for s in range(2)]
    for sweep, W, L, a, s in jobs:
        r = audit(make_cfg(W, L, a, s, args.device))
        rows.append({"sweep": sweep, "width": W, "depth": L, "alpha": a, "seed": s, **r})
        c = r["t10"]["change"]
        print(f"{sweep:5s} W{W:<5d} L{L:<3d} a{a:<4g} s{s}: d_emb {c['emb']:.4f} d_block0 {c['attn_first']:.3f}/"
              f"{c['mlp_first']:.3f} d_block_mean {c['block_mean']:.4f} d_final {c['final']:.3f} d_logits "
              f"{c['logits']:.3f}  logits0 {r['init']['logits']:.3f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "audit.json").write_text(json.dumps(rows, indent=1) + "\n")
    return rows


def slopes(rows):
    """log-log slope of each quantity against width (depth 8) and against depth (per alpha), seed means."""
    out = {}
    for sweep, xkey, keys in (("width", "width", [(None,)]), ("depth", "depth", [(0.5,), (1.0,)])):
        for (a,) in keys:
            sel = [r for r in rows if r["sweep"] == sweep and (a is None or r["alpha"] == a)]
            xs = sorted({r[xkey] for r in sel})
            tag = sweep if a is None else f"depth_a{a:g}"
            out[tag] = {}
            for part, field in (("init", None), ("t10", "change"), ("t10", "value")):
                names = sel[0][part].keys() if field is None else sel[0][part][field].keys()
                for k in names:
                    y = [np.mean([(r[part] if field is None else r[part][field])[k] for r in sel if r[xkey] == x])
                         for x in xs]
                    if min(y) > 0:
                        out[tag][f"{part}{'' if field is None else '.' + field}.{k}"] = {
                            "slope": float(np.polyfit(np.log2(xs), np.log2(y), 1)[0]), "x": xs, "y": [float(v) for v in y]}
            for k in sel[0]["t10"]["weight_rel_change"]:
                y = [np.mean([r["t10"]["weight_rel_change"][k] for r in sel if r[xkey] == x]) for x in xs]
                out[tag][f"t10.weight_rel_change.{k}"] = {"slope": float(np.polyfit(np.log2(xs), np.log2(y), 1)[0]),
                                                         "x": xs, "y": [float(v) for v in y]}
            for k in sel[0]["grad_rms"]:
                y = [np.mean([r["grad_rms"][k] for r in sel if r[xkey] == x]) for x in xs]
                out[tag][f"grad_rms.{k}"] = {"slope": float(np.polyfit(np.log2(xs), np.log2(y), 1)[0]), "x": xs,
                                             "y": [float(v) for v in y]}
    return out


def figure(rows, path):
    import seed_transfer_analysis as sta
    import seed_transfer_stage_s as S
    plt = S._plt()
    parts = [("emb", "embedding output"), ("block_mean", "block increment (mean)"), ("final", "stream into final norm"),
             ("logits", "logits")]
    colors = dict(zip([p[0] for p in parts], ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")))
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))
    panels = [("width", None, "width N (depth 8)"), ("depth", 1.0, "depth L (width 256, α = 1)"),
              ("depth", 0.5, "depth L (width 256, α = 1/2)")]
    for ax, (sweep, a, label) in zip(axes, panels):
        sel = [r for r in rows if r["sweep"] == sweep and (a is None or r["alpha"] == a)]
        xkey = "width" if sweep == "width" else "depth"
        xs = sorted({r[xkey] for r in sel})
        for k, name in parts:
            y = [np.mean([r["t10"]["change"][k] for r in sel if r[xkey] == x]) for x in xs]
            ax.plot(xs, y, "-o", ms=4, lw=1.5, color=colors[k], label=f"Δ {name}")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log", base=2)
        ax.set_xticks(xs, [str(x) for x in xs])
        ax.set_xlabel(label)
        sta._style(ax)
    axes[0].set_ylabel("RMS change after 10 steps")
    axes[0].set_title("width: flat lines = right µP scaling", fontsize=9)
    axes[1].set_title("depth, α = 1: flat except the block (∝ 1/L)", fontsize=9)
    axes[2].set_title("depth, α = 1/2", fontsize=9)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    rows = json.loads((OUT / "audit.json").read_text()) if args.plot_only else run(args)
    sl = slopes(rows)
    (OUT / "slopes.json").write_text(json.dumps(sl, indent=1) + "\n")
    for tag, d in sl.items():
        print(f"\n{tag}: log-log slope (per doubling)")
        for k, v in d.items():
            print(f"  {k:40s} {v['slope']:+.2f}   {' '.join(f'{y:.3g}' for y in v['y'])}")
    figure(rows, OUT / "figA2_scale_audit")


if __name__ == "__main__":
    main()
