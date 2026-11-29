"""Seed variance of LR transfer on Jean-Zay (24 November 2026; plan: campaign H1, H10, question A, and does the seed
effect fade with training time?). Recipe 2 exactly (cluster/hp_transfer.py: CompleteP + Complete^(d)P unembedding,
base width 256, base depth 2, decay 0.1 relative, 10% warmup + linear decay, GPT-2 32k), one GPU type (A100, bf16 +
compile, the "jz" class of hp_transfer: same microbatches and summation order as the xfer100m_w512_jz curves).
Only the init seed varies; the data order is seed 0's everywhere. Seeds are paired by integer across depths.

Phase 1, fixed width 512 (d_head 64, 8 heads):
  sx_depth   depths 8, 16, 24, 32; alpha 1/2 and 1; seeds 0-15; 6 LRs 1e-2 x 2^(k/2), k = -2..3 (5e-3 .. 2.83e-2,
             geometric centre 1.19e-2: the recipe-2 parabola vertices are 1.0-1.3e-2 at alpha 1 and 1.2-1.6e-2 at
             alpha 1/2, depths 8-32; 2.83e-2 stays below alpha 1's edge at 3e-2). 10^8 tokens.
             -> H1/A1 population transfer, A4 seed variance against depth and alpha, A6 R(k), A7, A10, Spearman of
                per-seed optima across depths.
  sx_ladder  depths 8 and 32; alpha 1/2 and 1; seeds 0-7; separate full schedules at 25, 50, 200, 400 M tokens
             (the 100 M rung is sx_depth); 5 LRs centred by the duration rule eta* ~ 1/sqrt(T) (Complete^(d)P,
             fixed batch): k = s-2 .. s+2 with s = log2(10^8/T), capped at k = 3 for alpha 1 (its edge).
             -> the time question: sd over seeds of the final loss and of the per-seed optimum against T.
Phase 2, the width effect (generated only on the user's go, after phase 1):
  sx_w0      width transfer at shallow depth: depths 4, 8; widths 128-1024 at d_head 64; both alphas; the 8 LRs of
             hp_transfer (x0.35 .. x4); seeds 0-1. Gate for the slices below; its analysis writes the LR centres.
  sx_width   d_head 64: width 256 (both alphas, depths 8-32) and 1024 (alpha 1/2, depths 8, 16); seeds 0-15.
  sx_heads   width 512, d_head 32 and 128, alpha 1/2, depths 8, 16; seeds 0-15.

Every run evaluates 50 times (val_sequences 256 as in recipe 2), for the seed spread along training.

  .venv/bin/python cluster/seed_xfer.py                       # dry run of phase 1: configs, manifests, A100-hours
  .venv/bin/python cluster/seed_xfer.py --stage sx_w0          # one stage (or phase1, phase2)
  .venv/bin/python cluster/seed_xfer.py --pilot --submit      # first: one run per shape (throughput, memory)
  .venv/bin/python cluster/seed_xfer.py --submit [--after JOB] # on a Jean-Zay login node (or: jz.sh run '...')
  .venv/bin/python cluster/seed_xfer.py --stage sx_depth_cm --submit   # Ceremade A6000: depths 8, 16 (24 Nov.)
  .venv/bin/python cluster/seed_xfer.py --stage STAGE --status      # finished / to run / broken
  .venv/bin/python cluster/seed_xfer.py --stage STAGE --resubmit    # only the unfinished runs (never redoes one)
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cluster"))
import hp_transfer as hx  # noqa: E402
from depthlab.compute import flops_per_token, parameter_counts  # noqa: E402
from depthlab.config import config_hash, from_dict, validate  # noqa: E402

CENTER_LR = hx.CENTER_LR  # 1e-2; LRs are CENTER_LR * 2^(k/2)
STEP = 32_768  # tokens per optimizer step (64 x 512)
BASE_TOKENS = hx.TOKENS  # 10^8 rounded down to whole steps (3,051)
N_EVALS = 50
K_DEPTH = tuple(range(-2, 4))  # 6 LRs, 5e-3 .. 2.83e-2
K_CAP_ALPHA1 = 3  # alpha 1 stalls from x4 = 4e-2 at depth >= 12 (hp_transfer_analysis.STALL)
HORIZONS = (25_000_000, 50_000_000, 200_000_000, 400_000_000)
WIDTH_FFN = 2.75  # SwiGLU hidden = 2.75 W (1,408 at 512)
GPU = hx.JZ_GPU
JZ = hx.ALL_CLASSES["jz"]  # precision, compile, memory budget, microbatches, TFLOP/s assumption (JZ_TFLOPS)
PROJECT = "depthlab-seed-xfer"

# Every stage runs on one GPU class of hp_transfer: "jz" (Jean-Zay, cluster/jeanzay/submit_array.sh) or a Ceremade
# class (sbatch with the class's node selection, cluster/sbatch/seed_transfer_array.sbatch).
STAGES = {
    # Ceremade A6000 (clust12), 24 Nov.: the depth-8 and depth-16 cells of sx_depth while Jean-Zay is not ready.
    "sx_depth_cm": {"phase": 0, "cls": "a6000", "time": "0-03:00:00", "parallel": 1},
    # Ceremade P4s, 25 Nov.: fp32 runs are bitwise reproducible there (49/49), so the spread over seeds has no
    # GPU-arithmetic noise in it. Depths 4 and 8, seeds 0-15; the recipe-2 runs that already exist on the P4
    # (xfer100m_w512: seed 0 at every LR, seeds 1-2 at the 5 central ones) are reused, not rerun.
    "sx_depth_p4": {"phase": 0, "cls": "p4", "time": "0-12:00:00", "parallel": 6},
    # Ceremade A6000, 26 Nov.: the deep end of the A6000 seed series. With sx_depth_cm (depths 8, 16, seeds 0-3) and
    # recipe 2's seed-0 A6000 curves (same configs), seeds 0-3 at depths 8-64 on one GPU type: does the seed spread
    # level off with depth at alpha 1/2 and keep falling at alpha 1 (protocol A4)? Seed 0 is reused from xfer100m_w512.
    "sx_depth_cm_deep": {"phase": 0, "cls": "a6000", "time": "0-03:00:00", "parallel": 1},
    "sx_depth": {"phase": 2, "time": "0-04:00:00", "parallel": 16},
    "sx_ladder": {"phase": 2, "time": "0-10:00:00", "parallel": 16},
    "sx_w0": {"phase": 1, "time": "0-04:00:00", "parallel": 16},  # 25 Nov.: the width check goes first
    "sx_width": {"phase": 3, "time": "0-10:00:00", "parallel": 16},
    "sx_heads": {"phase": 3, "time": "0-04:00:00", "parallel": 16},
    # 25 Nov.: why does alpha = 1/2 drift here and not in Complete^(d)P? Adam eps x QK-norm factorial, and the
    # rerun-noise floor on the A100 (seeds 0-3 of sx_depth run a second time, identical configs).
    "sx_epsqk": {"phase": 1, "time": "0-04:00:00", "parallel": 16},
    "sx_depth_rep": {"phase": 2, "time": "0-04:00:00", "parallel": 16},
    "sx_wd": {"phase": 1, "time": "0-04:00:00", "parallel": 16},
    # Ceremade A6000 (clust12), seed 0 only: the base arm is recipe 2's own A6000 seed-0 curves (xfer100m_w512:
    # depths 8 (bridge), 16, 32, 64, x0.35..x4, and x5.66 at alpha 1/2 from a6000_hi), same precision and grid.
    "sx_wd_cm": {"phase": 0, "cls": "a6000", "time": "0-06:00:00", "parallel": 1},
    # Ceremade P4s, 28 Nov.: seed spread under Kosson's independent decay rule (alpha 1/2, lambda x m_L^(1/2)). The
    # AdamW rescaling symmetry maps alpha 1/2 + independent onto alpha 1 at equilibrium (register O23), so it predicts
    # alpha 1's seed spread (1.9x alpha 1/2-relative's on the P4). Depth 8, seeds 0-15, x1 and x1.41 (the optima of all
    # three arms at depth 8 lie in x1-x2); the relative-rule and alpha-1 cells are sx_depth_p4's, same GPU, fp32, bitwise.
    "sx_kosson_p4": {"phase": 0, "cls": "p4", "time": "0-12:00:00", "parallel": 2},  # 65162 lowered to %4
    # Ceremade A6000, 28 Nov.: the gradient noise scale B_noise = tr(Sigma)/|G|^2 per module group along training
    # (train.log_grad_noise, every microbatch), so that the batch with SNR = delta is delta x B_noise. Depths 8-64,
    # alpha 1/2 (relative and independent decay) and alpha 1, seed 0, x1, 10^8 tokens; microbatch at most 32 (the
    # estimator needs two microbatches or more per step).
    "sx_noise_cm": {"phase": 0, "cls": "a6000", "time": "0-03:00:00", "parallel": 1},
    # Ceremade A6000, 29 Nov.: is weight decay the confounder of the alpha-1/2 drift? Two decay-free arms, seed 0, depths
    # 8-64, both alphas, against recipe 2's own A6000 seed-0 curves (xfer100m_w512, same init and data order):
    #   sx_hyper_cm  AdamH (optim.name = adam_h, Marin/Delphi): hidden matrices and readout on their init-norm sphere,
    #                relative step eta_H x m_L^(alpha-1), no decay anywhere; eta_H swept over 7.1e-3 .. 5.66e-2 (0.113 at alpha 1/2; recipe 2's
    #                measured peak relative step is 0.008-0.017), AdamW groups (embedding, gains) fixed at lr 1e-2.
    #   sx_nowd_cm   recipe 2 with lambda = 0 everywhere (AdamW, same scaling): the weights grow freely.
    # Docs: docs/hyperball.tex.
    "sx_hyper_cm": {"phase": 0, "cls": "a6000", "time": "0-03:00:00", "parallel": 1},
    "sx_nowd_cm": {"phase": 0, "cls": "a6000", "time": "0-03:00:00", "parallel": 1},
    # Ceremade Turing pool (clust1, clust2: T4; clust11: Quadro RTX 4000), 29 Nov.: the three arms (recipe 2's relative
    # decay, lambda = 0, AdamH) side by side at depths 4 and 8, seed 0, on one bitwise-interchangeable GPU type (fp32,
    # the P4 microbatches): the shallow end, where the P4 seed series has the strongest drift (b = +0.42 at alpha 1/2).
    "sx_wdfree_tu": {"phase": 0, "cls": "turing", "time": "0-12:00:00", "parallel": 3},
}
# The Turing cards are idle GPUs outside the P4 / A6000 classes of hp_transfer. Checked 29 Nov.: T4 and RTX 4000 give
# bitwise-identical fp32 losses (30 steps of p4_a1_L8_s7_x1), different from the P4 at 1e-7. Memory as the P4 (8 GB on
# the RTX 4000), hence its microbatches; the TFLOP/s is a guess (fp32 peak 8.1 / 7.1 against the P4's 5.5) until measured.
hx.ALL_CLASSES.setdefault("turing", {
    "device": "turing", "precision": "fp32", "compile": False, "memory_gb": 5.0,
    "select": ["--exclude=clust3,clust4,clust5,clust6,clust7,clust8,clust12"], "depths": (4, 8),
    "time": "0-12:00:00", "tflops": 2.8, "parallel": 3})
W0_ANALYSIS = ROOT / "results" / "seed_xfer" / "sx_w0" / "analysis.json"  # {"centres": {"<width>": lr}}


def lr(k: float) -> float:
    return CENTER_LR * 2 ** (k / 2)


def tokens(t: int) -> int:
    return t // STEP * STEP


def ladder_ks(T: int, alpha: float) -> list[int]:
    s = round(math.log2(BASE_TOKENS / T))
    top = s + 2 if alpha != 1.0 else min(s + 2, K_CAP_ALPHA1)
    return list(range(top - 4, top + 1))


def memory_gb(depth: int, mb: int, width: int, ffn: int) -> float:
    """hp_transfer.memory_gb at another width (same estimate, same margin)."""
    V, T = hx.BASE["model"]["vocab_size"], hx.CONTEXT
    params = depth * (4 * width * width + 3 * width * ffn + 2 * width) + 2 * V * width + width
    toks = mb * T
    return (16 * params + toks * (6 * width + 4 * ffn) * 4 * depth + toks * V * 10) / 1e9


def cls_of(stage: str) -> str:
    return STAGES[stage].get("cls", "jz")


def klass(stage: str) -> dict:
    return hx.ALL_CLASSES[cls_of(stage)]


def device_of(stage: str) -> str:
    return hx.device(cls_of(stage))


def microbatch(depth: int, width: int, ffn: int, cls: str = "jz") -> int:
    if width == hx.BASE["model"]["d_model"]:
        return hx.microbatch_for(depth, cls)  # identical to that class's xfer100m_w512 curves
    budget = hx.ALL_CLASSES[cls]["memory_gb"]
    for mb in (64, 32, 16, 8, 4, 2, 1):
        if memory_gb(depth, mb, width, ffn) <= budget:
            return mb
    raise SystemExit(f"depth {depth} width {width} does not fit {budget} GB")


# Factorial arms of sx_epsqk: recipe 2 (eps 1e-8, no QK-norm), CompleteP's eps 1e-16, Complete^(d)P's QK-norm (its
# gains get the hidden LR depth factor and eps x m_L^-alpha in depthlab.parameterization), and both.
EPSQK_ARMS = {"base": {}, "eps16": {"optim.eps": 1e-16}, "qk": {"model.qk_norm": True},
              "eps16qk": {"optim.eps": 1e-16, "model.qk_norm": True}}
# sx_wd (25 Nov.): is the weight decay right? At alpha 1/2 the "relative" depth rule leaves eta*lambda*T at 0.05-0.19
# for the hidden matrices of depths 16-64 (no decay in effect), against 1.5 at alpha 1. Arms: CompleteP's "coupled"
# rule and Kosson's "independent" one at alpha 1/2 (all rules coincide at alpha 1), and lambda 0.25 everywhere
# (eta*lambda*T near CompleteP's tau_EMA = 0.14) at both alphas. The relative-rule baseline is sx_depth / sx_epsqk.
WD_ARMS = {"wdcoup": ({"param.depth_weight_decay": "coupled"}, (0.5,)),
           "wdind": ({"param.depth_weight_decay": "independent"}, (0.5,)),
           "wd025": ({"optim.weight_decay": 0.25, "optim.embedding_weight_decay": 0.25,
                      "optim.readout_weight_decay": 0.25}, (0.5, 1.0))}
NO_DECAY = {"optim.weight_decay": 0.0, "optim.embedding_weight_decay": 0.0, "optim.readout_weight_decay": 0.0}
# adamh: the swept LR (lr(k)) is eta_H, the hyperball relative step; the AdamW groups keep CENTER_LR (run() below).
DECAY_FREE_ARMS = {"adamh": {**NO_DECAY, "optim.name": "adam_h"}, "nowd": dict(NO_DECAY)}
ARMS = {**EPSQK_ARMS, **{k: v for k, (v, _) in WD_ARMS.items()}, **DECAY_FREE_ARMS}
# eta_H = 1e-2 x 2^(k/2). alpha 1: 7.1e-3 .. 5.66e-2 (7 values, centre 2e-2). alpha 1/2: up to 0.113 (9 values): recipe 2's
# realized relative step at its optimum is depth-free (~0.015 at depths 8 and 64), which under m_L^(-1/2) would put the
# depth-64 optimum at eta_H ~ 0.085; the grid must reach it to tell HyperP's rule from a depth-free step.
HYPER_K = {0.5: tuple(range(-1, 8)), 1.0: tuple(range(-1, 6))}
EPSQK_DEPTHS = (8, 16, 32, 64)
EPSQK_K = {0.5: tuple(range(-3, 6)), 1.0: tuple(range(-3, 5))}  # x0.35 .. x5.66 (alpha 1/2: its optimum drifts up)


SX_DEPTHS, SX_SEEDS = (32, 24, 16, 8), 16


def in_xfer_p4(depth: int, k: float, seed: int) -> bool:
    """The run exists in xfer100m_w512 on the P4 (seed 0 on the full grid, extension E1: seeds 1-2 at x0.5-x2)."""
    return depth in (4, 8) and (seed == 0 or (seed in (1, 2) and -2 <= k <= 2))


def in_xfer_a6000(depth: int, alpha: float, k: float) -> bool:
    """Recipe 2 has this seed-0 point on the A6000 (xfer100m_w512: central grid at depths 8-64, x5.66+ at alpha 1/2
    from depth 16 on); sx_wd_cm uses it as its base arm."""
    return depth in (8, 16, 32, 64) and (k <= 4 or (alpha == 0.5 and depth >= 16))


def in_epsqk_base(depth: int, k: float, seed: int) -> bool:
    """The recipe-2 run exists as sx_epsqk's base arm (same config, same GPU class, run first): sx_depth reuses it.
    Valid only while the recipe is unchanged; if the checks change it, regenerate sx_depth from scratch."""
    return depth in EPSQK_DEPTHS and seed in (0, 1) and k in K_DEPTH


def run(stage: str, alpha: float, depth: int, seed: int, k: float, T: int = BASE_TOKENS, width: int = 512,
        head_dim: int = 64, arm: str | None = None) -> dict:
    """One run record with its config. k: LR exponent (lr = 1e-2 x 2^(k/2))."""
    rate = lr(k)
    cls = cls_of(stage)
    tag = f"a{alpha:g}_L{depth}" + ("" if width == 512 else f"_w{width}") + ("" if head_dim == 64 else f"_dh{head_dim}")
    name = (f"{hx.device(cls)}_{tag}_s{seed}_x{2 ** (k / 2):.3g}" + ("" if T == BASE_TOKENS else f"_T{T // 1_000_000}M")
            + ("" if arm is None else f"_{arm}"))
    ffn = round(WIDTH_FFN * width)
    steps = T // STEP
    overrides = {"train.train_tokens": T, "optim.warmup_tokens": T // 10,
                 "train.eval_interval_steps": max(1, steps // N_EVALS), "logging.project": PROJECT,
                 "model.d_model": width, "model.head_dim": head_dim, "model.ffn_dim": ffn}
    overrides.update(ARMS[arm] if arm else {})
    if arm == "adamh":  # the grid sweeps eta_H; embeddings and norm gains stay on AdamW at the recipe's centre LR
        overrides["optim.hyperball_lr"] = rate
        rate = CENTER_LR
    if cls == "jz":  # per-module W&B monitoring (depthlab/monitor.py), every 50 steps; Ceremade stages predate it
        overrides["train.log_module_stats"] = 50
    raw = hx.make_config(name, cls, alpha, depth, rate, seed, overrides)
    rate = overrides.get("optim.hyperball_lr", rate)  # the record's lr is the swept one
    mb = microbatch(depth, width, ffn, cls)
    raw["data"].update(microbatch_sequences=mb, accumulation_steps=hx.GLOBAL_SEQUENCES // mb)
    raw["logging"]["name"] = f"seed_xfer-{stage}-{name}"
    validate(from_dict(copy.deepcopy(raw)))
    return {"name": name, "gpu": hx.device(cls), "array": stage, "arm": arm, "alpha": alpha, "depth": depth, "seed": seed, "lr": rate,
            "lr_k": k, "lr_mult": 2 ** (k / 2), "width": width, "head_dim": head_dim, "raw": raw}


def centre_first(ks) -> list:
    mid = (min(ks) + max(ks)) / 2
    return sorted(ks, key=lambda k: (abs(k - mid), k))


def seed_blocks(seeds, size: int = 4):
    return [seeds[i:i + size] for i in range(0, len(seeds), size)]


def design(stage: str, reuse: bool = True) -> list[dict]:
    """Seed blocks of 4 first (a partial array holds complete landscapes for some seeds), then LRs from the centre
    outwards, deepest (longest) runs first."""
    runs = []
    if stage in ("sx_depth", "sx_depth_cm", "sx_depth_p4", "sx_depth_cm_deep"):
        depths = {"sx_depth": SX_DEPTHS, "sx_depth_cm": (16, 8), "sx_depth_p4": (8, 4), "sx_depth_cm_deep": (64, 32)}[stage]
        for block in ([[1, 2, 3]] if stage == "sx_depth_cm_deep" else seed_blocks(list(range(16)))):
            for k in centre_first(K_DEPTH):
                for depth in depths:
                    for alpha in (0.5, 1.0):
                        runs += [run(stage, alpha, depth, s, k) for s in block
                                 if not (reuse and stage == "sx_depth_p4" and in_xfer_p4(depth, k, s))
                                 and not (reuse and stage == "sx_depth" and in_epsqk_base(depth, k, s))]
    elif stage == "sx_ladder":
        for block in seed_blocks(list(range(8))):
            for T in sorted(HORIZONS, reverse=True):
                for i in range(5):
                    for depth in (32, 8):
                        for alpha in (0.5, 1.0):
                            k = centre_first(ladder_ks(T, alpha))[i]
                            runs += [run(stage, alpha, depth, s, k, tokens(T)) for s in block]
    elif stage == "sx_w0":
        ks = [round(2 * math.log2(m)) for m in hx.MULTS]
        for k in centre_first(ks):
            for width in (1024, 512, 256, 128):
                for depth in (8, 4):
                    for alpha in (0.5, 1.0):
                        runs += [run(stage, alpha, depth, s, k, width=width) for s in (0, 1)]
    elif stage == "sx_width":
        if not W0_ANALYSIS.exists():
            raise SystemExit(f"sx_width needs the per-width LR centres of sx_w0 ({W0_ANALYSIS.relative_to(ROOT)})")
        centres = json.loads(W0_ANALYSIS.read_text())["centres"]
        cells = [(256, a, d) for a in (0.5, 1.0) for d in (8, 16, 24, 32)] + [(1024, 0.5, d) for d in (8, 16)]
        for block in seed_blocks(list(range(16))):
            for i in range(len(K_DEPTH)):
                for width, alpha, depth in sorted(cells, key=lambda c: (-c[0] * c[2], c[1])):
                    shift = round(2 * math.log2(centres[str(width)] / lr(sum(K_DEPTH) / len(K_DEPTH))))
                    k = centre_first([kk + shift for kk in K_DEPTH])[i]
                    runs += [run(stage, alpha, depth, s, k, width=width) for s in block]
    elif stage == "sx_heads":
        for block in seed_blocks(list(range(16))):
            for k in centre_first(K_DEPTH):
                for depth in (16, 8):
                    for dh in (128, 32):
                        runs += [run(stage, 0.5, depth, s, k, head_dim=dh) for s in block]
    elif stage == "sx_epsqk":
        for seed in (0, 1):
            for i in range(max(len(v) for v in EPSQK_K.values())):
                for depth in sorted(EPSQK_DEPTHS, reverse=True):
                    for alpha in (0.5, 1.0):
                        ks = centre_first(EPSQK_K[alpha])
                        if i < len(ks):
                            runs += [run(stage, alpha, depth, seed, ks[i], arm=a) for a in EPSQK_ARMS]
    elif stage in ("sx_wd", "sx_wd_cm"):
        for seed in ((0, 1) if stage == "sx_wd" else (0,)):
            for i in range(max(len(v) for v in EPSQK_K.values())):
                for depth in sorted(EPSQK_DEPTHS, reverse=True):
                    for alpha in (0.5, 1.0):
                        ks = centre_first(EPSQK_K[alpha])
                        if i < len(ks):
                            runs += [run(stage, alpha, depth, seed, ks[i], arm=a) for a, (_, al) in WD_ARMS.items()
                                     if alpha in al]
                            if stage == "sx_wd_cm" and not in_xfer_a6000(depth, alpha, ks[i]):
                                runs.append(run(stage, alpha, depth, seed, ks[i], arm="base"))
    elif stage == "sx_kosson_p4":
        for block in seed_blocks(list(range(16))):
            for k in (0, 1):
                runs += [run(stage, 0.5, 8, s, k, arm="wdind") for s in block]
    elif stage == "sx_noise_cm":
        for depth in (64, 32, 16, 8):
            for alpha, arm in ((0.5, None), (1.0, None), (0.5, "wdind")):
                r = run(stage, alpha, depth, 0, 0, arm=arm)
                mb = min(r["raw"]["data"]["microbatch_sequences"], hx.GLOBAL_SEQUENCES // 2)
                r["raw"]["data"].update(microbatch_sequences=mb, accumulation_steps=hx.GLOBAL_SEQUENCES // mb)
                r["raw"]["train"]["log_grad_noise"] = True
                validate(from_dict(copy.deepcopy(r["raw"])))
                runs.append(r)
    elif stage in ("sx_hyper_cm", "sx_nowd_cm"):
        arm, ks = ("adamh", HYPER_K) if stage == "sx_hyper_cm" else ("nowd", {0.5: K_DEPTH, 1.0: K_DEPTH})
        for i in range(max(len(v) for v in ks.values())):
            for depth in sorted(EPSQK_DEPTHS, reverse=True):
                for alpha in (0.5, 1.0):
                    order = centre_first(ks[alpha])
                    if i < len(order):
                        runs.append(run(stage, alpha, depth, 0, order[i], arm=arm))
    elif stage == "sx_wdfree_tu":
        grids = {None: {0.5: K_DEPTH, 1.0: K_DEPTH}, "nowd": {0.5: K_DEPTH, 1.0: K_DEPTH}, "adamh": HYPER_K}
        for i in range(max(len(g[a]) for g in grids.values() for a in (0.5, 1.0))):
            for depth in (8, 4):
                for alpha in (0.5, 1.0):
                    for arm, g in grids.items():
                        order = centre_first(g[alpha])
                        if i < len(order):
                            runs.append(run(stage, alpha, depth, 0, order[i], arm=arm))
    elif stage == "sx_depth_rep":
        runs = [r for r in design("sx_depth", reuse=False) if r["seed"] < 4]
        for r in runs:
            r["array"] = stage
            r["raw"]["logging"]["name"] = r["raw"]["logging"]["name"].replace("sx_depth-", "sx_depth_rep-")
    else:
        raise SystemExit(f"unknown stage {stage}")
    return runs


def paths(stage: str) -> tuple[Path, Path]:
    return ROOT / "configs" / "seed_xfer" / stage, Path("runs") / "seed_xfer" / stage


def write(stage: str, runs: list[dict]) -> dict:
    """Configs, manifest and runs_<stage>.tsv; refuses to overwrite a different design (hp_transfer.write's guard)."""
    config_dir, run_root = paths(stage)
    files, entries, hashes = {}, [], set()
    for r in runs:
        cfg = from_dict(copy.deepcopy(r["raw"]))
        validate(cfg)
        h = config_hash(cfg)
        if h in hashes:
            raise SystemExit(f"duplicate config: {r['name']}")
        hashes.add(h)
        path = config_dir / f"{r['name']}.json"
        files[path] = json.dumps(r["raw"], indent=2) + "\n"
        counts = parameter_counts(cfg)
        entries.append({**{k: v for k, v in r.items() if k != "raw"}, "config": str(path.relative_to(ROOT)),
                        "run_dir": str(run_root / r["name"]), "config_hash": h,
                        "microbatch": cfg.data.microbatch_sequences, "precision": cfg.train.precision,
                        "train_tokens": cfg.train.train_tokens, "steps": cfg.total_steps,
                        "params_total": counts["total"], "params_non_embedding": counts["non_embedding"],
                        "train_flops": flops_per_token(cfg)["train"] * cfg.train.train_tokens})
    manifest = {"stage": stage, "script": "cluster/seed_xfer.py",
                "cluster": "jeanzay" if cls_of(stage) == "jz" else "ceremade", "center_lr": CENTER_LR,
                "base_tokens": BASE_TOKENS, "runs": entries}
    files[config_dir / "manifest.json"] = json.dumps(manifest, indent=2) + "\n"
    files[config_dir / f"runs_{stage}.tsv"] = "".join(f"{e['config']}\t{e['run_dir']}\n" for e in entries)
    # pilot_<stage>.tsv (written by --pilot --submit) lists runs of this same design: not a sign of another design
    stale = sorted(p.name for p in config_dir.glob("*") if p not in files and p.name != f"pilot_{stage}.tsv") \
        if config_dir.exists() else []
    changed = [p.name for p, text in files.items() if p.exists() and p.read_text() != text]
    if stale or changed:
        raise SystemExit(f"{config_dir.relative_to(ROOT)} holds a different design (e.g. {(stale or changed)[0]}); "
                         "use a new stage name or delete it if nothing was submitted")
    config_dir.mkdir(parents=True, exist_ok=True)
    for path, text in files.items():
        path.write_text(text)
    return manifest


def gpu_hours(entries: list[dict]) -> float:
    return sum(e["train_flops"] / klass(e["array"])["tflops"] for e in entries) / 1e12 / 3600


def print_plan(manifest: dict) -> None:
    runs = manifest["runs"]
    st = manifest["stage"]
    print(f"\n== {st}: {len(runs)} runs, {gpu_hours(runs):,.0f} {device_of(st).upper()}-hours at "
          f"{klass(st)['tflops']:g} TFLOP/s (estimate)")
    groups = {}
    for r in runs:
        groups.setdefault((r["width"], r["head_dim"], r["depth"], r["alpha"], r["train_tokens"]), []).append(r)
    print(f"{'W':>5s} {'dh':>4s} {'L':>3s} {'alpha':>5s} {'tokens':>11s} {'mb':>3s} {'params':>7s} {'h/run':>6s} "
          f"{'runs':>5s}  LRs")
    for (w, dh, d, a, t), g in sorted(groups.items()):
        lrs = sorted({r["lr"] for r in g})
        print(f"{w:5d} {dh:4d} {d:3d} {a:5g} {t:11,d} {g[0]['microbatch']:3d} {g[0]['params_total'] / 1e6:6.1f}M "
              f"{gpu_hours(g[:1]):6.2f} {len(g):5d}  {lrs[0]:.2e} .. {lrs[-1]:.2e} ({len(lrs)})")


def pilot(manifest: dict) -> list[dict]:
    """The first run of every shape (width, head_dim, depth, tokens): the longest runs first, to measure throughput
    and memory before the stage. They are ordinary runs of the stage: the full array skips them once completed."""
    seen, out = set(), []
    for e in manifest["runs"]:
        key = (e["width"], e["head_dim"], e["depth"], e["train_tokens"])
        if key not in seen:
            seen.add(key)
            out.append(e)
    return sorted(out, key=lambda e: -e["train_flops"])


def run_status(run_dir: str) -> str:
    """completed / diverged / resumable (has a checkpoint) / broken (directory without checkpoint) / new."""
    d = ROOT / run_dir
    try:
        status = json.loads((d / "status.json").read_text()).get("status", "")
    except (OSError, ValueError):
        status = ""
    if status in ("completed", "diverged"):
        return status
    if (d / "latest.json").exists():
        return "resumable"
    return "broken" if d.exists() else "new"


def array_spec(indices: list[int]) -> str:
    """Slurm --array list of ranges, e.g. 3-7,9,12-15."""
    out, i = [], 0
    while i < len(indices):
        j = i
        while j + 1 < len(indices) and indices[j + 1] == indices[j] + 1:
            j += 1
        out.append(str(indices[i]) if i == j else f"{indices[i]}-{indices[j]}")
        i = j + 1
    return ",".join(out)


def unfinished(manifest: dict) -> tuple[list[int], list[str]]:
    """Indices (lines of runs_<stage>.tsv) still to run (new or resumable), and broken run directories (a start
    that failed before its first checkpoint: the array refuses them until they are deleted by hand)."""
    todo, broken = [], []
    for i, r in enumerate(manifest["runs"]):
        st = run_status(r["run_dir"])
        if st in ("new", "resumable"):
            todo.append(i)
        elif st == "broken":
            broken.append(r["run_dir"])
    return todo, broken


def submit(manifest: dict, after: str | None, only_pilot: bool = False, resubmit: bool = False) -> None:
    """--submit: the whole stage, refused once any run directory exists. --resubmit: only the runs that are not
    completed or diverged (new ones, and those with a checkpoint, which resume); finished runs are never redone."""
    stage = manifest["stage"]
    if resubmit:
        todo, broken = unfinished(manifest)
        if broken:
            print(f"{len(broken)} run directories without a checkpoint are skipped: running now (check squeue), or a "
                  "start that failed (delete those to rerun):")
            print("\n".join(f"  {b}" for b in broken))
        done = len(manifest["runs"]) - len(todo) - len(broken)
        print(f"{stage}: {done} finished, {len(todo)} to run")
        if not todo:
            return
        if cls_of(stage) == "jz":
            raise SystemExit("--resubmit is Ceremade-only for now: on Jean-Zay resubmit the whole tsv "
                             "(cluster/jeanzay/submit_array.sh); finished runs exit at once")
        s = STAGES[stage]
        cmd = ["sbatch", f"--job-name={stage}", "--partition=gpu", "--cpus-per-task=4", f"--time={s['time']}",
               "--gres=gpu:1", *klass(stage)["select"], *([f"--dependency=afterany:{after}"] if after else []),
               f"--array={array_spec(todo)}%{s['parallel']}", "--signal=B:USR1@300",
               "--output=logs/cluster/%x.%A_%a.out",
               f"--export=ALL,CAMPAIGN_RUNS={paths(stage)[0].relative_to(ROOT)}/runs_{stage}.tsv",
               "cluster/sbatch/seed_transfer_array.sbatch"]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
        return
    if not (ROOT / hx.MANIFEST).exists():
        raise SystemExit(f"{hx.MANIFEST} missing: run this on the cluster (Jean-Zay: cluster/jeanzay/stage_data.sh)")
    pilots = {e["run_dir"] for e in pilot(manifest)}
    existing = [r["run_dir"] for r in manifest["runs"] if (ROOT / r["run_dir"]).exists()]
    if only_pilot and existing or [d for d in existing if d not in pilots]:
        raise SystemExit(f"{len(existing)} run directories exist (e.g. {existing[0]}); the array resumes them "
                         "itself, resubmit by hand if that is what you want")
    config_dir = paths(stage)[0]
    tsv_path = config_dir / f"runs_{stage}.tsv"
    if only_pilot:
        tsv_path = config_dir / f"pilot_{stage}.tsv"
        tsv_path.write_text("".join(f"{e['config']}\t{e['run_dir']}\n" for e in pilot(manifest)))
    tsv = str(tsv_path.relative_to(ROOT))
    s = STAGES[stage]
    name = f"{stage}_pilot" if only_pilot else stage
    if cls_of(stage) == "jz":
        cmd = ["bash", "cluster/jeanzay/submit_array.sh", tsv, name, s["time"], str(s["parallel"]),
               *([after] if after else [])]
    else:
        n = tsv_path.read_text().count("\n")
        (ROOT / "logs" / "cluster").mkdir(parents=True, exist_ok=True)
        cmd = ["sbatch", f"--job-name={name}", "--partition=gpu", "--cpus-per-task=4", f"--time={s['time']}",
               "--gres=gpu:1", *klass(stage)["select"], *([f"--dependency=afterany:{after}"] if after else []),
               f"--array=0-{n - 1}%{s['parallel']}", "--signal=B:USR1@300", "--output=logs/cluster/%x.%A_%a.out",
               f"--export=ALL,CAMPAIGN_RUNS={tsv}", "cluster/sbatch/seed_transfer_array.sbatch"]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", default="phase1", help="a stage of STAGES, or phase1 / phase2 / phase3 (default phase1)")
    ap.add_argument("--submit", action="store_true", help="submit (on the cluster of the stage's GPU class)")
    ap.add_argument("--after", help="start when this job id has succeeded")
    ap.add_argument("--pilot", action="store_true", help="with --submit: only the first run of every shape")
    ap.add_argument("--resubmit", action="store_true",
                    help="submit only the runs not yet completed or diverged (Ceremade); never redoes a finished run")
    ap.add_argument("--status", action="store_true", help="count finished / to-run / broken runs, submit nothing")
    args = ap.parse_args(argv)
    if args.stage in ("phase1", "phase2", "phase3"):
        stages = [k for k, v in STAGES.items() if v["phase"] == int(args.stage[-1])]
    else:
        stages = [args.stage]
    manifests = []
    for st in stages:
        if st == "sx_width" and not W0_ANALYSIS.exists() and len(stages) > 1:
            print(f"\n== sx_width: skipped until sx_w0 is analysed ({W0_ANALYSIS.relative_to(ROOT)})")
            continue
        manifests.append(write(st, design(st)))
    for m in manifests:
        print_plan(m)
    total = sum(gpu_hours(m["runs"]) for m in manifests)
    print(f"\ntotal: {sum(len(m['runs']) for m in manifests)} runs, {total:,.0f} GPU-hours")
    for m in manifests:
        if args.pilot:
            p = pilot(m)
            print(f"{m['stage']} pilot: {len(p)} runs, {gpu_hours(p):.1f} GPU-hours")
        if args.status:
            todo, broken = unfinished(m)
            print(f"{m['stage']}: {len(m['runs']) - len(todo) - len(broken)} finished, {len(todo)} to run "
                  f"({array_spec(todo) or '-'}), {len(broken)} without a checkpoint (running, or a failed start)")
        if args.resubmit:
            submit(m, args.after, resubmit=True)
        elif args.submit:
            submit(m, args.after, args.pilot)


if __name__ == "__main__":
    main()
