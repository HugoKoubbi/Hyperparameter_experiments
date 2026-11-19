"""Seed-conditioned transfer campaign (docs/seed_conditioned_transfer_campaign.md): stages that run on the
existing code. Writes configs and a manifest, validates them, prints the parameterization and budget, and submits
one Slurm job array per stage. Also runs the initialization Monte-Carlo (depthlab/init_mc.py).

Run from the project root with the project environment (dry run on the laptop, --submit on the cluster):

  .venv/bin/python cluster/seed_transfer.py pilot                         # dry run: write + validate, print budget
  .venv/bin/python cluster/seed_transfer.py pilot --submit                # one Slurm array, nothing else
  .venv/bin/python cluster/seed_transfer.py summary pilot                 # final val loss per LR, measured throughput
  .venv/bin/python cluster/seed_transfer.py stage_a --center-lr LR        # LR = the pilot's best LR
  .venv/bin/python cluster/seed_transfer.py stage_a --center-lr LR --submit
  .venv/bin/python cluster/seed_transfer.py summary stage_a               # landscape + seed Monte-Carlo
  (same four steps with deep_pilot / deep)
  .venv/bin/python cluster/seed_transfer.py init_mc                       # plan of the init Monte-Carlo
  .venv/bin/python cluster/seed_transfer.py init_mc --submit              # one GPU job (or --run here)

Families
  base   width 256, 4 heads of 64, SwiGLU 704, microbatch 32 x 2.
  deep   width 512, 16 heads of 32, SwiGLU 1408, microbatch 4 x 16 (same 32,768-token batch; fits 64 layers).
         base_width = 256 for both, so the deep family is muP-scaled from the base one (m_w = 2).

Stages
  pilot       base, base-LR scan at the proxy depth L0 = 8, one init seed, LR in 1.25e-4 * 2^k (k = 0..7). Centres
              the Stage A grid (the protocol's "base LR" was never tuned) and measures throughput.
  stage_a     base, protocol Stage A: alpha in {0.5, 0.75, 1.0}, L in {4, 8, 16}, 8 init seeds,
              LR = center * {0.5, 0.75, 1, 1.5, 2}. Population transfer and seed variance.
  deep_pilot  deep, the same LR scan at L0 = 8.
  deep        deep, seed Monte-Carlo at the transferred LR: alpha in {0.5, 1.0}, L in {8, 16, 32, 64}, 8 init
              seeds, LR = center. E_seed[final loss] per depth with CIs, paired depth differences, seed-sd exponent.
  None of these couples initializations across depths (the seed integer is shared, the draws are not aligned),
  so none tests same-path (seed-conditioned) transfer; that needs Stage B's coupled initializer.

Design
  - Context 512, FineWeb 2B BPE-4096, AdamW, no gradient clipping (a global clip threshold is not depth-scaled and
    would confound the depth transfer).
  - base_depth = L0 = 8: at L0, m_L = 1, so every alpha gives the same residual multiplier, hidden LR and Adam eps.
    The L0 runs are therefore shared by the alpha families (manifest field "alphas"); this is checked against
    parameterization.scaling_for before anything is written.
  - init seed = train.seed varies; data.data_seed = 0 everywhere, so every paired run sees the same batches in the
    same order (a batch is a pure function of (data_seed, cursor)) and the same validation windows.
  - Short horizon: --tokens, rounded down to whole optimizer steps, 10% linear warmup, linear decay to 0.1.

Files: configs/seed_transfer/<stage>/{<run>.json, manifest.json, runs.tsv}; runs in runs/seed_transfer/<stage>/<run>;
summaries in results/seed_transfer/<stage>/. An existing config with different content is an error (a changed
design is a new stage name, never an overwrite). --submit refuses if any run directory already exists;
--resubmit re-queues the whole array, where completed or diverged runs exit at once and stopped ones resume.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import csv
import json
import math
import os
import shlex
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from depthlab.compute import flops_per_token, parameter_counts  # noqa: E402
from depthlab.config import RunConfig, config_hash, from_dict, validate  # noqa: E402
from depthlab.mc import loglog_slope, mean_ci, paired_difference  # noqa: E402
from depthlab.parameterization import scaling_for  # noqa: E402

L0 = 8
PILOT_LRS = tuple(1.25e-4 * 2**k for k in range(8))  # 1.25e-4 ... 1.6e-2
LR_MULTS = (0.5, 0.75, 1.0, 1.5, 2.0)
ABL_MULTS = (2 ** -1.5, 0.5, 0.75, 1.0, 1.5, 2.0, 2 ** 1.5)  # the Stage A + stage_a_lr points from x0.35 to x2.83
DEFAULT_TOKENS = 50_000_000
# Complete^(d)P match at a fixed token budget (cdpm_* stages): 1,520 steps of 32,768 tokens = 190 steps of 262,144.
CDPM_TOKENS = 49_807_360
CDPM_BASE_BATCH = 262_144  # CompleteP's Fig. 2 batch; Complete^(d)P's Fig. 3 transfers from the base batch downwards
CDPM_MULTS = tuple(2 ** (k / 2) for k in range(-4, 5))  # x0.25 ... x4, consecutive points a factor sqrt 2 apart
CDPM_RECIPE = {
    "model.norm": "layernorm", "model.qk_norm": True,  # pre-norm with gains and biases; QK-norm (S5 Sec. 2)
    "param.preset": "complete_d_p",  # S5 Table 1: no unembedding forward factor, QK-norm and eps rules
    "param.base_batch_tokens": CDPM_BASE_BATCH, "param.base_train_tokens": CDPM_TOKENS,  # SDE rules, m_D = 1
    "optim.decay": "cosine", "optim.eps": 1e-12, "optim.z_loss": 1e-4,
    "optim.embedding_weight_decay": 0.1, "optim.readout_weight_decay": 0.1,  # S5 Table 1: decay on both embeddings
    "train.log_grad_noise": True,
}


def cdpm_stage(base_depth: int, batch_sequences: int) -> dict:
    """Complete^(d)P recipe at CDPM_TOKENS, base depth and batch (sequences of 512) as given, microbatch 16.
    Logs every 262,144 tokens and evaluates about 8 times, whatever the batch."""
    per_log = CDPM_BASE_BATCH // (batch_sequences * 512)
    every = CDPM_TOKENS // (batch_sequences * 512) // 8
    return {"family": "base", "kind": "grid", "alphas": (1.0,), "depths": (4, 8, 16), "seeds": 2, "mults": CDPM_MULTS,
            "tokens": CDPM_TOKENS, "time": "0-08:00:00", "after": "pilot",
            "overrides": {**CDPM_RECIPE, "param.base_depth": base_depth, "data.microbatch_sequences": 16,
                          "data.accumulation_steps": batch_sequences // 16, "train.log_interval_steps": per_log,
                          "train.eval_interval_steps": every, "train.checkpoint_interval_steps": every}}
# Measured: runs/fineweb_2b_completep (512 x 16, fp32, cluster GPU) did 7.425e17 FLOPs in 317,491 s = 2.34e12 FLOP/s.
# A 256-wide model uses the GPU less well; the pilot summary prints the measured value.
DEFAULT_TFLOPS = 1.5

FAMILIES = {
    "base": {"model": {"d_model": 256, "head_dim": 64, "ffn_dim": 704},
             "data": {"microbatch_sequences": 32, "accumulation_steps": 2}},
    "deep": {"model": {"d_model": 512, "head_dim": 32, "ffn_dim": 1408},
             "data": {"microbatch_sequences": 4, "accumulation_steps": 16}},
}
STAGES = {
    "pilot": {"family": "base", "kind": "pilot", "time": "0-08:00:00"},
    "stage_a": {"family": "base", "kind": "grid", "alphas": (0.5, 0.75, 1.0), "depths": (4, 8, 16), "seeds": 8,
                "mults": LR_MULTS, "time": "0-08:00:00", "after": "pilot"},
    # Extra depths for Stage A (same shape, alphas, seeds, LR grid, tokens and data order): with Stage A's 4, 8, 16
    # this gives depths 4, 6, 8, 12, 16, 24, i.e. two doubling chains (4, 8, 16) and (6, 12, 24). Run with Stage A's
    # centre: --center-lr 4e-3.
    "stage_a_ext": {"family": "base", "kind": "grid", "alphas": (0.5, 0.75, 1.0), "depths": (6, 12, 24), "seeds": 8,
                    "mults": LR_MULTS, "time": "0-08:00:00", "after": "pilot"},
    # More learning rates at the Stage A shape (same seeds, tokens, data order), to bracket the optimum at every depth
    # and to map the divergence edge: steps of a factor sqrt 2 below x0.5 and above x2 of the Stage A centre (4e-3). Depth 24
    # is a separate stage because, with the base family's microbatch of 32 sequences, it needs a GPU with more than
    # 8 GB (A6000 or T4); depths 4-16 fit everywhere.
    "stage_a_lr": {"family": "base", "kind": "grid", "alphas": (0.5, 0.75, 1.0), "depths": (4, 6, 8, 12, 16), "seeds": 8,
                   "mults": (2 ** -2, 2 ** -1.5, 2 ** 1.5, 2 ** 2, 2 ** 2.5), "time": "0-08:00:00", "after": "pilot"},
    "stage_a_lr24": {"family": "base", "kind": "grid", "alphas": (0.5, 0.75, 1.0), "depths": (24,), "seeds": 8,
                     "mults": (2 ** -2, 2 ** -1.5, 2 ** 1.5, 2 ** 2, 2 ** 2.5), "time": "0-12:00:00", "after": "pilot"},
    # Ablation of the LR drift with depth (report_2026-11-18_lr_transfer_vs_completep, Section 7): the Stage A shape at
    # depths 4 and 16, seeds 0-3, the 7 LRs x0.35-x2.83 that Stage A + stage_a_lr already have (the baseline), each arm
    # changing one setting towards CompleteP's experiments. Run with --center-lr 4e-3.
    #   abl_base_depth2: base depth 2 (residual branches (2/L)^alpha instead of (8/L)^alpha; hidden LR unchanged at
    #                    alpha = 1); abl_batch4: 4x the sequences per step at the same 1,525 steps (4x the tokens, same
    #                    warmup in steps); abl_attn: attention logits x 1/width (CompleteP's text) instead of
    #                    1/head_dim; abl_wd0: no weight decay (CompleteP's LR sweeps), at alpha 1/2 and 1.
    "abl_base_depth2": {"family": "base", "kind": "grid", "alphas": (1.0,), "depths": (4, 16), "seeds": 4,
                        "mults": ABL_MULTS, "overrides": {"param.base_depth": 2}, "time": "0-08:00:00",
                        "after": "pilot"},
    "abl_batch4": {"family": "base", "kind": "grid", "alphas": (1.0,), "depths": (4, 16), "seeds": 4,
                   "mults": ABL_MULTS, "overrides": {"data.accumulation_steps": 8}, "tokens_factor": 4,
                   "time": "0-20:00:00", "after": "pilot"},
    "abl_attn": {"family": "base", "kind": "grid", "alphas": (1.0,), "depths": (4, 16), "seeds": 4,
                 "mults": ABL_MULTS, "overrides": {"model.attn_scale": "inv_width"}, "time": "0-08:00:00",
                 "after": "pilot"},
    "abl_wd0": {"family": "base", "kind": "grid", "alphas": (0.5, 1.0), "depths": (4, 16), "seeds": 4,
                "mults": ABL_MULTS, "overrides": {"optim.weight_decay": 0.0}, "time": "0-08:00:00", "after": "pilot"},
    # Complete^(d)P (Mlodozeniec et al. 2512.22382, Table 1) instead of CompleteP: QK-norm (gains shared by heads,
    # LR m_L^(alpha-1), eps m_L^-alpha), z-loss 1e-4 (their coefficient is not stated), unembedding without forward
    # factor (a no-op at width 256 = base width). Same grid as the other ablations, alpha 1/2 and 1.
    "abl_cdp": {"family": "base", "kind": "grid", "alphas": (0.5, 1.0), "depths": (4, 16), "seeds": 4,
                "mults": ABL_MULTS, "overrides": {"param.preset": "complete_d_p", "model.qk_norm": True,
                                                  "optim.z_loss": 1e-4},
                "time": "0-08:00:00", "after": "pilot"},
    # Complete^(d)P match at a fixed token budget (49.8M tokens), base depth {8, 2} x batch {32,768, 262,144} tokens,
    # alpha 1, depths 4, 8, 16, 2 seeds, eta_base x0.25-x4 in steps of a factor sqrt 2. Recipe CDPM_RECIPE: LayerNorm with bias,
    # QK-norm, z-loss 1e-4, cosine to 0.1x, eps 1e-12, decay 0.1 on hidden matrices and both embeddings, and the SDE
    # batch rules with base batch 262,144: at 32,768 (m_B = 1/8) every LR and decay x 1/sqrt(8), eps x sqrt(8),
    # (1 - beta) x 1/8, i.e. betas (0.9875, 0.99375). eta_base is the LR at the base batch. Run with --center-lr 1e-2.
    "cdpm_b8_bs32k": cdpm_stage(8, 64),
    "cdpm_b2_bs32k": cdpm_stage(2, 64),
    "cdpm_b8_bs262k": cdpm_stage(8, 512),
    "cdpm_b2_bs262k": cdpm_stage(2, 512),
    # Scale ablations (scale audit, 19 Nov.). abl_emb10: embedding output x 10 in the forward pass (the trained stream is
    # 100-1000 times the embedding; muP codes often use 10). abl_modlr: at the Stage A centre (x1) and alpha 1, one
    # module's LR x {1/4, 1/2, 2, 4} (embedding, attention matrices, MLP matrices, norms, readout); module x1 is
    # Stage A itself (seeds 0-1). A module whose best multiplier differs between depths 4 and 16 carries the drift.
    "abl_emb10": {"family": "base", "kind": "grid", "alphas": (1.0,), "depths": (4, 16), "seeds": 4,
                  "mults": ABL_MULTS, "overrides": {"model.embedding_multiplier": 10.0}, "time": "0-08:00:00",
                  "after": "pilot"},
    "abl_modlr": {"family": "base", "kind": "grid", "alphas": (1.0,), "depths": (4, 16), "seeds": 2,
                  "modules": ("embedding", "attn", "mlp", "norms", "readout"), "module_mults": (0.25, 0.5, 2.0, 4.0),
                  "time": "0-08:00:00", "after": "pilot"},
    "deep_pilot": {"family": "deep", "kind": "pilot", "time": "1-00:00:00"},
    "deep": {"family": "deep", "kind": "grid", "alphas": (0.5, 1.0), "depths": (8, 16, 32, 64), "seeds": 8,
             "mults": (1.0,), "time": "2-00:00:00", "after": "deep_pilot"},
    # Shape-based stages (width x head_dim factorial; protocol H1 at scale and H10). Shapes come from shape() and the
    # microbatch from microbatch_for(); the global batch stays 64 sequences x 512 tokens.
    "width_pilot": {"family": "base", "kind": "pilot", "widths": (128, 512, 1024), "head_dims": (64,),
                    "time": "1-00:00:00"},
    # Sized for the cluster measured on 2026-11-07: one fast GPU (clust12) and slow ones (clust3/7/8). The full
    # factorial (d_head 16/32/64, L up to 32 or 64, width 1024; ~1,000 fast GPU-hours) is in the protocol, Stage S.
    "var": {"family": "base", "kind": "factorial", "widths": (128, 256, 512), "head_dims": (16, 64),
            "alphas": (0.5, 1.0), "depths": {128: (8, 16), 256: (8, 16), 512: (8, 16)}, "seeds": 8,
            "mults": None, "replicates": {"seeds": 4, "mult": 1.0}, "time": "2-00:00:00", "after": "width_pilot"},
    "scale": {"family": "base", "kind": "factorial", "widths": (512,), "head_dims": (64,),
              "alphas": (0.5, 1.0), "depths": {512: (8, 16, 32)}, "seeds": 3,
              "mults": None, "time": "2-00:00:00", "after": "width_pilot"},
}
ALPHAS = (0.5, 0.75, 1.0)  # every alpha the shared L0 runs stand for
GRID7 = tuple(2 ** (k / 2) for k in range(-2, 5))  # x0.5 ... x4, sqrt(2) spacing
GRID5 = tuple(2 ** (k / 2) for k in range(-1, 4))  # x0.71 ... x2.83: the optimum moves up with depth (Stage A)
STAGES["var"]["mults"] = STAGES["scale"]["mults"] = GRID5
GLOBAL_SEQUENCES = 64  # 64 x 512 = 32,768 tokens per optimizer step, as in Stage A
# Per-GPU memory the microbatch is sized for. Default 7 GB: the Ceremade cluster has T4 (16 GB) and P4 (8 GB) GPUs.
# On Jean-Zay A100s set SEEDTR_GPU_MEMORY_GB=30 (40 GB cards) or 60 (80 GB). Only the microbatch / accumulation
# split changes, never the batch or the schedule.
MEMORY_BUDGET_GB = float(os.environ.get("SEEDTR_GPU_MEMORY_GB", "7"))
# GPU speeds measured on the pilot and Stage A (fp32): fast nodes 8.8, slow 1.55 TFLOP/s; Stage A got 51 fast / 67 slow.
FAST_TFLOPS, SLOW_TFLOPS, SLOW_SHARE = 8.8, 1.55, 67 / 118
MIX_TFLOPS = 1 / ((1 - SLOW_SHARE) / FAST_TFLOPS + SLOW_SHARE / SLOW_TFLOPS)


def shape(width: int, head_dim: int) -> dict:
    """Model shape of the factorial stages: SwiGLU width 11/4 x d_model, the base family's ratio (704 / 256)."""
    if width % head_dim or (11 * width) % 4:
        raise SystemExit(f"width {width} and head_dim {head_dim} do not give a valid shape")
    return {"d_model": width, "head_dim": head_dim, "ffn_dim": 11 * width // 4}


def memory_gb(width: int, head_dim: int, depth: int, microbatch: int, context: int = 512) -> float:
    """Upper estimate of training memory (fp32): weights, grads and Adam states, saved activations, and the full
    attention matrix as if the SDPA math kernel were used. Calibrated against a CPU peak of 7.7 GB at 512 x 64 x mb 4
    (the estimate gives 12.2 GB there)."""
    ffn = 11 * width // 4
    params = depth * (4 * width * width + 3 * width * ffn + 2 * width) + 2 * 4096 * width
    tokens = microbatch * context
    activations = tokens * (6 * width + 4 * ffn) * 4 * depth
    attention = microbatch * (width // head_dim) * context * context * 4 * depth
    return (16 * params + activations + attention) / 1e9


def microbatch_for(width: int, head_dim: int, depth: int) -> int:
    """Largest microbatch (sequences, a divisor of 64, at most 32) whose memory estimate fits the budget."""
    for mb in (32, 16, 8, 4, 2, 1):
        if memory_gb(width, head_dim, depth, mb) <= MEMORY_BUDGET_GB:
            return mb
    raise SystemExit(f"width {width}, depth {depth} does not fit {MEMORY_BUDGET_GB} GB even with one sequence "
                     "(weights, gradients and Adam states alone may exceed it; run it on larger GPUs with "
                     "SEEDTR_GPU_MEMORY_GB set)")


def parse_centers(text: str | None, widths) -> dict | None:
    """--center-lr: one LR for every width ('4e-3') or per width ('128:4e-3,512:2.8e-3,1024:2e-3')."""
    if text is None:
        return None
    if ":" not in text:
        return {w: float(text) for w in widths}
    centers = {int(k): float(v) for k, v in (item.split(":") for item in text.split(","))}
    missing = sorted(set(widths) - set(centers))
    if missing:
        raise SystemExit(f"--center-lr has no value for widths {missing}")
    return centers

# Key order matters: configs are compared as text, so the family values fill these slots in place.
BASE = {
    "model": {"vocab_size": 4096, "context_length": 512, "d_model": None, "depth": L0, "head_dim": None,
              "ffn_dim": None, "attn_scale": "inv_head_dim", "attn_backend": "sdpa"},
    "param": {"preset": "alpha_family", "alpha": 0.5, "base_width": 256, "base_depth": L0, "init_std": 0.02},
    "optim": {"name": "adamw", "lr": 1e-3, "eps": 1e-8, "weight_decay": 0.1, "grad_clip": None,
              "warmup_tokens": 0, "decay": "linear", "min_lr_ratio": 0.1},
    "data": {"manifest": "data/fineweb_2b/manifest.json", "microbatch_sequences": None, "accumulation_steps": None,
             "data_seed": 0, "val_sequences": 256, "probe_sequences": 16, "probe_length": 512},
    "train": {"seed": 0, "train_tokens": 0, "log_interval_steps": 10, "eval_interval_steps": 250,
              "checkpoint_interval_steps": 250, "keep_full_checkpoints": 1, "device": "cuda", "precision": "fp32"},
    "logging": {"wandb": True, "project": "depthlab-seed-transfer", "entity": None, "name": None,
                "mode": "online", "save_checkpoints": False},
}


def family_base(family: str) -> dict:
    raw = copy.deepcopy(BASE)
    for section, values in FAMILIES[family].items():
        raw[section].update(values)
    return raw


def whole_step_tokens(tokens: int, family: str = "base") -> int:
    d = FAMILIES[family]["data"]
    gbt = d["microbatch_sequences"] * d["accumulation_steps"] * BASE["model"]["context_length"]
    if tokens < gbt:
        raise SystemExit(f"--tokens {tokens} is less than one global batch ({gbt} tokens)")
    return tokens // gbt * gbt


def make_config(stage: str, name: str, alpha: float, depth: int, seed: int, lr: float, tokens: int,
                family: str = "base", width: int | None = None, head_dim: int | None = None,
                overrides: dict | None = None) -> dict:
    """A run config. With width and head_dim, the shape and microbatch come from shape() and microbatch_for()
    instead of the family (the global batch is unchanged). `overrides` sets dotted fields last (ablation stages)."""
    raw = family_base(family)
    if width is not None:
        raw["model"].update(shape(width, head_dim))
        mb = microbatch_for(width, head_dim, depth)
        raw["data"].update(microbatch_sequences=mb, accumulation_steps=GLOBAL_SEQUENCES // mb)
    raw["model"]["depth"] = depth
    raw["param"]["alpha"] = alpha
    raw["optim"]["lr"] = lr
    raw["optim"]["warmup_tokens"] = tokens // 10
    raw["train"]["seed"] = seed
    raw["train"]["train_tokens"] = tokens
    raw["logging"]["name"] = f"seedtr-{stage}-{name}"
    for key, value in (overrides or {}).items():
        section, field = key.split(".")
        if field not in dataclasses.asdict(RunConfig())[section]:
            raise SystemExit(f"override {key}: no such config field")
        raw[section][field] = value
    validate(from_dict(copy.deepcopy(raw)))  # fail here, not in the queued job
    return raw


def check_shared_reference(family: str = "base", width: int | None = None, head_dim: int | None = None) -> None:
    """At depth L0 every alpha must resolve to the same multipliers, or the L0 runs cannot be shared."""
    resolved = []
    for alpha in ALPHAS:
        cfg = from_dict(make_config("check", "L0", alpha, L0, 0, 1e-3, whole_step_tokens(DEFAULT_TOKENS, family), family,
                                    width, head_dim))
        validate(cfg)
        s = scaling_for(cfg)
        resolved.append((s.m_L, s.residual_multiplier, s.readout_multiplier, s.rules))
    if any(r != resolved[0] for r in resolved[1:]):
        raise SystemExit(f"alphas {ALPHAS} differ at L0 = {L0}; the reference runs cannot be shared")


def stage_base_depth(spec: dict) -> int:
    return (spec.get("overrides") or {}).get("param.base_depth", L0)


def design(stage: str, tokens: int, center_lr: float | None, seeds: int | None = None,
           alphas: tuple | None = None, depths: tuple | None = None) -> list[dict]:
    """One entry per run: name, raw config and the design coordinates the analysis needs."""
    if stage not in STAGES:
        raise SystemExit(f"unknown stage {stage!r}")
    spec = STAGES[stage]
    family = spec["family"]
    tokens = whole_step_tokens(tokens, family)
    if "widths" in spec:
        return design_shapes(stage, spec, tokens, center_lr, seeds, alphas)
    check_shared_reference(family)
    runs = []
    if spec["kind"] == "pilot":
        for lr in PILOT_LRS:
            name = f"L{L0}_s0_lr{lr:.3e}"
            runs.append({"name": name, "alphas": list(ALPHAS), "depth": L0, "seed": 0, "lr": lr, "lr_mult": None,
                         "raw": make_config(stage, name, ALPHAS[0], L0, 0, lr, tokens, family)})
        return runs
    if center_lr is None:
        raise SystemExit(f"{stage} needs --center-lr (the best {spec['after']} LR: `summary {spec['after']}` prints it)")
    alphas = tuple(alphas or spec["alphas"])
    tokens *= spec.get("tokens_factor", 1)  # with a matching accumulation override: same steps, larger batch
    tokens = spec.get("tokens", tokens)  # a stage with a fixed budget ignores --tokens
    ref = stage_base_depth(spec)  # runs at the base depth are shared by the alphas
    if "module_mults" in spec:  # one module's LR x k at the global LR centre (x1); the rest of the network unchanged
        for seed in range(seeds or spec["seeds"]):
            for module in spec["modules"]:
                for k in spec["module_mults"]:
                    for depth in depths or spec["depths"]:
                        for a in alphas:
                            name = f"a{a:g}_L{depth}_s{seed}_{module}{k:g}"
                            over = {**spec.get("overrides", {}), "optim.module_lr_mults": {module: k}}
                            runs.append({"name": name, "alphas": [a], "depth": depth, "seed": seed, "lr": center_lr,
                                         "lr_mult": 1.0, "module": module, "module_mult": k,
                                         "raw": make_config(stage, name, a, depth, seed, center_lr, tokens, family,
                                                            overrides=over)})
        return runs
    for seed in range(seeds or spec["seeds"]):
        for mult in spec["mults"]:
            lr = center_lr * mult
            for depth in depths or spec["depths"]:
                groups = [alphas] if depth == ref else [(a,) for a in alphas]
                for group in groups:
                    tag = f"L{depth}" if depth == ref else f"a{group[0]:g}_L{depth}"
                    name = f"{tag}_s{seed}_x{mult:g}"
                    runs.append({"name": name, "alphas": list(group), "depth": depth, "seed": seed, "lr": lr,
                                 "lr_mult": mult, "raw": make_config(stage, name, group[0], depth, seed, lr, tokens, family,
                                                                     overrides=spec.get("overrides"))})
    return runs


def design_shapes(stage: str, spec: dict, tokens: int, center_lr, seeds: int | None, alphas: tuple | None) -> list[dict]:
    """Width x head_dim stages. center_lr: None (pilot), a float, or the --center-lr text (one LR or per width)."""
    family, widths, head_dims = spec["family"], spec["widths"], spec["head_dims"]
    runs = []

    def add(name, group, depth, seed, lr, mult, width, head_dim, replicate=0):
        runs.append({"name": name, "alphas": list(group), "depth": depth, "seed": seed, "lr": lr, "lr_mult": mult,
                     "width": width, "head_dim": head_dim, "replicate": replicate,
                     "raw": make_config(stage, name, group[0], depth, seed, lr, tokens, family, width, head_dim)})

    for width in widths:
        for head_dim in head_dims:
            check_shared_reference(family, width, head_dim)
    if spec["kind"] == "pilot":
        for width in widths:
            for head_dim in head_dims:
                for lr in PILOT_LRS:
                    add(f"W{width}_h{head_dim}_L{L0}_s0_lr{lr:.3e}", ALPHAS, L0, 0, lr, None, width, head_dim)
        return runs
    centers = center_lr if isinstance(center_lr, dict) else parse_centers(
        None if center_lr is None else str(center_lr), widths)
    if centers is None:
        raise SystemExit(f"{stage} needs --center-lr (one LR, or per width as 128:4e-3,512:2.8e-3; "
                         f"`summary {spec['after']}` prints them)")
    alphas = tuple(alphas or spec["alphas"])
    rep = spec.get("replicates")
    for seed in range(seeds or spec["seeds"]):
        for width in widths:
            for head_dim in head_dims:
                for mult in spec["mults"]:
                    lr = centers[width] * mult
                    for depth in spec["depths"][width]:
                        for group in ([alphas] if depth == L0 else [(a,) for a in alphas]):
                            tag = f"W{width}_h{head_dim}_" + (f"L{depth}" if depth == L0 else f"a{group[0]:g}_L{depth}")
                            name = f"{tag}_s{seed}_x{mult:.3g}"
                            add(name, group, depth, seed, lr, mult, width, head_dim)
                            if rep and seed < rep["seeds"] and math.isclose(mult, rep["mult"]):
                                add(name + "_r1", group, depth, seed, lr, mult, width, head_dim, replicate=1)
    return runs


def paths(stage: str) -> tuple[Path, Path, Path]:
    return ROOT / "configs" / "seed_transfer" / stage, Path("runs") / "seed_transfer" / stage, ROOT / "results" / "seed_transfer" / stage


def write(stage: str, runs: list[dict], settings: dict) -> dict:
    config_dir, run_root, _ = paths(stage)
    entries, files, hashes, run_dirs = [], {}, set(), set()
    for r in runs:
        cfg = from_dict(copy.deepcopy(r["raw"]))
        validate(cfg)
        h = config_hash(cfg)
        run_dir = run_root / r["name"]
        if h in hashes or run_dir in run_dirs:
            raise SystemExit(f"duplicate config hash or run directory: {r['name']}")
        hashes.add(h)
        run_dirs.add(run_dir)
        path = config_dir / f"{r['name']}.json"
        files[path] = json.dumps(r["raw"], indent=2) + "\n"
        counts, flops = parameter_counts(cfg), flops_per_token(cfg)["train"]
        entries.append({
            "name": r["name"], "config": str(path.relative_to(ROOT)), "run_dir": str(run_dir), "config_hash": h,
            "alphas": r["alphas"], "config_alpha": cfg.param.alpha, "depth": r["depth"], "width": cfg.model.width,
            "heads": cfg.model.n_heads, "init_seed": r["seed"], "data_seed": cfg.data.data_seed, "lr": r["lr"],
            "lr_mult": r["lr_mult"], "train_tokens": cfg.train.train_tokens,
            "global_batch_tokens": cfg.global_batch_tokens, "steps": cfg.total_steps,
            "params_total": counts["total"], "params_non_embedding": counts["non_embedding"],
            "train_flops": flops * cfg.train.train_tokens, "init_coupling": "same_integer (train.seed; uncoupled)",
        })
        if "head_dim" in r:  # shape-based stages only, so the older manifests stay byte-identical
            entries[-1].update(head_dim=r["head_dim"], replicate=r["replicate"],
                               microbatch=cfg.data.microbatch_sequences)
        if "module" in r:  # per-module LR stages only
            entries[-1].update(module=r["module"], module_mult=r["module_mult"])
    manifest = {"stage": stage, "protocol": "docs/seed_conditioned_transfer_campaign.md", "settings": settings,
                "runs": entries}
    files[config_dir / "manifest.json"] = json.dumps(manifest, indent=2) + "\n"
    files[config_dir / "runs.tsv"] = "".join(f"{e['config']}\t{e['run_dir']}\n" for e in entries)
    stale = sorted(p.name for p in config_dir.glob("*") if p not in files) if config_dir.exists() else []
    changed = [p for p, text in files.items() if p.exists() and p.read_text() != text]
    if stale or changed:  # check everything before writing anything
        example = (stale or [p.name for p in changed])[0]
        raise SystemExit(f"{config_dir.relative_to(ROOT)} holds a different design (e.g. {example}): "
                         "use a new stage name, or delete it if nothing was submitted from it")
    config_dir.mkdir(parents=True, exist_ok=True)
    for path, text in files.items():
        path.write_text(text)
    return manifest


def gpu_hours(flops: float) -> tuple[float, float]:
    """(hours if every run gets a fast node, hours at Stage A's node mix)."""
    return flops / FAST_TFLOPS / 1e12 / 3600, flops / MIX_TFLOPS / 1e12 / 3600


def print_shape_plan(manifest: dict) -> None:
    runs = manifest["runs"]
    print(f"stage {manifest['stage']}: {len(runs)} runs ({sum(r['replicate'] for r in runs)} replicates), "
          f"{runs[0]['train_tokens']:,} tokens each, {runs[0]['global_batch_tokens']:,}-token batch, "
          f"init seeds {sorted({r['init_seed'] for r in runs})}")
    print(f"LR multipliers: {sorted({round(r['lr_mult'], 3) for r in runs if r['lr_mult']}) or 'pilot scan'}")
    print(f"\n{'width':>5s} {'d_head':>6s} {'heads':>5s} {'L':>3s} {'alpha':>9s} {'params':>8s} {'mb':>3s} "
          f"{'h/run fast':>10s} {'runs':>5s} {'h fast':>8s} {'h mix':>8s}")
    groups = {}
    for r in runs:
        key = (r["width"], r["head_dim"], r["depth"], "/".join(f"{a:g}" for a in r["alphas"]))
        groups.setdefault(key, []).append(r)
    for (w, hd, L, al), g in sorted(groups.items()):
        fast, mix = gpu_hours(sum(r["train_flops"] for r in g))
        print(f"{w:5d} {hd:6d} {w // hd:5d} {L:3d} {al:>9s} {g[0]['params_total'] / 1e6:7.1f}M {g[0]['microbatch']:3d} "
              f"{gpu_hours(g[0]['train_flops'])[0]:10.2f} {len(g):5d} {fast:8.1f} {mix:8.1f}")
    fast, mix = gpu_hours(sum(r["train_flops"] for r in runs))
    print(f"\ntotal: {fast:,.0f} GPU-hours if every run gets a fast node ({FAST_TFLOPS} TFLOP/s), "
          f"{mix:,.0f} at Stage A's node mix ({MIX_TFLOPS:.1f} TFLOP/s effective)")
    print(f"configs: {Path(runs[0]['config']).parent}/  runs: {Path(runs[0]['run_dir']).parent}/")


def print_plan(manifest: dict, tflops: float) -> None:
    runs = manifest["runs"]
    if "head_dim" in runs[0]:
        return print_shape_plan(manifest)
    print(f"stage {manifest['stage']}: {len(runs)} runs, {runs[0]['train_tokens']:,} tokens each "
          f"({runs[0]['steps']} steps of {runs[0]['global_batch_tokens']:,} tokens), width {runs[0]['width']} "
          f"({runs[0]['heads']} heads), data_seed {sorted({r['data_seed'] for r in runs})}, "
          f"init seeds {sorted({r['init_seed'] for r in runs})}")
    print(f"LRs: {sorted({r['lr'] for r in runs})}")
    print(f"\n{'alpha':>6s} {'L':>3s} {'params':>12s} {'non-emb':>12s} {'m_L':>5s} {'branch':>7s} {'hidden lr':>9s} "
          f"{'block eps':>9s} {'GFLOP/tok':>9s} {'h/run':>6s} {'runs':>5s}")
    seen = {}
    for r in runs:
        seen.setdefault((r["config_alpha"], r["depth"], tuple(r["alphas"])), []).append(r)
    for (alpha, depth, alphas), group in sorted(seen.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        cfg = from_dict(json.loads((ROOT / group[0]["config"]).read_text()))
        validate(cfg)
        s = scaling_for(cfg)
        label = "all" if len(alphas) > 1 else f"{alpha:g}"
        hours = group[0]["train_flops"] / tflops / 1e12 / 3600
        print(f"{label:>6s} {depth:3d} {group[0]['params_total']:12,d} {group[0]['params_non_embedding']:12,d} "
              f"{s.m_L:5.2f} {s.residual_multiplier:7.4f} {s.rules['hidden_matrix'].lr_mult:9.4f} "
              f"{s.rules['hidden_matrix'].eps:9.2e} {flops_per_token(cfg)['train'] / 1e9:9.4f} {hours:6.1f} {len(group):5d}")
    flops = sum(r["train_flops"] for r in runs)
    print(f"\ntotal {flops:.3e} FLOPs = {flops / tflops / 1e12 / 3600:,.0f} GPU-hours at {tflops:g} TFLOP/s")
    print(f"configs: {Path(runs[0]['config']).parent}/  runs: {Path(runs[0]['run_dir']).parent}/")


def _sbatch_base(job_name: str, time_limit: str) -> list[str]:
    env = os.environ
    cmd = ["sbatch", f"--job-name={job_name}", f"--partition={env.get('CLUSTER_PARTITION', 'gpu')}",
           f"--cpus-per-task={env.get('CLUSTER_CPUS', '4')}", f"--time={time_limit}"]
    gres = env.get("CLUSTER_GRES", "gpu:1")
    if gres:
        cmd.append(f"--gres={gres}")
    # Explicit node choice (visible in the printed command). Measured 2026-11-07: clust12 is the fast GPU node
    # (8.8 TFLOP/s); clust3, clust7, clust8 run the same jobs about 5.5x slower. Each array task is its own job,
    # so a nodelist applies per task.
    if env.get("CLUSTER_NODELIST"):
        cmd.append(f"--nodelist={env['CLUSTER_NODELIST']}")
    if env.get("CLUSTER_EXCLUDE"):
        cmd.append(f"--exclude={env['CLUSTER_EXCLUDE']}")
    (ROOT / "logs" / "cluster").mkdir(parents=True, exist_ok=True)
    return cmd


def submit(manifest: dict, args: argparse.Namespace) -> None:
    stage = manifest["stage"]
    config_dir, _, _ = paths(stage)
    existing = [r["run_dir"] for r in manifest["runs"] if (ROOT / r["run_dir"]).exists()]
    if existing and not args.resubmit:
        raise SystemExit(f"{len(existing)} run directories already exist (e.g. {existing[0]}); "
                         "use --resubmit to finish incomplete runs, or a new stage name")
    n = len(manifest["runs"])
    cmd = _sbatch_base(f"seedtr_{stage}", args.time or STAGES[stage]["time"]) + [
        f"--array=0-{n - 1}%{args.max_parallel}", "--signal=B:USR1@300", "--output=logs/cluster/%x.%A_%a.out",
        f"--export=ALL,CAMPAIGN_RUNS={(config_dir / 'runs.tsv').relative_to(ROOT)}",
        "cluster/sbatch/seed_transfer_array.sbatch",
    ]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


# ----------------------------------------------------------------------------------------------- summary


def run_record(entry: dict) -> dict:
    run_dir = ROOT / entry["run_dir"]
    rec = {k: entry[k] for k in ("name", "config_alpha", "depth", "init_seed", "data_seed", "lr", "lr_mult",
                                 "train_tokens", "steps", "params_total", "train_flops")}
    rec["alphas"] = "/".join(f"{a:g}" for a in entry["alphas"])
    rec["width"], rec["head_dim"] = entry["width"], entry.get("head_dim", entry["width"] // entry["heads"])
    rec["replicate"] = entry.get("replicate", 0)
    status = json.loads((run_dir / "status.json").read_text())["status"] if (run_dir / "status.json").exists() else "missing"
    rec.update(status=status, final_val_loss=None, last_step=0, elapsed_s=None, tflops=None)
    metrics = run_dir / "metrics.jsonl"
    if metrics.exists():
        records = [json.loads(line) for line in metrics.read_text().splitlines() if line.strip()]
        evals = [r for r in records if r.get("event") == "eval"]
        trains = [r for r in records if r.get("event") == "train"]
        if evals and evals[-1]["step"] == entry["steps"]:
            rec["final_val_loss"] = evals[-1]["val_loss"]
        if trains:
            rec["last_step"] = trains[-1]["step"]
            # elapsed_s restarts at each resume; only an uninterrupted run gives a throughput
            if not any(r.get("event") == "resume" for r in records) and trains[-1]["elapsed_s"] > 0:
                rec["elapsed_s"] = trains[-1]["elapsed_s"]
                rec["tflops"] = entry["train_flops"] * trains[-1]["step"] / entry["steps"] / trains[-1]["elapsed_s"] / 1e12
    if status == "diverged":
        rec["final_val_loss"] = math.inf
    return rec


def seed_mc(rows: list[dict], alphas: list[float]) -> dict:
    """Monte-Carlo over init seeds of the final loss, per (alpha, depth, lr_mult); shared L0 runs count for every alpha."""
    out = {"cells": [], "differences": [], "exponents": []}
    for mult in sorted({r["lr_mult"] for r in rows}):
        for a in alphas:
            by_depth = {}
            for r in rows:
                if r["lr_mult"] == mult and f"{a:g}" in r["alphas"].split("/") and r["final_val_loss"] is not None:
                    by_depth.setdefault(r["depth"], {})[r["init_seed"]] = r["final_val_loss"]
            depths = sorted(by_depth)
            for L in depths:
                out["cells"].append({"alpha": a, "lr_mult": mult, "depth": L, **mean_ci(by_depth[L].values())})
            for L, L2 in zip(depths, depths[1:]):
                out["differences"].append({"alpha": a, "lr_mult": mult, "depth": L, "next_depth": L2,
                                           **paired_difference(by_depth[L], by_depth[L2])})
            fit = loglog_slope(by_depth, stat="sd")
            out["exponents"].append({"alpha": a, "lr_mult": mult, "stat": "sd(final loss)",
                                     "init_prediction": 0.5 - a, **{k: fit[k] for k in ("slope", "lo", "hi")}})
    return out


def _fmt(c: dict) -> str:
    if c["mean"] is None:
        return "-"
    if c["se"] is None:
        return f"{c['mean']:.4f} (n={c['n']})"
    return f"{c['mean']:.4f} ± {c['hi'] - c['mean']:.4f} (sd {c['sd']:.4f}, n={c['n']})"


def summary(stage: str) -> None:
    config_dir, _, results_dir = paths(stage)
    manifest = json.loads((config_dir / "manifest.json").read_text())
    rows = [run_record(e) for e in manifest["runs"]]
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "runs.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    by_status = {}
    for r in rows:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    print(f"stage {stage}: {len(rows)} runs  " + "  ".join(f"{k} {v}" for k, v in sorted(by_status.items())))
    speeds = [r["tflops"] for r in rows if r["tflops"]]
    if speeds:
        print(f"measured throughput: median {statistics.median(speeds):.2f} TFLOP/s over {len(speeds)} runs")

    if STAGES[stage]["kind"] == "pilot":
        best_by_width = {}
        for (w, hd) in sorted({(r["width"], r["head_dim"]) for r in rows}):
            group = [r for r in rows if (r["width"], r["head_dim"]) == (w, hd)]
            print(f"\nwidth {w}, head_dim {hd}\n{'lr':>10s} {'status':>10s} {'step':>6s} {'final val loss':>15s}")
            for r in sorted(group, key=lambda r: r["lr"]):
                loss = f"{r['final_val_loss']:.4f}" if r["final_val_loss"] is not None else "-"
                print(f"{r['lr']:10.3e} {r['status']:>10s} {r['last_step']:6d} {loss:>15s}")
            done = [r for r in group if r["final_val_loss"] is not None and math.isfinite(r["final_val_loss"])]
            if len(done) == len(group):
                best = min(done, key=lambda r: r["final_val_loss"])
                edge = best["lr"] in (min(PILOT_LRS), max(PILOT_LRS))
                best_by_width[w] = best["lr"]
                print(f"best LR {best['lr']:.3e}{'  (at the edge of the scan: widen it first)' if edge else ''}")
        nexts = [s for s, v in STAGES.items() if v.get("after") == stage]
        if "widths" not in STAGES[stage]:
            if len(best_by_width) == len({r["width"] for r in rows}):
                print(f"\nnext: .venv/bin/python cluster/seed_transfer.py {nexts[0]} --center-lr {best_by_width.popitem()[1]:.3e}")
            return
        best_by_width.setdefault(256, 4e-3)  # width 256: the Stage A pilot
        print()
        for nxt in nexts:  # each next stage as soon as the widths it needs are done
            missing = [w for w in STAGES[nxt]["widths"] if w not in best_by_width]
            if missing:
                print(f"{nxt}: waiting for width {missing}")
                continue
            centers = ",".join(f"{w}:{best_by_width[w]:.3e}" for w in STAGES[nxt]["widths"])
            print(f"next: .venv/bin/python cluster/seed_transfer.py {nxt} --center-lr {centers}")
        print("(width 256 uses the Stage A pilot's 4e-3)")
        return

    mults = sorted({r["lr_mult"] for r in rows})
    alphas = manifest["settings"]["alphas"]
    if len(mults) > 1:  # landscape: seed-mean final loss per (alpha, depth) and LR multiplier
        cells = {}
        for r in rows:
            if r["final_val_loss"] is not None and math.isfinite(r["final_val_loss"]):
                cells.setdefault((r["alphas"], r["depth"], r["lr_mult"]), []).append(r["final_val_loss"])
        print(f"\nseed-mean final val loss (sd over seeds, n); * = best multiplier")
        print(f"{'alpha':>14s} {'L':>3s} " + " ".join(f"{'x' + format(m, 'g'):>20s}" for m in mults))
        for key in sorted({(r["alphas"], r["depth"]) for r in rows}, key=lambda k: (k[1], k[0])):
            means = {m: statistics.mean(cells[(*key, m)]) for m in mults if cells.get((*key, m))}
            best = min(means, key=means.get) if means else None
            out = []
            for m in mults:
                v = cells.get((*key, m), [])
                if not v:
                    out.append(f"{'-':>20s}")
                    continue
                sd = statistics.stdev(v) if len(v) > 1 else 0.0
                out.append(f"{statistics.mean(v):8.4f} ({sd:.4f},{len(v):2d}){'*' if m == best else ' '}")
            print(f"{key[0]:>14s} {key[1]:3d} " + " ".join(out))

    mc = seed_mc(rows, alphas)
    (results_dir / "seed_mc.json").write_text(json.dumps(mc, indent=2) + "\n")
    show = 1.0 if 1.0 in mults else mults[0]
    print(f"\nMonte-Carlo over init seeds, LR x{show:g}: E[final val loss] ± 95% CI (diverged runs count as inf)")
    for c in mc["cells"]:
        if c["lr_mult"] == show:
            print(f"  alpha {c['alpha']:<5g} L {c['depth']:3d}  {_fmt(c)}")
    print("paired depth differences E[loss(L) - loss(next L)], same seeds:")
    for d in mc["differences"]:
        if d["lr_mult"] == show:
            print(f"  alpha {d['alpha']:<5g} L {d['depth']:3d} -> {d['next_depth']:3d}  {_fmt(d)}")
    print("seed sd exponent p in sd ~ L^p (95% bootstrap; 0.5 - alpha is the INIT prediction, exploratory here):")
    for e in mc["exponents"]:
        if e["lr_mult"] == show and e["slope"] is not None:
            print(f"  alpha {e['alpha']:<5g} p = {e['slope']:.3f} [{e['lo']:.3f}, {e['hi']:.3f}]  init prediction {e['init_prediction']:.2f}")
    print(f"\nper-run table: {(results_dir / 'runs.csv').relative_to(ROOT)}   statistics: {(results_dir / 'seed_mc.json').relative_to(ROOT)}")


# ----------------------------------------------------------------------------------------------- init Monte-Carlo


def init_mc(args: argparse.Namespace) -> None:
    """Initialization Monte-Carlo for one family, or (--widths/--head-dims) for every (width, head_dim) cell.
    At fixed width the weights do not depend on head_dim (same shapes, same seed), so the head_dim comparison is
    paired: only the head split and the 1 / d_head attention scale change."""
    from depthlab import init_mc as imc
    from depthlab.data import fixed_windows

    tokens_cfg = whole_step_tokens(DEFAULT_TOKENS, args.family)
    grid = bool(args.widths or args.head_dims)
    if grid and not (args.widths and args.head_dims):
        raise SystemExit("give both --widths and --head-dims")
    cells = [(w, h) for w in args.widths for h in args.head_dims] if grid else [None]

    def raw_for(cell):
        raw = (make_config("init_mc", "x", 0.5, L0, 0, 1e-3, tokens_cfg, "base", cell[0], cell[1]) if cell
               else make_config("init_mc", "x", 0.5, L0, 0, 1e-3, tokens_cfg, args.family))
        if args.manifest:
            raw["data"]["manifest"] = args.manifest
        return raw

    def at_depth(raw, L):
        cfg = from_dict(dict(raw, model=dict(raw["model"], depth=L)))
        validate(cfg)
        return cfg

    tag = "grid" if grid else args.family
    out_dir = Path(args.out_dir).resolve() if args.out_dir else ROOT / "results" / "seed_transfer" / f"init_mc_{tag}"
    tokens = args.probe_sequences * args.probe_length
    draws = flops = 0
    for cell in cells:
        raw = raw_for(cell)
        draws += sum(parameter_counts(at_depth(raw, L))["total"] for L in args.depths)
        flops += sum(flops_per_token(at_depth(raw, L))["forward"] for L in args.depths) * tokens * len(args.alphas)
    shapes = ", ".join(f"{c[0]}/{c[1]}" for c in cells) if grid else (
        f"{raw_for(None)['model']['d_model']}/{raw_for(None)['model']['head_dim']}")
    print(f"init Monte-Carlo ({tag}): width/head_dim {shapes}; depths {args.depths}, alphas {args.alphas}, "
          f"seeds 0..{args.seeds - 1}, {args.probe_sequences} x {args.probe_length} validation tokens")
    print(f"per seed: {draws / 1e6:,.0f}M parameters drawn, {flops / 1e12:.1f} TFLOP forward; total "
          f"{draws * args.seeds / 1e9:.0f}G draws, {flops * args.seeds / 1e15:.1f} PFLOP")
    print(f"output: {out_dir}/ (samples.csv, summary.json, summary.md)")
    if args.submit:
        cmd = [".venv/bin/python", "cluster/seed_transfer.py", "init_mc", "--run", "--family", args.family,
               "--seeds", str(args.seeds), "--probe-sequences", str(args.probe_sequences),
               "--probe-length", str(args.probe_length), "--device", "cuda",
               "--depths", *map(str, args.depths), "--alphas", *map(str, args.alphas)]
        if grid:
            cmd += ["--widths", *map(str, args.widths), "--head-dims", *map(str, args.head_dims)]
        sb = _sbatch_base(f"seedtr_init_mc_{tag}", args.time or "0-12:00:00") + [
            "--output=logs/cluster/%x.%j.out", f"--wrap={shlex.join(cmd)}"]
        print(" ".join(sb[:-1]) + f" --wrap='{shlex.join(cmd)}'", flush=True)
        subprocess.run(sb, cwd=ROOT, check=True)
        return
    if not args.run:
        print("\ndry run: add --run to compute here, or --submit on the cluster")
        return
    if (out_dir / "samples.csv").exists():
        raise SystemExit(f"{out_dir}/samples.csv exists; move it away to recompute")
    x, y, _ = fixed_windows(raw_for(cells[0])["data"]["manifest"], "val", args.probe_sequences, args.probe_length)
    start = time.perf_counter()
    rows, summaries = [], {}
    for cell in cells:
        raw = raw_for(cell)
        label = f"W{raw['model']['d_model']}_h{raw['model']['head_dim']}"

        def progress(depth, seed):
            if seed == args.seeds - 1 or (seed + 1) % 32 == 0:
                print(f"  {label} L {depth:4d} seed {seed + 1:4d}/{args.seeds}  {time.perf_counter() - start:7.0f} s",
                      flush=True)

        cell_rows = imc.sample(raw, args.depths, args.alphas, range(args.seeds), x, y, args.device, progress)
        for r in cell_rows:
            r.update(width=raw["model"]["d_model"], head_dim=raw["model"]["head_dim"])
        rows += cell_rows
        summaries[label] = imc.summarise(cell_rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "samples.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    settings = {"family": args.family, "cells": [list(c) for c in cells] if grid else None, "config": raw_for(cells[0]),
                "depths": args.depths, "alphas": args.alphas, "seeds": args.seeds,
                "probe_sequences": args.probe_sequences, "probe_length": args.probe_length, "device": args.device,
                "direction_seed": imc.DIRECTION_SEED, "seconds": time.perf_counter() - start}
    if grid:
        (out_dir / "summary.json").write_text(json.dumps({"settings": settings, "cells": summaries}, indent=2) + "\n")
        text = imc.format_grid(summaries, f"# Initialization Monte-Carlo over width x head_dim\n\n"
                               f"alpha_family, base width 256, base depth {L0}; init seeds 0..{args.seeds - 1} (same "
                               f"integer at every depth and head_dim: paired); {args.probe_sequences} x "
                               f"{args.probe_length} fixed validation tokens.\n")
    else:
        summ = summaries[next(iter(summaries))]
        (out_dir / "summary.json").write_text(json.dumps({"settings": settings, **summ}, indent=2) + "\n")
        w, hd = settings["config"]["model"]["d_model"], settings["config"]["model"]["head_dim"]
        text = imc.format_summary(summ, f"# Initialization Monte-Carlo, family {args.family}\n\nWidth {w}, head_dim "
                                  f"{hd}, alpha_family with base_depth {L0}, init seeds 0..{args.seeds - 1} (same "
                                  f"integer at every depth: paired, uncoupled), {args.probe_sequences} x "
                                  f"{args.probe_length} fixed validation tokens.\n")
    (out_dir / "summary.md").write_text(text + "\n")
    print(text)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=(*STAGES, "summary", "init_mc"))
    parser.add_argument("summary_stage", nargs="?", help="with `summary`: the stage to summarise")
    parser.add_argument("--center-lr", default=None,
                        help="grid stages: centre of the LR grid (eta_base); shape stages also accept 128:4e-3,512:2.8e-3")
    parser.add_argument("--tokens", type=int, default=DEFAULT_TOKENS, help="train tokens per run")
    parser.add_argument("--seeds", type=int, default=None, help="init seeds 0..N-1 (default: the stage's; init_mc 256)")
    parser.add_argument("--alphas", type=float, nargs="+", default=None, help="override the stage's alphas")
    parser.add_argument("--depths", type=int, nargs="+", default=None, help="override the stage's depths")
    parser.add_argument("--tflops", type=float, default=DEFAULT_TFLOPS, help="assumed throughput for the GPU-hour estimate")
    parser.add_argument("--submit", action="store_true", help="submit to Slurm; without it, dry run only")
    parser.add_argument("--resubmit", action="store_true", help="with --submit: re-queue a stage whose runs exist")
    parser.add_argument("--max-parallel", type=int, default=8, help="array tasks running at once")
    parser.add_argument("--time", default=None, help="Slurm time limit per run (default: the stage's)")
    mc = parser.add_argument_group("init_mc")
    mc.add_argument("--family", choices=tuple(FAMILIES), default="deep")
    mc.add_argument("--run", action="store_true", help="compute here (in the job, or locally)")
    mc.add_argument("--device", default="cpu")
    mc.add_argument("--probe-sequences", type=int, default=8)
    mc.add_argument("--probe-length", type=int, default=256)
    mc.add_argument("--manifest", default=None, help="dataset manifest for the probe windows (default: FineWeb 2B)")
    mc.add_argument("--out-dir", default=None, help="output directory (default: results/seed_transfer/init_mc_<family|grid>)")
    mc.add_argument("--widths", type=int, nargs="+", default=None,
                    help="init_mc: grid over widths; shape stages: subset of the stage's widths")
    mc.add_argument("--head-dims", type=int, nargs="+", default=None,
                    help="init_mc: grid over head dimensions; shape stages: subset of the stage's head dimensions")
    mc.add_argument("--max-depth", type=int, default=None, help="shape stages: drop depths above this")
    mc.add_argument("--mults", type=float, nargs="+", default=None,
                    help="shape stages: LR multipliers instead of the 7-point grid (e.g. 0.7071 1 1.4142 2 2.8284)")
    args = parser.parse_args(argv)

    if args.stage == "summary":
        if args.summary_stage not in STAGES:
            raise SystemExit(f"usage: seed_transfer.py summary {{{','.join(STAGES)}}}")
        summary(args.summary_stage)
        return
    if args.summary_stage is not None:
        raise SystemExit(f"unexpected argument {args.summary_stage!r}")
    if args.stage == "init_mc":
        grid = bool(args.widths or args.head_dims)
        args.depths = args.depths or ([8, 16, 32, 64] if grid else [8, 16, 32, 64, 128])
        args.alphas = args.alphas or [0.5, 0.75, 1.0]
        args.seeds = args.seeds or (128 if grid else 256)
        init_mc(args)
        return
    spec = STAGES[args.stage]
    if "widths" in spec:
        if args.depths:
            raise SystemExit("--depths is not supported for the width x head_dim stages (use --max-depth)")
        spec = dict(spec, widths=tuple(args.widths or spec["widths"]), head_dims=tuple(args.head_dims or spec["head_dims"]))
        if args.mults:
            if spec.get("replicates") and not any(math.isclose(m, spec["replicates"]["mult"]) for m in args.mults):
                raise SystemExit(f"--mults must contain the replicate multiplier {spec['replicates']['mult']}")
            spec["mults"] = tuple(args.mults)
        if "depths" in spec:
            spec["depths"] = {w: tuple(L for L in STAGES[args.stage]["depths"][w] if L <= (args.max_depth or 10**6))
                              for w in spec["widths"]}
        centers = parse_centers(args.center_lr, spec["widths"])
        runs = design_shapes(args.stage, spec, whole_step_tokens(args.tokens, spec["family"]), centers, args.seeds,
                             tuple(args.alphas) if args.alphas else None)
        settings = {"family": spec["family"], "tokens": whole_step_tokens(args.tokens, spec["family"]),
                    "widths": list(spec["widths"]), "head_dims": list(spec["head_dims"]),
                    "center_lr": {str(k): v for k, v in centers.items()} if centers else None,
                    "seeds": args.seeds or spec.get("seeds", 1),
                    "alphas": list(args.alphas or spec.get("alphas", ALPHAS)),
                    "depths": {str(k): list(v) for k, v in spec["depths"].items()} if "depths" in spec else {"all": [L0]},
                    "reference_depth": L0, "lr_mults": list(spec["mults"]) if spec.get("mults") else None,
                    "pilot_lrs": list(PILOT_LRS) if spec["kind"] == "pilot" else None,
                    "replicates": spec.get("replicates"), "global_batch_sequences": GLOBAL_SEQUENCES,
                    "memory_budget_gb": MEMORY_BUDGET_GB}
        manifest = write(args.stage, runs, settings)
        print_plan(manifest, args.tflops)
        if args.submit:
            submit(manifest, args)
        else:
            print("\ndry run: nothing submitted (add --submit on the cluster)")
        return
    center = None if args.center_lr is None else float(args.center_lr)
    runs = design(args.stage, args.tokens, center, args.seeds,
                  tuple(args.alphas) if args.alphas else None, tuple(args.depths) if args.depths else None)
    settings = {"family": spec["family"],
                "tokens": spec.get("tokens", whole_step_tokens(args.tokens, spec["family"]) * spec.get("tokens_factor", 1)),
                "overrides": spec.get("overrides"), "center_lr": center, "seeds": args.seeds or spec.get("seeds", 1),
                "alphas": list(args.alphas or spec.get("alphas", ALPHAS)),
                "depths": list(args.depths or spec.get("depths", (L0,))), "reference_depth": L0,
                "lr_mults": list(spec["mults"]) if "mults" in spec else None,
                "pilot_lrs": list(PILOT_LRS) if spec["kind"] == "pilot" else None}
    if "module_mults" in spec:
        settings.update(modules=list(spec["modules"]), module_mults=list(spec["module_mults"]))
    if "tokens" in spec:  # fixed-budget stages; older manifests stay byte-identical
        settings["shared_depth"] = stage_base_depth(spec)
    manifest = write(args.stage, runs, settings)
    print_plan(manifest, args.tflops)
    if args.submit:
        submit(manifest, args)
    else:
        print("\ndry run: nothing submitted (add --submit on the cluster)")


if __name__ == "__main__":
    main()
