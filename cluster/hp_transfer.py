"""Learning-rate transfer across depth at a fixed horizon (20 November 2026, branch weight-decay-only).

One figure: final validation loss against the base LR, one curve per depth, for alpha = 1/2 and alpha = 1.

Recipe: CompleteP's parametrization with Complete^(d)P's corrections, Kosson-style weight decay, base depth 2.
  - param.preset = complete_d_p (CompleteP's Table 1 + Complete^(d)P's unembedding: no forward factor, init m_N^-2,
    LR m_N^-1, unscaled output eps; embedding LR x1, i.e. swept with the base LR). base width 256, base depth 2: the
    depth-2 runs serve both alphas (m_L = 1). No QK-norm, no z-loss (not CompleteP's), RMSNorm, SwiGLU, RoPE.
  - Weight decay (Kosson et al. 2510.19093): lambda = 0.1 on every matrix (embedding, blocks, readout), not on gains;
    hidden lambda x m_L^(alpha-1) (param.depth_weight_decay = relative): 1/sqrt(m_L) at alpha 1/2, constant at alpha 1.
  - CompleteP's schedule: 10% linear warmup, linear decay to 0. AdamW (0.9, 0.95), eps 1e-8.
  - Width 512 (8 heads of 64, SwiGLU 1,408), depths 2, 4, 8, 12, 16, 20, 24, 32, 48, 64 (32-64 added 21 Nov. while
    waiting for the A6000); 100M tokens for every depth, i.e. 15.6 tokens per non-embedding parameter at depth 2 (6.43M), 1.3 at
    24 and 0.5 at 64
    (3,051 steps of 64 x 512 tokens); GPT-2's BPE cut to 32,768 ids (data/fineweb_2b_gpt2_32k).
  - Base LR 1e-2 x 2^(k/2), k = -3..4 (3.5e-3 .. 4e-2); seed 0.

Execution: each depth runs all its LRs on one GPU type, so a curve has one arithmetic (replicates differ by 0.014 across
GPU models, results/seed_transfer/report_2026-11-20_weight_decay_and_v2). One Slurm array per GPU class:
  - p4 (array 62272): depths 2, 4, 8 in fp32, LRs from the centre outwards.
  - p4_deep (array 62549): depth 12 in fp32, microbatch fixed by measurement (L8 at microbatch 8 uses 6.7 GiB of the
    P4's 7.5). Depths 16 and 20 were planned here too, until the A6000 freed up early (21 Nov.).
  - a6000 (array 62573, then 62619 for the last 16 lines): bf16 + torch.compile, 47 TFLOP/s measured at L24 (23 min a
    run, about 25 times a P4); depth 24, 8 (bridge: does the GPU / precision change move the curve?), 16, 20, 32, 48, 64.

Extensions on the P4s (p4_ext, 22 Nov.; EXTENSIONS), same arithmetic as the seed-0 curve they are compared with:
  E1 seeds 1 and 2 (init seed; data order of seed 0) at depths 2, 4, 8, both alphas, the 5 central LRs: seed noise.
  E2 alpha 1/2 with depth_weight_decay = independent (Kosson's rule transposed, lambda x m_L^(1/2), eta * lambda
     depth-free) at depths 8 and 12: does the decay rule cause the hint of an upward drift of the optimum at alpha 1/2?
  E3 no weight decay anywhere (embedding, blocks, readout), alpha 1, depths 4 and 8: does the decay matter at 100M tokens?

Higher LRs for alpha = 1/2 (22 Nov.; HIGH_MULTS, classes p4_hi and a6000_hi): at x4 = 4e-2 alpha 1/2 is only 0.03-0.05
above its best (alpha 1 already 0.7-0.9 above from depth 12), so its stability edge is not on the grid. x5.66 ... x32
(5.7e-2 .. 0.32), each depth on the GPU type and microbatch of its seed-0 curve, lowest LR first (the top ones can be
cancelled once a curve has diverged). Divergence = non-finite loss (depthlab stops the run); a blown-up but finite
run trains to the end.

Lower LRs for alpha = 1 (24 Nov.; LOW_MULTS, classes p4_lo and a6000_lo): at x0.35 = 3.5e-3 alpha 1 is only 0.03-0.07
above its best, so the left arm of the parabola is barely seen. x0.25, x0.177, x0.125 (2.5e-3 .. 1.25e-3; 2.5-3 octaves
below the optimum), same GPU type and microbatch as the seed-0 curve, highest LR first (nearest the optimum).

Jean-Zay (--cluster jeanzay, stage xfer100m_w512_jz; cluster/jeanzay/README.md): the same grid with every depth on
one GPU type (A100 or H100, JZ_GPU), bf16 + compile, W&B offline (no internet on the compute nodes). No bridge, no
extensions; one array submitted through cluster/jeanzay/submit_array.sh (account, QoS, modules from
cluster/jeanzay/config.sh).

  .venv/bin/python cluster/hp_transfer.py                       # dry run: configs, manifest, cost
  .venv/bin/python cluster/hp_transfer.py --submit [--after JOB] # on the cluster; --after: start when JOB succeeded
  .venv/bin/python cluster/hp_transfer.py --figure               # figure from the fetched runs (laptop)
  .venv/bin/python cluster/hp_transfer.py --cluster jeanzay [--submit | --figure]
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from depthlab.compute import flops_per_token, parameter_counts  # noqa: E402
from depthlab.config import config_hash, from_dict, validate  # noqa: E402
from depthlab.parameterization import scaling_for  # noqa: E402

STAGE = "xfer100m_w512"
DEPTHS = (2, 4, 8, 12, 16, 20, 24, 32, 48, 64)
ALPHAS = (0.5, 1.0)
BASE_DEPTH = 2
CENTER_LR = 1e-2
MULTS = tuple(2 ** (k / 2) for k in range(-3, 5))  # x0.35 ... x4
GLOBAL_SEQUENCES, CONTEXT = 64, 512
TOKENS = 100_000_000 // (GLOBAL_SEQUENCES * CONTEXT) * (GLOBAL_SEQUENCES * CONTEXT)  # 3,051 steps
MANIFEST = "data/fineweb_2b_gpt2_32k/manifest.json"
# GPU classes: precision, compile, memory budget for the microbatch (with a margin: a task that runs out of memory at
# step 1 leaves a failed run directory that the array does not retry), node selection, depths, Slurm time, TFLOP/s used for
# the cost estimate (P4: 2.3 measured at width 512 on runs/fineweb_2b_completep; A6000: 35-41 at width 256 compiled bf16,
# assumed 45 at width 512; the summary prints the measured value).
# "device" names the GPU type in run names and in the figure (default: the class name); "depth_major": one depth after the
# other, in the order given, instead of LR-major; "microbatch": fixed per depth instead of the memory estimate.
# P4 measured 21 Nov.: 2.05 TFLOP/s at width 512 (depths 2-8, fp32); nvidia-smi 5.3 GiB at L4 and 6.7 GiB at L8 with
# microbatch 8 (about 0.35 GiB per layer), i.e. twice memory_gb()'s activations; hence 4 at L12/L16 (~5.5/6.2 GiB) and 2 at L20.
# A6000 (48 GB) with that factor and fp32 activations (an upper bound under bf16 autocast): L24 at 32 ~35 GB; L32 at 16
# ~24 GB, L48 at 16 ~34 GB, L64 at 8 ~24 GB. Measured 21 Nov.: L8 at 64 uses 20.5 GiB of 48 under bf16 + compile.
GPU_CLASSES = {
    "a6000": {"precision": "bf16_autocast", "compile": True, "memory_gb": 32.0, "select": ["--nodelist=clust12"],
              "depths": (24, 8, 16, 20, 32, 48, 64), "depth_major": True, "microbatch": {32: 16, 48: 16, 64: 8},
              "time": "0-06:00:00", "tflops": 47.0, "parallel": 1},
    "p4": {"precision": "fp32", "compile": False, "memory_gb": 5.0,
           "select": ["--exclude=clust1,clust2,clust11,clust12"], "depths": (2, 4, 8), "time": "0-12:00:00",
           "tflops": 2.05, "parallel": 6},
    "p4_deep": {"device": "p4", "precision": "fp32", "compile": False, "microbatch": {12: 4},
                "select": ["--exclude=clust1,clust2,clust11,clust12"], "depths": (12,), "depth_major": True,
                "time": "0-16:00:00", "tflops": 1.8, "parallel": 6},
    "p4_ext": {"device": "p4", "precision": "fp32", "compile": False, "memory_gb": 5.0, "microbatch": {12: 4},
               "select": ["--exclude=clust1,clust2,clust11,clust12"], "depths": (), "time": "0-12:00:00",
               "tflops": 2.05, "parallel": 6},
}
# Extensions (array p4_ext): variant name, depths, alphas, init seeds, LR multipliers, config overrides.
EXTENSIONS = (
    {"variant": "base", "tag": "E1", "depths": (2, 4, 8), "alphas": ALPHAS, "seeds": (1, 2),
     "mults": tuple(m for m in MULTS if 0.49 < m < 2.01), "overrides": {}},
    {"variant": "wdind", "tag": "E2", "depths": (8, 12), "alphas": (0.5,), "seeds": (0,), "mults": MULTS,
     "overrides": {"param.depth_weight_decay": "independent"}},
    {"variant": "wd0", "tag": "E3", "depths": (4, 8), "alphas": (1.0,), "seeds": (0,), "mults": MULTS,
     "overrides": {"optim.weight_decay": 0.0, "optim.embedding_weight_decay": 0.0, "optim.readout_weight_decay": 0.0}},
)
HIGH_MULTS = tuple(2 ** (k / 2) for k in range(5, 11))  # x5.66 ... x32, alpha 1/2 only
HIGH_ALPHAS = (0.5,)
LOW_MULTS = tuple(2 ** (k / 2) for k in (-4, -5, -6))  # x0.25, x0.177, x0.125, alpha 1 only
LOW_ALPHAS = (1.0,)
EXTRA_LRS = {"high_lr": (HIGH_MULTS, HIGH_ALPHAS, "hiLR"), "low_lr": (LOW_MULTS, LOW_ALPHAS, "loLR")}
GPU_CLASSES.update({
    "p4_hi": {"device": "p4", "precision": "fp32", "compile": False, "memory_gb": 5.0, "microbatch": {12: 4},
              "select": ["--exclude=clust1,clust2,clust11,clust12"], "depths": (2, 4, 8, 12), "time": "0-16:00:00",
              "tflops": 2.0, "parallel": 2, "high_lr": True},
    "a6000_hi": {"device": "a6000", "precision": "bf16_autocast", "compile": True, "memory_gb": 32.0,
                 "select": ["--nodelist=clust12"], "depths": (16, 20, 24, 32, 48, 64),
                 "microbatch": {32: 16, 48: 16, 64: 8}, "time": "0-06:00:00", "tflops": 47.0, "parallel": 1,
                 "high_lr": True},
    "p4_lo": {"device": "p4", "precision": "fp32", "compile": False, "memory_gb": 5.0, "microbatch": {12: 4},
              "select": ["--exclude=clust1,clust2,clust11,clust12"], "depths": (2, 4, 8, 12), "time": "0-16:00:00",
              "tflops": 2.0, "parallel": 6, "low_lr": True},
    "a6000_lo": {"device": "a6000", "precision": "bf16_autocast", "compile": True, "memory_gb": 32.0,
                 "select": ["--nodelist=clust12"], "depths": (16, 20, 24, 32, 48, 64),
                 "microbatch": {32: 16, 48: 16, 64: 8}, "time": "0-06:00:00", "tflops": 47.0, "parallel": 1,
                 "low_lr": True},
})
DEVICES = ("p4", "a6000")
PRIMARY = {d: ("a6000" if d >= 16 else "p4") for d in DEPTHS}  # the curve the optimum panel uses when both exist

# Jean-Zay: one class, every depth, LR-major from the centre outwards and the deepest (longest) runs first within an LR.
# Memory budget and microbatches as on the A6000 (48 GB, measured), which fit a 40 or 80 GB card with a margin, so the
# summation order matches the A6000 curves. The TFLOP/s is an assumption for the dry-run cost until the preflight job
# measures it (cluster/jeanzay/smoke.sbatch prints the value to export as JZ_TFLOPS).
JZ_GPU = os.environ.get("JZ_GPU", "a100")
JZ_CLASSES = {
    "jz": {"device": JZ_GPU, "precision": "bf16_autocast", "compile": True, "memory_gb": 32.0,
           "microbatch": {32: 16, 48: 16, 64: 8}, "depths": DEPTHS, "time": "0-04:00:00",
           "tflops": float(os.environ.get("JZ_TFLOPS", "60")), "parallel": int(os.environ.get("JZ_PARALLEL", "16")),
           "logging_mode": "offline"},
}
ALL_CLASSES = {**GPU_CLASSES, **JZ_CLASSES}
CLUSTERS = {
    "ceremade": {"stage": STAGE, "classes": tuple(GPU_CLASSES), "extensions": True},
    "jeanzay": {"stage": f"{STAGE}_jz", "classes": tuple(JZ_CLASSES), "extensions": False},
}


def device(cls: str) -> str:
    return ALL_CLASSES[cls].get("device", cls)


def device_depths(dev: str) -> set[int]:
    return {d for k, c in ALL_CLASSES.items() if device(k) == dev for d in c["depths"]}


def devices(cluster: str = "ceremade") -> tuple[str, ...]:
    return DEVICES if cluster == "ceremade" else tuple(dict.fromkeys(device(k) for k in CLUSTERS[cluster]["classes"]))


def primary(cluster: str = "ceremade") -> dict[int, str]:
    return PRIMARY if cluster == "ceremade" else {d: devices(cluster)[0] for d in DEPTHS}

BASE = {
    "model": {"vocab_size": 32768, "context_length": CONTEXT, "d_model": 512, "depth": BASE_DEPTH, "head_dim": 64,
              "ffn_dim": 1408, "attn_scale": "inv_head_dim", "attn_backend": "sdpa"},
    "param": {"preset": "complete_d_p", "alpha": 1.0, "base_width": 256, "base_depth": BASE_DEPTH, "init_std": 0.02,
              "depth_weight_decay": "relative"},
    "optim": {"name": "adamw", "lr": CENTER_LR, "beta1": 0.9, "beta2": 0.95, "eps": 1e-8, "weight_decay": 0.1,
              "embedding_weight_decay": 0.1, "readout_weight_decay": 0.1, "grad_clip": None,
              "warmup_tokens": TOKENS // 10, "decay": "linear", "min_lr_ratio": 0.0},
    "data": {"manifest": MANIFEST, "microbatch_sequences": 32, "accumulation_steps": 2, "data_seed": 0,
             "val_sequences": 256, "probe_sequences": 16, "probe_length": 512},
    "train": {"seed": 0, "train_tokens": TOKENS, "log_interval_steps": 10, "eval_interval_steps": 305,
              "checkpoint_interval_steps": 500, "keep_full_checkpoints": 1, "device": "cuda", "precision": "fp32",
              "compile": False, "final_optimizer_state": False},
    "logging": {"wandb": True, "project": "depthlab-hp-transfer", "entity": None, "name": None, "mode": "online",
                "save_checkpoints": False},
}


def memory_gb(depth: int, microbatch: int, precision: str) -> float:
    """Upper estimate: weights + grads + Adam (16 B/param), saved activations as fp32 (an autocast run keeps less),
    logits with their fp32 copy and gradient; SDPA's fused kernels keep no T x T matrix (fp32 on a P4 uses the
    memory-efficient kernel). Checked against results/throughput/bench_*_w512v32k_*.json when they exist."""
    m = BASE["model"]
    W, F, V, T = m["d_model"], m["ffn_dim"], m["vocab_size"], CONTEXT
    params = depth * (4 * W * W + 3 * W * F + 2 * W) + 2 * V * W + W
    tokens = microbatch * T
    activations = tokens * (6 * W + 4 * F) * 4 * depth
    logits = tokens * V * (4 + 4 + (2 if precision != "fp32" else 4))
    return (16 * params + activations + logits) / 1e9


def microbatch_for(depth: int, gpu: str) -> int:
    c = ALL_CLASSES[gpu]
    if depth in c.get("microbatch", {}):
        return c["microbatch"][depth]
    for mb in (64, 32, 16, 8, 4, 2, 1):
        if memory_gb(depth, mb, c["precision"]) <= c["memory_gb"]:
            return mb
    raise SystemExit(f"depth {depth} does not fit {c['memory_gb']} GB on {gpu}")


def make_config(name: str, gpu: str, alpha: float, depth: int, lr: float, seed: int = 0,
                overrides: dict | None = None) -> dict:
    c = ALL_CLASSES[gpu]
    raw = copy.deepcopy(BASE)
    for key, value in (overrides or {}).items():
        section, field = key.split(".")
        raw[section][field] = value
    mb = microbatch_for(depth, gpu)
    raw["model"]["depth"] = depth
    raw["param"]["alpha"] = alpha
    raw["optim"]["lr"] = lr
    raw["data"].update(microbatch_sequences=mb, accumulation_steps=GLOBAL_SEQUENCES // mb)
    raw["train"].update(seed=seed, precision=c["precision"], compile=c["compile"])
    raw["logging"]["name"] = f"{STAGE}-{name}"
    if "logging_mode" in c:
        raw["logging"]["mode"] = c["logging_mode"]
    validate(from_dict(copy.deepcopy(raw)))
    return raw


def lr_order() -> list[float]:
    """Centre first, then outwards: a partial array already brackets the optimum."""
    return sorted(MULTS, key=lambda m: (abs(math.log2(m)), m))


def design(seed: int = 0, cluster: str = "ceremade") -> list[dict]:
    runs = []
    for cls in CLUSTERS[cluster]["classes"]:
        c = ALL_CLASSES[cls]
        if c.get("high_lr") or c.get("low_lr"):
            continue
        if c.get("depth_major"):
            order = [(depth, mult) for depth in c["depths"] for mult in lr_order()]
        else:
            order = [(depth, mult) for mult in lr_order() for depth in sorted(c["depths"], reverse=True)]
        for depth, mult in order:
            groups = [ALPHAS] if depth == BASE_DEPTH else [(a,) for a in ALPHAS]
            for g in groups:
                tag = f"L{depth}" if depth == BASE_DEPTH else f"a{g[0]:g}_L{depth}"
                name = f"{device(cls)}_{tag}_s{seed}_x{mult:.3g}"
                runs.append({"name": name, "gpu": device(cls), "array": cls, "variant": "base", "alphas": list(g),
                             "depth": depth, "seed": seed, "lr": CENTER_LR * mult, "lr_mult": mult,
                             "raw": make_config(name, cls, g[0], depth, CENTER_LR * mult, seed)})
    if cluster != "ceremade":
        return runs
    return runs + extensions() + extra_lr("high_lr") + extra_lr("low_lr")


def extra_lr(flag: str, seed: int = 0) -> list[dict]:
    """EXTRA_LRS[flag]: LR multipliers for some alphas (depth 2 is alpha-free), one array per GPU type; from the LR
    nearest the central grid outwards, deepest first."""
    mults, alphas, ext_tag = EXTRA_LRS[flag]
    runs = []
    for cls, c in GPU_CLASSES.items():
        if not c.get(flag):
            continue
        for mult in sorted(mults, key=lambda m: abs(math.log2(m))):
            for depth in sorted(c["depths"], reverse=True):
                for g in ([ALPHAS] if depth == BASE_DEPTH else [(a,) for a in alphas]):
                    tag = f"L{depth}" if depth == BASE_DEPTH else f"a{g[0]:g}_L{depth}"
                    name = f"{device(cls)}_{tag}_s{seed}_x{mult:.3g}"
                    runs.append({"name": name, "gpu": device(cls), "array": cls, "variant": "base", "extension": ext_tag,
                                 "alphas": list(g), "depth": depth, "seed": seed, "lr": CENTER_LR * mult,
                                 "lr_mult": mult, "raw": make_config(name, cls, g[0], depth, CENTER_LR * mult, seed)})
    return runs


def extensions(cls: str = "p4_ext") -> list[dict]:
    """EXTENSIONS, LRs from the centre outwards across all of them (every extension fills early), longest runs first
    within an LR."""
    ext = []
    for e in EXTENSIONS:
        for depth in e["depths"]:
            groups = [ALPHAS] if depth == BASE_DEPTH else [(a,) for a in e["alphas"]]
            for g in groups:
                for seed in e["seeds"]:
                    for mult in e["mults"]:
                        tag = f"L{depth}" if depth == BASE_DEPTH else f"a{g[0]:g}_L{depth}"
                        suffix = "" if e["variant"] == "base" else f"_{e['variant']}"
                        name = f"{device(cls)}_{tag}_s{seed}_x{mult:.3g}{suffix}"
                        ext.append({"name": name, "gpu": device(cls), "array": cls, "variant": e["variant"],
                                    "extension": e["tag"], "alphas": list(g), "depth": depth, "seed": seed,
                                    "lr": CENTER_LR * mult, "lr_mult": mult,
                                    "raw": make_config(name, cls, g[0], depth, CENTER_LR * mult, seed, e["overrides"])})
    rank = {m: i for i, m in enumerate(lr_order())}
    return sorted(ext, key=lambda r: (rank[r["lr_mult"]], -r["depth"], r["name"]))


def paths(stage: str = STAGE) -> tuple[Path, Path, Path]:
    return (ROOT / "configs" / "hp_transfer" / stage, Path("runs") / "hp_transfer" / stage,
            ROOT / "results" / "hp_transfer" / stage)


def write(runs: list[dict], stage: str = STAGE, cluster: str = "ceremade") -> dict:
    config_dir, run_root, _ = paths(stage)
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
        entries.append({"name": r["name"], "gpu": r["gpu"], "array": r["array"], "variant": r["variant"],
                        "extension": r.get("extension"), "config": str(path.relative_to(ROOT)),
                        "run_dir": str(run_root / r["name"]), "config_hash": h, "alphas": r["alphas"],
                        "depth": r["depth"], "seed": r["seed"], "lr": r["lr"], "lr_mult": r["lr_mult"],
                        "microbatch": cfg.data.microbatch_sequences, "precision": cfg.train.precision,
                        "train_tokens": cfg.train.train_tokens, "steps": cfg.total_steps,
                        "params_total": counts["total"], "params_non_embedding": counts["non_embedding"],
                        "train_flops": flops_per_token(cfg)["train"] * cfg.train.train_tokens})
    manifest = {"stage": stage, "script": "cluster/hp_transfer.py", "center_lr": CENTER_LR, "depths": list(DEPTHS),
                "alphas": list(ALPHAS), "base_depth": BASE_DEPTH, "runs": entries}
    if cluster != "ceremade":
        manifest = {"cluster": cluster, **manifest}
    files[config_dir / "manifest.json"] = json.dumps(manifest, indent=2) + "\n"
    for cls in CLUSTERS[cluster]["classes"]:
        files[config_dir / f"runs_{cls}.tsv"] = "".join(f"{e['config']}\t{e['run_dir']}\n" for e in entries
                                                         if e["array"] == cls)
    stale = sorted(p.name for p in config_dir.glob("*") if p not in files) if config_dir.exists() else []
    changed = [p.name for p, text in files.items() if p.exists() and p.read_text() != text]
    if stale or changed:
        raise SystemExit(f"{config_dir.relative_to(ROOT)} holds a different design (e.g. {(stale or changed)[0]}); "
                         "use a new stage name or delete it if nothing was submitted")
    config_dir.mkdir(parents=True, exist_ok=True)
    for path, text in files.items():
        path.write_text(text)
    return manifest


def print_plan(manifest: dict) -> None:
    runs = manifest["runs"]
    print(f"stage {manifest['stage']}: {len(runs)} runs, {runs[0]['train_tokens']:,} tokens each "
          f"({runs[0]['steps']} steps), base LR {CENTER_LR:g} x {[round(m, 3) for m in MULTS]}")
    print(f"\n{'class':>7s} {'L':>3s} {'alpha':>7s} {'params':>8s} {'mb':>3s} {'m_L':>5s} {'branch':>7s} {'hid lr':>7s} "
          f"{'hid wd':>7s} {'emb wd':>6s} {'out wd':>6s} {'h/run':>6s} {'runs':>5s}")
    groups = {}
    for r in runs:
        groups.setdefault((r["array"], r["depth"], "/".join(f"{a:g}" for a in r["alphas"])), []).append(r)
    for (gpu, depth, al), g in sorted(groups.items()):
        cfg = from_dict(json.loads((ROOT / g[0]["config"]).read_text()))
        validate(cfg)
        s = scaling_for(cfg)
        hid = s.rules["hidden_matrix"]
        print(f"{gpu:>7s} {depth:3d} {al:>7s} {g[0]['params_total'] / 1e6:7.1f}M {g[0]['microbatch']:3d} {s.m_L:5.1f} "
              f"{s.residual_multiplier:7.4f} {hid.lr_mult:7.4f} {hid.weight_decay:7.4f} "
              f"{s.rules['embedding'].weight_decay:6.3f} {s.rules['readout'].weight_decay:6.3f} "
              f"{g[0]['train_flops'] / ALL_CLASSES[gpu]['tflops'] / 1e12 / 3600:6.2f} {len(g):5d}")
    for gpu in dict.fromkeys(r["array"] for r in runs):
        c = ALL_CLASSES[gpu]
        flops = sum(r["train_flops"] for r in runs if r["array"] == gpu)
        n = sum(r["array"] == gpu for r in runs)
        print(f"{gpu}: {n} runs, {flops:.2e} FLOP = {flops / c['tflops'] / 1e12 / 3600:,.0f} GPU-hours at "
              f"{c['tflops']:g} TFLOP/s (estimate)")


def submit(manifest: dict, after: str | None, only: list[str] | None = None, cluster: str = "ceremade",
           dependency: str = "afterok") -> None:
    config_dir, _, _ = paths(manifest["stage"])
    if not (ROOT / MANIFEST).exists() and not after:
        raise SystemExit(f"{MANIFEST} missing: wait for the tokenization job, or pass --after <its job id>")
    classes = only or list(CLUSTERS[cluster]["classes"])
    if any(c not in CLUSTERS[cluster]["classes"] for c in classes):
        raise SystemExit(f"--only {classes}: not all of them belong to the {cluster} cluster")
    existing = [r["run_dir"] for r in manifest["runs"] if r["array"] in classes and (ROOT / r["run_dir"]).exists()]
    if existing:
        raise SystemExit(f"{len(existing)} run directories exist (e.g. {existing[0]}); the array resumes them "
                         "itself, resubmit by hand if that is what you want")
    env = os.environ
    (ROOT / "logs" / "cluster").mkdir(parents=True, exist_ok=True)
    for gpu in classes:
        c = ALL_CLASSES[gpu]
        n = sum(r["array"] == gpu for r in manifest["runs"])
        tsv = str((config_dir / f"runs_{gpu}.tsv").relative_to(ROOT))
        if cluster == "jeanzay":  # account, QoS, constraint and modules from cluster/jeanzay/config.sh
            cmd = ["bash", "cluster/jeanzay/submit_array.sh", tsv, f"xfer_{gpu}", c["time"], str(c["parallel"]),
                   *([after] if after else [])]
            print(" ".join(cmd), flush=True)
            subprocess.run(cmd, cwd=ROOT, check=True)
            continue
        cmd = ["sbatch", f"--job-name=xfer_{gpu}", f"--partition={env.get('CLUSTER_PARTITION', 'gpu')}",
               "--cpus-per-task=4", f"--time={c['time']}", "--gres=gpu:1", *c["select"],
               *([f"--dependency={dependency}:{after}"] if after else []),
               f"--array=0-{n - 1}%{c['parallel']}", "--signal=B:USR1@300", "--output=logs/cluster/%x.%A_%a.out",
               f"--export=ALL,CAMPAIGN_RUNS={tsv}",
               "cluster/sbatch/seed_transfer_array.sbatch"]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)


# --------------------------------------------------------------------------------------------------- figure


def final_losses(manifest: dict) -> list[dict]:
    rows = []
    for e in manifest["runs"]:
        metrics = ROOT / e["run_dir"] / "metrics.jsonl"
        status_file = ROOT / e["run_dir"] / "status.json"
        status = json.loads(status_file.read_text())["status"] if status_file.exists() else "missing"
        loss, gpu, tflops = None, None, None
        if metrics.exists():
            records = [json.loads(line) for line in metrics.read_text().splitlines() if line.strip()]
            evals = [r for r in records if r.get("event") == "eval"]
            if evals and evals[-1]["step"] == e["steps"]:
                loss = evals[-1]["val_loss"]
            sessions = [r for r in records if r.get("event") == "session"]
            gpu = sessions[-1].get("gpu") if sessions else None
            trains = [r for r in records if r.get("event") == "train"]
            if len(sessions) == 1 and trains and trains[-1]["elapsed_s"] > 0:
                tflops = e["train_flops"] * trains[-1]["step"] / e["steps"] / trains[-1]["elapsed_s"] / 1e12
        if status == "diverged":
            loss = math.inf
        rows.append({**{k: e[k] for k in ("name", "gpu", "variant", "seed", "alphas", "depth", "lr", "lr_mult",
                                          "precision")},
                     "status": status, "final_val_loss": loss, "device": gpu, "tflops": tflops})
    return rows


def figure(cluster: str = "ceremade") -> None:
    stage, DEVICES, PRIMARY = CLUSTERS[cluster]["stage"], devices(cluster), primary(cluster)
    YMAX = 4.6  # final losses above it (blown-up runs) are drawn as triangles on the top edge, diverged runs as crosses

    def bridge_of(gpu: str, depth: int) -> bool:
        return gpu != PRIMARY[depth]
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    sys.path.insert(0, str(ROOT / "cluster"))
    from depth_series_analysis import vertex

    config_dir, _, out = paths(stage)
    manifest = json.loads((config_dir / "manifest.json").read_text())
    rows = final_losses(manifest)
    out.mkdir(parents=True, exist_ok=True)
    done = [r for r in rows if r["final_val_loss"] is not None and r["variant"] == "base" and r["seed"] == 0]
    print(f"{len(done)} of {len(rows)} runs finished; " + ", ".join(
        f"{g}: median {np.median([r['tflops'] for r in rows if r['gpu'] == g and r['tflops']]):.1f} TFLOP/s"
        for g in DEVICES if any(r["gpu"] == g and r["tflops"] for r in rows)))
    import transfer_style as ts
    from hp_transfer_analysis import window_fit

    ts.apply_rc()
    colors = dict(zip(DEPTHS, ts.size_colors(len(DEPTHS))))
    summary = {"stage": stage, "curves": []}
    for alpha in ALPHAS:  # the summary keeps every curve, the bridge included
        for depth in DEPTHS:
            for gpu in DEVICES:
                if depth not in device_depths(gpu):
                    continue
                pts = sorted((r["lr"], r["final_val_loss"]) for r in done
                             if r["gpu"] == gpu and r["depth"] == depth and alpha in r["alphas"]
                             and math.isfinite(r["final_val_loss"]))
                if not pts:
                    continue
                full = {round(m, 6) for m in MULTS} <= {round(lr / CENTER_LR, 6) for lr, _ in pts}
                v = vertex(np.array([p[0] for p in pts]), np.array([p[1] for p in pts])) if full else None
                best = min(pts, key=lambda p: p[1])
                summary["curves"].append({"alpha": alpha, "depth": depth, "gpu": gpu, "points": len(pts),
                                          "best_lr": best[0], "best_loss": best[1], "vertex_lr": v})
    # Complete^(d)P style (transfer_style): every run of the primary GPU type as a dot (seed 0, and seeds 1-2 of
    # extension E1 at depths 2-8), the smooth curve through the per-LR means, a cross at the window-parabola vertex.
    every = [r for r in rows if r["final_val_loss"] is not None and r["variant"] == "base"]

    def depth_panel(ax, alpha, depths, ymax, span, legend_loc="upper right"):
        groups = []
        for depth in depths:
            sel = [r for r in every if r["gpu"] == PRIMARY[depth] and r["depth"] == depth and alpha in r["alphas"]]
            if not sel:
                continue
            s0 = sorted((r["lr"], r["final_val_loss"]) for r in sel if r["seed"] == 0 and math.isfinite(r["final_val_loss"]))
            opt = None
            if len(s0) >= 4:
                lr0, y0 = map(np.array, zip(*s0))
                _, C = window_fit(lr0, y0)
                opt = 2 ** (-C[1] / (2 * C[0])) if C[0] > 0 else None
            groups.append({"label": str(depth), "color": colors[depth], "x": [r["lr"] for r in sel],
                           "y": [r["final_val_loss"] for r in sel], "opt": opt})
        ts.transfer_panel(ax, groups, legend_title="Depth", ymax=ymax, span=span, legend_loc=legend_loc,
                          ylabel="final validation loss" if alpha == ALPHAS[0] else None,
                          title=f"Depth transfer ($\\alpha = {'1/2' if alpha == 0.5 else '1'}$)")
        if legend_loc == "upper right":
            ax.legend_.set_bbox_to_anchor((1.02, 1.0))

    # figX2: the depth transfer alone, depths 8-64 (depths 2 and 4 sit 0.1-0.4 above and set the y-range otherwise)
    deep = [d for d in DEPTHS if d >= 8]
    fig2, axes2 = plt.subplots(1, 2, figsize=(7.4, 3.2), sharey=True, sharex=True)
    for ax, alpha in zip(axes2, ALPHAS):
        depth_panel(ax, alpha, deep, ymax=4.25, span=0.3, legend_loc="upper left" if alpha == 0.5 else "upper center")
    axes2[0].set_xlim(1.0e-3, 0.2)
    fig2.tight_layout()
    for ext in ("png", "pdf"):
        fig2.savefig(out / f"figX2_depth_transfer.{ext}")
    plt.close(fig2)

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.3), gridspec_kw={"width_ratios": [1, 1, 0.78]})
    for ax, alpha in zip(axes[:2], ALPHAS):
        depth_panel(ax, alpha, DEPTHS, ymax=YMAX - 0.1, span=0.6)
    ax = axes[2]  # bootstrap optimum and 68% interval from hp_transfer_analysis.py (its last run), primary GPU type
    an = out / "analysis.json"
    boot = json.loads(an.read_text())["curves"] if an.exists() else []
    for alpha, marker, dx in zip(ALPHAS, ("o", "s"), (0.97, 1.03)):
        cs = sorted((c for c in boot if c["alpha"] == alpha and c["gpu"] == PRIMARY.get(c["depth"])
                     and c.get("vertex_lr_boot_median")), key=lambda c: c["depth"])
        if cs:
            L = np.array([c["depth"] for c in cs]) * dx
            m = np.array([c["vertex_lr_boot_median"] for c in cs])
            lo, hi = (np.array([c["vertex_lr_16_84"][i] for c in cs]) for i in (0, 1))
            ax.errorbar(L, m, yerr=[m - lo, hi - m], marker=marker, ms=4, lw=1.2, capsize=2,
                        color=ts.ALPHA_COLOR[alpha], label=f"$\\alpha = {'1/2' if alpha == 0.5 else '1'}$")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("depth $L$")
    ax.set_ylabel(r"optimal $\eta_{base}$ (68% interval)")
    ax.set_title("Optimum against depth")
    ax.legend(loc="upper left")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(out / f"figX1_lr_transfer.{ext}")
    (out / "summary.json").write_text(json.dumps({**summary, "runs": rows}, indent=1) + "\n")
    print(f"wrote {out.relative_to(ROOT)}/figX1_lr_transfer.png")
    for c in summary["curves"]:
        v = "-" if c["vertex_lr"] is None else f"{c['vertex_lr']:.2e}"
        print(f"alpha {c['alpha']:g} L{c['depth']:2d} {c['gpu']:5s} {c['points']}/{len(MULTS)} LRs  best {c['best_lr']:.2e} "
              f"({c['best_loss']:.4f})  vertex {v}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--after", default=None, help="Slurm job id the arrays wait for (afterok), e.g. the tokenization")
    ap.add_argument("--afterany", action="store_true", help="--after JOB waits for JOB to end, whatever its outcome")
    ap.add_argument("--figure", action="store_true")
    ap.add_argument("--only", nargs="+", choices=list(ALL_CLASSES), help="submit only these GPU classes' arrays")
    ap.add_argument("--cluster", choices=list(CLUSTERS), default="ceremade",
                    help="jeanzay: stage xfer100m_w512_jz, one GPU type for every depth (cluster/jeanzay/README.md)")
    args = ap.parse_args()
    if args.figure:
        return figure(args.cluster)
    manifest = write(design(cluster=args.cluster), CLUSTERS[args.cluster]["stage"], args.cluster)
    print_plan(manifest)
    if args.submit:
        submit(manifest, args.after, args.only, args.cluster, "afterany" if args.afterany else "afterok")


if __name__ == "__main__":
    main()
