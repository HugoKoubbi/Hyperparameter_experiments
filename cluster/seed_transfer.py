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
from depthlab.config import config_hash, from_dict, validate  # noqa: E402
from depthlab.mc import loglog_slope, mean_ci, paired_difference  # noqa: E402
from depthlab.parameterization import scaling_for  # noqa: E402

L0 = 8
PILOT_LRS = tuple(1.25e-4 * 2**k for k in range(8))  # 1.25e-4 ... 1.6e-2
LR_MULTS = (0.5, 0.75, 1.0, 1.5, 2.0)
DEFAULT_TOKENS = 50_000_000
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
    "deep_pilot": {"family": "deep", "kind": "pilot", "time": "1-00:00:00"},
    "deep": {"family": "deep", "kind": "grid", "alphas": (0.5, 1.0), "depths": (8, 16, 32, 64), "seeds": 8,
             "mults": (1.0,), "time": "2-00:00:00", "after": "deep_pilot"},
}
ALPHAS = (0.5, 0.75, 1.0)  # every alpha the shared L0 runs stand for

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
                family: str = "base") -> dict:
    raw = family_base(family)
    raw["model"]["depth"] = depth
    raw["param"]["alpha"] = alpha
    raw["optim"]["lr"] = lr
    raw["optim"]["warmup_tokens"] = tokens // 10
    raw["train"]["seed"] = seed
    raw["train"]["train_tokens"] = tokens
    raw["logging"]["name"] = f"seedtr-{stage}-{name}"
    validate(from_dict(copy.deepcopy(raw)))  # fail here, not in the queued job
    return raw


def check_shared_reference(family: str = "base") -> None:
    """At depth L0 every alpha must resolve to the same multipliers, or the L0 runs cannot be shared."""
    resolved = []
    for alpha in ALPHAS:
        cfg = from_dict(make_config("check", "L0", alpha, L0, 0, 1e-3, whole_step_tokens(DEFAULT_TOKENS, family), family))
        validate(cfg)
        s = scaling_for(cfg)
        resolved.append((s.m_L, s.residual_multiplier, s.readout_multiplier, s.rules))
    if any(r != resolved[0] for r in resolved[1:]):
        raise SystemExit(f"alphas {ALPHAS} differ at L0 = {L0}; the reference runs cannot be shared")


def design(stage: str, tokens: int, center_lr: float | None, seeds: int | None = None,
           alphas: tuple | None = None, depths: tuple | None = None) -> list[dict]:
    """One entry per run: name, raw config and the design coordinates the analysis needs."""
    if stage not in STAGES:
        raise SystemExit(f"unknown stage {stage!r}")
    spec = STAGES[stage]
    family = spec["family"]
    tokens = whole_step_tokens(tokens, family)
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
    for seed in range(seeds or spec["seeds"]):
        for mult in spec["mults"]:
            lr = center_lr * mult
            for depth in depths or spec["depths"]:
                groups = [alphas] if depth == L0 else [(a,) for a in alphas]
                for group in groups:
                    tag = f"L{depth}" if depth == L0 else f"a{group[0]:g}_L{depth}"
                    name = f"{tag}_s{seed}_x{mult:g}"
                    runs.append({"name": name, "alphas": list(group), "depth": depth, "seed": seed, "lr": lr,
                                 "lr_mult": mult, "raw": make_config(stage, name, group[0], depth, seed, lr, tokens, family)})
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


def print_plan(manifest: dict, tflops: float) -> None:
    runs = manifest["runs"]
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
        print(f"\n{'lr':>10s} {'status':>10s} {'step':>6s} {'final val loss':>15s}")
        for r in sorted(rows, key=lambda r: r["lr"]):
            loss = f"{r['final_val_loss']:.4f}" if r["final_val_loss"] is not None else "-"
            print(f"{r['lr']:10.3e} {r['status']:>10s} {r['last_step']:6d} {loss:>15s}")
        done = [r for r in rows if r["final_val_loss"] is not None]
        if len(done) == len(rows):
            best = min(done, key=lambda r: r["final_val_loss"])
            edge = best["lr"] in (min(PILOT_LRS), max(PILOT_LRS))
            nxt = next(s for s, v in STAGES.items() if v.get("after") == stage)
            print(f"\nbest LR {best['lr']:.3e}{'  (at the edge of the scan: widen it first)' if edge else ''}")
            print(f"next: .venv/bin/python cluster/seed_transfer.py {nxt} --center-lr {best['lr']:.3e}")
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
    from depthlab import init_mc as imc
    from depthlab.data import fixed_windows

    raw = make_config("init_mc", "x", 0.5, L0, 0, 1e-3, whole_step_tokens(DEFAULT_TOKENS, args.family), args.family)
    if args.manifest:
        raw["data"]["manifest"] = args.manifest
    out_dir = Path(args.out_dir).resolve() if args.out_dir else ROOT / "results" / "seed_transfer" / f"init_mc_{args.family}"
    w = raw["model"]["d_model"]

    def at_depth(L):
        cfg = from_dict(dict(raw, model=dict(raw["model"], depth=L)))
        validate(cfg)
        return cfg

    per_seed = sum(parameter_counts(at_depth(L))["total"] for L in args.depths)
    tokens = args.probe_sequences * args.probe_length
    fwd = sum(flops_per_token(at_depth(L))["forward"] for L in args.depths)
    print(f"init Monte-Carlo, family {args.family} (width {w}, head_dim {raw['model']['head_dim']}): depths "
          f"{args.depths}, alphas {args.alphas}, seeds 0..{args.seeds - 1}, {args.probe_sequences} x "
          f"{args.probe_length} validation tokens")
    print(f"per seed: {per_seed / 1e6:,.0f}M parameters drawn, {fwd * tokens * len(args.alphas) / 1e12:.1f} TFLOP forward; "
          f"total {per_seed * args.seeds / 1e9:.1f}G draws, {fwd * tokens * len(args.alphas) * args.seeds / 1e15:.2f} PFLOP")
    print(f"output: {out_dir}/ (samples.csv, summary.json, summary.md)")
    if args.submit:
        cmd = [".venv/bin/python", "cluster/seed_transfer.py", "init_mc", "--run", "--family", args.family,
               "--seeds", str(args.seeds), "--probe-sequences", str(args.probe_sequences),
               "--probe-length", str(args.probe_length), "--device", "cuda",
               "--depths", *map(str, args.depths), "--alphas", *map(str, args.alphas)]
        sb = _sbatch_base(f"seedtr_init_mc_{args.family}", args.time or "0-12:00:00") + [
            "--output=logs/cluster/%x.%j.out", f"--wrap={shlex.join(cmd)}"]
        print(" ".join(sb[:-1]) + f" --wrap='{shlex.join(cmd)}'", flush=True)
        subprocess.run(sb, cwd=ROOT, check=True)
        return
    if not args.run:
        print("\ndry run: add --run to compute here, or --submit on the cluster")
        return
    if (out_dir / "samples.csv").exists():
        raise SystemExit(f"{out_dir}/samples.csv exists; move it away to recompute")
    x, y, _ = fixed_windows(raw["data"]["manifest"], "val", args.probe_sequences, args.probe_length)
    start = time.perf_counter()

    def progress(depth, seed):
        if seed == args.seeds - 1 or (seed + 1) % 32 == 0:
            print(f"  L {depth:4d} seed {seed + 1:4d}/{args.seeds}  {time.perf_counter() - start:7.0f} s", flush=True)

    rows = imc.sample(raw, args.depths, args.alphas, range(args.seeds), x, y, args.device, progress)
    summ = imc.summarise(rows)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "samples.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    settings = {"family": args.family, "config": raw, "depths": args.depths, "alphas": args.alphas,
                "seeds": args.seeds, "probe_sequences": args.probe_sequences, "probe_length": args.probe_length,
                "device": args.device, "direction_seed": imc.DIRECTION_SEED, "seconds": time.perf_counter() - start}
    (out_dir / "summary.json").write_text(json.dumps({"settings": settings, **summ}, indent=2) + "\n")
    header = (f"# Initialization Monte-Carlo, family {args.family}\n\nWidth {w}, head_dim {raw['model']['head_dim']}, "
              f"alpha_family with base_depth {L0}, init seeds 0..{args.seeds - 1} (same integer at every depth: "
              f"paired, uncoupled), {args.probe_sequences} x {args.probe_length} fixed validation tokens.\n")
    text = imc.format_summary(summ, header)
    (out_dir / "summary.md").write_text(text + "\n")
    print(text)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=(*STAGES, "summary", "init_mc"))
    parser.add_argument("summary_stage", nargs="?", help="with `summary`: the stage to summarise")
    parser.add_argument("--center-lr", type=float, default=None, help="grid stages: centre of the LR grid (eta_base)")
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
    mc.add_argument("--out-dir", default=None, help="output directory (default: results/seed_transfer/init_mc_<family>)")
    args = parser.parse_args(argv)

    if args.stage == "summary":
        if args.summary_stage not in STAGES:
            raise SystemExit(f"usage: seed_transfer.py summary {{{','.join(STAGES)}}}")
        summary(args.summary_stage)
        return
    if args.summary_stage is not None:
        raise SystemExit(f"unexpected argument {args.summary_stage!r}")
    if args.stage == "init_mc":
        args.depths = args.depths or [8, 16, 32, 64, 128]
        args.alphas = args.alphas or [0.5, 0.75, 1.0]
        args.seeds = args.seeds or 256
        init_mc(args)
        return
    runs = design(args.stage, args.tokens, args.center_lr, args.seeds,
                  tuple(args.alphas) if args.alphas else None, tuple(args.depths) if args.depths else None)
    spec = STAGES[args.stage]
    settings = {"family": spec["family"], "tokens": whole_step_tokens(args.tokens, spec["family"]),
                "center_lr": args.center_lr, "seeds": args.seeds or spec.get("seeds", 1),
                "alphas": list(args.alphas or spec.get("alphas", ALPHAS)),
                "depths": list(args.depths or spec.get("depths", (L0,))), "reference_depth": L0,
                "lr_mults": list(spec["mults"]) if "mults" in spec else None,
                "pilot_lrs": list(PILOT_LRS) if spec["kind"] == "pilot" else None}
    manifest = write(args.stage, runs, settings)
    print_plan(manifest, args.tflops)
    if args.submit:
        submit(manifest, args)
    else:
        print("\ndry run: nothing submitted (add --submit on the cluster)")


if __name__ == "__main__":
    main()
