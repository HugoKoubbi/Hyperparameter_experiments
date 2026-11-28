"""Seed-to-seed campaign, version 2 (20 November 2026): new vocabulary, compute-sized runs, fast execution.

What changes from cluster/seed_transfer.py (whose stages stay frozen, byte for byte):
  - Vocabulary: GPT-2's BPE cut to 32,768 ids by merge rank (data/fineweb_2b_gpt2_32k, `depthlab prepare
    --tokenizer gpt2`). Stage A used a 4,096-id BPE trained on the corpus.
  - Horizon: every run trains to its own 20 tokens per parameter (protocol D2). Which parameters count is a choice
    (--count): "non_embedding" (default; Kaplan et al., and Kosson et al. 2510.19093 App. F.3) or "total". With
    32,768 ids at width 256 the embedding and readout hold 16.8M parameters, more than the blocks of a depth-16
    model, so "total" makes every horizon long and nearly depth-independent.
  - alpha in {1/2, 1} only (alpha 3/4 dropped).
  - Execution (results/throughput, 19 November): bf16 autocast + torch.compile on the RTX A6000 (clust12), 4.4x its fp32
    speed at depth 16. One GPU model for a whole stage: replicates of one configuration agree bitwise on the same GPU
    model (34 of 41 in `var`) and never across models (0 of 30; replicate sd 0.014 vs seed sd 0.041), so mixing
    models adds noise to every seed comparison. --gpus turing_ampere (fp16, A6000 + T4s) trades that for capacity.
  - Final checkpoints keep the weights but not the Adam moments (train.final_optimizer_state = false), as
    cluster/strip_optimizer_state.py does after the fact for the earlier stages.
  - Recipe arms (--arm) for what the ablations and Kosson et al. suggest: "std" (Stage A's recipe), "emb10"
    (embedding output x10: best ablation arm, removes the loss-7 plateau), "base2" (base depth 2). Every arm uses
    depth-independent hidden weight decay (param.depth_weight_decay = independent: eta*lambda the same at every
    depth; identical to Stage A's rule at alpha = 1). --wd-depth coupled restores Stage A's rule.

Stages
  v2_pilot   depth 8 (shared by both alphas), seed 0, base LR 1e-3 x 2^(k/2), k = 0..10 (1e-3 .. 3.2e-2), one arm per
             --arm (default std and emb10). Sets the centre LR and picks the arm.
  v2_seeds   alpha 1/2 and 1, depths 4, 8, 16, seeds 0-7, LR = centre x {0.35, 0.5, 0.71, 1, 1.41, 2, 2.83};
             replicates (same seed, same everything, run again) for seeds 0-1 at x1: the numerical noise floor.

  .venv/bin/python cluster/seed_v2.py v2_pilot                          # dry run: configs, manifest, cost
  .venv/bin/python cluster/seed_v2.py v2_pilot --submit                 # on the cluster
  .venv/bin/python cluster/seed_v2.py summary v2_pilot
  .venv/bin/python cluster/seed_v2.py v2_seeds --arm emb10 --center-lr 8e-3 [--submit]
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from depthlab.compute import flops_per_token, parameter_counts  # noqa: E402
from depthlab.config import RunConfig, config_hash, from_dict, validate  # noqa: E402
from depthlab.parameterization import scaling_for  # noqa: E402

L0 = 8  # base depth of the std and emb10 arms: the depth-8 runs are shared by both alphas
ALPHAS = (0.5, 1.0)
VOCAB = 32768
MANIFEST = "data/fineweb_2b_gpt2_32k/manifest.json"
GLOBAL_SEQUENCES, CONTEXT, MICROBATCH = 64, 512, 32  # 32,768 tokens per step, as Stage A
PILOT_LRS = tuple(1e-3 * 2 ** (k / 2) for k in range(11))
SEED_MULTS = tuple(2 ** (k / 2) for k in range(-3, 4))  # x0.35 ... x2.83
ARMS = {
    "std": {},
    "emb10": {"model.embedding_multiplier": 10.0},
    "base2": {"param.base_depth": 2},
}
# Measured, 4,096-id vocabulary (results/throughput): compile + bf16 on the A6000 runs 33 (depth 4) to 41 (depth 16)
# TFLOP/s of the depthlab.compute count; T4 compile + fp16 7-8. The 32,768-id readout is one large matrix product,
# so the A6000 figure should hold; the pilot's measured throughput replaces it (summary prints it).
TFLOPS = {"a6000": 35.0, "turing_ampere": 35.0}
GPUS = {  # precision, Slurm node selection. Each array task is a one-node job.
    "a6000": ("bf16_autocast", ["--nodelist=clust12"]),
    "turing_ampere": ("fp16_autocast", ["--exclude=clust3,clust4,clust5,clust6,clust7,clust8,clust11"]),
}
STAGES = {
    "v2_pilot": {"kind": "pilot", "depths": (L0,), "seeds": 1, "time": "0-04:00:00"},
    "v2_seeds": {"kind": "grid", "depths": (4, 8, 16), "seeds": 8, "mults": SEED_MULTS,
                 "replicates": {"seeds": 2, "mult": 1.0}, "time": "0-04:00:00"},
}

BASE = {
    "model": {"vocab_size": VOCAB, "context_length": CONTEXT, "d_model": 256, "depth": L0, "head_dim": 64,
              "ffn_dim": 704, "attn_scale": "inv_head_dim", "attn_backend": "sdpa", "embedding_multiplier": 1.0},
    "param": {"preset": "alpha_family", "alpha": 0.5, "base_width": 256, "base_depth": L0, "init_std": 0.02,
              "depth_weight_decay": "independent"},
    "optim": {"name": "adamw", "lr": 1e-3, "eps": 1e-8, "weight_decay": 0.1, "grad_clip": None,
              "warmup_tokens": 0, "decay": "linear", "min_lr_ratio": 0.1},
    "data": {"manifest": MANIFEST, "microbatch_sequences": MICROBATCH,
             "accumulation_steps": GLOBAL_SEQUENCES // MICROBATCH, "data_seed": 0, "val_sequences": 256,
             "probe_sequences": 16, "probe_length": 512},
    "train": {"seed": 0, "train_tokens": 0, "log_interval_steps": 10, "eval_interval_steps": 250,
              "checkpoint_interval_steps": 500, "keep_full_checkpoints": 1, "device": "cuda",
              "precision": "bf16_autocast", "compile": True, "final_optimizer_state": False},
    "logging": {"wandb": True, "project": "depthlab-seed-v2", "entity": None, "name": None, "mode": "online",
                "save_checkpoints": False},
}


def set_field(raw: dict, key: str, value) -> None:
    section, name = key.split(".")
    if name not in dataclasses.asdict(RunConfig())[section]:
        raise SystemExit(f"no such config field: {key}")
    raw[section][name] = value


def horizon_tokens(depth: int, overrides: dict, tokens_per_param: float, count: str) -> int:
    """tokens_per_param x the counted parameters, rounded down to whole optimizer steps."""
    raw = copy.deepcopy(BASE)
    raw["model"]["depth"] = depth
    for k, v in overrides.items():
        set_field(raw, k, v)
    n = parameter_counts(from_dict(raw))[count]
    step = GLOBAL_SEQUENCES * CONTEXT
    return int(tokens_per_param * n) // step * step


def make_config(stage: str, name: str, alpha: float, depth: int, seed: int, lr: float, tokens: int,
                overrides: dict, precision: str) -> dict:
    raw = copy.deepcopy(BASE)
    raw["model"]["depth"] = depth
    raw["param"]["alpha"] = alpha
    raw["optim"]["lr"] = lr
    raw["optim"]["warmup_tokens"] = tokens // 10
    raw["train"].update(seed=seed, train_tokens=tokens, precision=precision)
    steps = tokens // (GLOBAL_SEQUENCES * CONTEXT)
    raw["train"]["eval_interval_steps"] = max(50, steps // 10)  # ~10 evaluations per run, whatever its length
    raw["logging"]["name"] = f"seedv2-{stage}-{name}"
    for k, v in overrides.items():
        set_field(raw, k, v)
    validate(from_dict(copy.deepcopy(raw)))
    return raw


def design(stage: str, arms: list[str], center_lr: float | None, tokens_per_param: float, count: str,
           wd_depth: str, precision: str, seeds: int | None = None, embedding_lr: float | None = None,
           tau: float | None = None) -> list[dict]:
    """embedding_lr: the embedding trains at this absolute LR in every run, and the swept LR moves only the other
    groups (Kosson et al. App. F.2). tau: hidden weight decay set per depth so that 1 / (eta_hidden lambda T) = tau at
    the centre LR, T the run's steps (needs wd_depth = independent, so that the hidden LR's depth factor cancels)."""
    spec = STAGES[stage]
    if tau is not None and (spec["kind"] == "pilot" or wd_depth != "independent"):
        raise SystemExit("--tau needs v2_seeds (a centre LR) and --wd-depth independent")
    runs = []
    for arm in arms:
        over = {**ARMS[arm], "param.depth_weight_decay": wd_depth}
        ref = over.get("param.base_depth", L0)  # at the base depth m_L = 1: one run serves both alphas

        def add(name, group, depth, seed, lr, mult, replicate=0):
            tokens = horizon_tokens(depth, over, tokens_per_param, count)
            run_over = dict(over)
            if embedding_lr is not None:
                run_over["optim.module_lr_mults"] = {"embedding": embedding_lr / lr}
            if tau is not None:
                run_over["optim.weight_decay"] = 1.0 / (tau * center_lr * (tokens // (GLOBAL_SEQUENCES * CONTEXT)))
            runs.append({"name": name, "arm": arm, "alphas": list(group), "depth": depth, "seed": seed, "lr": lr,
                         "lr_mult": mult, "replicate": replicate,
                         "raw": make_config(stage, name, group[0], depth, seed, lr, tokens, run_over, precision)})

        if spec["kind"] == "pilot":
            for lr in PILOT_LRS:
                for depth in spec["depths"]:
                    groups = [ALPHAS] if depth == ref else [(a,) for a in ALPHAS]
                    for g in groups:
                        tag = f"L{depth}" if depth == ref else f"a{g[0]:g}_L{depth}"
                        add(f"{arm}_{tag}_s0_lr{lr:.3e}", g, depth, 0, lr, None)
            continue
        if center_lr is None:
            raise SystemExit(f"{stage} needs --center-lr (`summary v2_pilot` prints the best LR per arm)")
        rep = spec.get("replicates")
        for seed in range(seeds or spec["seeds"]):
            for mult in spec["mults"]:
                for depth in spec["depths"]:
                    for g in ([ALPHAS] if depth == ref else [(a,) for a in ALPHAS]):
                        tag = f"L{depth}" if depth == ref else f"a{g[0]:g}_L{depth}"
                        name = f"{arm}_{tag}_s{seed}_x{mult:.3g}"
                        add(name, g, depth, seed, center_lr * mult, mult)
                        if rep and seed < rep["seeds"] and math.isclose(mult, rep["mult"]):
                            add(name + "_r1", g, depth, seed, center_lr * mult, mult, replicate=1)
    return runs


def paths(stage: str) -> tuple[Path, Path, Path]:
    return (ROOT / "configs" / "seed_v2" / stage, Path("runs") / "seed_v2" / stage,
            ROOT / "results" / "seed_v2" / stage)


def write(stage: str, runs: list[dict], settings: dict) -> dict:
    """Configs + manifest + runs.tsv; refuses to overwrite a different design (a new design is a new stage name)."""
    config_dir, run_root, _ = paths(stage)
    entries, files, hashes = [], {}, set()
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
        entries.append({
            "name": r["name"], "config": str(path.relative_to(ROOT)), "run_dir": str(run_root / r["name"]),
            "config_hash": h, "arm": r["arm"], "alphas": r["alphas"], "config_alpha": cfg.param.alpha,
            "depth": r["depth"], "width": cfg.model.width, "heads": cfg.model.n_heads, "init_seed": r["seed"],
            "data_seed": cfg.data.data_seed, "lr": r["lr"], "lr_mult": r["lr_mult"], "replicate": r["replicate"],
            "train_tokens": cfg.train.train_tokens, "steps": cfg.total_steps,
            "params_total": counts["total"], "params_non_embedding": counts["non_embedding"],
            "train_flops": flops_per_token(cfg)["train"] * cfg.train.train_tokens,
        })
    manifest = {"stage": stage, "protocol": "docs/jean_zay_protocol.tex (question A); cluster/seed_v2.py",
                "settings": settings, "runs": entries}
    files[config_dir / "manifest.json"] = json.dumps(manifest, indent=2) + "\n"
    files[config_dir / "runs.tsv"] = "".join(f"{e['config']}\t{e['run_dir']}\n" for e in entries)
    stale = sorted(p.name for p in config_dir.glob("*") if p not in files) if config_dir.exists() else []
    changed = [p for p, text in files.items() if p.exists() and p.read_text() != text]
    if stale or changed:
        raise SystemExit(f"{config_dir.relative_to(ROOT)} holds a different design (e.g. {(stale or changed)[0]}): "
                         "use a new stage name, or delete it if nothing was submitted from it")
    config_dir.mkdir(parents=True, exist_ok=True)
    for path, text in files.items():
        path.write_text(text)
    return manifest


def print_plan(manifest: dict, gpus: str) -> None:
    runs, tflops = manifest["runs"], TFLOPS[gpus]
    print(f"stage {manifest['stage']}: {len(runs)} runs ({sum(r['replicate'] for r in runs)} replicates), "
          f"arms {sorted({r['arm'] for r in runs})}, seeds {sorted({r['init_seed'] for r in runs})}, "
          f"{manifest['settings']['precision']} on {gpus}")
    print(f"\n{'arm':>6s} {'L':>3s} {'alphas':>7s} {'params':>8s} {'non-emb':>8s} {'tokens':>8s} {'steps':>6s} "
          f"{'m_L':>5s} {'branch':>7s} {'hidden lr':>9s} {'hidden wd':>9s} {'min/run':>7s} {'runs':>5s}")
    groups = {}
    for r in runs:
        groups.setdefault((r["arm"], r["depth"], "/".join(f"{a:g}" for a in r["alphas"])), []).append(r)
    for (arm, depth, al), g in sorted(groups.items()):
        cfg = from_dict(json.loads((ROOT / g[0]["config"]).read_text()))
        validate(cfg)
        s = scaling_for(cfg)
        hid = s.rules["hidden_matrix"]
        print(f"{arm:>6s} {depth:3d} {al:>7s} {g[0]['params_total'] / 1e6:7.1f}M {g[0]['params_non_embedding'] / 1e6:7.1f}M "
              f"{g[0]['train_tokens'] / 1e6:7.0f}M {g[0]['steps']:6d} {s.m_L:5.2f} {s.residual_multiplier:7.4f} "
              f"{hid.lr_mult:9.4f} {hid.weight_decay:9.4f} {g[0]['train_flops'] / tflops / 1e12 / 60:7.1f} {len(g):5d}")
    flops = sum(r["train_flops"] for r in runs)
    print(f"\ntotal {flops:.3e} FLOP = {flops / tflops / 1e12 / 3600:,.1f} GPU-hours at {tflops:g} TFLOP/s "
          f"(estimate from the 4,096-vocabulary benchmark; the pilot measures it)")
    print(f"configs: {Path(runs[0]['config']).parent}/  runs: {Path(runs[0]['run_dir']).parent}/")


def submit(manifest: dict, gpus: str, max_parallel: int, resubmit: bool) -> None:
    stage = manifest["stage"]
    config_dir, _, _ = paths(stage)
    existing = [r["run_dir"] for r in manifest["runs"] if (ROOT / r["run_dir"]).exists()]
    if existing and not resubmit:
        raise SystemExit(f"{len(existing)} run directories exist (e.g. {existing[0]}); --resubmit or a new stage name")
    if not (ROOT / MANIFEST).exists():
        raise SystemExit(f"{MANIFEST} not found: prepare the dataset first (cluster/sbatch/prepare_gpt2_32k.sbatch)")
    env = os.environ
    n = len(manifest["runs"])
    cmd = ["sbatch", f"--job-name=seedv2_{stage}", f"--partition={env.get('CLUSTER_PARTITION', 'gpu')}",
           f"--cpus-per-task={env.get('CLUSTER_CPUS', '4')}", f"--time={manifest['settings']['time']}",
           f"--gres={env.get('CLUSTER_GRES', 'gpu:1')}", *GPUS[gpus][1],
           f"--array=0-{n - 1}%{max_parallel}", "--signal=B:USR1@300", "--output=logs/cluster/%x.%A_%a.out",
           f"--export=ALL,CAMPAIGN_RUNS={(config_dir / 'runs.tsv').relative_to(ROOT)}",
           "cluster/sbatch/seed_transfer_array.sbatch"]
    (ROOT / "logs" / "cluster").mkdir(parents=True, exist_ok=True)
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


# ------------------------------------------------------------------------------------------------- summary


def run_record(entry: dict) -> dict:
    run_dir = ROOT / entry["run_dir"]
    rec = {k: entry[k] for k in ("name", "arm", "depth", "init_seed", "lr", "lr_mult", "replicate", "steps",
                                 "train_flops")}
    rec["alphas"] = "/".join(f"{a:g}" for a in entry["alphas"])
    status_file = run_dir / "status.json"
    rec.update(status=json.loads(status_file.read_text())["status"] if status_file.exists() else "missing",
               final_val_loss=None, gpu=None, tflops=None)
    metrics = run_dir / "metrics.jsonl"
    if metrics.exists():
        records = [json.loads(line) for line in metrics.read_text().splitlines() if line.strip()]
        evals = [r for r in records if r.get("event") == "eval"]
        sessions = [r for r in records if r.get("event") == "session"]
        trains = [r for r in records if r.get("event") == "train"]
        if evals and evals[-1]["step"] == entry["steps"]:
            rec["final_val_loss"] = evals[-1]["val_loss"]
        gpus = {s.get("gpu") for s in sessions}
        rec["gpu"] = gpus.pop() if len(gpus) == 1 else ("mixed" if gpus else None)
        if len(sessions) == 1 and trains and trains[-1]["elapsed_s"] > 0:  # uninterrupted: a clean throughput
            rec["tflops"] = entry["train_flops"] * trains[-1]["step"] / entry["steps"] / trains[-1]["elapsed_s"] / 1e12
    if rec["status"] == "diverged":
        rec["final_val_loss"] = math.inf
    return rec


def summary(stage: str) -> None:
    config_dir, _, results_dir = paths(stage)
    manifest = json.loads((config_dir / "manifest.json").read_text())
    rows = [run_record(e) for e in manifest["runs"]]
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "runs.json").write_text(json.dumps(rows, indent=1) + "\n")
    states = {}
    for r in rows:
        states[r["status"]] = states.get(r["status"], 0) + 1
    print(f"stage {stage}: {len(rows)} runs  " + "  ".join(f"{k} {v}" for k, v in sorted(states.items())))
    speeds = [r["tflops"] for r in rows if r["tflops"]]
    if speeds:
        print(f"measured throughput: median {statistics.median(speeds):.1f} TFLOP/s over {len(speeds)} runs "
              f"(GPUs {sorted({r['gpu'] for r in rows if r['gpu']})})")
    done = [r for r in rows if r["final_val_loss"] is not None]
    if manifest["settings"]["kind"] == "pilot":
        for arm in sorted({r["arm"] for r in rows}):
            group = sorted((r for r in rows if r["arm"] == arm), key=lambda r: r["lr"])
            print(f"\narm {arm}\n{'lr':>10s} {'status':>10s} {'final val loss':>15s}")
            for r in group:
                loss = "-" if r["final_val_loss"] is None else f"{r['final_val_loss']:.4f}"
                print(f"{r['lr']:10.3e} {r['status']:>10s} {loss:>15s}")
            finished = [r for r in group if r["final_val_loss"] is not None and math.isfinite(r["final_val_loss"])]
            if len(finished) == len(group):
                best = min(finished, key=lambda r: r["final_val_loss"])
                edge = best["lr"] in (min(PILOT_LRS), max(PILOT_LRS))
                print(f"best LR {best['lr']:.3e}{'  (edge of the scan)' if edge else ''}")
        return
    # landscape: seed-mean final loss per (arm, alpha, depth) and LR multiplier; replicate noise floor
    cells = {}
    for r in done:
        if r["replicate"]:
            continue
        for a in r["alphas"].split("/"):
            cells.setdefault((r["arm"], a, r["depth"]), {}).setdefault(round(r["lr_mult"], 4), []).append(
                r["final_val_loss"])
    mults = sorted({m for c in cells.values() for m in c})
    print(f"\n{'arm':>6s} {'alpha':>5s} {'L':>3s} " + " ".join(f"x{m:<7.3g}" for m in mults) + "  seed sd at x1")
    for (arm, a, depth), c in sorted(cells.items()):
        means = [statistics.fmean(c[m]) if m in c else None for m in mults]
        sd = statistics.stdev(c[1.0]) if len(c.get(1.0, [])) > 1 else None
        print(f"{arm:>6s} {a:>5s} {depth:3d} " + " ".join("   -    " if v is None else f"{v:8.4f}" for v in means)
              + ("" if sd is None else f"  {sd:.4f} (n {len(c[1.0])})"))
    by_name = {r["name"]: r for r in done}
    pairs = [(by_name[r["name"][:-3]], r) for r in done if r["replicate"] and r["name"][:-3] in by_name]
    if pairs:
        diffs = [abs(a["final_val_loss"] - b["final_val_loss"]) for a, b in pairs]
        same = sum(d == 0 for d in diffs)
        rms = math.sqrt(statistics.fmean(d * d for d in diffs) / 2)
        print(f"\nreplicates: {len(pairs)} pairs, {same} bitwise-equal final losses, replicate sd {rms:.4f} "
              f"(GPUs per pair: {sorted({(a['gpu'], b['gpu']) for a, b in pairs})})")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", help="v2_pilot | v2_seeds | summary")
    ap.add_argument("target", nargs="?", help="stage name after `summary`")
    ap.add_argument("--arm", action="append", choices=sorted(ARMS),
                    help="recipe arm (repeatable); default: std and emb10 for the pilot, required for v2_seeds")
    ap.add_argument("--center-lr", type=float, default=None)
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--tokens-per-param", type=float, default=20.0)
    ap.add_argument("--count", choices=("non_embedding", "total"), default="non_embedding")
    ap.add_argument("--wd-depth", choices=("independent", "coupled"), default="independent")
    ap.add_argument("--gpus", choices=sorted(GPUS), default="a6000")
    ap.add_argument("--embedding-lr", type=float, default=None,
                    help="absolute embedding LR, fixed across the LR sweep (Kosson et al. App. F.2); default: swept")
    ap.add_argument("--tau", type=float, default=None,
                    help="hidden weight decay per depth from tau = 1/(eta lambda T) at the centre LR; default: 0.1")
    ap.add_argument("--stage-name", default=None, help="write under another name (a variant of the design)")
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--resubmit", action="store_true")
    ap.add_argument("--max-parallel", type=int, default=8)
    args = ap.parse_args()
    if args.stage == "summary":
        return summary(args.target)
    if args.stage not in STAGES:
        raise SystemExit(f"unknown stage {args.stage!r}; one of {sorted(STAGES)} or summary")
    arms = args.arm or (["std", "emb10"] if args.stage == "v2_pilot" else None)
    if not arms:
        raise SystemExit("v2_seeds needs --arm (the pilot's choice)")
    precision = GPUS[args.gpus][0]
    runs = design(args.stage, arms, args.center_lr, args.tokens_per_param, args.count, args.wd_depth, precision,
                  args.seeds, args.embedding_lr, args.tau)
    settings = {"design": args.stage, "kind": STAGES[args.stage]["kind"], "time": STAGES[args.stage]["time"],
                "arms": arms, "alphas": list(ALPHAS), "center_lr": args.center_lr,
                "tokens_per_param": args.tokens_per_param, "count": args.count, "wd_depth": args.wd_depth,
                "embedding_lr": args.embedding_lr, "tau": args.tau,
                "precision": precision, "gpus": args.gpus, "vocab_size": VOCAB, "dataset": MANIFEST}
    manifest = write(args.stage_name or args.stage, runs, settings)
    print_plan(manifest, args.gpus)
    if args.submit or args.resubmit:
        submit(manifest, args.gpus, args.max_parallel, args.resubmit)


if __name__ == "__main__":
    main()
