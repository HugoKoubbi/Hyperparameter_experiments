"""Does a larger batch reduce the random walk of the weights, and does that depend on depth? (recipe 2, seed 0)

Question (user, 26 Nov.): grow the batch with depth, since the per-block gradient shrinks with depth (x m_L^-alpha),
to reduce the variance of the updates. Prediction (displacement report, Section on the batch): the branch factor
multiplies the gradient's mean and its noise alike, so the per-coordinate signal-to-noise ratio r = r_1 sqrt(B) does
not depend on depth (gamma = 0 in r_1 ~ L^-gamma); at a fixed token budget the coherent / noise ratio of the
displacement is r_1 sqrt(D), whatever B; a larger batch only changes the walk once r ~ 0.3 (rms U 0.35 instead of
0.226). If r_1 does fall with depth, the rule is B ~ L^(2 gamma) at a fixed number of steps.

Stage batch_depth: A6000 (clust12, bf16 + compile), 49.8M tokens (half the recipe), eta_base = 1e-2, depths 8, 16, 32,
64, both alphas. Arms:
  b1      batch 64 x 512 = 32,768 tokens (the recipe)
  b4fix   batch x4, nothing else                   } the batch ladder at a fixed LR: rms U against B gives r(B),
  b16fix  batch x16, nothing else (95 steps)       } per depth and alpha (gamma), and where Adam leaves the noise
  b4sde   batch x4 with Complete^(d)P's SDE rule (alpha 1/2 only; at x16 the rule makes beta1 negative): eta and
          lambda x2, eps / 2, beta1 0.6, beta2 0.8. Predicted: displacement as b1, rms U ~0.46 (pure noise at beta1 0.6).
Adam's moments are kept at every checkpoint (5 per run) and the gradient-noise scale is logged (train.log_grad_noise).
Measured by cluster/wd_shrinkage.py --measure (every checkpoint of runs/hp_transfer/batch_*).

  .venv/bin/python cluster/batch_probe.py            # write configs, manifest, tsv, cost
  .venv/bin/python cluster/batch_probe.py --submit   # on the cluster
  .venv/bin/python cluster/batch_probe.py --clean    # after cluster/wd_shrinkage.py --measure: free the checkpoints
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "cluster"))
import hp_transfer as hx  # noqa: E402
from depthlab.compute import flops_per_token  # noqa: E402
from depthlab.config import config_hash, from_dict, validate  # noqa: E402

STAGE = "batch_depth"
CONFIGS = ROOT / "configs" / "hp_transfer" / STAGE
RUNS = Path("runs") / "hp_transfer" / STAGE
LR, SEED, DEPTHS = 1e-2, 0, (8, 16, 32, 64)
SEQS = {"b1": hx.GLOBAL_SEQUENCES, "b4fix": 4 * hx.GLOBAL_SEQUENCES, "b16fix": 16 * hx.GLOBAL_SEQUENCES,
        "b4sde": 4 * hx.GLOBAL_SEQUENCES}  # sequences per step
ARMS = {0.5: ("b1", "b4fix", "b16fix", "b4sde"), 1.0: ("b1", "b4fix", "b16fix")}
BIG = max(SEQS.values())
TOKENS = 50_000_000 // (BIG * hx.CONTEXT) * BIG * hx.CONTEXT  # 95 steps of the largest batch = 49,807,360
GPU = "a6000"
TIME = "0-01:30:00"


def config(alpha: float, arm: str, depth: int) -> dict:
    name = f"{GPU}_a{alpha:g}_L{depth}_s{SEED}_{arm}"
    raw = hx.make_config(name, GPU, alpha, depth, LR, SEED)
    raw["logging"]["name"] = f"{STAGE}-{name}"
    seqs = SEQS[arm]
    mb = min(raw["data"]["microbatch_sequences"], hx.GLOBAL_SEQUENCES // 2)  # >= 2 microbatches: gradient noise
    raw["data"]["microbatch_sequences"] = mb
    steps = TOKENS // (seqs * hx.CONTEXT)
    raw["data"]["accumulation_steps"] = seqs // mb
    raw["optim"]["warmup_tokens"] = TOKENS // 10
    raw["train"].update(train_tokens=TOKENS, checkpoint_interval_steps=max(1, steps // 4), keep_full_checkpoints=5,
                        final_optimizer_state=True, log_grad_noise=True, eval_interval_steps=max(1, steps // 5))
    if arm == "b4sde":
        raw["param"].update(base_batch_tokens=hx.GLOBAL_SEQUENCES * hx.CONTEXT, base_train_tokens=TOKENS)
    cfg = from_dict(copy.deepcopy(raw))
    validate(cfg)
    return {"name": name, "arm": arm, "alpha": alpha, "depth": depth, "raw": raw, "steps": steps, "microbatch": mb,
            "train_flops": flops_per_token(cfg)["train"] * cfg.train.train_tokens, "hash": config_hash(cfg)}


def write() -> dict:
    CONFIGS.mkdir(parents=True, exist_ok=True)
    runs, lines = [], []
    for alpha, arms in ARMS.items():  # alpha 1/2 first, shallow to deep: the first answers come first
        for depth in DEPTHS:
            for arm in arms:
                r = config(alpha, arm, depth)
                path = CONFIGS / f"{r['name']}.json"
                path.write_text(json.dumps(r["raw"], indent=1) + "\n")
                run_dir = RUNS / r["name"]
                runs.append({k: r[k] for k in ("name", "arm", "alpha", "depth", "steps", "microbatch", "train_flops")}
                            | {"lr": LR, "seed": SEED, "gpu": GPU, "config": str(path.relative_to(ROOT)),
                               "run_dir": str(run_dir), "config_hash": r["hash"]})
                lines.append(f"{path.relative_to(ROOT)}\t{run_dir}")
    manifest = {"stage": STAGE, "tokens": TOKENS, "runs": runs}
    (CONFIGS / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    (CONFIGS / "runs.tsv").write_text("\n".join(lines) + "\n")
    tf = hx.ALL_CLASSES[GPU]["tflops"]
    for r in runs:
        print(f"{r['name']:30s} steps {r['steps']:5d} mb {r['microbatch']:3d} {r['train_flops'] / tf / 1e12 / 60:5.1f} min")
    print(f"{len(runs)} runs, {sum(r['train_flops'] for r in runs) / tf / 1e12 / 3600:.1f} A6000-h at {tf} TFLOP/s "
          "(plus about 2 min of compilation and evaluation per run)")
    return manifest


def clean(manifest: dict) -> None:
    """Delete the intermediate checkpoints (Adam moments, ~170 GB in all) of completed runs once every one of them has
    a record in results/wd_shrinkage/measure_*.jsonl; the final checkpoint stays."""
    import shutil

    done = set()
    for f in (ROOT / "results" / "wd_shrinkage").glob("measure_*.jsonl"):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            done.add((r["run_dir"], r["K"]))
    freed = 0
    for r in manifest["runs"]:
        d = ROOT / r["run_dir"]
        status = json.loads((d / "status.json").read_text())["status"] if (d / "status.json").exists() else None
        if status != "completed":
            continue
        ckpts = sorted((int(c.name.split("_")[1]), c) for c in (d / "checkpoints").glob("step_*"))
        if not all((r["run_dir"], k) in done for k, _ in ckpts):
            print(f"keep {r['name']}: not every checkpoint measured", flush=True)
            continue
        for k, c in ckpts[:-1]:
            freed += sum(f.stat().st_size for f in c.rglob("*") if f.is_file())
            shutil.rmtree(c)
    print(f"freed {freed / 1e9:.1f} GB", flush=True)


def submit(manifest: dict) -> None:
    existing = [r["run_dir"] for r in manifest["runs"] if (ROOT / r["run_dir"]).exists()]
    if existing:
        raise SystemExit(f"{len(existing)} run directories exist (e.g. {existing[0]})")
    (ROOT / "logs" / "cluster").mkdir(parents=True, exist_ok=True)
    cmd = ["sbatch", f"--job-name={STAGE}", "--partition=gpu", "--cpus-per-task=4", f"--time={TIME}", "--gres=gpu:1",
           *hx.ALL_CLASSES[GPU]["select"], f"--array=0-{len(manifest['runs']) - 1}%1", "--signal=B:USR1@300",
           "--output=logs/cluster/%x.%A_%a.out",
           f"--export=ALL,CAMPAIGN_RUNS={(CONFIGS / 'runs.tsv').relative_to(ROOT)}",
           "cluster/sbatch/seed_transfer_array.sbatch"]
    print(" ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--submit", action="store_true")
    ap.add_argument("--clean", action="store_true", help="delete measured intermediate checkpoints")
    a = ap.parse_args()
    if a.clean:
        clean(json.loads((CONFIGS / "manifest.json").read_text()))
    else:
        m = write()
        if a.submit:
            submit(m)
