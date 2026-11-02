"""Learning-rate sweep: one config and one run per (base config, learning rate).

Run ON THE CLUSTER from the project root, with the project environment:

  .venv/bin/python cluster/submit_lr_sweep.py --name gate_lr \
      --configs configs/fineweb_2b_completep.json configs/fineweb_2b_gated_completep.json \
      --lrs 1e-4 3e-4 1e-3 3e-3 --tokens 200000000        # dry run: write and validate the configs
  ... same arguments ... --submit [--jobs 2]             # then submit one job chain per run

Configs go to configs/sweeps/<name>/<stem>_lr<lr>.json, runs to runs/sweeps/<name>/<stem>_lr<lr>.
`--tokens` shortens every run (rounded down to whole optimizer steps) and keeps the base config's
warmup fraction, so each run has a complete warmup + decay schedule. `--set section.key=value`
applies to every run. The W&B name gets a `-lr<lr>` suffix. Submission goes through
cluster/submit_chain.sh, so the CLUSTER_* / SBATCH_EXCLUDE variables apply (docs/USER_GUIDE.md 6.4).
A run whose directory already exists is skipped; an existing sweep config that differs is an error.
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
from depthlab.config import apply_overrides, from_dict, validate  # noqa: E402


def sweep_config(base: dict, lr: float, tokens: int | None, overrides: list[str]) -> dict:
    raw = apply_overrides(base, overrides)
    raw["optim"]["lr"] = lr
    if tokens is not None:
        cfg = from_dict(copy.deepcopy(raw))
        validate(cfg)
        steps = tokens // cfg.global_batch_tokens
        if steps < 1:
            raise SystemExit(f"--tokens {tokens} is less than one global batch ({cfg.global_batch_tokens} tokens)")
        new_tokens = steps * cfg.global_batch_tokens
        raw["optim"]["warmup_tokens"] = round(cfg.optim.warmup_tokens * new_tokens / cfg.train.train_tokens)
        raw["train"]["train_tokens"] = new_tokens
    name = raw.setdefault("logging", {}).get("name")
    raw["logging"]["name"] = f"{name}-lr{lr:g}" if name else None
    validate(from_dict(copy.deepcopy(raw)))  # fail here, not in the queued job
    return raw


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--name", required=True, help="sweep name: configs/sweeps/<name>, runs/sweeps/<name>")
    parser.add_argument("--configs", type=Path, nargs="+", required=True)
    parser.add_argument("--lrs", type=float, nargs="+", required=True, help="optim.lr values (eta_base)")
    parser.add_argument("--tokens", type=int, default=None, help="train tokens per run (default: the base config's)")
    parser.add_argument("--set", action="append", default=[], metavar="section.key=value")
    parser.add_argument("--jobs", type=int, default=1, help="chained jobs per run (submit_chain.sh N_JOBS)")
    parser.add_argument("--submit", action="store_true", help="submit; without it, only write and validate configs")
    args = parser.parse_args(argv)

    config_dir, run_root = ROOT / "configs" / "sweeps" / args.name, Path("runs") / "sweeps" / args.name
    config_dir.mkdir(parents=True, exist_ok=True)
    for base_path in args.configs:
        base = json.loads(base_path.read_text())
        for lr in args.lrs:
            raw = sweep_config(base, lr, args.tokens, args.set)
            stem = f"{base_path.stem}_lr{lr:g}"
            path = config_dir / f"{stem}.json"
            text = json.dumps(raw, indent=2) + "\n"
            if path.exists() and path.read_text() != text:
                raise SystemExit(f"{path} exists with different content; use a new --name or delete it")
            path.write_text(text)
            run_dir = run_root / stem
            rel = path.relative_to(ROOT)
            print(f"{rel}  lr={lr:g}  train_tokens={raw['train']['train_tokens']:,}  warmup={raw['optim']['warmup_tokens']:,}"
                  f"  -> {run_dir}", flush=True)
            if not args.submit:
                continue
            if (ROOT / run_dir).exists():
                print(f"  {run_dir} exists; skipped (resume it with cluster/submit_depth.sh --resume)", flush=True)
                continue
            subprocess.run(["bash", "cluster/submit_chain.sh", str(rel), str(run_dir), str(args.jobs)], cwd=ROOT, check=True)
    if not args.submit:
        print("dry run: configs written and validated; add --submit to queue them")


if __name__ == "__main__":
    main()
