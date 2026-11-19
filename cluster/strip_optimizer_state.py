"""Free disk space: remove the Adam moments from the final checkpoint of finished seed-transfer runs.

A full checkpoint (checkpoints/step_*/state.pt) holds the weights, the AdamW state (exp_avg and exp_avg_sq for
every parameter: two tensors of the parameter's shape, 2/3 of the file) and small metadata. A finished run is never
resumed, and the analyses read the weights; the one analysis that reads the Adam state (cluster/theory_checks.py,
sqrt(v_hat) against eps and the last update) must have run first, so by default a run is only stripped when its
theory-check JSON exists.

What is changed, per run (atomically: written next to the file, verified, then renamed over it):
  state.pt   "optimizer" keeps its param_groups (LR, eps, weight decay, tensor names) and loses its per-tensor state;
             a key "optimizer_state_removed" records when, why and the original size. Every other key (model weights,
             config, RNG, data cursor, code identity) is copied unchanged and checked bitwise after the write.
  meta.json  gains "optimizer_state_removed": true.
Not touched: snapshots/ (initial weights), metrics.jsonl, status.json, configs. Runs that are not completed are
skipped. train.py refuses to resume from a stripped checkpoint.

  .venv/bin/python cluster/strip_optimizer_state.py --dry-run              # what would be done, sizes
  .venv/bin/python cluster/strip_optimizer_state.py --stage stage_a --limit 3
  .venv/bin/python cluster/strip_optimizer_state.py                        # every stage
Log: logs/strip_optimizer_state.jsonl (one line per stripped run).
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from depthlab import checkpoint as ckpt  # noqa: E402

RUNS = ROOT / "runs" / "seed_transfer"
CHECKS = ROOT / "results" / "seed_transfer" / "theory_checks"
LOG = ROOT / "logs" / "strip_optimizer_state.jsonl"
REASON = "disk space: finished run, Adam moments not needed for analysis (theory checks already recorded them)"


def _same(a, b) -> bool:
    if torch.is_tensor(a) or torch.is_tensor(b):
        return torch.is_tensor(a) and torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):  # RNG states
        return isinstance(a, np.ndarray) and isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def is_stripped(ckpt_dir: Path) -> bool:
    meta = json.loads((ckpt_dir / "meta.json").read_text())
    return bool(meta.get("optimizer_state_removed"))


def strip_checkpoint(ckpt_dir: Path) -> dict:
    """Remove the per-tensor Adam state from one full checkpoint, in place and atomically. Returns sizes."""
    path = ckpt_dir / "state.pt"
    before = path.stat().st_size
    old = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    if old.get("schema_version") != ckpt.SCHEMA_VERSION or old.get("kind") != "full":
        raise ValueError(f"{ckpt_dir}: not a full checkpoint of schema {ckpt.SCHEMA_VERSION}")
    if old.get("optimizer_state_removed"):
        return {"before": before, "after": before, "skipped": "already stripped"}
    opt = old["optimizer"]
    new = {k: v for k, v in old.items() if k != "optimizer"}
    new["optimizer"] = {"state": {}, "param_groups": opt["param_groups"]}
    new["optimizer_state_removed"] = {"date": datetime.date.today().isoformat(), "reason": REASON,
                                      "original_bytes": before,
                                      "tensors_removed": sum(len(s) for s in opt["state"].values())}
    tmp = ckpt_dir / f".state.pt.tmp-{os.getpid()}"
    with open(tmp, "wb") as f:
        torch.save(new, f)
        f.flush()
        os.fsync(f.fileno())
    check = torch.load(tmp, map_location="cpu", weights_only=False, mmap=True)
    kept = [k for k in old if k != "optimizer"]
    if not all(_same(check[k], old[k]) for k in kept) or not _same(check["optimizer"]["param_groups"], opt["param_groups"]):
        tmp.unlink()
        raise RuntimeError(f"{ckpt_dir}: verification of the rewritten checkpoint failed; original kept")
    del check, old
    os.replace(tmp, path)
    meta_path = ckpt_dir / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["optimizer_state_removed"] = True
    tmp_meta = ckpt_dir / f".meta.json.tmp-{os.getpid()}"
    tmp_meta.write_text(json.dumps(meta, indent=2))
    os.replace(tmp_meta, meta_path)
    fd = os.open(ckpt_dir, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    return {"before": before, "after": path.stat().st_size}


def candidates(stage: str, require_checks: bool):
    """(name, run_dir, reason-to-skip or None) for every manifest entry of a stage."""
    manifest = ROOT / "configs" / "seed_transfer" / stage / "manifest.json"
    if not manifest.exists():
        return
    for e in json.loads(manifest.read_text())["runs"]:
        run_dir = ROOT / e["run_dir"]
        status = run_dir / "status.json"
        if not status.exists() or json.loads(status.read_text()).get("status") != "completed":
            yield e["name"], run_dir, "not completed"
        elif not (run_dir / "latest.json").exists():
            yield e["name"], run_dir, "no checkpoint"
        elif require_checks and not (CHECKS / stage / f"{e['name']}.json").exists():
            yield e["name"], run_dir, "no theory-check JSON yet"
        else:
            yield e["name"], run_dir, None


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", action="append", help="stage(s) to process (default: every stage under runs/seed_transfer)")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--limit", type=int, default=None, help="at most this many runs (first tests)")
    p.add_argument("--no-require-theory-checks", action="store_true",
                   help="strip even when the run's theory-check JSON is missing (its Adam statistics are then lost)")
    args = p.parse_args()
    stages = args.stage or sorted(d.name for d in RUNS.iterdir() if d.is_dir() and not d.name.startswith("_"))
    done = freed = 0
    LOG.parent.mkdir(parents=True, exist_ok=True)
    for stage in stages:
        counts = {}
        for name, run_dir, skip in candidates(stage, not args.no_require_theory_checks):
            ckpt_dir = ckpt.latest_full(run_dir) if skip is None else None
            if skip is None and is_stripped(ckpt_dir):
                skip = "already stripped"
            if skip is not None:
                counts[skip] = counts.get(skip, 0) + 1
                continue
            if args.limit is not None and done >= args.limit:
                counts["over --limit"] = counts.get("over --limit", 0) + 1
                continue
            if args.dry_run:
                size = (ckpt_dir / "state.pt").stat().st_size
                counts["would strip"] = counts.get("would strip", 0) + 1
                freed += size * 2 // 3  # estimate: the moments are 2/3 of the file
                done += 1
                continue
            sizes = strip_checkpoint(ckpt_dir)
            freed += sizes["before"] - sizes["after"]
            done += 1
            counts["stripped"] = counts.get("stripped", 0) + 1
            with open(LOG, "a") as f:
                f.write(json.dumps({"stage": stage, "run": name, "checkpoint": str(ckpt_dir.relative_to(ROOT)),
                                    **sizes, "time": datetime.datetime.now().isoformat(timespec="seconds")}) + "\n")
        print(f"{stage:22s} {counts}", flush=True)
    print(f"{'would free (estimate)' if args.dry_run else 'freed'}: {freed / 2**30:.1f} GiB over {done} runs")


if __name__ == "__main__":
    main()
