"""Free disk space on the cluster: delete the initialization snapshots of finished runs, after checking that each one
is rebuilt from its config and seed (depthlab.init_state) to within a relative 1e-6.

For every run directory under the campaign trees (runs/seed_transfer/*/*, runs/hp_transfer/*/*, runs/seed_xfer/*/*)
whose status is "completed" and that still has snapshots/init/state.pt:
  1. rebuild the initialization on this machine and compare it tensor by tensor with the snapshot: same names and
     shapes, largest absolute difference, and relative Frobenius difference over all tensors;
  2. if the relative difference is <= TOL: delete snapshots/init/state.pt and write snapshots/init/DELETED.json (what
     was checked, when, and how to rebuild); keep meta.json;
  3. otherwise keep the snapshot and report the run.
The first finished run of every stage directory keeps its snapshot as a reference. Runs still running, pending or
failed are not touched. Every decision goes to results/storage/clean_init_snapshots.jsonl; the run is resumable.

  # Ceremade, CPU, with a depthlab that has depthlab/init_state.py on PYTHONPATH:
  .venv/bin/python cluster/clean_init_snapshots.py --dry-run --per-stage 3   # check a sample, delete nothing
  .venv/bin/python cluster/clean_init_snapshots.py                           # check every run, delete the matching ones
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TREES = ("runs/seed_transfer", "runs/hp_transfer", "runs/seed_xfer")
TOL = 1e-6
LOG = ROOT / "results" / "storage" / "clean_init_snapshots.jsonl"


def compare(saved: dict, rebuilt: dict) -> dict:
    if saved.keys() != rebuilt.keys():
        return {"ok": False, "why": "different tensor names"}
    d2 = n2 = 0.0
    worst = 0.0
    for k, a in saved.items():
        b = rebuilt[k]
        if a.shape != b.shape:
            return {"ok": False, "why": f"shape of {k}"}
        diff = (a.double() - b.double())
        d2 += float(diff.pow(2).sum())
        n2 += float(a.double().pow(2).sum())
        worst = max(worst, float(diff.abs().max()) if diff.numel() else 0.0)
    rel = math.sqrt(d2 / n2) if n2 else 0.0
    return {"ok": rel <= TOL, "rel": rel, "max_abs": worst}


def main() -> None:
    import torch

    from depthlab import checkpoint as ckpt
    from depthlab.init_state import rebuild_init, snapshot_path

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="check only, delete nothing")
    ap.add_argument("--per-stage", type=int, default=0, help="check at most this many runs per stage (0 = all)")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if LOG.exists():
        done = {json.loads(l)["run"] for l in LOG.read_text().splitlines() if l.strip() and json.loads(l).get("deleted")}
    freed = checked = kept_ref = failed = 0
    for tree in TREES:
        for stage in sorted(p for p in (ROOT / tree).glob("*") if p.is_dir()):
            runs = sorted(d for d in stage.iterdir() if (snapshot_path(d) / "state.pt").exists())
            finished = [d for d in runs if (d / "status.json").exists()
                        and json.loads((d / "status.json").read_text()).get("status") == "completed"]
            if not finished:
                continue
            reference, todo = finished[0], finished[1:]
            kept_ref += 1
            if args.per_stage:
                todo = todo[:args.per_stage]
            for d in todo:
                rel_name = str(d.relative_to(ROOT))
                if rel_name in done:
                    continue
                t0 = time.time()
                try:
                    saved = ckpt.load(snapshot_path(d), "weights")["model"]
                    res = compare(saved, rebuild_init(d)["model"])
                except Exception as e:  # noqa: BLE001 - report and keep the snapshot
                    res = {"ok": False, "why": f"{type(e).__name__}: {e}"}
                checked += 1
                size = (snapshot_path(d) / "state.pt").stat().st_size
                rec = {"run": rel_name, "stage": str(stage.relative_to(ROOT)), "bytes": size, **res,
                       "deleted": False, "seconds": round(time.time() - t0, 1)}
                if res["ok"] and not args.dry_run:
                    (snapshot_path(d) / "DELETED.json").write_text(json.dumps({
                        "deleted": time.strftime("%Y-%m-%d %H:%M:%S"), "bytes": size, "rel_diff_rebuild": res["rel"],
                        "max_abs_diff_rebuild": res["max_abs"], "reference_kept": str(reference.relative_to(ROOT)),
                        "rebuild": "depthlab.init_state.load_init(run_dir) (config.json + train.seed, CPU)"}, indent=1))
                    (snapshot_path(d) / "state.pt").unlink()
                    rec["deleted"] = True
                    freed += size
                if not res["ok"]:
                    failed += 1
                with LOG.open("a") as f:
                    f.write(json.dumps(rec) + "\n")
                print(f"{'DEL ' if rec['deleted'] else ('ok  ' if res['ok'] else 'KEEP')} {rel_name}  "
                      f"rel {res.get('rel', float('nan')):.1e}  max {res.get('max_abs', float('nan')):.1e}"
                      + ("" if res["ok"] else f"  ({res.get('why', 'above tolerance')})"), flush=True)
    print(f"\nchecked {checked}, kept as references {kept_ref}, above tolerance or failed {failed}, "
          f"freed {freed / 1e9:.1f} GB{' (dry run: nothing deleted)' if args.dry_run else ''}")


if __name__ == "__main__":
    main()  # depthlab from PYTHONPATH or the installed package (on Ceremade: the copy that has init_state.py)
