"""A run's initialization: its saved snapshot, or rebuilt from its configuration and seed.

The initialization is a pure function of the configuration: `train.build` seeds torch with `train.seed` and draws every
tensor on the CPU, in name order, before anything else consumes randomness. So `snapshots/init` can be deleted to save
space (cluster/clean_init_snapshots.py) and rebuilt here when an analysis needs it.

Exactness: on the same machine the rebuild is bitwise equal to the snapshot. On another CPU type the random draws can
differ in the last bits (measured on Ceremade, 51 runs over every stage: at most 5e-8 absolute on weights of size
about 0.02, i.e. below 1e-6 relative), which no analysis of the campaign can see. cluster/clean_init_snapshots.py deletes
a snapshot only after checking its rebuild against it on the cluster.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch

from . import checkpoint as ckpt
from .config import config_hash, from_dict, validate


def snapshot_path(run_dir: Path) -> Path:
    return Path(run_dir) / "snapshots" / "init"


def rebuild_init(run_dir: Path) -> dict:
    """The initial weights rebuilt from run_dir/config.json, as a weights payload (same keys as a snapshot)."""
    from .train import build  # late import: train imports this package's checkpoint module

    raw = json.loads((Path(run_dir) / "config.json").read_text())
    cfg = from_dict(raw.get("config", raw))
    validate(cfg)
    rng = torch.get_rng_state()
    try:
        model, _, _ = build(cfg, "cpu")
    finally:
        torch.set_rng_state(rng)  # leave the caller's RNG as it was
    return {"schema_version": ckpt.SCHEMA_VERSION, "kind": "weights", "model": model.state_dict(), "step": 0,
            "run_id": raw.get("run_id"), "config_hash": raw.get("config_hash") or config_hash(cfg), "rebuilt": True}


def load_init(run_dir: Path) -> dict:
    """The initialization payload: the snapshot when it exists, else the rebuild."""
    path = snapshot_path(run_dir)
    if (path / "state.pt").exists():
        return ckpt.load(path, "weights")
    return rebuild_init(run_dir)
