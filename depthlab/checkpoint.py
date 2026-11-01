"""Full restart checkpoints and weight-only snapshots, published atomically.

A checkpoint directory is written under a temporary name, flushed, then renamed;
`latest.json` is replaced afterwards. A partial write is never visible as latest.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
from pathlib import Path

import numpy as np
import torch

SCHEMA_VERSION = 1
PACKAGE_DIR = Path(__file__).resolve().parent


def code_identity() -> dict:
    h = hashlib.sha256()
    for path in sorted(PACKAGE_DIR.rglob("*.py")):
        h.update(path.relative_to(PACKAGE_DIR).as_posix().encode())
        h.update(path.read_bytes())
    ident = {"package_sha256": h.hexdigest(), "git_commit": None, "git_dirty_sha256": None}
    try:
        run = lambda *a: subprocess.run(["git", *a], cwd=PACKAGE_DIR, capture_output=True, text=True, check=True).stdout
        ident["git_commit"] = run("rev-parse", "HEAD").strip()
        ident["git_dirty_sha256"] = hashlib.sha256(run("diff", "HEAD").encode()).hexdigest()
    except (OSError, subprocess.CalledProcessError):
        pass
    return ident


def environment() -> dict:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "cuda": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
    }


def capture_rng() -> dict:
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_rng(state: dict) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if state["torch_cuda"] is not None:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def _fsync_dir(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish(final_dir: Path, payload: dict, meta: dict) -> None:
    if final_dir.exists():
        raise FileExistsError(f"refusing to overwrite {final_dir}")
    tmp = final_dir.with_name(f".{final_dir.name}.tmp-{os.getpid()}")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    with open(tmp / "state.pt", "wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    (tmp / "meta.json").write_text(json.dumps(meta, indent=2))
    _fsync_dir(tmp)
    os.replace(tmp, final_dir)
    _fsync_dir(final_dir.parent)


def _write_json_atomic(path: Path, obj: dict) -> None:
    tmp = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2))
    with open(tmp, "rb+") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_full(run_dir: Path, payload: dict, keep: int) -> Path:
    """Publish a full restart state at an optimizer-step boundary and rotate older ones."""
    step = payload["step"]
    ckpt_dir = run_dir / "checkpoints" / f"step_{step:08d}"
    payload = {"schema_version": SCHEMA_VERSION, "kind": "full", **payload}
    meta = {k: payload[k] for k in ("schema_version", "kind", "run_id", "parent", "step", "tokens", "data_cursor", "config_hash")}
    _publish(ckpt_dir, payload, meta)
    _write_json_atomic(run_dir / "latest.json", {"step": step, "path": str(ckpt_dir.relative_to(run_dir))})
    full = sorted(p for p in (run_dir / "checkpoints").glob("step_*") if p.is_dir())
    for old in full[:-keep]:
        shutil.rmtree(old)
    return ckpt_dir


def save_weights(run_dir: Path, name: str, model: torch.nn.Module, meta: dict) -> Path:
    """Weight-only analysis snapshot (e.g. initialization); not a restart state."""
    path = run_dir / "snapshots" / name
    payload = {"schema_version": SCHEMA_VERSION, "kind": "weights", "model": model.state_dict(), **meta}
    _publish(path, payload, {"schema_version": SCHEMA_VERSION, "kind": "weights", **meta})
    return path


def load(path: Path, kind: str) -> dict:
    payload = torch.load(path / "state.pt", map_location="cpu", weights_only=False)
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"{path}: schema {payload.get('schema_version')} != {SCHEMA_VERSION}")
    if payload.get("kind") != kind:
        raise ValueError(f"{path}: expected a {kind!r} checkpoint, found {payload.get('kind')!r}")
    return payload


def latest_full(run_dir: Path) -> Path:
    pointer = json.loads((run_dir / "latest.json").read_text())
    return run_dir / pointer["path"]
