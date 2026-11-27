"""cluster/clean_init_snapshots.py: deletes only verified snapshots of finished runs, keeps one reference per stage."""

import json
import sys
from pathlib import Path

import torch

from depthlab.init_state import load_init, snapshot_path
from depthlab.train import train

from conftest import make_cfg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cluster"))
import clean_init_snapshots as cleaner  # noqa: E402


def test_cleaner(tiny_manifest, tmp_path, monkeypatch):
    stage = tmp_path / "runs" / "hp_transfer" / "stage"
    for i in range(3):
        train(make_cfg(tiny_manifest, train={"seed": i}), stage / f"r{i}")
    train(make_cfg(tiny_manifest, train={"seed": 9}), stage / "running")
    (stage / "running" / "status.json").write_text(json.dumps({"status": "running"}))
    before = {d.name: load_init(d)["model"] for d in stage.iterdir()}
    monkeypatch.setattr(cleaner, "ROOT", tmp_path)
    monkeypatch.setattr(cleaner, "LOG", tmp_path / "log.jsonl")
    monkeypatch.setattr(sys, "argv", ["clean", "--dry-run"])
    cleaner.main()
    assert all((snapshot_path(d) / "state.pt").exists() for d in stage.iterdir())  # dry run deletes nothing
    (tmp_path / "log.jsonl").unlink()
    monkeypatch.setattr(sys, "argv", ["clean"])
    cleaner.main()
    kept = {d.name for d in stage.iterdir() if (snapshot_path(d) / "state.pt").exists()}
    assert kept == {"r0", "running"}  # the reference and the unfinished run
    assert (snapshot_path(stage / "r1") / "DELETED.json").exists()
    for d in stage.iterdir():  # every init is still available, identical
        after = load_init(d)["model"]
        assert all(torch.equal(before[d.name][k], after[k]) for k in after)
    log = [json.loads(l) for l in (tmp_path / "log.jsonl").read_text().splitlines()]
    assert {r["run"].split("/")[-1] for r in log if r["deleted"]} == {"r1", "r2"}
