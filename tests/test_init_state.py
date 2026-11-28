"""depthlab.init_state: a deleted initialization snapshot is rebuilt from the run's config and seed."""

import shutil

import torch

from depthlab import checkpoint as ckpt
from depthlab.init_state import load_init, rebuild_init, snapshot_path
from depthlab.probe import probe_report
from depthlab.train import train

from conftest import make_cfg


def test_rebuild_matches_the_snapshot(tiny_manifest, tmp_path):
    run = tmp_path / "r"
    train(make_cfg(tiny_manifest, model={"depth": 3}), run)
    saved = ckpt.load(snapshot_path(run), "weights")
    torch.manual_seed(123)
    before = torch.get_rng_state()
    rebuilt = rebuild_init(run)
    assert torch.equal(torch.get_rng_state(), before)  # the caller's RNG is left alone
    assert saved["model"].keys() == rebuilt["model"].keys()
    assert all(torch.equal(saved["model"][k], rebuilt["model"][k]) for k in saved["model"])  # same machine: bitwise
    assert rebuilt["config_hash"] == saved["config_hash"] and rebuilt["rebuilt"]


def test_analyses_work_without_the_snapshot(tiny_manifest, tmp_path):
    run = tmp_path / "r"
    train(make_cfg(tiny_manifest), run)
    with_snapshot = probe_report(run)
    shutil.rmtree(snapshot_path(run))
    assert load_init(run).get("rebuilt")
    without = probe_report(run)
    assert [p["drift_rms"] for p in with_snapshot["parameters"]] == [p["drift_rms"] for p in without["parameters"]]
