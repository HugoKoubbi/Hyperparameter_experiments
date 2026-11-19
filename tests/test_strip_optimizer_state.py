import copy
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from depthlab import checkpoint as ckpt
from depthlab.train import train

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("strip", ROOT / "cluster" / "strip_optimizer_state.py")
strip = importlib.util.module_from_spec(spec)
spec.loader.exec_module(strip)


def test_strip_keeps_everything_but_the_adam_moments(tiny_cfg, tmp_path):
    run = tmp_path / "run"
    train(copy.deepcopy(tiny_cfg), run)
    target = ckpt.latest_full(run)
    before = ckpt.load(target, "full")
    assert before["optimizer"]["state"], "the tiny run should have Adam moments to remove"

    sizes = strip.strip_checkpoint(target)
    after = ckpt.load(target, "full")  # still a loadable full checkpoint
    assert sizes["after"] < sizes["before"]
    assert after["optimizer"]["state"] == {}
    assert strip._same(after["optimizer"]["param_groups"], before["optimizer"]["param_groups"])
    for key in before:
        if key != "optimizer":
            assert strip._same(after[key], before[key]), key
    assert after["optimizer_state_removed"]["original_bytes"] == sizes["before"]
    assert json.loads((target / "meta.json").read_text())["optimizer_state_removed"] is True
    assert strip.is_stripped(target)
    assert not list(target.glob(".*tmp*"))
    # init snapshot untouched, and a second pass is a no-op
    assert (run / "snapshots" / "init" / "state.pt").exists()
    assert strip.strip_checkpoint(target)["skipped"] == "already stripped"


def test_resume_refuses_a_stripped_checkpoint(tiny_cfg, tmp_path):
    run = tmp_path / "run"
    train(copy.deepcopy(tiny_cfg), run, stop_at_step=5)
    strip.strip_checkpoint(ckpt.latest_full(run))
    with pytest.raises(ValueError, match="Adam state was removed"):
        train(None, run, resume=True)
