"""depthlab.monitor: per-module statistics are logging only (training bitwise unchanged), and survive a resume."""

import copy
import json

from depthlab.config import config_hash, from_dict, to_dict, validate
from depthlab.monitor import group_of
from depthlab.train import train

from conftest import make_cfg


def records(run_dir, event):
    return [r for r in map(json.loads, (run_dir / "metrics.jsonl").read_text().splitlines()) if r.get("event") == event]


def test_groups():
    assert group_of("blocks.3.attn.w_qkv") == ("attn_qkv", 3)
    assert group_of("blocks.0.mlp.w_down") == ("mlp_out", 0)
    assert group_of("embedding.weight") == ("embedding", None)
    assert group_of("blocks.1.attn_norm.weight") == ("block_norm", None)


def test_monitor_is_logging_only(tiny_manifest, tmp_path):
    off = make_cfg(tiny_manifest)
    on = make_cfg(tiny_manifest, train={"log_module_stats": 2})
    assert config_hash(off) == config_hash(make_cfg(tiny_manifest, train={"log_module_stats": 0}))  # old hashes kept
    train(off, tmp_path / "off")
    train(on, tmp_path / "on")
    assert [(r["step"], r["loss"]) for r in records(tmp_path / "off", "train")] == \
           [(r["step"], r["loss"]) for r in records(tmp_path / "on", "train")]
    assert [r["val_loss"] for r in records(tmp_path / "off", "eval")] == [r["val_loss"] for r in records(tmp_path / "on", "eval")]
    mon = records(tmp_path / "on", "monitor")
    assert [r["step"] for r in mon] == [2, 4, 6, 8, 10]
    r = mon[-1]
    for g in ("embedding", "readout", "attn_qkv", "attn_out", "mlp_in", "mlp_out", "hidden"):
        assert r[f"mon/{g}/grad_norm"] > 0 and r[f"mon/{g}/upd_ratio"] > 0 and r[f"mon/{g}/disp_init"] > 0
    assert "mon/mlp_out/upd_ratio_first" in r and "mon/mlp_out/upd_ratio_last" in r
    assert mon[0]["mon/hidden/disp_init"] < mon[-1]["mon/hidden/disp_init"]  # moves away from the init


def test_monitor_resume(tiny_manifest, tmp_path):
    cfg = make_cfg(tiny_manifest, train={"log_module_stats": 2})
    train(copy.deepcopy(cfg), tmp_path / "a")
    train(copy.deepcopy(cfg), tmp_path / "b", stop_at_step=4)
    train(None, tmp_path / "b", resume=True)
    a, b = records(tmp_path / "a", "monitor"), records(tmp_path / "b", "monitor")
    assert [r["step"] for r in a] == [r["step"] for r in b]
    # after the resume the distance from the init is still measured from the saved initialization
    assert abs(a[-1]["mon/hidden/disp_init"] - b[-1]["mon/hidden/disp_init"]) < 1e-6


def test_attention_logit_stats():
    import math

    import torch

    from depthlab.model import attention_logit_stats

    q = torch.zeros(1, 2, 4, 8)
    k = torch.zeros(1, 2, 4, 8)
    st = attention_logit_stats(q, k, 0.125)
    assert torch.allclose(st[:, 0], torch.zeros(2)) and torch.allclose(st[:, 1], torch.zeros(2))
    # uniform attention: query t attends to t + 1 positions, entropy log(t + 1), mean over t = 1..3
    assert math.isclose(st[0, 2].item(), (math.log(2) + math.log(3) + math.log(4)) / 3, rel_tol=1e-5)
    q[0, 0, 3, 0], k[0, 0, 0, 0] = 10.0, 10.0  # one large causal logit in head 0: 100 * 0.125
    assert math.isclose(attention_logit_stats(q, k, 0.125)[0, 0].item(), 12.5, rel_tol=1e-6)


def test_eval_logs_attention_logits(tiny_manifest, tmp_path):
    train(make_cfg(tiny_manifest), tmp_path / "r")
    ev = records(tmp_path / "r", "eval")[-1]
    assert ev["attn_logit_max"] > 0 and 0 < ev["attn_entropy"] < 5
    assert ev["out_logit_max"] > 0 and ev["out_logsumexp_sq"] >= ev["out_logsumexp"] ** 2 - 1e-9
    assert any(k.startswith("attn_logit_max/block") for k in ev)
