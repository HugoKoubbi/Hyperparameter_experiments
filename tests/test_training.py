import copy
import json
import shutil

import pytest
import torch

from depthlab import checkpoint as ckpt
from depthlab.config import from_dict, validate
from depthlab.model import lm_loss
from depthlab.probe import probe_report
from depthlab.train import build, train

from conftest import make_cfg


def test_bpe_manifest_can_feed_training(tiny_bpe_manifest):
    manifest = json.loads(tiny_bpe_manifest.read_text())
    assert manifest["tokenizer"]["type"] == "bpe"
    assert manifest["tokenizer"]["vocab_size"] == manifest["tokenizer"]["vocab_size"]
    assert (tiny_bpe_manifest.parent / manifest["tokenizer"]["file"]).is_file()
    assert manifest["dtype"] == "uint32"


def records(run_dir, event):
    return [r for r in map(json.loads, (run_dir / "metrics.jsonl").read_text().splitlines()) if r["event"] == event]


def final_weights(run_dir):
    return ckpt.load(ckpt.latest_full(run_dir), "full")["model"]


def assert_same_weights(a, b):
    assert a.keys() == b.keys()
    for k in a:
        assert torch.equal(a[k], b[k]), k


def test_resume_matches_uninterrupted(tiny_cfg, tmp_path):
    full = train(copy.deepcopy(tiny_cfg), tmp_path / "a")
    stopped = train(copy.deepcopy(tiny_cfg), tmp_path / "b", stop_at_step=5)
    assert stopped["step"] == 5 and json.loads((tmp_path / "b" / "status.json").read_text())["status"] == "stopped"
    resumed = train(None, tmp_path / "b", resume=True)

    assert {k: v for k, v in full.items() if k != "run_id"} == {k: v for k, v in resumed.items() if k != "run_id"}
    for key in ("loss", "grad_norm", "lr_scale", "tokens"):
        assert [r[key] for r in records(tmp_path / "a", "train")] == [r[key] for r in records(tmp_path / "b", "train")]
    assert [r["val_loss"] for r in records(tmp_path / "a", "eval")] == [r["val_loss"] for r in records(tmp_path / "b", "eval")]
    assert_same_weights(final_weights(tmp_path / "a"), final_weights(tmp_path / "b"))


def test_evaluation_does_not_perturb_training(tiny_manifest, tmp_path):
    frequent = make_cfg(tiny_manifest, train={"eval_interval_steps": 1})
    rare = make_cfg(tiny_manifest, train={"eval_interval_steps": 1000})
    train(frequent, tmp_path / "frequent")
    train(rare, tmp_path / "rare")
    assert [r["loss"] for r in records(tmp_path / "frequent", "train")] == [r["loss"] for r in records(tmp_path / "rare", "train")]
    assert_same_weights(final_weights(tmp_path / "frequent"), final_weights(tmp_path / "rare"))


def test_accumulation_matches_full_batch(tiny_manifest, tmp_path):
    whole = make_cfg(tiny_manifest, data={"microbatch_sequences": 4, "accumulation_steps": 1}, train={"train_tokens": 3 * 128})
    split = make_cfg(tiny_manifest, data={"microbatch_sequences": 2, "accumulation_steps": 2}, train={"train_tokens": 3 * 128})
    train(whole, tmp_path / "whole")
    train(split, tmp_path / "split")
    a, b = final_weights(tmp_path / "whole"), final_weights(tmp_path / "split")
    for k in a:
        torch.testing.assert_close(a[k], b[k], rtol=1e-5, atol=1e-6)


def test_overfits_a_tiny_batch(tiny_cfg):
    model, _, opt = build(tiny_cfg, "cpu")
    idx = torch.randint(0, 257, (2, 33), generator=torch.Generator().manual_seed(0))
    for group in opt.param_groups:
        group["lr"] = 1e-2 * group["lr_mult"]
    for _ in range(150):
        loss = lm_loss(model(idx[:, :-1]), idx[:, 1:])
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    assert loss.item() < 0.1


def test_partial_save_is_ignored_and_mismatch_refused(tiny_cfg, tmp_path):
    run = tmp_path / "run"
    train(copy.deepcopy(tiny_cfg), run, stop_at_step=4)
    # A crashed save leaves a temporary directory behind; it must never be picked up.
    (run / "checkpoints" / ".step_00000008.tmp-123").mkdir()
    assert ckpt.latest_full(run).name == "step_00000004"

    path = ckpt.latest_full(run) / "state.pt"
    payload = torch.load(path, weights_only=False)
    payload["config"]["optim"]["lr"] *= 2  # silent config drift
    torch.save(payload, path)
    with pytest.raises(ValueError, match="hash"):
        train(None, run, resume=True)


def test_probe_report_runs_offline(tiny_cfg, tmp_path):
    train(copy.deepcopy(tiny_cfg), tmp_path / "run")
    report = probe_report(tmp_path / "run")
    names = {a["name"] for a in report["activations"]}
    assert {"block0.attn.q", "block1.mlp.gate", "block1.mlp_branch_scaled", "logits"} <= names
    emb = next(p for p in report["parameters"] if p["name"] == "embedding.weight")
    assert emb["drift_rms"] > 0
    sinks = report["attention_sinks"]
    assert [s["block"] for s in sinks] == [0, 1] and not any(s["name"].endswith("attn_sink") for s in report["activations"])
    assert all(0 < s["target"] < 1 and len(s["target_per_head"]) == tiny_cfg.model.n_heads for s in sinks)
    # every eval logs the same statistic for the live model; the last one is the probed checkpoint
    last = records(tmp_path / "run", "eval")[-1]
    assert {"attn_sink", "attn_sink/block0", "attn_sink/block1"} <= last.keys()
    assert last["attn_sink/block1"] == pytest.approx(sinks[1]["target"], rel=1e-6)


def test_probe_places_looped_blocks_in_the_unrolled_stack(tiny_manifest, tmp_path):
    train(make_cfg(tiny_manifest, model={"depth": 2, "loop_count": 2}), tmp_path / "run")
    acts = {a["name"]: a for a in probe_report(tmp_path / "run")["activations"]}
    assert acts["loop0.block0.resid_in"]["relative_depth"] == 0.0
    assert acts["loop1.block0.resid_in"]["relative_depth"] == 2 / 3
    assert acts["loop1.block1.resid_in"]["relative_depth"] == 1.0
    assert (acts["loop1.block0.attn.q"]["loop"], acts["loop1.block0.attn.q"]["block"]) == (1, 0)


def test_gated_run_resumes_and_probes_its_gates(tiny_manifest, tmp_path):
    cfg = make_cfg(tiny_manifest, model={"attn_gate": "headwise"})
    full = train(copy.deepcopy(cfg), tmp_path / "a")
    train(copy.deepcopy(cfg), tmp_path / "b", stop_at_step=5)
    resumed = train(None, tmp_path / "b", resume=True)  # the saved gate keys reproduce hash and report
    assert resumed["step"] == full["step"]
    assert_same_weights(final_weights(tmp_path / "a"), final_weights(tmp_path / "b"))
    acts = {a["name"]: a for a in probe_report(tmp_path / "b")["activations"]}
    assert {"block0.attn.gate_score", "block1.attn.attn_out_gated"} <= acts.keys()
    assert acts["block1.attn.gate_score"]["drift_rms"] > 0


def test_complete_d_p_run_resumes_and_logs_gradient_noise(tiny_manifest, tmp_path):
    """LayerNorm + QK-norm + z-loss + cosine schedule + batch/horizon factors: resumes bit-exactly, and the
    gradient-noise fields are logged (microbatch squared norm above the full-batch one on average)."""
    cfg = make_cfg(tiny_manifest, model={"norm": "layernorm", "qk_norm": True},
                   param={"preset": "complete_d_p", "alpha": 0.5, "base_batch_tokens": 64, "base_train_tokens": 640},
                   optim={"z_loss": 1e-4, "decay": "cosine"},
                   data={"microbatch_sequences": 2, "accumulation_steps": 2}, train={"log_grad_noise": True})
    full = train(copy.deepcopy(cfg), tmp_path / "a")
    train(copy.deepcopy(cfg), tmp_path / "b", stop_at_step=5)
    resumed = train(None, tmp_path / "b", resume=True)
    assert resumed["step"] == full["step"]
    assert_same_weights(final_weights(tmp_path / "a"), final_weights(tmp_path / "b"))
    rows = [json.loads(l) for l in (tmp_path / "a" / "metrics.jsonl").read_text().splitlines() if '"train"' in l]
    assert all({"grad_sq_micro", "grad_sq_full", "micro_tokens", "batch_tokens"} <= r.keys() for r in rows)
    assert sum(r["grad_sq_micro"] for r in rows) > sum(r["grad_sq_full"] for r in rows)
    groups = {k.split("/", 1)[1] for k in rows[0] if k.startswith("grad_sq_full/")}
    assert {"attn_qkv", "attn_out", "embedding", "readout"} <= groups
    for r in rows:  # per-group fields sum to the totals; the full-batch total is the logged step's grad_norm^2
        assert abs(sum(r[f"grad_sq_micro/{g}"] for g in groups) - r["grad_sq_micro"]) <= 1e-9 * r["grad_sq_micro"]
        assert abs(sum(r[f"grad_sq_full/{g}"] for g in groups) - r["grad_sq_full"]) <= 1e-9 * r["grad_sq_full"]
        if r["grad_noise_steps"] == 1:
            assert abs(r["grad_sq_full"] - r["grad_norm"] ** 2) <= 1e-4 * r["grad_sq_full"]
