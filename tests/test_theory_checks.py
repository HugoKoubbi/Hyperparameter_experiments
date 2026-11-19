"""cluster/theory_checks.py on a tiny CPU run: output keys, the JVP against a finite difference, and the regrouped
network with groups of one block equal to the full forward pass."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest
import torch
from torch.func import functional_call, jvp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "cluster"))
import theory_checks as T  # noqa: E402
from depthlab.config import from_dict, validate  # noqa: E402
from depthlab.train import train  # noqa: E402

MANIFEST = ROOT / "data" / "tinystories_bytes" / "manifest.json"
CONFIG = {
    "model": {"vocab_size": 257, "context_length": 64, "width": 32, "depth": 4, "head_dim": 16, "ffn_dim": 88,
              "attn_scale": "inv_head_dim", "attn_backend": "sdpa"},
    "param": {"preset": "alpha_family", "alpha": 0.5, "base_width": 32, "base_depth": 2, "init_std": 0.02},
    "optim": {"lr": 0.003, "eps": 1e-8, "weight_decay": 0.1, "grad_clip": None, "warmup_tokens": 1024,
              "decay": "linear"},
    "data": {"manifest": str(MANIFEST), "microbatch_sequences": 4, "accumulation_steps": 1, "data_seed": 0,
             "val_sequences": 8, "probe_sequences": 4, "probe_length": 64},
    "train": {"seed": 0, "train_tokens": 2048, "log_interval_steps": 2, "eval_interval_steps": 4,
              "checkpoint_interval_steps": 4, "device": "cpu", "precision": "fp32"},
    "logging": {"wandb": False},
}


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    if not MANIFEST.exists():
        pytest.skip("needs data/tinystories_bytes")
    d = tmp_path_factory.mktemp("tc") / "run"
    cfg = from_dict(json.loads(json.dumps(CONFIG)))
    validate(cfg)  # fills d_model from width, as config.load does
    train(cfg, d)
    return d


def args(**kw):
    base = dict(probe_seqs=2, probe_len=64, jvp_seqs=1, jvp_len=32, dirs=1)
    base.update(kw)
    return argparse.Namespace(**base)


def test_output(run_dir):
    r = T.check_run(run_dir, args())
    assert r["shape"]["depth"] == 4 and len(r["blocks"]) == 4 and len(r["linear"]) == 4
    assert [s["depth"] for s in r["regroup"]["end"]["subnetworks"]] == [2, 1]
    hidden = [w for w in r["weights"] if w["role"] == "hidden_matrix"]
    assert hidden and all("adam" in w and w["drift_rel"] > 0 for w in hidden)
    assert abs(r["regroup"]["end"]["loss_full"] - r["summary"]["loss_end"]) < 1e-5


def test_jvp_and_regroup(run_dir):
    cfg, _, m0, mT, _ = T.load_run(run_dir)
    m0, mT = m0.double(), mT.double()
    x = torch.randint(0, 257, (1, 32))
    h = T.stream(mT, x.long())[0][2].double()
    b0, bT = m0.blocks[2], mT.blocks[2]
    p0 = {n: p.detach() for n, p in b0.named_parameters()}
    d = {n: bT.get_parameter(n).detach() - p0[n] for n in p0}
    f = lambda P: functional_call(b0, P, (h, None, "b")) - h  # noqa: E731
    _, jd = jvp(f, (p0,), (d,))
    e = 1e-3
    fd = (f({n: p0[n] + e * d[n] for n in p0}) - f({n: p0[n] - e * d[n] for n in p0})) / (2 * e)
    assert T.rel(jd - fd, fd) < 1e-3
    with torch.no_grad():
        assert torch.equal(T.regrouped(mT, x, 1)[1], mT(x))
