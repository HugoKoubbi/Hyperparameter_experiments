"""AdamH (optim.name = "adam_h"): the update rule, the fixed radius per packed block, the LR multipliers, resume."""

import copy
import json
import math

import pytest
import torch

from depthlab.config import from_dict, validate
from depthlab.model import lm_loss
from depthlab.optim import HyperballAdamW, packed_blocks
from depthlab.parameterization import scaling_for
from depthlab.train import build, train

from conftest import make_cfg

ADAMH = {"name": "adam_h", "lr": 3e-3, "hyperball_lr": 0.05, "warmup_tokens": 0}


def adamh_cfg(manifest="", **optim):
    return make_cfg(manifest, optim={**ADAMH, **optim})


def batch():
    return torch.randint(0, 257, (4, 33), generator=torch.Generator().manual_seed(0))


def block_norms(model):
    return {n: p.detach().reshape(packed_blocks(n, tuple(p.shape)), -1).norm(dim=1).clone()
            for n, p in model.named_parameters()}


def one_step(model, opt, idx):
    loss = lm_loss(model(idx[:, :-1]), idx[:, 1:])
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    return float(loss.detach())


def test_groups_roles_and_multipliers():
    cfg = adamh_cfg()
    model, scaling, opt = build(cfg, "cpu")
    assert isinstance(opt, HyperballAdamW)
    kinds = {g["role"]: g["optimizer"] for g in opt.param_groups}
    assert kinds["hidden_matrix"] == kinds["readout"] == "hyperball"
    assert kinds["embedding"] == kinds["block_norm"] == kinds["final_norm"] == "adamw"
    hb = {g["role"]: g for g in opt.param_groups if g["optimizer"] == "hyperball"}
    depth_lr = scaling.m_L ** (scaling.alpha - 1.0)  # completep: alpha 1 -> 1; checked again at alpha 1/2 below
    assert hb["hidden_matrix"]["base_lr"] == pytest.approx(0.05 * depth_lr)  # no 1/m_w (m_w = 2 here)
    assert hb["readout"]["base_lr"] == pytest.approx(0.05)
    assert all(g["weight_decay"] == 0.0 for g in hb.values())
    half = make_cfg("", param={"preset": "alpha_family", "alpha": 0.5, "base_width": 32, "base_depth": 1},
                    model={"vocab_size": 257, "context_length": 32, "width": 64, "depth": 4, "head_dim": 16,
                           "ffn_dim": 128}, optim=ADAMH)
    s = scaling_for(half)
    assert s.hyperball_lr_mult["hidden_matrix"] == pytest.approx(4 ** -0.5)  # m_L^(alpha - 1), m_L = 4
    assert s.hyperball_lr_mult["readout"] == 1.0
    no_readout = scaling_for(adamh_cfg(hyperball_readout=False))
    assert "readout" not in no_readout.hyperball_lr_mult


def test_radius_fixed_per_packed_block_and_adamw_groups_move():
    cfg = adamh_cfg()
    model, _, opt = build(cfg, "cpu")
    before = block_norms(model)
    idx = batch()
    for _ in range(5):
        one_step(model, opt, idx)
    after = block_norms(model)
    for name, p in model.named_parameters():
        role = next(g["optimizer"] for g in opt.param_groups if any(q is p for q in g["params"]))
        if role == "hyperball":
            k = packed_blocks(name, tuple(p.shape))
            assert before[name].numel() == k  # q, k, v (and gate, up) are separate spheres
            torch.testing.assert_close(after[name], before[name], rtol=1e-6, atol=0)
        elif name == "embedding.weight":
            assert not torch.allclose(after[name], before[name])  # AdamW: the norm is free


def test_step_matches_algorithm_1():
    """One step on a single matrix, against the closed form of Eq. (1): W' = R N(W - eta R N(u))."""
    torch.manual_seed(0)
    w = torch.nn.Parameter(torch.randn(6, 5))
    w0 = w.detach().clone()
    g = torch.randn(6, 5)
    w.grad = g.clone()
    eta, eps, (b1, b2) = 0.1, 1e-8, (0.9, 0.95)
    opt = HyperballAdamW([{"params": [w], "tensor_names": ["blocks.0.attn.w_out"], "role": "hidden_matrix",
                           "optimizer": "hyperball", "lr": eta, "eps": eps, "betas": (b1, b2),
                           "weight_decay": 0.0, "lr_mult": 1.0}], cfg=None)
    opt.step()
    m_hat = (1 - b1) * g / (1 - b1)
    v_hat = (1 - b2) * g * g / (1 - b2)
    u = m_hat / (v_hat.sqrt() + eps)
    R = w0.norm()
    w_tmp = w0 - eta * R * u / u.norm()
    expected = R * w_tmp / w_tmp.norm()
    torch.testing.assert_close(w.detach(), expected, rtol=1e-6, atol=1e-7)
    # the step length: |W' - W| = R |N(W^ - eta u^) - W^|, first order eta R sqrt(1 - <W^, u^>^2)
    c = float((w0 / R * u / u.norm()).sum())
    exact = float(R * ((w0 / R - eta * u / u.norm()) / math.sqrt(1 - 2 * eta * c + eta ** 2) - w0 / R).norm())
    assert float((w.detach() - w0).norm()) == pytest.approx(exact, rel=1e-5)


def test_validation_refuses_decay_on_the_sphere():
    raw = json.loads(json.dumps({"optim": {**ADAMH, "weight_decay": 0.1}}))
    with pytest.raises(ValueError, match="weight_decay must be 0"):
        make_cfg("", optim=raw["optim"])
    with pytest.raises(ValueError, match="readout_weight_decay"):
        make_cfg("", optim={**ADAMH, "readout_weight_decay": 0.1})
    make_cfg("", optim={**ADAMH, "readout_weight_decay": 0.1, "hyperball_readout": False})  # readout on AdamW: allowed
    make_cfg("", optim={**ADAMH, "embedding_weight_decay": 0.1})  # embeddings stay on AdamW


def test_config_hash_unchanged_for_adamw_runs(tiny_manifest):
    from depthlab.config import config_hash, to_dict
    cfg = make_cfg(tiny_manifest)
    raw = to_dict(cfg)
    raw["optim"].pop("hyperball_lr")
    raw["optim"].pop("hyperball_readout")
    old = from_dict(raw)
    validate(old)
    assert config_hash(old) == config_hash(cfg)


def test_trains_and_resumes_exactly(tiny_manifest, tmp_path):
    cfg = adamh_cfg(tiny_manifest)
    full = train(copy.deepcopy(cfg), tmp_path / "a")
    train(copy.deepcopy(cfg), tmp_path / "b", stop_at_step=5)
    resumed = train(None, tmp_path / "b", resume=True)
    assert {k: v for k, v in full.items() if k != "run_id"} == {k: v for k, v in resumed.items() if k != "run_id"}
    losses = [json.loads(line)["loss"] for line in (tmp_path / "a" / "metrics.jsonl").read_text().splitlines()
              if json.loads(line).get("event") == "train"]
    assert losses[-1] < losses[0]
