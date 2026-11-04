import hashlib
import json
import math

import pytest
import torch

from depthlab.config import config_hash, from_dict, to_dict, validate
from depthlab.optim import lr_scale, set_lr
from depthlab.parameterization import parameterization_report, role_of, scaling_for
from depthlab.train import build

from conftest import make_cfg

EPS, WD = 1e-16, 0.1

# width 512 / base 256 -> m_w = 2;  depth 8 / base 2 -> m_L = 4.  Expected values written out by hand
# from S1 Table 1, independently of the implementation's formulas.
EXPECTED = {
    ("sp_paper", None): dict(hidden_lr=1, norm_lr=1, branch=1, readout=1, hidden_std=0.02, hidden_wd=WD,
                             eps_block=EPS, eps_io=EPS),
    ("mup", None): dict(hidden_lr=1 / 2, norm_lr=1, branch=1, readout=1 / 2, hidden_std=0.02 / math.sqrt(2),
                        hidden_wd=2 * WD, eps_block=EPS / 2, eps_io=EPS / 2),
    ("depth_mup_adamw", None): dict(hidden_lr=1 / 4, norm_lr=1 / 2, branch=1 / 2, readout=1 / 2,
                                    hidden_std=0.02 / math.sqrt(2), hidden_wd=2 * WD, eps_block=EPS / 4, eps_io=EPS / 2),
    ("completep", None): dict(hidden_lr=1 / 2, norm_lr=1, branch=1 / 4, readout=1 / 2,
                              hidden_std=0.02 / math.sqrt(2), hidden_wd=2 * WD, eps_block=EPS / 8, eps_io=EPS / 2),
    ("alpha_family", 0.75): dict(hidden_lr=0.5 * 4**-0.25, norm_lr=4**-0.25, branch=4**-0.75, readout=1 / 2,
                                 hidden_std=0.02 / math.sqrt(2), hidden_wd=2 * WD, eps_block=EPS / 2 * 4**-0.75,
                                 eps_io=EPS / 2),
}


def wide_deep_cfg(preset, alpha):
    cfg = from_dict({
        "model": {"width": 512, "depth": 8, "ffn_dim": 1408},
        "param": {"preset": preset, "alpha": alpha},
        "optim": {"eps": EPS, "weight_decay": WD},
        "train": {"train_tokens": 8 * 128},
    })
    validate(cfg)
    return cfg


@pytest.mark.parametrize("preset,alpha", list(EXPECTED))
def test_multipliers_match_table1(preset, alpha):
    s, e = scaling_for(wide_deep_cfg(preset, alpha)), EXPECTED[(preset, alpha)]
    close = lambda a, b: math.isclose(a, b, rel_tol=1e-12)
    assert close(s.rules["hidden_matrix"].lr_mult, e["hidden_lr"])
    assert close(s.rules["block_norm"].lr_mult, e["norm_lr"])
    assert close(s.residual_multiplier, e["branch"])
    assert close(s.readout_multiplier, e["readout"])
    assert close(s.rules["hidden_matrix"].init_std, e["hidden_std"])
    assert close(s.rules["hidden_matrix"].weight_decay, e["hidden_wd"])
    assert close(s.rules["hidden_matrix"].eps, e["eps_block"]) and close(s.rules["block_norm"].eps, e["eps_block"])
    for role in ("embedding", "readout", "final_norm"):
        assert s.rules[role].lr_mult == 1.0
        assert close(s.rules[role].eps, e["eps_io"])
    for role in ("embedding", "readout"):
        assert s.rules[role].init_std == 0.02
    assert s.rules["block_norm"].weight_decay == 0 and s.rules["final_norm"].weight_decay == 0


@pytest.mark.parametrize("extra", [{}, {"attn_gate": "headwise"}])
def test_every_parameter_in_exactly_one_group(extra):
    model, _, opt = build(make_cfg(model=extra), "cpu")
    grouped = [n for g in opt.param_groups for n in g["tensor_names"]]
    assert sorted(grouped) == sorted(n for n, _ in model.named_parameters())
    assert len(grouped) == len(set(grouped))
    with pytest.raises(ValueError):
        role_of("blocks.0.attn.w_new")


def test_base_model_equivalence_across_presets():
    base = {"width": 32, "depth": 1, "head_dim": 16}
    presets = [("sp_paper", None), ("mup", None), ("depth_mup_adamw", None), ("completep", None), ("alpha_family", 0.3)]
    outs = []
    for preset, alpha in presets:
        cfg = make_cfg(model=base, param={"preset": preset, "alpha": alpha})
        model, scaling, opt = build(cfg, "cpu")
        idx = torch.arange(32).unsqueeze(0)
        groups = [(g["role"], g["lr_mult"], g["eps"], g["weight_decay"]) for g in opt.param_groups]
        outs.append((scaling.rules, scaling.residual_multiplier, scaling.readout_multiplier, groups,
                     model.state_dict(), model(idx).detach()))
    for other in outs[1:]:
        assert other[:4] == outs[0][:4]
        for k in outs[0][4]:
            assert torch.equal(other[4][k], outs[0][4][k])
        assert torch.equal(other[5], outs[0][5])


def test_initialization_statistics():
    cfg = wide_deep_cfg("completep", None)
    cfg.model.depth = 2
    model, _, _ = build(cfg, "cpu")
    sd = model.state_dict()
    assert math.isclose(sd["blocks.0.attn.w_qkv"].std().item(), 0.02 / math.sqrt(2), rel_tol=0.02)
    assert math.isclose(sd["blocks.1.mlp.w_down"].std().item(), 0.02 / math.sqrt(2), rel_tol=0.02)
    assert math.isclose(sd["readout.weight"].std().item(), 0.02, rel_tol=0.03)
    assert math.isclose(sd["embedding.weight"].std().item(), 0.02, rel_tol=0.03)
    assert torch.equal(sd["final_norm.weight"], torch.ones(512))


@pytest.mark.parametrize("gate,rows", [("headwise", 8), ("tokenwise", 1)])
def test_gate_weights_follow_the_hidden_matrix_rule(gate, rows):
    cfg = wide_deep_cfg("completep", None)
    cfg.model.attn_gate = gate
    validate(cfg)
    model, scaling, opt = build(cfg, "cpu")
    w = model.state_dict()["blocks.0.attn.w_gate"]
    assert w.shape == (rows, 512)
    assert math.isclose(w.std().item(), 0.02 / math.sqrt(2), rel_tol=0.1 if rows == 1 else 0.05)
    group = next(g for g in opt.param_groups if "blocks.0.attn.w_gate" in g["tensor_names"])
    assert group["role"] == "hidden_matrix" and group["lr_mult"] == scaling.rules["hidden_matrix"].lr_mult
    report = parameterization_report(model, cfg)
    assert (report["attn_gate"], report["attn_gate_position"]) == (gate, "sdpa_output")


def test_schedule_preserves_group_ratios():
    cfg = make_cfg()
    _, _, opt = build(cfg, "cpu")
    gbt = cfg.global_batch_tokens
    scales = []
    for tokens in range(0, cfg.train.train_tokens, gbt):
        scale = lr_scale(tokens, cfg)
        set_lr(opt, cfg.optim.lr, scale)
        for g in opt.param_groups:
            assert math.isclose(g["lr"], cfg.optim.lr * scale * g["lr_mult"], rel_tol=1e-15)
        scales.append(scale)
    assert scales[0] == gbt / cfg.optim.warmup_tokens and max(scales) == 1.0 and 0 < scales[-1] < scales[2]


@pytest.mark.parametrize("bad", [
    {"model": {"widht": 64}},
    {"model": {"tie_embeddings": True}},
    {"model": {"width": 65}},
    {"param": {"preset": "completep", "alpha": 0.5}},
    {"param": {"preset": "mup", "alpha": 0.5}},
    {"param": {"preset": "alpha_family"}},
    {"model": {"loop_count": 0}},
    {"model": {"loop_count": 1.5}},
    {"model": {"attn_gate": "elementwise"}},
    {"model": {"attn_gate": "headwise", "attn_gate_position": "after_output"}},
    {"model": {"attn_gate_position": "dense_output"}},  # position without a gate
])
def test_invalid_configs_fail(bad):
    with pytest.raises((ValueError, TypeError)):
        make_cfg(**bad)


def test_d_model_is_normalized_to_width():
    cfg = from_dict({"model": {"d_model": 128, "head_dim": 32}, "train": {"train_tokens": 1024}})
    validate(cfg)
    assert cfg.model.d_model == 128
    assert cfg.model.width == 128


def test_d_model_and_width_conflict_is_rejected():
    with pytest.raises(ValueError, match="conflicts"):
        from_dict({"model": {"d_model": 128, "width": 256}, "train": {"train_tokens": 1024}})


def test_plain_configs_keep_the_hash_and_report_saved_before_loops_and_gates():
    """Checkpoints written before model.loop_count and model.attn_gate* existed must still pass the resume checks."""
    cfg = make_cfg()
    raw = to_dict(cfg)
    for key in ("loop_count", "attn_gate", "attn_gate_position"):
        del raw["model"][key]
    saved = hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert config_hash(cfg) == saved
    assert config_hash(make_cfg(model={"loop_count": 2})) != saved
    assert config_hash(make_cfg(model={"attn_gate": "headwise"})) != saved
    hashes = {config_hash(make_cfg(model={"attn_gate": "headwise", "attn_gate_position": p}))
              for p in ("sdpa_output", "dense_output")}
    assert len(hashes) == 2
    report = parameterization_report(build(cfg, "cpu")[0], cfg)
    assert not {"loop_count", "attn_gate", "attn_gate_position"} & report.keys()
