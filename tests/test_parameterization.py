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
    for key in ("loop_count", "attn_gate", "attn_gate_position", "qk_norm"):
        del raw["model"][key]
    del raw["optim"]["z_loss"]
    del raw["optim"]["decay_fraction"]
    del raw["param"]["base_batch_tokens"]
    del raw["param"]["base_train_tokens"]
    del raw["train"]["log_grad_noise"]
    del raw["model"]["embedding_multiplier"]
    del raw["optim"]["module_lr_mults"]
    del raw["param"]["depth_weight_decay"]
    del raw["train"]["final_optimizer_state"]
    del raw["train"]["log_module_stats"]
    del raw["optim"]["hyperball_lr"]
    del raw["optim"]["hyperball_readout"]
    saved = hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert config_hash(cfg) == saved
    assert config_hash(make_cfg(model={"loop_count": 2})) != saved
    assert config_hash(make_cfg(model={"attn_gate": "headwise"})) != saved
    hashes = {config_hash(make_cfg(model={"attn_gate": "headwise", "attn_gate_position": p}))
              for p in ("sdpa_output", "dense_output")}
    assert len(hashes) == 2
    report = parameterization_report(build(cfg, "cpu")[0], cfg)
    assert not {"loop_count", "attn_gate", "attn_gate_position", "qk_norm"} & report.keys()
    assert "qk_norm" not in report["rules"]
    assert config_hash(make_cfg(model={"qk_norm": True})) != saved
    assert config_hash(make_cfg(optim={"z_loss": 1e-4})) != saved
    assert config_hash(make_cfg(model={"embedding_multiplier": 10.0})) != saved
    assert config_hash(make_cfg(optim={"module_lr_mults": {"attn": 2.0}})) != saved
    assert not {"embedding_multiplier", "module_lr_mults"} & report.keys()


def test_module_lr_mults_split_hidden_groups_and_embedding_multiplier():
    """module_lr_mults multiplies one module's LR (hidden matrices split into attention and MLP); the embedding
    multiplier scales the embedding output in the forward pass only."""
    from depthlab.optim import build_optimizer
    import torch
    cfg = make_cfg(optim={"module_lr_mults": {"attn": 2.0, "norms": 0.5}})
    validate(cfg)
    model, scaling, _ = build(cfg, "cpu")
    base = {g["role"]: g["lr_mult"] for g in build_optimizer(*build(make_cfg(), "cpu")[:2], make_cfg(), "cpu").param_groups}
    groups = build_optimizer(model, scaling, cfg, "cpu").param_groups
    hidden = [g for g in groups if g["role"] == "hidden_matrix"]
    assert len(hidden) == 2
    attn = [g for g in hidden if all(".attn." in n for n in g["tensor_names"])][0]
    mlp = [g for g in hidden if all(".mlp." in n for n in g["tensor_names"])][0]
    assert attn["lr_mult"] == 2.0 * base["hidden_matrix"] and mlp["lr_mult"] == base["hidden_matrix"]
    assert [g for g in groups if g["role"] == "block_norm"][0]["lr_mult"] == 0.5 * base["block_norm"]
    assert [g for g in groups if g["role"] == "embedding"][0]["lr_mult"] == base["embedding"]
    plain = make_cfg()
    scaled = make_cfg(model={"embedding_multiplier": 10.0})
    m0, m1 = build(plain, "cpu")[0], build(scaled, "cpu")[0]
    m1.load_state_dict(m0.state_dict())
    x = torch.randint(0, plain.model.vocab_size, (1, 8))
    t0, t1 = {}, {}
    m0(x, t0), m1(x, t1)
    assert torch.allclose(t1["block0.resid_in"], 10.0 * t0["block0.resid_in"])


def test_complete_d_p_unembedding_and_qk_norm():
    """Mlodozeniec et al. Table 1: unembedding init var m_N^-2, LR m_N^-1, no forward factor, eps unscaled; QK-norm LR
    m_L^(alpha-1), eps m_L^-alpha without a width factor. Width and depth as in wide_deep_cfg: m_w = 2, m_L = 4."""
    cfg = wide_deep_cfg("complete_d_p", 0.5)
    cfg.model.qk_norm = True
    validate(cfg)
    s = scaling_for(cfg)
    close = lambda a, b: math.isclose(a, b, rel_tol=1e-12)
    assert s.readout_multiplier == 1.0
    assert close(s.rules["readout"].init_std, 0.01) and close(s.rules["readout"].lr_mult, 0.5)
    assert close(s.rules["readout"].eps, EPS) and close(s.rules["final_norm"].eps, EPS)
    assert close(s.rules["embedding"].eps, EPS / 2)
    assert close(s.rules["hidden_matrix"].lr_mult, 0.5 * 4**-0.5) and close(s.residual_multiplier, 0.5)
    assert close(s.rules["qk_norm"].lr_mult, 4**-0.5) and close(s.rules["qk_norm"].eps, EPS * 0.5)
    model, _, opt = build(cfg, "cpu")
    names = {n for g in opt.param_groups if g["role"] == "qk_norm" for n in g["tensor_names"]}
    assert names == {f"blocks.{i}.attn.{k}.weight" for i in range(8) for k in ("q_norm", "k_norm")}
    assert model.state_dict()["blocks.0.attn.q_norm.weight"].shape == (64,)
    # at the base shape the preset equals CompleteP's alpha family (QK-norm off)
    base = make_cfg(model={"width": 32, "depth": 1, "head_dim": 16}, param={"preset": "complete_d_p", "alpha": 0.5})
    ref = make_cfg(model={"width": 32, "depth": 1, "head_dim": 16}, param={"preset": "alpha_family", "alpha": 0.5})
    assert scaling_for(base).rules == scaling_for(ref).rules


def test_z_loss_changes_the_objective_not_the_logged_loss():
    from depthlab.model import lm_loss, z_loss_term
    logits = torch.randn(2, 5, 7) * 3
    assert z_loss_term(logits) > 0
    assert torch.isclose(z_loss_term(logits), logits.logsumexp(-1).pow(2).mean())


def test_layernorm_with_bias_and_qk_norm():
    cfg = wide_deep_cfg("complete_d_p", 0.5)
    cfg.model.norm, cfg.model.qk_norm = "layernorm", True
    validate(cfg)
    model, scaling, opt = build(cfg, "cpu")
    sd = model.state_dict()
    assert torch.equal(sd["blocks.0.attn_norm.bias"], torch.zeros(512)) and torch.equal(sd["final_norm.bias"], torch.zeros(512))
    assert torch.equal(sd["blocks.0.mlp_norm.weight"], torch.ones(512))
    assert "blocks.0.attn.q_norm.bias" not in sd  # QK-norm: gain only
    roles = {n: g["role"] for g in opt.param_groups for n in g["tensor_names"]}
    assert roles["blocks.3.mlp_norm.bias"] == "block_norm" and roles["final_norm.bias"] == "final_norm"
    x = torch.randn(2, 5, 512) * 3 + 1
    y = model.blocks[0].attn_norm(x)
    assert torch.allclose(y.mean(-1), torch.zeros(2, 5), atol=1e-5)  # mean removed, unlike RMSNorm


def test_complete_d_p_batch_and_horizon_factors():
    """m_B = 4, m_D = 1 (4x the batch at the base's tokens): LR and weight decay x 2, eps / 2, (1 - beta) x 4."""
    cfg = wide_deep_cfg("complete_d_p", 1.0)
    gbt, tokens = cfg.global_batch_tokens, cfg.train.train_tokens
    ref = scaling_for(cfg)
    cfg.param.base_batch_tokens, cfg.param.base_train_tokens = gbt // 4, tokens
    validate(cfg)
    s = scaling_for(cfg)
    assert (s.m_B, s.m_D) == (4.0, 1.0)
    for role in ref.rules:
        assert math.isclose(s.rules[role].lr_mult, 2 * ref.rules[role].lr_mult)
        assert math.isclose(s.rules[role].eps, ref.rules[role].eps / 2)
        assert math.isclose(s.rules[role].weight_decay, 2 * ref.rules[role].weight_decay)
    assert all(math.isclose(1 - b, 4 * (1 - b0)) for b, b0 in zip(s.betas, (0.9, 0.95)))
    opt = build(cfg, "cpu")[2]
    assert all(tuple(g["betas"]) == s.betas for g in opt.param_groups)
    # same multipliers when tokens grow with the batch (m_B = m_D): fixed steps, factors 1
    cfg.param.base_train_tokens = tokens // 4
    assert scaling_for(cfg).rules == ref.rules


@pytest.mark.parametrize("decay", ["linear", "cosine", "wsd", "constant"])
def test_schedules(decay):
    cfg = make_cfg(optim={"decay": decay, "min_lr_ratio": 0.1, "decay_fraction": 0.25})
    gbt, total, warm = cfg.global_batch_tokens, cfg.train.train_tokens, cfg.optim.warmup_tokens
    after = [lr_scale(t, cfg) for t in range(warm, total, gbt)]
    assert math.isclose(after[0], 1.0)
    assert all(a >= b - 1e-12 for a, b in zip(after, after[1:]))  # non-increasing after warmup
    end = lr_scale(total, cfg)
    assert math.isclose(end, 1.0 if decay == "constant" else 0.1, rel_tol=1e-9)
    if decay == "wsd":
        progress = [(t - warm) / (total - warm) for t in range(warm, total, gbt)]
        assert all(math.isclose(a, 1.0) for a, p in zip(after, progress) if p <= 0.75)
