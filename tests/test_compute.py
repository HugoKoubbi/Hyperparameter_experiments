import math

import pytest

from depthlab.compute import compute_budget, flops_per_token, parameter_counts
from depthlab.train import build

from conftest import make_cfg


@pytest.mark.parametrize("model", [{}, {"depth": 3, "ffn_dim": 96}, {"width": 128, "head_dim": 32, "vocab_size": 300},
                                   {"depth": 2, "loop_count": 3}, {"attn_gate": "headwise"},
                                   {"attn_gate": "tokenwise", "attn_gate_position": "dense_output", "loop_count": 2}])
def test_parameter_count_matches_the_model(model):
    cfg = make_cfg(model=model)
    built, _, _ = build(cfg, "cpu")
    counted = parameter_counts(cfg)
    assert counted["total"] == sum(p.numel() for p in built.parameters())
    assert counted["embedding"] + counted["readout"] + counted["non_embedding"] == counted["total"]


def test_flops_follow_the_6n_rule_plus_attention():
    cfg = make_cfg()
    m = cfg.model
    f = flops_per_token(cfg)
    expected_matmul = m.depth * (4 * m.width**2 + 3 * m.width * m.ffn_dim) + m.vocab_size * m.width
    assert f["train_matmul"] == 6 * expected_matmul
    assert f["train_attention"] == 12 * m.depth * m.width * m.context_length
    assert flops_per_token(cfg, causal_discount=True)["train_attention"] == f["train_attention"] / 2
    assert compute_budget(cfg)["train_flops"] == f["train"] * cfg.train.train_tokens


def test_looped_flops_count_every_applied_block():
    looped = make_cfg(model={"depth": 2, "loop_count": 3})
    assert flops_per_token(looped) == flops_per_token(make_cfg(model={"depth": 6}))
    assert parameter_counts(looped) == parameter_counts(make_cfg(model={"depth": 2}))


def test_gate_flops_count_one_matmul_per_applied_block():
    m = make_cfg().model  # width 64, head_dim 16: 4 heads
    plain = flops_per_token(make_cfg(model={"loop_count": 2}))["train_matmul"]
    headwise = flops_per_token(make_cfg(model={"loop_count": 2, "attn_gate": "headwise"}))["train_matmul"]
    assert headwise - plain == 6 * m.depth * 2 * m.n_heads * m.width


def test_optimal_tokens_are_consistent():
    cfg = make_cfg(model={"width": 128, "head_dim": 32, "depth": 4, "ffn_dim": 256})
    b = compute_budget(cfg)
    n, core = b["params"]["total"], b["params"]["non_embedding"]
    assert b["optimal_tokens"]["chinchilla_20x_total"] == 20 * n
    assert b["optimal_tokens"]["chinchilla_20x_non_embedding"] == 20 * core
    # the Hoffmann token count and the compute-optimal size for the matching FLOPs agree
    d = b["optimal_tokens"]["hoffmann_fit"]
    flops = 6 * n * d
    compute = compute_budget(cfg, tokens=int(d))
    assert math.isclose(compute["at_run_flops"]["hoffmann_fit"]["params"], n, rel_tol=0.02)
    assert math.isclose(compute["at_run_flops"]["chinchilla_20x"]["tokens"] / compute["at_run_flops"]["chinchilla_20x"]["params"], 20)
    assert 5 < d / n < 100 and flops > 0
