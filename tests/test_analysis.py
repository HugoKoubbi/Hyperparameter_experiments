import copy

import pytest
import torch

from depthlab.layers import layers_report
from depthlab.speculative import (accept_or_resample, default_drafts, generate, parse_layers, speculate_report,
                                  speculative_generate)
from depthlab.train import build, train
from depthlab.weights import function_similarity, law_distances, weights_report

from conftest import make_cfg


@pytest.mark.parametrize("model", [{"depth": 3}, {"depth": 2, "loop_count": 2}])
def test_all_layers_and_unit_scale_reproduce_the_full_forward(model):
    net, _, _ = build(make_cfg(model=model), "cpu")
    idx = torch.randint(0, 257, (2, 32))
    applied = list(range(len(net.applied_blocks())))
    assert torch.equal(net(idx, layers=applied, branch_scale=1.0), net(idx))


def test_sub_network_applies_only_the_listed_blocks():
    net, _, _ = build(make_cfg(model={"depth": 2, "loop_count": 2}), "cpu")  # positions: b0 b1 b0 b1
    idx = torch.randint(0, 257, (2, 32))
    with torch.no_grad():
        h = net.embedding(idx)
        for block in (net.blocks[1], net.blocks[0]):  # positions 1 and 2
            h = block(h, None, "", 2.0)
        manual = net.readout(net.final_norm(h)) * net.readout_multiplier
        torch.testing.assert_close(net(idx, layers=[1, 2], branch_scale=2.0), manual, rtol=0, atol=0)


def test_parse_layers():
    assert parse_layers("all", 4) == [0, 1, 2, 3]
    assert parse_layers("stride:2", 5) == [0, 2, 4]
    assert parse_layers("stride:2@4", 10) == [0, 1, 2, 3, 4, 6, 8]
    assert parse_layers("stride:2@0.25", 16) == [0, 1, 2, 3, 4, 6, 8, 10, 12, 14]
    assert parse_layers("stride:3@0", 7) == parse_layers("stride:3", 7)
    assert parse_layers("first:2", 4) == [0, 1]
    assert parse_layers("skip:1,3", 5) == [0, 2, 4]
    assert parse_layers("0,3", 4) == [0, 3]
    with pytest.raises(ValueError):
        parse_layers("first:5", 4)
    assert default_drafts(16) == ["all", "stride:2", "stride:3", "stride:4", "stride:2@4", "stride:2@8",
                                  "first:4", "first:8", "first:12"]
    assert default_drafts(2) == ["all", "first:1"]


@pytest.mark.parametrize("draft", ["stride:2", "first:1", "all"])
def test_greedy_speculative_decoding_reproduces_greedy_decoding(draft):
    torch.manual_seed(0)
    net, _, _ = build(make_cfg(model={"depth": 4}), "cpu")
    prompt = torch.randint(0, 257, (1, 5))
    reference = generate(net, prompt, 20, 0.0, torch.Generator())
    layers = parse_layers(draft, 4)
    out, stats = speculative_generate(net, prompt, 20, layers, 3, 0.0, 1.0, torch.Generator())
    assert torch.equal(out, reference)
    assert out.shape[1] - prompt.shape[1] == 20 and stats["accepted"] <= stats["tested"] <= stats["drafted"]
    if draft == "all":
        assert stats["accepted"] == stats["tested"] == stats["drafted"]


def test_top_1_sampling_is_greedy_and_eos_stops():
    torch.manual_seed(0)
    net, _, _ = build(make_cfg(model={"depth": 2}), "cpu")
    prompt = torch.randint(0, 257, (1, 5))
    greedy = generate(net, prompt, 12, 0.0, torch.Generator())
    assert torch.equal(generate(net, prompt, 12, 1.0, torch.Generator().manual_seed(1), top_k=1), greedy)
    stopped = generate(net, prompt, 12, 0.0, torch.Generator(), eos_id=int(greedy[0, 7]))
    assert torch.equal(stopped, greedy[:, :8])


def test_sample_report_decodes_text(tiny_manifest, tmp_path):
    from depthlab.sample import sample_report

    train(make_cfg(tiny_manifest), tmp_path / "run")
    r = sample_report(tmp_path / "run", ["the cat"], new_tokens=10, samples=2)
    assert len(r["samples"]) == 2 and all(isinstance(s["continuation"], str) for s in r["samples"])


def test_speculative_sampling_step_is_distributed_as_the_target():
    gen = torch.Generator().manual_seed(0)
    p = torch.tensor([0.5, 0.3, 0.15, 0.05])
    q = torch.tensor([0.1, 0.2, 0.3, 0.4])
    counts = torch.zeros(4)
    n = 40_000
    for _ in range(n):
        token = int(torch.multinomial(q, 1, generator=gen))
        counts[accept_or_resample(p, q, token, gen)[1]] += 1
    torch.testing.assert_close(counts / n, p, rtol=0, atol=0.015)


def _permuted_copy(state: dict, src: int, dst: int, n_heads: int, gain: float) -> dict:
    """Block dst := block src with its MLP units and heads permuted, its norm gains x gain and inputs / gain."""
    out = dict(state)
    b = lambda name: state[f"blocks.{src}.{name}"]
    ffn, width = b("mlp.w_down").shape[1], b("attn.w_out").shape[0]
    units = torch.randperm(ffn)
    heads = torch.randperm(n_heads)
    head_rows = (heads[:, None] * (width // n_heads) + torch.arange(width // n_heads)).flatten()
    gate, up = b("mlp.w_gate_up").chunk(2)
    out[f"blocks.{dst}.mlp.w_gate_up"] = torch.cat([gate[units], up[units]]) / gain
    out[f"blocks.{dst}.mlp.w_down"] = b("mlp.w_down")[:, units]
    out[f"blocks.{dst}.attn.w_qkv"] = torch.cat([m[head_rows] for m in b("attn.w_qkv").chunk(3)]) / gain
    out[f"blocks.{dst}.attn.w_out"] = b("attn.w_out")[:, head_rows]
    for norm in ("attn_norm", "mlp_norm"):
        out[f"blocks.{dst}.{norm}.weight"] = b(f"{norm}.weight") * gain
    return out


def test_unit_laws_ignore_unit_order_and_folded_norm_gains():
    torch.manual_seed(0)
    cfg = make_cfg(model={"depth": 3, "ffn_dim": 256})
    net, _, _ = build(cfg, "cpu")
    init = {k: v.clone() for k, v in net.state_dict().items()}
    target = _permuted_copy(init, 0, 1, cfg.model.n_heads, gain=2.0)
    target[f"blocks.2.mlp.w_down"] = 3 * init["blocks.2.mlp.w_down"]  # a different law
    laws = law_distances(target, init, 3, cfg.model.n_heads)
    for kind in ("mlp", "attn_qk", "attn_ov"):
        s = laws[kind]
        assert s["sw2"][0][1] == pytest.approx(0.0, abs=1e-5)
        assert abs(s["energy"][0][1]) < 2.0 / s["n_units"]  # a permuted copy: -E|X-X'|/N from the self-pairs
        assert abs(s["energy_init"][0][1]) < 0.01  # independent draws from one law
    # down x 3 on a third of the coordinates: (2 sqrt(14) - sqrt(6) - sqrt(22)) / (2 sqrt(14)) = 0.046 in high dimension
    mlp = laws["mlp"]
    assert mlp["energy"][0][2] == pytest.approx(0.046, abs=0.005) and mlp["energy"][0][2] > 20 * abs(mlp["energy_init"][0][2])
    assert mlp["sw2"][0][2] > 3 * mlp["sw2_floor"][0]
    assert mlp["sw2_floor"][0] == pytest.approx(mlp["sw2_init"][0][1], rel=0.5)  # the half-split floor is calibrated
    assert laws["mlp"]["energy_drift"][0] == pytest.approx(0.0, abs=0.01)  # block 0 is unchanged


def test_function_similarity_diagonal_is_exact():
    net, _, _ = build(make_cfg(model={"depth": 2, "loop_count": 2}), "cpu")
    f = function_similarity(net, torch.randint(0, 257, (2, 32)))
    assert f["own_block"] == [0, 1, 0, 1]
    for l, k in enumerate(f["own_block"]):
        assert f["cos"][l][k] == pytest.approx(1.0, abs=1e-6)
        assert f["relative_distance"][l][k] == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("model", [{"depth": 3}, {"depth": 2, "loop_count": 2}])
def test_analysis_reports_run_offline(tiny_manifest, tmp_path, model):
    cfg = make_cfg(tiny_manifest, model=model)
    train(copy.deepcopy(cfg), tmp_path / "run")
    applied = cfg.model.depth * cfg.model.loop_count

    layers = layers_report(tmp_path / "run")
    for state in ("trained", "init"):
        blocks = layers[state]["blocks"]
        assert len(blocks) == applied
        assert all(0 < b["rel_both"] < float("inf") and -1 <= b["cos_both"] <= 1 for b in blocks)
        assert blocks[0]["pre_attn"]["p05"] <= blocks[0]["pre_attn"]["median"] <= blocks[0]["pre_attn"]["p95"]

    w = weights_report(tmp_path / "run", function_sequences=2)
    assert len(w["laws"]["mlp"]["energy"]) == cfg.model.depth
    assert len(w["functions"]["trained"]["cos"]) == applied

    spec = speculate_report(tmp_path / "run", ["all", "stride:2"], n_draft=2, prompts=2, prompt_length=8,
                            new_tokens=6, scan=True)
    full = spec["drafts"][0]
    assert full["teacher_forced"]["accept"] == pytest.approx(1.0, abs=1e-5)
    assert all(d["decoding"]["generated"] == 12 for d in spec["drafts"])
    assert len(spec["skip_one"]) == applied
    assert sorted(p.name.split("_step")[0] for p in (tmp_path / "run" / "analysis").iterdir()) == \
        ["layers", "speculate", "weights"]
