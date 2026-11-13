"""Depth compression with learned residual factors: the scientific invariants of depthlab/compress.py."""

import copy
import math
from pathlib import Path

import pytest
import torch
from torch import nn

from depthlab.compress import (FitSettings, Group, Plan, ResidualGates, Source, Windows, arm_logits,
                               calibration_windows, evaluate, fit, freeze, init_gates_from, kl_sum, load_artifact,
                               make_plan, network_fingerprint, nll_sum, save_artifact, validate_plan, weight_change)
from depthlab.data import fixed_windows
from depthlab.model import RMSNorm
from depthlab.train import build
from depthlab.train import evaluate as repo_evaluate

from conftest import make_cfg

QUIET = lambda *a: None


def net(depth: int = 6, seed: int = 0, manifest: str = "", **model):
    """A small network with non-trivial weights (unit-variance projections), so that its logits are far from
    uniform and the gate gradients are not degenerate."""
    cfg = make_cfg(manifest, model={"depth": depth, **model})
    model, _, _ = build(cfg, "cpu")
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 2:
                p.copy_(torch.randn(p.shape, generator=g) / math.sqrt(p.shape[1]))
    freeze(model)
    return model, cfg


def tokens(n: int = 3, T: int = 32, seed: int = 0) -> torch.Tensor:
    return torch.randint(0, 257, (n, T), generator=torch.Generator().manual_seed(seed))


# ---- plans --------------------------------------------------------------------------------------------------------

def test_plan_matches_the_worked_example():
    plan = make_plan(10, cutoff=2)
    assert plan.layers == [0, 1, 2, 4, 6, 8]
    assert [(g.start, g.end, g.omitted) for g in plan.groups] == [(2, 4, [3]), (4, 6, [5]), (6, 8, [7]), (8, 10, [9])]
    assert plan.corrections() == [1, 1, 2, 2, 2, 2]  # 2 in the suffix, not the global ratio 10/6
    assert make_plan(10, cutoff=2, pattern="last").layers == [0, 1, 3, 5, 7, 9]


def test_odd_suffix_keeps_a_singleton_group_uncorrected_and_ungated():
    plan = make_plan(9, cutoff=2)
    assert plan.groups[-1] == Group(8, 9, 8) and plan.corrections()[-1] == 1.0 and plan.gated()[-1] is False
    assert ResidualGates(plan).blocks == [2, 4, 6]


def test_invalid_plans_are_refused():
    with pytest.raises(ValueError):
        make_plan(6, cutoff=7)
    with pytest.raises(ValueError):
        make_plan(6, cutoff=0, pattern="middle")
    with pytest.raises(ValueError):  # a gap: block 4 belongs to no group
        validate_plan(Plan(6, 2, 2, "first", (Group(2, 4, 2), Group(5, 6, 5))))
    with pytest.raises(ValueError):  # representative outside its group
        validate_plan(Plan(4, 0, 2, "first", (Group(0, 2, 2), Group(2, 4, 2))))


# ---- 1. full-path identity ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("model", [{}, {"depth": 3, "loop_count": 2}])
def test_full_mode_is_the_trained_network_bitwise(model):
    m, _ = net(**model)
    idx = tokens()
    applied = len(m.applied_blocks())
    with torch.no_grad():
        reference = m(idx)
        assert torch.equal(arm_logits(m, idx, make_plan(applied, 1), "teacher"), reference)
        assert torch.equal(m(idx, layers=list(range(applied)), branch_factors=[(1.0, 1.0)] * applied), reference)


# ---- 2, 3, 9. only the gates train; the network and other configurations are untouched ----------------------------

def _snapshot(model: nn.Module) -> dict:
    return {n: t.detach().clone() for n, t in [*model.named_parameters(), *model.named_buffers()]}


def test_fitting_changes_only_the_gates(tiny_manifest):
    model, cfg = net(depth=6, manifest=tiny_manifest)
    plan = make_plan(6, cutoff=1)
    gates = ResidualGates(plan)
    other = ResidualGates(make_plan(6, cutoff=1, pattern="last"))  # an independent configuration
    before, idx = _snapshot(model), tokens()
    with torch.no_grad():
        full_before = model(idx)
    calib = calibration_windows(tiny_manifest, 32, 16, seed=1)
    val, _ = _heldout(tiny_manifest)
    fit(model, plan, gates, calib, val, FitSettings(lr=0.05, microbatch=4, eval_every=1), torch.device("cpu"), QUIET)
    assert gates.delta_attn.abs().sum() > 0 and gates.delta_mlp.abs().sum() > 0
    after = _snapshot(model)
    assert before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before)
    with torch.no_grad():
        assert torch.equal(model(idx), full_before)
    assert torch.equal(other.delta_attn, torch.zeros_like(other.delta_attn))
    assert torch.equal(other.delta_mlp, torch.zeros_like(other.delta_mlp))
    assert all(not p.requires_grad for p in model.parameters())
    assert {n for n, p in gates.named_parameters()} == {"delta_attn", "delta_mlp"}


def test_network_fingerprint_detects_a_one_ulp_change():
    model, _ = net(depth=2)
    before = network_fingerprint(model)
    assert network_fingerprint(model) == before
    with torch.no_grad():
        w = model.blocks[1].mlp.w_down
        w[0, 0] = torch.nextafter(w[0, 0], torch.tensor(float("inf")))
    assert network_fingerprint(model) != before


def _heldout(manifest):
    x, y, ids = fixed_windows(manifest, "val", 8, 32)
    return Windows(x[:4], y[:4], "val", ids[:4]), Windows(x[4:], y[4:], "val", ids[4:])


def test_early_and_late_gates_receive_gradient_through_frozen_blocks():
    model, _ = net(depth=8)
    plan = make_plan(8, cutoff=0)
    gates = ResidualGates(plan)
    idx = tokens()
    with torch.no_grad():
        teacher = model(idx)
    kl_sum(teacher, arm_logits(model, idx, plan, "learned", gates)).backward()
    for grad in (gates.delta_attn.grad, gates.delta_mlp.grad):
        assert torch.isfinite(grad).all()
        assert grad[0] != 0 and grad[-1] != 0  # first and last gated blocks


# ---- 4. autograd against finite differences, float64 -------------------------------------------------------------

def test_gate_gradient_matches_central_differences(monkeypatch):
    # The repository's RMSNorm computes in float32 even for a float64 input (meant for bf16 training); here the
    # whole network must be float64 for central differences to resolve the gradient, so the norm stays in float64.
    def rmsnorm_float64(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

    monkeypatch.setattr(RMSNorm, "forward", rmsnorm_float64)
    model, _ = net(depth=6, seed=3)
    model.double()
    plan = make_plan(6, cutoff=1)
    gates = ResidualGates(plan).double()
    idx = tokens(2, seed=4)
    with torch.no_grad():
        teacher = model(idx)

    def loss():
        return kl_sum(teacher, arm_logits(model, idx, plan, "learned", gates)) / idx.numel()

    assert float(loss().detach()) > 1e-3  # the student differs from the teacher: not a zero-residual case
    loss().backward()
    eps = 1e-4
    for delta in (gates.delta_attn, gates.delta_mlp):
        for k in (0, len(delta) - 1):
            with torch.no_grad():
                delta[k] += eps
                up = float(loss())
                delta[k] -= 2 * eps
                down = float(loss())
                delta[k] += eps
            numeric = (up - down) / (2 * eps)
            assert numeric == pytest.approx(float(delta.grad[k]), rel=1e-6, abs=1e-10)


# ---- 5. mask semantics: dropped blocks are not computed ----------------------------------------------------------

@pytest.mark.parametrize("arm", ["naive", "fixed", "learned"])
def test_only_retained_blocks_run_once_in_order(arm):
    model, _ = net(depth=7)
    plan = make_plan(7, cutoff=2)
    calls = []
    hooks = [b.register_forward_pre_hook(lambda mod, args, i=i: calls.append(i)) for i, b in enumerate(model.blocks)]
    with torch.no_grad():
        arm_logits(model, tokens(1), plan, arm, ResidualGates(plan))
    for h in hooks:
        h.remove()
    assert calls == plan.layers == [0, 1, 2, 4, 6]


def test_wrong_number_of_factor_pairs_is_refused():
    model, _ = net(depth=4)
    with pytest.raises(ValueError):
        model(tokens(1), layers=[0, 2], branch_factors=[(1.0, 1.0)])


# ---- 6. scaling semantics: the group-size correction preserves a constant drift ----------------------------------

class ConstantBranch(nn.Module):
    """A branch whose output does not depend on its input: every block adds the same step."""

    def __init__(self, value: torch.Tensor):
        super().__init__()
        self.value = value

    def forward(self, x, trace, prefix):
        return self.value.expand_as(x)


def test_correction_preserves_total_displacement_and_naive_pruning_does_not():
    model, cfg = net(depth=10)
    torch.manual_seed(0)
    for block in model.blocks:
        block.attn = ConstantBranch(torch.randn(cfg.model.width))
        block.mlp = ConstantBranch(torch.randn(cfg.model.width))
    # identical blocks: give every block the same two constants
    for block in model.blocks[1:]:
        block.attn, block.mlp = model.blocks[0].attn, model.blocks[0].mlp
    plan = make_plan(10, cutoff=3)  # prefix 0-2, groups [3,5) [5,7) [7,9), singleton [9,10)
    h0 = torch.zeros(1, 4, cfg.model.width)
    with torch.no_grad():
        full = model.backbone(h0, None) - h0
        fixed = model.backbone(h0, None, plan.layers, branch_factors=[(q, q) for q in plan.corrections()]) - h0
        naive = model.backbone(h0, None, plan.layers) - h0
    torch.testing.assert_close(fixed, full, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(naive, full * len(plan.layers) / 10, rtol=1e-6, atol=1e-6)


# ---- 7. loss semantics ---------------------------------------------------------------------------------------------

def test_kl_is_zero_for_identical_distributions_and_ignores_masked_positions():
    logits = torch.randn(2, 5, 11)
    assert float(kl_sum(logits, logits)) == pytest.approx(0.0, abs=1e-5)
    student = torch.randn(2, 5, 11)
    mask = torch.ones(2, 5, dtype=torch.bool)
    mask[:, -2:] = False
    perturbed = student.clone()
    perturbed[:, -2:] += 100 * torch.randn(2, 2, 11)
    assert torch.equal(kl_sum(logits, student, mask), kl_sum(logits, perturbed, mask))
    targets = torch.randint(0, 11, (2, 5))
    assert torch.equal(nll_sum(student, targets, mask), nll_sum(perturbed, targets, mask))


def test_teacher_nll_matches_the_repository_evaluator(tiny_manifest):
    model, cfg = net(depth=4, manifest=tiny_manifest)
    x, y, ids = fixed_windows(tiny_manifest, "val", cfg.data.val_sequences, cfg.model.context_length)
    ours = evaluate(model, make_plan(4, 0), Windows(x, y, "val", ids), 4, torch.device("cpu"),
                    arms=("teacher",))["teacher"]
    assert ours["nll"] == pytest.approx(repo_evaluate(model, cfg)["val_loss"], rel=1e-6)
    assert ours["kl"] == pytest.approx(0.0, abs=1e-6)


# ---- 8. serialization ----------------------------------------------------------------------------------------------

def _source(model, cfg, sha="a" * 64):
    return Source(Path("ckpt"), {"run_id": "test"}, cfg, model, sha, "manifest.json", "m" * 64)


def test_saved_gates_reproduce_the_student_and_refuse_another_source(tiny_manifest, tmp_path):
    model, cfg = net(depth=6, manifest=tiny_manifest)
    plan = make_plan(6, cutoff=1)
    gates = ResidualGates(plan)
    settings = FitSettings(lr=0.05, microbatch=4, eval_every=2)
    result = fit(model, plan, gates, calibration_windows(tiny_manifest, 32, 8, 1), _heldout(tiny_manifest)[0],
                 settings, torch.device("cpu"), QUIET)
    source = _source(model, cfg)
    save_artifact(tmp_path / "gates", gates, plan, source, settings, result, {}, seed=1)
    loaded, loaded_plan, _ = load_artifact(tmp_path / "gates", source)
    idx = tokens()
    with torch.no_grad():
        assert torch.equal(arm_logits(model, idx, loaded_plan, "learned", loaded),
                           arm_logits(model, idx, plan, "learned", gates))
    with pytest.raises(ValueError, match="fitted on checkpoint"):
        load_artifact(tmp_path / "gates", _source(model, cfg, sha="b" * 64))
    other, other_cfg = net(depth=4)
    with pytest.raises(ValueError, match="architecture"):
        load_artifact(tmp_path / "gates", _source(other, other_cfg))


# ---- 11. compressed ranges: blocks after the range run intact ------------------------------------------------------

def test_range_plan_keeps_the_blocks_after_the_range_intact():
    plan = make_plan(10, cutoff=0, stop=6)
    assert plan.layers == [0, 2, 4, 6, 7, 8, 9] and plan.name == "range0-6_g2_first"
    assert plan.corrections() == [2, 2, 2, 1, 1, 1, 1] and plan.gated() == [True] * 3 + [False] * 4
    assert make_plan(10, cutoff=1, stop=6, pattern="last").layers == [0, 2, 4, 5, 6, 7, 8, 9]
    three = make_plan(16, cutoff=0, group_size=3, stop=12)
    assert three.layers == [0, 3, 6, 9, 12, 13, 14, 15] and three.corrections() == [3] * 4 + [1] * 4
    assert make_plan(10, 2, stop=10) == make_plan(10, 2) and make_plan(10, 2).name == "cut2_g2_first"
    assert Plan.from_dict(plan.to_dict()) == plan
    old = make_plan(10, 2).to_dict()
    del old["stop"]  # an artifact saved before ranges existed
    assert Plan.from_dict(old) == make_plan(10, 2)
    for bad in ({"cutoff": 4, "stop": 2}, {"cutoff": 0, "stop": 11}):
        with pytest.raises(ValueError):
            make_plan(10, **bad)
    with pytest.raises(ValueError):  # a block after the compressed range may not be compressed
        validate_plan(Plan(6, 0, 2, "first", (Group(0, 2, 0), Group(2, 4, 2), Group(4, 6, 4)), stop=4))


# ---- 12. more expressive corrections -------------------------------------------------------------------------------

def test_a_block_override_by_an_identical_copy_changes_nothing():
    model, _ = net(depth=4)
    idx = tokens()
    with torch.no_grad():
        assert torch.equal(model(idx, block_overrides={2: copy.deepcopy(model.blocks[2])}), model(idx))
        changed = copy.deepcopy(model.blocks[2])
        changed.mlp.w_down.mul_(2.0)
        assert not torch.equal(model(idx, block_overrides={2: changed}), model(idx))
        assert torch.equal(model(idx, layers=[0, 1, 3], block_overrides={2: changed}), model(idx, layers=[0, 1, 3]))


@pytest.mark.parametrize("kind", ["channel", "lora", "full"])
def test_every_correction_starts_at_the_fixed_correction(kind):
    model, _ = net(depth=6)
    plan = make_plan(6, cutoff=0, stop=4)
    gates = ResidualGates(plan, kind, model, rank=4)
    idx = tokens()
    with torch.no_grad():
        learned = arm_logits(model, idx, plan, "learned", gates)
        if kind == "channel":  # a vector of q instead of the scalar q: equal up to float rounding of s q
            assert torch.allclose(learned, arm_logits(model, idx, plan, "fixed"), rtol=1e-6, atol=0)
        else:  # B = 0 and exact copies: bitwise the scalar correction
            assert torch.equal(learned, arm_logits(model, idx, plan, "learned", ResidualGates(plan)))
    width = model.cfg.width
    gated = len(gates.slots)
    if kind == "channel":
        assert gates.n_trainable() == 2 * gated * width
    elif kind == "lora":
        matrices = sum(sum(p.shape) for p in model.blocks[0].parameters() if p.dim() == 2)
        assert gates.n_trainable() == 2 * gated + gated * 4 * matrices
    else:
        assert gates.n_trainable() == 2 * gated + gated * sum(p.numel() for p in model.blocks[0].parameters())


def _fit_small(kind, manifest, plan, model, **settings):
    gates = ResidualGates(plan, kind, model, rank=4, seed=3)
    s = FitSettings(lr=0.05, microbatch=4, eval_every=1, adapter_lr=0.01 if kind in ("lora", "full") else None,
                    **settings)
    result = fit(model, plan, gates, calibration_windows(manifest, 32, 16, seed=1), _heldout(manifest)[0], s,
                 torch.device("cpu"), QUIET)
    return gates, s, result


@pytest.mark.parametrize("kind", ["channel", "lora", "full"])
def test_expressive_corrections_train_only_their_own_tensors(tiny_manifest, kind):
    model, cfg = net(depth=6, manifest=tiny_manifest)
    plan = make_plan(6, cutoff=0, stop=4)
    before, fingerprint, idx = _snapshot(model), network_fingerprint(model), tokens()
    with torch.no_grad():
        full_before = model(idx)
    gates, _, result = _fit_small(kind, tiny_manifest, plan, model)
    after = _snapshot(model)
    assert before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before)
    assert network_fingerprint(model) == fingerprint
    with torch.no_grad():
        assert torch.equal(model(idx), full_before)
    assert all(not p.requires_grad for p in model.parameters())
    assert result["best_val_kl"] <= result["history"][0]["val_kl"]
    if kind == "channel":
        assert gates.delta_attn.shape == (len(gates.slots), cfg.model.width)
        assert gates.delta_attn.std(-1).min() > 0  # the channels moved apart
    else:
        assert all(v > 0 for v in weight_change(gates, model).values())
        if kind == "lora":  # the copies' own matrices stay frozen: only A and B moved
            assert all(not p.requires_grad for n, p in gates.adapted.named_parameters() if n.endswith("original"))
            assert all(torch.equal(m.parametrizations.w_down.original, model.blocks[int(k)].mlp.w_down)
                       for k, b in gates.adapted.items() for m in [b.mlp])


@pytest.mark.parametrize("kind", ["channel", "lora", "full"])
def test_saved_corrections_reproduce_the_student(tiny_manifest, tmp_path, kind):
    model, cfg = net(depth=6, manifest=tiny_manifest)
    plan = make_plan(6, cutoff=0, stop=4)
    gates, settings, result = _fit_small(kind, tiny_manifest, plan, model)
    source = _source(model, cfg)
    save_artifact(tmp_path / "gates", gates, plan, source, settings, result, {}, seed=1)
    loaded, loaded_plan, payload = load_artifact(tmp_path / "gates", source)
    assert loaded.kind == kind and loaded_plan == plan
    if kind == "lora":  # the frozen copies of the network's matrices are rebuilt from the source, not stored
        assert not any(k.endswith("original") for k in payload["gate_state"])
    idx = tokens()
    with torch.no_grad():
        assert torch.equal(arm_logits(model, idx, loaded_plan, "learned", loaded),
                           arm_logits(model, idx, plan, "learned", gates))


def test_merged_low_rank_updates_give_the_same_student():
    model, _ = net(depth=6)
    plan = make_plan(6, cutoff=0, stop=4)
    gates = ResidualGates(plan, "lora", model, rank=4)
    with torch.no_grad():
        for p in gates.adapter_parameters():
            p.add_(0.1 * torch.randn(p.shape, generator=torch.Generator().manual_seed(p.numel())))
    idx = tokens()
    merged = gates.merged_overrides()
    with torch.no_grad():
        reference = arm_logits(model, idx, plan, "learned", gates)
        factors = [(float(a), float(m)) for a, m in gates.branch_factors()]
        out = model(idx, layers=plan.layers, branch_factors=factors, block_overrides=merged)
    assert torch.allclose(out, reference, rtol=1e-5, atol=1e-5)
    assert all(not p.requires_grad for b in merged.values() for p in b.parameters())
    assert all(not hasattr(m, "parametrizations") for b in merged.values() for m in b.modules())
    with torch.no_grad():  # merging left the trainable student as it was
        assert torch.equal(arm_logits(model, idx, plan, "learned", gates), reference)
    assert all(hasattr(b.mlp, "parametrizations") for b in gates.adapted.values())


def test_gates_can_start_from_a_scalar_fit(tiny_manifest, tmp_path):
    model, cfg = net(depth=6, manifest=tiny_manifest)
    plan = make_plan(6, cutoff=0, stop=4)
    scalar, settings, result = _fit_small("scalar", tiny_manifest, plan, model)
    source = _source(model, cfg)
    save_artifact(tmp_path / "scalar", scalar, plan, source, settings, result, {}, seed=1)
    lora = ResidualGates(plan, "lora", model, rank=2)
    init_gates_from(lora, tmp_path / "scalar", source, plan)
    assert torch.equal(lora.delta_attn, scalar.delta_attn) and torch.equal(lora.delta_mlp, scalar.delta_mlp)
    idx = tokens()
    with torch.no_grad():  # B = 0: the lora student starts exactly at the scalar fit
        assert torch.equal(arm_logits(model, idx, plan, "learned", lora), arm_logits(model, idx, plan, "learned", scalar))
    channel = ResidualGates(plan, "channel", model)
    init_gates_from(channel, tmp_path / "scalar", source, plan)
    assert torch.equal(channel.delta_attn, scalar.delta_attn[:, None].expand_as(channel.delta_attn))
    with pytest.raises(ValueError, match="another plan"):
        init_gates_from(ResidualGates(make_plan(6, 0)), tmp_path / "scalar", source, make_plan(6, 0))
