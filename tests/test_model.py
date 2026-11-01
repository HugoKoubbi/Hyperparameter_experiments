import pytest
import torch

from depthlab.model import causal_attention, lm_loss
from depthlab.train import build

from conftest import make_cfg


@pytest.mark.parametrize("scale", [1 / 16, 1 / 4, 0.37])
def test_sdpa_matches_reference_with_explicit_scale(scale):
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, 7, 16, dtype=torch.float64, requires_grad=True) for _ in range(3))
    outs, grads = [], []
    for backend in ("sdpa", "reference"):
        out = causal_attention(q, k, v, scale, backend)
        g = torch.autograd.grad(out.square().sum(), (q, k, v))
        outs.append(out)
        grads.append(g)
    torch.testing.assert_close(outs[0], outs[1])
    for a, b in zip(*grads):
        torch.testing.assert_close(a, b)


def test_reference_backend_uses_the_scale():
    torch.manual_seed(0)
    q, k, v = (torch.randn(1, 1, 5, 8) for _ in range(3))
    assert not torch.allclose(causal_attention(q, k, v, 1 / 8, "reference"), causal_attention(q, k, v, 1 / 64, "reference"))


@pytest.mark.parametrize("backend", ["sdpa", "reference"])
def test_causal_invariance(backend):
    model, _, _ = build(make_cfg(model={"attn_backend": backend}), "cpu")
    idx = torch.randint(0, 257, (2, 32))
    changed = idx.clone()
    changed[:, 20:] = torch.randint(0, 257, (2, 12))
    with torch.no_grad():
        torch.testing.assert_close(model(idx)[:, :20], model(changed)[:, :20])


def test_logits_identical_across_modes_and_readout_multiplier_applied():
    cfg = make_cfg()
    model, scaling, _ = build(cfg, "cpu")
    assert scaling.readout_multiplier == 0.5
    idx = torch.randint(0, 257, (2, 32))
    train_logits = model.train()(idx)
    trace = {}
    with torch.no_grad():
        eval_logits = model.eval()(idx, trace)
    assert torch.equal(train_logits.detach(), eval_logits)
    raw = model.readout(trace["final_norm_out"])
    torch.testing.assert_close(eval_logits, raw * 0.5)
    # The loss is a function of these logits only; there is no separate inference path.
    assert torch.isfinite(lm_loss(eval_logits, idx))
