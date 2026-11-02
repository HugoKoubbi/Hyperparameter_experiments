import pytest
import torch
import torch.nn.functional as F

from depthlab.model import GatedAttention, LoopedTransformer, Transformer, causal_attention, lm_loss
from depthlab.train import build

from conftest import make_cfg

GATES = [{"attn_gate": g, "attn_gate_position": p}
         for g in ("headwise", "tokenwise") for p in ("sdpa_output", "dense_output")]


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


@pytest.mark.parametrize("backend,gate", [("sdpa", {}), ("reference", {}), ("sdpa", GATES[0]), ("sdpa", GATES[3])])
def test_causal_invariance(backend, gate):
    model, _, _ = build(make_cfg(model={"attn_backend": backend, **gate}), "cpu")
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


@pytest.mark.parametrize("gate", GATES)
def test_gated_attention_matches_its_definition(gate):
    """Reference: Y' = Y * sigmoid(x W_gate^T), one scalar per (token, head) or per token, before or after w_out."""
    model, _, _ = build(make_cfg(model=gate), "cpu")
    attn = model.blocks[0].attn
    assert isinstance(attn, GatedAttention)
    B, T, W, H, D = 2, 32, 64, 4, 16
    x = torch.randn(B, T, W)
    q, k, v = (t.view(B, T, H, D).transpose(1, 2) for t in F.linear(x, attn.w_qkv).split(W, dim=-1))
    y = causal_attention(attn.rotary(q), attn.rotary(k), v, attn.scale, "reference").transpose(1, 2)  # (B, T, H, D)
    g = torch.sigmoid(x @ attn.w_gate.T)
    assert g.shape == (B, T, H if gate["attn_gate"] == "headwise" else 1)
    if gate["attn_gate_position"] == "sdpa_output":
        expected = (y * g[..., None]).reshape(B, T, W) @ attn.w_out.T
    else:
        expected = ((y.reshape(B, T, W) @ attn.w_out.T).view(B, T, H, D) * g[..., None]).reshape(B, T, W)
    trace = {}
    torch.testing.assert_close(attn(x, trace, "a"), expected)
    torch.testing.assert_close(trace["a.gate_score"], g)


@pytest.mark.parametrize("gate", GATES)
def test_zero_gate_weights_halve_the_attention_output(gate):
    """With w_gate = 0 every gate is sigmoid(0) = 1/2: the plain model with w_out halved."""
    gated, _, _ = build(make_cfg(model=gate), "cpu")
    plain, _, _ = build(make_cfg(), "cpu")
    state = {n: (0.5 * v if n.endswith("attn.w_out") else v)
             for n, v in gated.state_dict().items() if not n.endswith("attn.w_gate")}
    plain.load_state_dict(state, strict=True)
    with torch.no_grad():
        for block in gated.blocks:
            block.attn.w_gate.zero_()
        idx = torch.randint(0, 257, (2, 32))
        torch.testing.assert_close(gated(idx), plain(idx))


@pytest.mark.parametrize("gate", [{}, GATES[0]])
def test_looped_model_equals_its_unrolled_copy(gate):
    """2 shared blocks x 3 loops == a plain 6-block model holding the blocks repeated."""
    looped, scaling, _ = build(make_cfg(model={"depth": 2, "loop_count": 3, **gate}), "cpu")
    plain, plain_scaling, _ = build(make_cfg(model={"depth": 6, **gate}), "cpu")
    assert isinstance(looped, LoopedTransformer) and type(plain) is Transformer
    assert scaling == plain_scaling  # m_L counts applied blocks, so every multiplier matches

    def unrolled(name):
        if not name.startswith("blocks."):
            return [name]
        _, i, rest = name.split(".", 2)
        return [f"blocks.{loop * 2 + int(i)}.{rest}" for loop in range(3)]

    plain.load_state_dict({u: v for n, v in looped.state_dict().items() for u in unrolled(n)}, strict=True)
    idx = torch.randint(0, 257, (2, 32))
    trace = {}
    out = looped(idx, trace)
    assert torch.equal(out, plain(idx))
    assert {"loop0.block0.resid_in", "loop2.block1.mlp_branch_scaled", "resid_final"} <= trace.keys()

    lm_loss(out, idx).backward()
    lm_loss(plain(idx), idx).backward()
    copies = dict(plain.named_parameters())
    for name, p in looped.named_parameters():
        torch.testing.assert_close(p.grad, sum(copies[u].grad for u in unrolled(name)))
