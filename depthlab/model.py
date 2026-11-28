"""Decoder-only transformer: pre-norm RMSNorm, RoPE, bias-free projections, SwiGLU, untied readout.

Parameters are allocated empty; parameterization.init_parameters is the only initializer.
Forward multipliers (residual branch, readout, attention scale) come from a Scaling object,
so there is one forward path for training, evaluation and generation.

Pass a dict as `trace` to record detached intermediate activations for probes.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .config import ModelConfig
from .parameterization import Scaling


def _record(trace: dict | None, key: str, value: torch.Tensor) -> None:
    if trace is not None:
        trace[key] = value.detach()


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x32 = x.float()
        normed = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (normed * self.weight.float()).to(x.dtype)


class LayerNorm(nn.Module):
    """LayerNorm in fp32 with a gain and (optionally) a bias, both allocated empty (init_parameters fills 1 and 0)."""

    def __init__(self, dim: int, eps: float, bias: bool = True):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.empty(dim))
        self.bias = nn.Parameter(torch.empty(dim)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = None if self.bias is None else self.bias.float()
        return F.layer_norm(x.float(), self.weight.shape, self.weight.float(), b, self.eps).to(x.dtype)


def make_norm(kind: str, dim: int, eps: float, bias: bool = True) -> nn.Module:
    """`rmsnorm`: gain only (the default); `layernorm`: gain and bias (Complete^(d)P's norms have both)."""
    return RMSNorm(dim, eps) if kind == "rmsnorm" else LayerNorm(dim, eps, bias)


class Rotary(nn.Module):
    """RoPE on interleaved pairs (x[2i], x[2i+1]); tables are derived buffers, not state."""

    def __init__(self, head_dim: int, max_len: int, theta: float):
        super().__init__()
        inv_freq = theta ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
        angles = torch.outer(torch.arange(max_len, dtype=torch.float64), inv_freq)
        self.register_buffer("cos", angles.cos().float(), persistent=False)
        self.register_buffer("sin", angles.sin().float(), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, H, T, D)
        T = x.shape[-2]
        cos, sin = self.cos[:T].to(x.dtype), self.sin[:T].to(x.dtype)
        x1, x2 = x[..., 0::2], x[..., 1::2]
        return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


def causal_attention(q, k, v, scale: float, backend: str) -> torch.Tensor:
    """softmax(q k^T * scale + causal mask) v, with an explicit scale on both backends."""
    if backend == "sdpa":
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale)
    T = q.shape[-2]
    scores = (q @ k.transpose(-2, -1)) * scale
    future = torch.ones(T, T, dtype=torch.bool, device=q.device).triu(1)
    scores = scores.masked_fill(future, float("-inf"))
    return scores.softmax(dim=-1) @ v


def first_token_attention(q: torch.Tensor, k: torch.Tensor, scale: float) -> torch.Tensor:
    """Attention-sink statistic per head: mean attention probability that queries t >= 1 put on position 0.

    Materializes the (B, H, T, T) probabilities in fp32, so it runs only when a trace is requested.
    Query 0 is left out because it can only attend to itself.
    """
    T = q.shape[-2]
    scores = (q.float() @ k.float().transpose(-2, -1)) * scale
    future = torch.ones(T, T, dtype=torch.bool, device=q.device).triu(1)
    probs = scores.masked_fill(future, float("-inf")).softmax(dim=-1)
    return probs[..., 1:, 0].mean(dim=(0, 2))  # (H,)


def attention_logit_stats(q: torch.Tensor, k: torch.Tensor, scale: float) -> torch.Tensor:
    """Per head (H, 3): the largest |logit| q.k * scale over causal pairs, the logits' sd over causal pairs, and the
    mean entropy (nats) of the attention distributions of queries t >= 1. Logit growth is what QK-norm prevents;
    an entropy near 0 means heads that look at a single token. Runs only when a trace is requested."""
    T = q.shape[-2]
    scores = (q.float() @ k.float().transpose(-2, -1)) * scale
    past = torch.ones(T, T, dtype=torch.bool, device=q.device).tril()
    valid = scores.masked_select(past.expand_as(scores)).view(*scores.shape[:2], -1)  # (B, H, causal pairs)
    probs = scores.masked_fill(~past, float("-inf")).softmax(dim=-1)[..., 1:, :]
    ent = -(probs * probs.clamp_min(1e-30).log()).sum(-1).mean(dim=(0, 2))
    return torch.stack([valid.abs().amax(dim=(0, 2)), valid.std(dim=2).mean(0), ent], dim=-1)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, scale: float):
        super().__init__()
        self.n_heads, self.head_dim, self.scale, self.backend = cfg.n_heads, cfg.head_dim, scale, cfg.attn_backend
        self.w_qkv = nn.Parameter(torch.empty(3 * cfg.width, cfg.width))  # rows: q | k | v
        self.w_out = nn.Parameter(torch.empty(cfg.width, cfg.width))
        self.rotary = Rotary(cfg.head_dim, cfg.context_length, cfg.rope_theta)
        if cfg.qk_norm:  # one gain of size head_dim, shared by all heads (Complete^(d)P); no bias
            self.q_norm = make_norm(cfg.norm, cfg.head_dim, cfg.norm_eps, bias=False)
            self.k_norm = make_norm(cfg.norm, cfg.head_dim, cfg.norm_eps, bias=False)

    def heads(self, x: torch.Tensor, trace: dict | None, prefix: str) -> torch.Tensor:
        """Per-head attention output, shape (B, H, T, D)."""
        B, T, W = x.shape
        q, k, v = F.linear(x, self.w_qkv).split(W, dim=-1)
        _record(trace, f"{prefix}.q", q)
        _record(trace, f"{prefix}.k", k)
        _record(trace, f"{prefix}.v", v)
        q, k, v = (t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2) for t in (q, k, v))
        return self.attend(q, k, v, trace, prefix)

    def attend(self, q, k, v, trace: dict | None, prefix: str) -> torch.Tensor:
        """[QK-norm +] RoPE + causal attention on (B, H, T, D) projections; records the output and the sink statistic."""
        if hasattr(self, "q_norm"):
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = self.rotary(q), self.rotary(k)
        y = causal_attention(q, k, v, self.scale, self.backend)
        _record(trace, f"{prefix}.attn_out", y)
        if trace is not None:
            _record(trace, f"{prefix}.attn_sink", first_token_attention(q, k, self.scale))
            _record(trace, f"{prefix}.attn_logits", attention_logit_stats(q, k, self.scale))
        return y

    def forward(self, x: torch.Tensor, trace: dict | None, prefix: str) -> torch.Tensor:
        B, T, W = x.shape
        return F.linear(self.heads(x, trace, prefix).transpose(1, 2).reshape(B, T, W), self.w_out)


class GatedAttention(Attention):
    """Attention times a sigmoid gate computed from the block input (Qiu et al. 2025, arXiv:2505.06708).

    The gate sigmoid(x w_gate^T) holds one scalar per (token, head) (`headwise`) or per token
    (`tokenwise`). At `sdpa_output` (their G1) it scales each head's output before w_out. At
    `dense_output` (their G5) it scales the w_out output; there `headwise` gates n_heads contiguous
    blocks of head_dim channels, which are not heads any more since w_out mixes them. At `query`,
    `key` or `value` it scales that projection, per head, before attention.
    """

    def __init__(self, cfg: ModelConfig, scale: float):
        super().__init__(cfg, scale)
        self.position = cfg.attn_gate_position
        self.w_gate = nn.Parameter(torch.empty(cfg.attn_gate_dim, cfg.width))

    def heads(self, x: torch.Tensor, trace: dict | None, prefix: str) -> torch.Tensor:
        if self.position not in ("query", "key", "value"):
            return super().heads(x, trace, prefix)
        B, T, W = x.shape
        q, k, v = F.linear(x, self.w_qkv).split(W, dim=-1)
        _record(trace, f"{prefix}.q", q)
        _record(trace, f"{prefix}.k", k)
        _record(trace, f"{prefix}.v", v)
        q, k, v = (t.view(B, T, self.n_heads, self.head_dim) for t in (q, k, v))  # (B, T, H, D)
        gate = torch.sigmoid(F.linear(x, self.w_gate))  # (B, T, n_heads) or (B, T, 1)
        _record(trace, f"{prefix}.gate_score", gate)
        if self.position == "query":
            q = q * gate.unsqueeze(-1)
        elif self.position == "key":
            k = k * gate.unsqueeze(-1)
        else:
            v = v * gate.unsqueeze(-1)
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        return self.attend(q, k, v, trace, prefix)

    def forward(self, x: torch.Tensor, trace: dict | None, prefix: str) -> torch.Tensor:
        B, T, W = x.shape
        if self.position in ("query", "key", "value"):
            return super().forward(x, trace, prefix)  # heads() already applied the gate
        if self.position == "sdpa_output":
            y = self.heads(x, trace, prefix).transpose(1, 2)  # (B, T, H, D)
        else:
            y = super().forward(x, trace, prefix)
            _record(trace, f"{prefix}.dense_out", y)
            y = y.view(B, T, self.n_heads, self.head_dim)
        gate = torch.sigmoid(F.linear(x, self.w_gate))  # (B, T, n_heads) or (B, T, 1)
        _record(trace, f"{prefix}.gate_score", gate)
        y = (y * gate.unsqueeze(-1)).reshape(B, T, W)
        if self.position == "dense_output":
            return y
        _record(trace, f"{prefix}.attn_out_gated", y)
        return F.linear(y, self.w_out)


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w_gate_up = nn.Parameter(torch.empty(2 * cfg.ffn_dim, cfg.width))  # rows: gate | up
        self.w_down = nn.Parameter(torch.empty(cfg.width, cfg.ffn_dim))

    def forward(self, x: torch.Tensor, trace: dict | None, prefix: str) -> torch.Tensor:
        gate, up = F.linear(x, self.w_gate_up).chunk(2, dim=-1)
        act = F.silu(gate) * up
        _record(trace, f"{prefix}.gate", gate)
        _record(trace, f"{prefix}.up", up)
        _record(trace, f"{prefix}.act", act)
        return F.linear(act, self.w_down)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, scaling: Scaling):
        super().__init__()
        self.branch_multiplier = scaling.residual_multiplier
        self.attn_norm = make_norm(cfg.norm, cfg.width, cfg.norm_eps)
        self.attn = (Attention if cfg.attn_gate == "none" else GatedAttention)(cfg, scaling.attn_scale)
        self.mlp_norm = make_norm(cfg.norm, cfg.width, cfg.norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, h: torch.Tensor, trace: dict | None, prefix: str, branch_scale: float = 1.0,
                factors: tuple | None = None) -> torch.Tensor:
        """`branch_scale` multiplies both branch multipliers (1.0 = the trained network; see Transformer.forward).

        `factors` = (g_attention, g_mlp), floats or 0-dim tensors, multiplies each branch's multiplier on top of that:
        h + s g_attention attn(norm(h)), then + s g_mlp mlp(norm(.)). None leaves the block as trained.
        """
        multiplier = self.branch_multiplier * branch_scale
        attn_multiplier, mlp_multiplier = (multiplier, multiplier) if factors is None else (
            multiplier * factors[0], multiplier * factors[1])
        _record(trace, f"{prefix}.resid_in", h)
        x = self.attn_norm(h)
        _record(trace, f"{prefix}.attn_norm_out", x)
        a = self.attn(x, trace, f"{prefix}.attn")
        _record(trace, f"{prefix}.attn_branch", a)
        a = attn_multiplier * a
        _record(trace, f"{prefix}.attn_branch_scaled", a)
        h = h + a
        x = self.mlp_norm(h)
        _record(trace, f"{prefix}.mlp_norm_out", x)
        m = self.mlp(x, trace, f"{prefix}.mlp")
        _record(trace, f"{prefix}.mlp_branch", m)
        m = mlp_multiplier * m
        _record(trace, f"{prefix}.mlp_branch_scaled", m)
        return h + m


class Readout(nn.Module):
    """Bias-free unembedding; unlike nn.Linear it runs no default initializer."""

    def __init__(self, width: int, vocab_size: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab_size, width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig, scaling: Scaling):
        super().__init__()
        self.cfg = cfg
        self.readout_multiplier = scaling.readout_multiplier
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.width, _weight=torch.empty(cfg.vocab_size, cfg.width))
        self.blocks = nn.ModuleList(Block(cfg, scaling) for _ in range(cfg.depth))
        self.final_norm = make_norm(cfg.norm, cfg.width, cfg.norm_eps)
        self.readout = Readout(cfg.width, cfg.vocab_size)

    def forward(self, idx: torch.Tensor, trace: dict | None = None, layers: list[int] | None = None,
                branch_scale: float = 1.0, branch_factors: list[tuple] | None = None,
                block_overrides: dict | None = None) -> torch.Tensor:
        """Logits of the full network, or of the sub-network that applies only `layers`.

        `layers` lists positions in the applied stack (0 .. depth * loop_count - 1, see `applied_blocks`), in the
        order they run; skipped blocks are not computed. `branch_scale` multiplies every applied branch, e.g.
        applied / len(layers) to keep the total residual step of a uniformly thinned stack. `branch_factors` gives
        one (g_attention, g_mlp) pair per applied position (see Block.forward), e.g. learned residual factors.
        `block_overrides` maps an applied position to a module with Block's forward signature that runs in place of
        that block (e.g. an adapted copy; the network's own block is then not used).
        """
        if idx.shape[1] > self.cfg.context_length:
            raise ValueError(f"sequence length {idx.shape[1]} exceeds context_length {self.cfg.context_length}")
        e = self.embedding(idx)
        if self.cfg.embedding_multiplier != 1.0:
            e = e * self.cfg.embedding_multiplier
        h = self.backbone(e, trace, layers, branch_scale, branch_factors, block_overrides)
        _record(trace, "resid_final", h)
        x = self.final_norm(h)
        _record(trace, "final_norm_out", x)
        logits = self.readout(x) * self.readout_multiplier
        _record(trace, "logits", logits)
        return logits

    def applied_blocks(self) -> list[tuple[str, Block]]:
        """(trace prefix, block) for every residual block of a full forward, in order."""
        return [(f"block{i}", block) for i, block in enumerate(self.blocks)]

    def backbone(self, h: torch.Tensor, trace: dict | None, layers: list[int] | None = None,
                 branch_scale: float = 1.0, branch_factors: list[tuple] | None = None,
                 block_overrides: dict | None = None) -> torch.Tensor:
        applied = self.applied_blocks()
        positions = list(range(len(applied))) if layers is None else list(layers)
        if branch_factors is not None and len(branch_factors) != len(positions):
            raise ValueError(f"{len(branch_factors)} branch factor pairs for {len(positions)} applied blocks")
        for j, position in enumerate(positions):
            prefix, block = applied[position]
            if block_overrides is not None and position in block_overrides:
                block = block_overrides[position]
            h = block(h, trace, prefix, branch_scale, None if branch_factors is None else branch_factors[j])
        return h


class LoopedTransformer(Transformer):
    """Weight-shared depth: the `depth` blocks run in sequence `loop_count` times.

    Same parameters as a `depth`-block Transformer; the forward applies depth * loop_count
    residual blocks, and equals a plain Transformer of that depth holding repeated block copies.
    """

    def applied_blocks(self) -> list[tuple[str, Block]]:
        return [(f"loop{loop}.block{i}", block) for loop in range(self.cfg.loop_count) for i, block in enumerate(self.blocks)]


def build_model(cfg: ModelConfig, scaling: Scaling) -> Transformer:
    """Plain or looped stack; `Block` picks gated or plain attention from cfg.attn_gate, so both compose."""
    return (LoopedTransformer if cfg.loop_count > 1 else Transformer)(cfg, scaling)


def z_loss_term(logits: torch.Tensor) -> torch.Tensor:
    """Mean over tokens of logsumexp(logits)^2 (the z-loss of PaLM; Complete^(d)P trains with it)."""
    return logits.float().logsumexp(dim=-1).pow(2).mean()


def lm_loss(logits: torch.Tensor, targets: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), reduction=reduction)
