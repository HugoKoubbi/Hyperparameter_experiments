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


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, scale: float):
        super().__init__()
        self.n_heads, self.head_dim, self.scale, self.backend = cfg.n_heads, cfg.head_dim, scale, cfg.attn_backend
        self.w_qkv = nn.Parameter(torch.empty(3 * cfg.width, cfg.width))  # rows: q | k | v
        self.w_out = nn.Parameter(torch.empty(cfg.width, cfg.width))
        self.rotary = Rotary(cfg.head_dim, cfg.context_length, cfg.rope_theta)

    def forward(self, x: torch.Tensor, trace: dict | None, prefix: str) -> torch.Tensor:
        B, T, W = x.shape
        q, k, v = F.linear(x, self.w_qkv).split(W, dim=-1)
        _record(trace, f"{prefix}.q", q)
        _record(trace, f"{prefix}.k", k)
        _record(trace, f"{prefix}.v", v)
        q, k, v = (t.view(B, T, self.n_heads, self.head_dim).transpose(1, 2) for t in (q, k, v))
        y = causal_attention(self.rotary(q), self.rotary(k), v, self.scale, self.backend)
        return F.linear(y.transpose(1, 2).reshape(B, T, W), self.w_out)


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
        self.attn_norm = RMSNorm(cfg.width, cfg.norm_eps)
        self.attn = Attention(cfg, scaling.attn_scale)
        self.mlp_norm = RMSNorm(cfg.width, cfg.norm_eps)
        self.mlp = SwiGLU(cfg)

    def forward(self, h: torch.Tensor, trace: dict | None, prefix: str) -> torch.Tensor:
        _record(trace, f"{prefix}.resid_in", h)
        x = self.attn_norm(h)
        _record(trace, f"{prefix}.attn_norm_out", x)
        a = self.attn(x, trace, f"{prefix}.attn")
        _record(trace, f"{prefix}.attn_branch", a)
        a = self.branch_multiplier * a
        _record(trace, f"{prefix}.attn_branch_scaled", a)
        h = h + a
        x = self.mlp_norm(h)
        _record(trace, f"{prefix}.mlp_norm_out", x)
        m = self.mlp(x, trace, f"{prefix}.mlp")
        _record(trace, f"{prefix}.mlp_branch", m)
        m = self.branch_multiplier * m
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
        self.final_norm = RMSNorm(cfg.width, cfg.norm_eps)
        self.readout = Readout(cfg.width, cfg.vocab_size)

    def forward(self, idx: torch.Tensor, trace: dict | None = None) -> torch.Tensor:
        if idx.shape[1] > self.cfg.context_length:
            raise ValueError(f"sequence length {idx.shape[1]} exceeds context_length {self.cfg.context_length}")
        h = self.embedding(idx)
        for i, block in enumerate(self.blocks):
            h = block(h, trace, f"block{i}")
        _record(trace, "resid_final", h)
        x = self.final_norm(h)
        _record(trace, "final_norm_out", x)
        logits = self.readout(x) * self.readout_multiplier
        _record(trace, "logits", logits)
        return logits


def lm_loss(logits: torch.Tensor, targets: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), reduction=reduction)
