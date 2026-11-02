"""Parameter count, training FLOPs and token budgets implied by a run configuration.

Everything is closed-form (no model is built). Conventions:

* FLOPs count multiply-adds as 2. Training = forward + backward = 3x the forward matmul cost,
  so every matmul weight costs 6 FLOPs per token (the "6N" rule). The embedding is a lookup
  and costs nothing; the readout is a matmul and does.
* Attention scores (QK^T and AV) add 12 * depth * width * context FLOPs per token for training
  (PaLM convention, full context, no causal discount; pass `causal_discount=True` to halve it).
* A looped model (loop_count > 1) has the parameters of `depth` blocks but applies
  depth * loop_count of them, so block FLOPs scale with the applied count, not the parameters.
* An attention gate adds a (attn_gate_dim x width) matmul per block; the sigmoid and the
  gating product are elementwise.
* RMSNorm, RoPE, SiLU and softmax are elementwise and ignored (<1% at the sizes used here).

Token budgets are "optimal" under different scaling-law assumptions; they disagree, so all are
returned. The Hoffmann et al. 2022 fit (MassiveText, 32k tokenizer) is only indicative for other
corpora and tokenizers.
"""

from __future__ import annotations

from .config import RunConfig

# Hoffmann et al. 2022 (Chinchilla), parametric fit L(N, D) = E + A / N^alpha + B / D^beta.
HOFFMANN = {"E": 1.69, "A": 406.4, "B": 410.7, "alpha": 0.34, "beta": 0.28}


def parameter_counts(cfg: RunConfig) -> dict:
    """Exact parameter counts of the `Transformer` in model.py (untied readout, no biases; loops share blocks)."""
    m = cfg.model
    W, F, L, V, G = m.width, m.ffn_dim, m.depth, m.vocab_size, m.attn_gate_dim
    per_block = 4 * W * W + G * W + 3 * W * F + 2 * W  # w_qkv + w_out + w_gate + w_gate_up + w_down + two norms
    non_embedding = L * per_block + W  # blocks + final norm
    return {
        "embedding": V * W,
        "readout": V * W,
        "per_block": per_block,
        "non_embedding": non_embedding,
        "total": non_embedding + 2 * V * W,
    }


def flops_per_token(cfg: RunConfig, causal_discount: bool = False) -> dict:
    """Training and forward FLOPs per token (context length = cfg.model.context_length)."""
    m = cfg.model
    W, F, V, T, G = m.width, m.ffn_dim, m.vocab_size, m.context_length, m.attn_gate_dim
    L = m.depth * m.loop_count  # blocks applied per token
    matmul_params = L * (4 * W * W + G * W + 3 * W * F) + V * W  # matmul weights applied per token
    attention = 12 * L * W * T * (0.5 if causal_discount else 1.0)
    return {
        "matmul_params": matmul_params,
        "train_matmul": 6 * matmul_params,
        "train_attention": attention,
        "train": 6 * matmul_params + attention,
        "forward": 2 * matmul_params + attention / 3,
    }


def _hoffmann_optimal_tokens(n_params: float) -> float:
    """Tokens D that make a model with n_params compute-optimal under the Hoffmann fit."""
    a, b, A, B = HOFFMANN["alpha"], HOFFMANN["beta"], HOFFMANN["A"], HOFFMANN["B"]
    g = (a * A / (b * B)) ** (1 / (a + b))
    return (n_params / g) ** (a / b) / g


def _hoffmann_optimal_for_flops(flops: float) -> tuple[float, float]:
    """Compute-optimal (N, D) for a 6ND budget under the Hoffmann fit."""
    a, b, A, B = HOFFMANN["alpha"], HOFFMANN["beta"], HOFFMANN["A"], HOFFMANN["B"]
    g = (a * A / (b * B)) ** (1 / (a + b))
    n = g * (flops / 6) ** (b / (a + b))
    return n, flops / (6 * n)


def compute_budget(cfg: RunConfig, tokens: int | None = None, causal_discount: bool = False) -> dict:
    """Parameters, FLOPs and optimal token counts for `cfg`.

    `tokens` defaults to cfg.train.train_tokens. Returned token budgets (all in tokens):
      chinchilla_20x_total          20 * total parameters
      chinchilla_20x_non_embedding  20 * non-embedding parameters
      hoffmann_fit                  D at which this model size is compute-optimal (Hoffmann fit)
      overtrained_100x              100 * total parameters (inference-oriented, Llama-style)
    `at_run_flops` gives the compute-optimal (params, tokens) for the FLOPs this run actually uses.
    """
    tokens = cfg.train.train_tokens if tokens is None else tokens
    params = parameter_counts(cfg)
    per_token = flops_per_token(cfg, causal_discount)
    total_flops = per_token["train"] * tokens
    n_total, n_core = params["total"], params["non_embedding"]
    optimal = {
        "chinchilla_20x_total": 20 * n_total,
        "chinchilla_20x_non_embedding": 20 * n_core,
        "hoffmann_fit": _hoffmann_optimal_tokens(n_total),
        "overtrained_100x": 100 * n_total,
    }
    n_opt_h, d_opt_h = _hoffmann_optimal_for_flops(total_flops)
    n_opt_20 = (total_flops / 120) ** 0.5  # C = 6 N D with D = 20 N
    return {
        "params": params,
        "flops_per_token": per_token,
        "tokens": tokens,
        "tokens_per_param": tokens / n_total,
        "train_flops": total_flops,
        "train_flops_6nd": 6 * n_total * tokens,  # the usual rule of thumb, for comparison
        "optimal_tokens": optimal,
        "tokens_over_optimal": {name: tokens / value for name, value in optimal.items()},
        "at_run_flops": {
            "chinchilla_20x": {"params": n_opt_20, "tokens": 20 * n_opt_20},
            "hoffmann_fit": {"params": n_opt_h, "tokens": d_opt_h},
        },
    }


def format_budget(b: dict) -> str:
    p, f = b["params"], b["flops_per_token"]
    lines = [
        f"parameters: total {p['total']:,}  non-embedding {p['non_embedding']:,}  "
        f"(embedding {p['embedding']:,} + readout {p['readout']:,})",
        f"FLOPs/token (train): {f['train']:.3e}  = matmul {f['train_matmul']:.3e} + attention {f['train_attention']:.3e}",
        f"training tokens: {b['tokens']:,}  ({b['tokens_per_param']:.1f} per parameter)",
        f"training FLOPs: {b['train_flops']:.3e}  (6*N*D rule of thumb: {b['train_flops_6nd']:.3e})",
        "optimal token counts for this model size:",
    ]
    for name, value in b["optimal_tokens"].items():
        lines.append(f"  {name:30s} {value:>16,.0f}  (run uses {b['tokens_over_optimal'][name]:.2f}x)")
    lines.append("compute-optimal (params, tokens) for the FLOPs this run uses:")
    for name, value in b["at_run_flops"].items():
        lines.append(f"  {name:30s} N={value['params']:,.0f}  D={value['tokens']:,.0f}")
    return "\n".join(lines)
