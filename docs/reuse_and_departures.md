# Reuse audit and architecture departures

## Reuse

| Source | Status of reuse | License |
|---|---|---|
| `HugoKoubbi/assignment1-basics` @ `d993522` (checked: same commit as the brief) | **No code copied.** Its own `AGENTS.md` asks AI agents not to write code into that coursework repository, so it was read only, and the research package was written separately. Conventions kept: interleaved-pair RoPE, a fused gate/up SwiGLU layout, RoPE tables as buffers, and pre-norm blocks. | MIT (Stanford CS336 scaffold) |
| `EleutherAI/nanoGPT-mup` @ `88458c3` | **No code copied.** The parameter grouping and multipliers were reimplemented from S1 Table 1, using S3 as a cross-check. | MIT |
| Qiu et al., *Gated Attention for Large Language Models* (arXiv:2505.06708, S4 in the spec) | **No code copied.** `GatedAttention` was written from the paper's description of the gate: `Y' = Y ⊙ σ(X W_θ)`, where X is the pre-normed block input. The authors' released code was not read. Departures: only head-specific `headwise` and head-shared `tokenwise` gates are implemented (their best variant, `elementwise` G1, is not); the positions are G1 (`sdpa_output`), G5 (`dense_output`) and the query, key and value projections (`query`/`key`/`value`, a scalar per token and head); at G5, `headwise` gates blocks of head_dim channels of the w_out output. The attention-sink statistic (`first_token_attention`) follows the paper's "share of attention on the first token" but leaves out query 0 and is measured on our probe windows, not BOS-started documents. | — |

Problems in the coursework code, from the brief Sec. 3, are avoided as follows:
- One `RMSNorm` per branch (`attn_norm`, `mlp_norm`).
- Norm gain starts at 1.
- Init std is set per role by a single function, applied once.
- `max_seq_len` is taken from the config.
- The branch multiplier is `m_L^−α`, not `depth^α`.
- PyTorch AdamW is used with per-group multipliers that the schedule keeps fixed.
- CUDA/CPU device is explicit.
- Data preparation is separate from training.

## Departures from S1's experimental architecture

This is an **architectural adaptation**, not a replication of S1.

| Aspect | S1 (Sec. 3) | depthlab default |
|---|---|---|
| Norm | LayerNorm with gain and bias | RMSNorm, gain only |
| Positions | ALiBi | RoPE (θ = 10000, interleaved pairs) |
| MLP | ReLU², ffn = 4N | SwiGLU, ffn configurable (704 at width 256) |
| Embeddings | untied | untied (same) |
| Biases | present in LayerNorm | none |
| Attention scale | "QᵀK/N" (see spec, issue 4) | `1/head_dim` by default, recorded per run |
| Attention gate | none | none by default; `model.attn_gate` adds the S4 sigmoid gate (spec, issue 8) |
| Tokenizer / data | GPT-2, SlimPajama, seq 2048 | smoke: byte-level TinyStories, seq 128; campaign: not chosen yet |
| Adam ε base | 1e-16 | 1e-16 (same) |
| Betas | (0.9, 0.95) | (0.9, 0.95) (same) |
| Schedule | warmup min(10%, 375M tokens), linear decay to 0 | token warmup + linear decay to `min_lr_ratio` (same shape) |
