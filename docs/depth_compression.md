# Depth compression with learned residual factors (frozen backbone)

Does a trained CompleteP model survive the removal of blocks if the residual step size is restored, and then learned?
The full network is never modified: every original parameter is frozen and only two scalars per retained compressed
block are fitted. This tests compensation after pruning; it is not a claim that CompleteP guarantees compressibility,
and an improvement alone is not evidence of a neural-ODE limit.

Code: `depthlab/compress.py` (everything below) and two optional arguments of the forward pass in `depthlab/model.py`.
Tests: `tests/test_compress.py`.

## The model, as found in this repository

| | |
|---|---|
| Target checkpoint | `runs/fineweb_2b_completep` (cluster): 512 × 16, SwiGLU 1024, BPE vocabulary 4096, context 512, 46,154,240 parameters (41,959,424 in the 16 blocks), AdamW, 2.0B FineWeb tokens, fp32 |
| Unit of removal | one `Block`: attention branch then MLP branch (layer = block, not a single branch) |
| Block | pre-norm: `u = h + s attn(RMSNorm(h))`, `out = u + s mlp(RMSNorm(u))`; RMSNorm with a gain, no biases, no dropout, RoPE |
| Residual multiplier | `s = m_L^(-alpha)` with `m_L = applied depth / base_depth`, the same on both branches (`Block.branch_multiplier`). Target: alpha = 1, base_depth = 2, L = 16, so **s = 1/8**, not 1/L |
| Readout | untied, multiplied by 1/m_w (0.5 for the target) |
| Checkpoint | full state `checkpoints/step_*/state.pt`: model, optimizer, config and hash, dataset manifest path and sha256 |
| Data | manifest shards; train and validation splits are disjoint documents; windows of T + 1 tokens, targets shifted by one, crossing documents, no padding and no EOS mask (every position is a valid target) |

The target's weights and `data/fineweb_2b` are on the cluster only. Everything was validated locally on the
**test bed** `runs/local_completep`: CompleteP, alpha = 1, 256 × 16 (also s = 1/8), 12,985,088 parameters, TinyStories
bytes, 8.2M training tokens. Its numbers below check the pipeline; they are not research results.

## The intervention

`Transformer.forward(idx, layers=plan.layers, branch_factors=[(g_attn, g_mlp), ...])` runs only the listed blocks, in
order, the skipped ones not computed, and multiplies each branch's multiplier: `u = h + s g_attn attn(...)`,
`out = u + s g_mlp mlp(...)`. Without these arguments the forward is the trained network, bitwise.

**Plan** (`make_plan`, checked by `validate_plan`): blocks `[0, cutoff)` run unchanged with g = 1. The suffix is cut
into consecutive groups of 2; the first block of each group runs (`--pattern last`: the last, a separate ablation with
its own gates). A group of q blocks has the fixed correction g = q (q steps of size s become one of size q s). A last
group of one block keeps g = 1 and no gate. Example L = 10, cutoff 2: retained [0, 1, 2, 4, 6, 8], corrections
[1, 1, 2, 2, 2, 2] (not the global ratio 10/6).

**Arms** (same plan and windows): teacher (all blocks), naive (g = 1), fixed (g = q), learned (g = q exp(delta), delta
initialized at 0, float32, one scalar for attention and one for the MLP of each gated block; `ResidualGates`).

**Objective**: forward KL from the teacher at temperature 1, `sum_v p_t (log p_t - log p_s)`, in float32, averaged over
all target positions; the teacher's soft distribution on the same ground-truth prefixes. Accumulated microbatches are
normalized by the total number of tokens of the step. Optional ground-truth cross-entropy term `--ce-weight`
(default 0). Adam, constant learning rate (`--lr`, default 0.01, a starting hypothesis), weight decay 0, no bounds,
no clipping, no penalty on delta. A non-finite KL, gradient or gate stops the fit.

**Autograd**: every network parameter has `requires_grad=False` and the model is in eval mode; the teacher runs under
`no_grad`; the student runs with autograd, so the gradient reaches early gates through the later frozen blocks. The
optimizer holds exactly the two delta tensors (asserted).

**Data discipline**: calibration windows come from the training split, in the order of a permutation seeded by
`--seed` (`calibration_windows`); validation and test are the first `--val-sequences` and the next
`--test-sequences` windows of the validation split (`heldout_windows`): disjoint ranges, from documents never trained
on. The gates of the lowest validation KL are kept, step 0 (= the fixed correction) included; the test set is used
only for the final table. The manifest must have the sha256 recorded in the checkpoint (same tokenizer and splits).
Window ids, token counts, seed, tokenizer identity and context length are written to `results.json` and the artifact.

## Commands

From the repository root, with the project's environment:

```bash
python -m pytest tests/test_compress.py                                      # the invariants below

# full-model invariance (loading + bitwise identity of the full path)
python -m depthlab.compress --run-dir runs/fineweb_2b_completep --mode check --device cuda

# teacher / naive / fixed on the test windows, with prefill timing
python -m depthlab.compress --run-dir runs/fineweb_2b_completep --mode baseline --cutoff K --latency --device cuda

# smoke fit (a few optimizer steps)
python -m depthlab.compress --run-dir runs/fineweb_2b_completep --mode fit --cutoff K \
    --calib-tokens 65536 --max-steps 8 --eval-every 2 --device cuda

# proposed pilot budget (NOT run): 1M calibration tokens, ~100k validation tokens (196 x 512), 256 test windows
python -m depthlab.compress --run-dir runs/fineweb_2b_completep --mode fit --cutoff K \
    --calib-tokens 1000000 --val-sequences 196 --test-sequences 256 --microbatch 16 --accumulation 4 \
    --eval-every 5 --latency --device cuda

# the other representative of each group (its own gates)
python -m depthlab.compress ... --mode fit --pattern last

# a saved gate artifact on the test windows
python -m depthlab.compress --run-dir runs/fineweb_2b_completep --mode evaluate --gates <out>/gates --device cuda
```

`--cutoff` defaults to 0: a runnable default, not a reproduction of an earlier experiment. Outputs go to
`<run-dir>/compression/cut<K>_g<group>_<pattern>/` unless `--out` is given: `results.json`, `report.md`, `arms.png`
(NLL and KL of the four arms), `val_kl.png` (validation KL against calibration tokens), `factors.png` (factors against
the original block index, with q), and `gates/` (`gates.pt`, `gates.json`): source checkpoint path and sha256,
architecture and multipliers, plan, deltas and factors, settings, optimizer state, history, split identities, RNG and
code revision. Loading an artifact refuses another checkpoint (sha256) or another architecture.

The validation split must hold `val + test` windows of the context length (an error says so otherwise). The teacher's
training run logged its validation loss on the first 128 validation windows but selected nothing with it.

## Checks (tests/test_compress.py, tiny models, CPU)

1. Full path: no layers/factors, and all blocks with unit factors, give logits bitwise equal to the unwrapped forward
   (plain and looped stacks).
2. Source preservation: every parameter and buffer is bitwise unchanged after fitting; full logits unchanged.
3. Trainable set: only `delta_attn`, `delta_mlp`; the first and last gated blocks get finite non-zero gradients.
4. Autograd: gate gradients equal central differences to 1e-6 (relative) in a float64 network (RMSNorm kept in
   float64 for that test only; the repository's norm computes in float32).
5. Mask: forward hooks show the dropped blocks never run and the retained ones run once, in order.
6. Scaling: with identical constant branch outputs, a prefix and an odd suffix, the fixed correction keeps the total
   displacement and naive pruning scales it by retained / total.
7. Loss: zero KL for identical distributions; masked positions do not affect KL or NLL; the teacher NLL equals the
   repository's `train.evaluate` on the same windows.
8. Serialization: reloaded gates give bitwise identical student logits; another checkpoint hash or architecture is
   refused.
9. Isolation: fitting one configuration leaves another configuration's gates and the full network unchanged.

## What was executed (test bed only)

`runs/local_completep`, step 2000, CPU, cutoff 0 (retained [0, 2, ..., 14], 8 of 16 blocks), 32 test windows (8,192
tokens):

| arm | blocks | trainable | test NLL | ΔNLL | KL from teacher |
|---|---|---|---|---|---|
| teacher | 16 | 0 | 0.7293 | 0 | 0 |
| naive | 8 | 0 | 2.0258 | +1.297 | 1.268 |
| fixed (q = 2) | 8 | 0 | 2.1691 | +1.440 | 1.408 |
| learned, 8 steps (16,384 tokens) | 8 | 16 | 2.0900 | +1.361 | 1.331 |

Full path identical (max logit difference 0.0); saved gates re-evaluate to the same numbers; source sha256 unchanged.
Prefill of 8 × 256 tokens on CPU: 204 ms (teacher), 103 ms (naive), 119 ms (fixed), median of 10. Eight optimizer steps
are a smoke test: they say nothing about what the gates can recover.

## Limits

- No KV cache: latency is one prefill forward, not autoregressive decoding; every arm keeps the whole checkpoint in
  memory (fewer executed parameters, not less resident memory). No physical export of the student.
- One device, no distributed evaluation (the repository is single-process); runs in the checkpoint's own precision.
- Losses are reduced in at least float32 (float64 inputs stay float64, for the gradient test).
- Not done (follow-ups of the brief): other cutoffs and depth budgets, shared attention/MLP factor, block-pair
  distillation, copied student weights, shared backbones across depths.
