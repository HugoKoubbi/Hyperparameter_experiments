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
    --calib-tokens 32768 --max-steps 8 --eval-every 2 --device cuda

# proposed pilot budget (NOT run): 1M calibration tokens at 4,096 tokens per Adam step (~244 steps),
# ~100k validation tokens (196 x 512), 256 test windows
python -m depthlab.compress --run-dir runs/fineweb_2b_completep --mode fit --cutoff K \
    --calib-tokens 1000000 --microbatch 8 --accumulation 1 --val-sequences 196 --test-sequences 256 \
    --eval-every 8 --latency --device cuda

# the other representative of each group (its own gates)
python -m depthlab.compress ... --mode fit --pattern last

# a saved gate artifact on the test windows
python -m depthlab.compress --run-dir runs/fineweb_2b_completep --mode evaluate \
    --gates runs/fineweb_2b_completep/compression/cutK_g2_first/fit/gates --device cuda
```

On the cluster, `cluster/submit_compress.sh` wraps these (one GPU, 1 h limit by default, `COMPRESS_TIME` to change):

```bash
bash cluster/submit_compress.sh runs/fineweb_2b_completep                # check, baseline, 8-step fit, reload
CUTOFF=8 PATTERN=last bash cluster/submit_compress.sh runs/fineweb_2b_completep
STAGE=pilot bash cluster/submit_compress.sh runs/fineweb_2b_completep    # the pilot above; only with a budget
# back on the laptop:
rsync -av --include 'compression/***' --exclude '*' <user>@<host>:Run_Ceremade/runs/fineweb_2b_completep/ \
    runs/fineweb_2b_completep/
```

**Step budget.** Adam moves each delta by at most about the learning rate per step. The fixed correction starts at
g = q = 2; on the test bed it is worse than naive pruning (g = 1), as the global rescale was on the target (below),
so the gates may need delta of about -0.7 or less, i.e. 70+ steps at lr 0.01. Count steps, not only tokens: the
earlier pilot setting (32,768 tokens per step) gave ~30 steps for 1M tokens. With two scalars per gated block, a
step's gradient is averaged over 4,096 positions, which leaves little noise.

`--cutoff` defaults to 0: a runnable default, not a reproduction of an earlier experiment. Outputs go to
`<run-dir>/compression/cut<K>_g<group>_<pattern>/<mode>/` unless `--out` is given (one folder per mode, so a later
baseline or evaluate run does not overwrite a fit): `results.json` (with the command-line arguments), `report.md`,
`arms.png` (NLL and KL of the four arms), `val_kl.png` (validation KL against calibration tokens), `factors.png`
(factors against the original block index, with q), and for a fit `gates/` (`gates.pt`, `gates.json`): source
checkpoint path and sha256, architecture and multipliers, plan, deltas and factors, settings, optimizer state, history,
split identities, RNG and code revision. Loading an artifact refuses another checkpoint (sha256) or another
architecture.

Every run also hashes all parameters and buffers of the loaded network (`network_fingerprint`) and keeps the teacher
logits of two test windows, before and after; `results.json` records both under `source_preservation`, and the run
stops with an error if either changed. `--mode check` prints the fingerprint.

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
10. The fingerprint of check 2 in real runs detects a one-ulp change of a single weight.

Against the code before this change: `depthlab/model.py` of commit 7eba4a9, loaded next to the current one with the
test bed's trained weights, gives bitwise the same logits as the current default forward, as all blocks with unit
float factors, and as all blocks with unit 0-dim tensor factors (the type the learned gates pass), on CPU and on MPS
(8 validation windows; max difference 0.0). This was a one-off check, not a test, because it reads the git history.

## Earlier layer skipping on the target (already on disk, not produced by this module)

`runs/fineweb_2b_completep/analysis/speculate_step_00007630_n4_t1[_rescaled].json` (`depthlab speculate`, run on the
cluster) holds teacher-forced losses of sub-networks of the target on validation windows 0-15 (8,192 tokens). These
windows are the default validation windows of this module, not its test windows. `--rescale` multiplied **every** kept
block by applied / kept: a global ratio, applied to an intact prefix too, which this module does not do.

| kept blocks | unscaled: NLL / KL | global rescale: NLL / KL |
|---|---|---|
| all 16 | 2.759 / 0 | — |
| 0, 2, ..., 14 (stride 2) | 5.370 / 2.551 | 5.977 / 3.168 (×2) |
| 0, 3, ..., 15 (stride 3) | 5.655 / 2.845 | 6.737 / 3.890 (×8/3) |
| 0-7 (first 8) | 5.698 / 2.861 | 5.874 / 3.040 (×2) |
| 0-11 (first 12) | 4.566 / 1.751 | 4.560 / 1.752 (×4/3) |

Removing one block alone costs 0.04-0.07 nats for blocks 0-4, 0.13 and 0.21 for blocks 5 and 6, and 0.29-0.54 for each
of blocks 7-15.

At cutoff 0 the stride-2 rows are exactly two arms of this module: unscaled = naive, ×2 = fixed (q = 2 on every kept
block; the same multiplier, bitwise the same computation). So on the target, the fixed correction is already known to
be worse than naive pruning at cutoff 0 on these windows. Whether learned factors do better is the open question; for
cutoffs > 0 the earlier rescale is not this module's fixed arm.

## What was executed (test bed only)

`runs/local_completep`, step 2000, CPU, cutoff 0 (retained [0, 2, ..., 14], 8 of 16 blocks), 32 test windows (8,192
tokens):

| arm | blocks | trainable | test NLL | ΔNLL | KL from teacher |
|---|---|---|---|---|---|
| teacher | 16 | 0 | 0.7293 | 0 | 0 |
| naive | 8 | 0 | 2.0258 | +1.297 | 1.268 |
| fixed (q = 2) | 8 | 0 | 2.1691 | +1.440 | 1.408 |
| learned, 8 steps (16,384 tokens) | 8 | 16 | 2.0900 | +1.361 | 1.331 |
| learned, 256 steps (524,288 tokens) | 8 | 16 | 1.9335 | +1.204 | 1.173 |

Full path identical (max logit difference 0.0); saved gates re-evaluate to the same numbers; network fingerprint and
teacher logits unchanged after every run; the 8-step run was repeated after the changes of this revision and gave
the same numbers to the last digit.

256 steps (lr 0.01, 2,048 tokens per step, 3 min on CPU): validation KL 1.396 (step 0, fixed) → 1.272 (16) → 1.202 (48)
→ 1.175 (128) → 1.158 (256), still decreasing; the last step was selected. Recovery (naive − learned) / (naive −
teacher) = 0.071. Factors after 256 steps, blocks 0, 2, ..., 14: attention 1.45 1.74 2.07 1.74 1.57 1.34 1.03 0.80;
MLP 2.00 2.68 1.36 1.76 1.62 1.55 1.39 1.01 — not a uniform q, and the last blocks move towards 1 or below. Time:
teacher forwards 78 s, student forward + backward 80 s, validation 15 s.

`cluster/sbatch/depth_compress.sbatch` (smoke stage) was run locally on CPU against a copy of the test bed, with
cutoff 4 and the last block of each group: check identical; test NLL teacher 0.7293, naive 1.2986, fixed 1.5147,
learned (8 steps) 1.4381; the reloaded gates gave the same numbers.

Prefill of 8 × 256 tokens on CPU, median of 10: 267 ms (teacher), 134 ms (naive), 134 ms (fixed), 133 ms (learned);
an earlier run on the same machine gave 204, 103, 119 ms, so CPU timings vary with load. Eight optimizer steps are a
smoke test, and 256 steps on a 13M byte-level model trained on 8M tokens say nothing about the target.

## Limits

- No KV cache: latency is one prefill forward, not autoregressive decoding; every arm keeps the whole checkpoint in
  memory (fewer executed parameters, not less resident memory). No physical export of the student.
- One device, no distributed evaluation (the repository is single-process); runs in the checkpoint's own precision.
- Losses are reduced in at least float32 (float64 inputs stay float64, for the gradient test).
- Not done (follow-ups of the brief): other cutoffs and depth budgets, shared attention/MLP factor, block-pair
  distillation, copied student weights, shared backbones across depths.
