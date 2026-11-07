# Seed-conditioned hyperparameter transfer campaign

## Purpose

This document is the implementation and run protocol for testing whether a small Transformer can transfer
not only population-optimal hyperparameters, but also a seed-conditioned training landscape to a larger
Transformer when both initializations approximate the same random depth path.

The campaign combines four questions:

1. Does ordinary hyperparameter transfer hold after averaging over initialization seeds?
2. In the Depth-muP regime (`alpha = 0.5`), is transfer stronger when the proxy and target share the same
   limiting depth noise?
3. Does that matched-seed advantage disappear as `alpha` approaches `1`, where initialization fluctuations
   should vanish?
4. Can module- and depth-dependent optimizer multipliers be predicted from measured functional responses,
   then transferred across width, depth, batch size and token horizon with much less black-box search?

The current weak-error result motivates Questions 1-3 but proves only convergence of expectations. A
seed-conditioned conclusion is a stronger conjecture. Do not describe matched-seed transfer as a consequence
of the theorem.

## Non-negotiable experimental distinctions

Keep these sources of randomness separate in every run record:

- `init_seed`: model initialization and the proposed depth-noise coupling;
- `data_seed`: order of training examples, already represented by `data.data_seed`;
- `sampling_seed`: generation-only randomness;
- dropout seed, if dropout is added later.

The first campaign varies only `init_seed`. Keep `data_seed` fixed within every paired comparison. A later
campaign may couple minibatch noise separately.

Passing the same integer to PyTorch is not evidence that two model sizes approximate the same random depth
path. Treat the following as different experimental conditions:

1. `independent`: unrelated initialization seeds;
2. `same_integer`: the current initializer with the same integer at both sizes;
3. `coordinate`: counter-based random keys aligned by module, normalized depth cell, head/neuron and tensor
   coordinate;
4. `brownian_output`: a coarse-to-fine Gaussian refinement applied at the residual-output contribution level.

Condition 4 is the hypothesis-aligned coupling. Conditions 1-3 are controls.

## Repository state and existing capabilities

The following are already implemented and should be reused:

- presets `depth_mup_adamw`, `completep` and `alpha_family`;
- `train.seed` and `data.data_seed`;
- immutable resolved configs, config hashes, initialization snapshots and bitwise resume;
- learning-rate sweep generation in `cluster/submit_lr_sweep.py`;
- `probe`, `layers`, `weights` and `plot`;
- FineWeb configs, budget reports, chained Slurm jobs and W&B logging.

The following are not implemented and must not be simulated by silently reusing an unrelated option:

- initialization families coupled across depths;
- branch-specific exponents for attention and MLP;
- optimizer multipliers by module type and normalized depth;
- Complete(d)P batch/token-horizon scaling;
- matched-seed transfer matrices and their statistical summaries;
- Query-Key normalization.

Do not change existing configs or run directories. Put all new configs under `configs/seed_transfer/`, runs
under `runs/seed_transfer/`, and campaign summaries under `results/seed_transfer/`.

## Scientific hypotheses

### H1. Population transfer

After applying the prescribed width/depth scaling, the mean validation-loss landscape over initialization
seeds transfers from proxy to target models even when their seeds are independent.

Primary statistic: correlation of the seed-averaged loss across the same learning-rate grid, plus the regret
of the proxy population optimum on the target.

### H2. Seed-conditioned transfer at `alpha = 0.5`

For a proxy seed family `i`, hyperparameters optimized on the proxy have lower target regret on the matched
target member `i` than on a target member `j != i` when initialization uses `brownian_output`.

Primary statistic for an `S x S` matrix:

```text
R[i,j] = target_loss(seed=j, hp=proxy_optimum(seed=i))
         - target_loss(seed=j, target_optimum(seed=j)).
```

Report the paired diagonal-minus-off-diagonal difference with a bootstrap confidence interval over seed
families. Retain the signed matrix; do not report only its average.

### H3. Deterministic-depth control

The matched-seed advantage remains order one for `alpha = 0.5` but decreases with depth for `alpha > 0.5`.
The initialization fluctuation scale predicted by independent residual increments is
`L ** (0.5 - alpha)`. Test `alpha in {0.5, 0.75, 1.0}` and fit the observed seed-effect scale against this
quantity. `alpha = 1` is the main negative control.

### H4. Coupling quality

The ordering of seed-conditioned transfer should be

```text
brownian_output > coordinate >= same_integer > independent
```

only if the proposed coupling actually aligns residual paths. Before training, quantify alignment on fixed
probe windows using residual-output correlation, relative RMS difference and hidden-state correlation at
matched normalized depths.

### H5. Transfer of seed quality

Seeds selected using short proxy training retain their ranking at target scale under `brownian_output` for
`alpha = 0.5`. Compare Spearman rank correlation for matched coupling, `same_integer` and independent
targets. Repeat at `alpha = 1` as the negative control.

### H6. Low-rank module-by-depth response

Let `m` index module type and `ell` depth. For an actual Adam-normalized unit step, measure

```text
S[m,ell] = RMS(J[m,ell] @ adam_direction[m,ell])
```

on fixed probe batches without updating the model. Test whether `log S` is approximately low rank. Report
the singular-value spectrum and the variance explained by ranks 1-3. The predeclared practical threshold for
an adequate type-plus-depth factorization is 80% variance explained by rank 1.

### H7. Functional-response initialization of modulewise learning rates

Initialize modulewise multipliers proportionally to the inverse smoothed response,

```text
lr_mult[m,ell] proportional to 1 / max(S[m,ell], floor).
```

Compare this initialization followed by a small trust-region search with:

- one global learning rate;
- module-type multipliers only;
- module-type plus shared depth-profile multipliers;
- an equal-budget random search.

The main result is search efficiency: best loss as a function of completed trials and GPU-hours.

### H8. Separate attention and MLP depth exponents

For branch type `b`, use

```text
residual_multiplier[b] proportional to L ** (-alpha[b])
AdamW block LR[b] proportional to L ** (alpha[b] - 1)
AdamW epsilon[b] proportional to L ** (-alpha[b]).
```

Test `(alpha_attn, alpha_mlp)` in

```text
(0.5, 0.5), (0.5, 1.0), (1.0, 0.5), (1.0, 1.0).
```

This is exploratory. A branch with exponent `0.5` is expected to retain initialization noise in the depth
limit; a branch with exponent greater than `0.5` should lose that initialization noise while its trained drift
can remain order one.

### H9. Batch-size and token-horizon transfer

After the seed/depth experiments are stable, add the Complete(d)P ratios

```text
r_B = target_batch_tokens / base_batch_tokens
r_T = target_train_tokens / base_train_tokens.
```

For AdamW, test the proposed multipliers

```text
LR              x sqrt(r_B / r_T)
epsilon         x sqrt(r_T / r_B)
weight_decay    x sqrt(r_B / r_T)
(1 - beta_i)    x (r_B / r_T)
training_steps  x (r_T / r_B).
```

Combine them multiplicatively with the existing width/depth rules. First verify each axis separately, then
run a small factorial test of depth x batch x token horizon. Do not infer factorization from one diagonal
scaling path.

### H10. Does a larger head dimension d_head improve depth transfer?

Added 2026-11-07 after the interim Stage A report (`results/seed_transfer/report_2026-11-07_stage_a_interim.pdf`).
In Stage A (width 256, d_head 64, 4 heads), the depth 8 -> 16 optimum stays within a factor ~1.2 of the proxy
optimum for alpha = 0.5 and 0.75. It moves up by a factor >= 1.5 for alpha = 1, and the seed spread is 0.02-0.07
nats. Question: does the head dimension d_head change how well hyperparameters transfer across depth?

Factor: d_head at fixed width d_model = 256, so heads = 256 / d_head. Parameter count, FLOPs and every
width/depth multiplier are then identical across arms; only how the width is split into heads changes.
Under muP the attention logit scale is 1 / d_head (`attn_scale = inv_head_dim`, as in Stage A).

Hypothesis (direction to be measured, not assumed): the depth-transfer error depends on d_head,

```text
|shift(d_head, L)| = |log2 eta*(d_head, L) - log2 eta*(d_head, L0)|   and   regret(d_head, L)
```

decrease as d_head grows. Per-head quantities average over more coordinates, so per-head noise is smaller.
The opposite is also plausible: fewer heads means less averaging across heads. Two limits frame it: many heads
of fixed d_head (infinite-head) vs few wide heads (with the 1 / d_head scale, attention at initialization
approaches uniform and heads become similar).

Secondary measurements:

- head-dimension transfer at L0: does eta*(d_head, L0) depend on d_head?
- seed sd of the final loss against d_head, per alpha (which source of seed dependence the head split controls);
- the early fast/slow-start event of Stage A: its frequency against d_head.

Optional arm: attention scale 1 / sqrt(d_head) at the same d_head values, to separate the head dimension from the
scale rule. At fixed d_head the two scales differ only by a constant, but across d_head they do not.

## Required implementation

### 1. Configuration schema

Add a strict configuration section whose resolved values are saved in checkpoints and hashes:

```json
"seed_transfer": {
  "mode": "independent",
  "family": 0,
  "reference_depth": 8,
  "reference_width": 512,
  "refinement_depth": 1,
  "refinement_width": 1
}
```

Allowed modes are `independent`, `same_integer`, `coordinate`, and `brownian_output`. `family` identifies the
latent initialization realization independently of the target architecture. Preserve `train.seed` as the
ordinary run seed for backward compatibility, but record an explicit derived initialization key in the
parameterization report.

Add optional branch exponents and module multipliers in a separate, strict section. Do not overload the
existing scalar `param.alpha` silently.

### 2. Counter-based initialization

Random draws in `coordinate` mode must be pure functions of stable semantic keys, not parameter traversal
order. Include at least

```text
(family, module_type, parent_depth_cell, child_index, tensor_coordinate).
```

Changing logging, parameter registration order or unrelated tensor shapes must not change overlapping
coordinates.

### 3. Brownian coarse-to-fine refinement

For a coarse standard Gaussian tensor `Z` and refinement factor `q`, draw independent standard Gaussian
innovations `E_i`, let `E_bar = mean_i E_i`, and set

```text
Z_i = Z / sqrt(q) + E_i - E_bar.
```

Then each `Z_i` is standard Gaussian, the `Z_i` are jointly independent, and

```text
sum_i Z_i / sqrt(q) = Z.
```

Apply this first to the random coefficients controlling residual-output contributions (`attn.w_out` and
`mlp.w_down`). Record clearly that this is exact for linear output coefficients but only an approximate
function-level coupling for a full Transformer block. Do not claim that coupling every raw tensor preserves
the same random field.

Add an initialization-only diagnostic that evaluates every branch on fixed probe inputs and measures whether
the coarse residual increment agrees with the normalized sum of its fine children. A coupling is not accepted
for the training campaign unless it improves this diagnostic relative to `same_integer`.

### 4. Module and depth optimizer groups

Split the current `hidden_matrix` role at least into:

- packed `qkv`;
- attention output projection;
- packed MLP gate/up;
- MLP down projection;
- block norm;
- embedding;
- final norm;
- readout.

The current packed tensors mean that Q, K and V cannot receive different optimizer settings without changing
their representation. Keep QKV together in the first campaign.

Represent the transferable profile as

```text
log multiplier[m,ell] = type[m] + depth(ell / L)
```

where `depth` is either piecewise linear or a cubic spline with 3-4 knots. Save the resolved multiplier of
every tensor in `param_report.json`. When transferring to another depth, evaluate the same function at the
new normalized layer positions; never copy by raw layer index.

### 5. Functional-response probe

Add an offline command that:

1. loads a checkpoint and fixed validation windows;
2. computes the actual Adam-normalized direction for each module group without mutating optimizer/model/RNG;
3. uses JVPs or a reversible virtual step to measure induced changes in branch outputs and logits;
4. writes raw `S[m,ell]`, smoothed values, singular values and proposed inverse-response multipliers.

The command must be deterministic and must leave checkpoint files, RNG state and the data cursor unchanged.

### 6. Campaign generator and analysis

Add one campaign generator rather than hand-writing hundreds of configs. It must support a dry run that:

- writes configs and a machine-readable manifest;
- validates every config;
- prints `depthlab report` and `depthlab budget` summaries;
- refuses duplicate run directories;
- submits nothing unless `--submit` is passed.

Add an analysis command that consumes the manifest and writes:

- tidy per-run metrics;
- learning-rate landscape correlations;
- matched/off-diagonal regret matrices;
- seed-rank correlations;
- initialization/path-alignment diagnostics;
- module-by-depth singular spectra;
- paired bootstrap confidence intervals;
- PNG/PDF figures and a Markdown summary with explicit supported/inconclusive/not-supported labels.

Keep raw statistics separate from plots so figures can be regenerated without training.

## Tests required before GPU submission

1. Existing test suite remains green.
2. Same config and family reproduce initialization bitwise.
3. `independent` families differ.
4. Coordinate mode is invariant to parameter traversal order.
5. For `q in {2, 4, 8}`, Brownian-refined tensors have correct empirical mean/variance, negligible
   cross-child covariance, and satisfy the sum identity to numerical precision.
6. A refinement round trip preserves the coarse tensor.
7. A CPU toy model shows better coarse/fine residual-output alignment for `brownian_output` than for
   `same_integer` and independent seeds.
8. Data cursor and data order are identical in paired runs.
9. Functional-response probing does not change model, optimizer, RNG or run files except its report.
10. Generated configs have unique hashes and run directories.
11. A stopped/resumed coupled run remains bitwise identical to an uninterrupted run.
12. Analysis reproduces known synthetic regret matrices and bootstrap signs.

Run `pytest` and a real-config CPU smoke test before every cluster sync.

## Campaign stages

### Stage A: immediate baseline using existing code

No coupling implementation is needed for this stage.

- Config family: `alpha_family` with `alpha in {0.5, 0.75, 1.0}`.
- Depths: `L in {4, 8, 16}`.
- Initialization seeds: at least 8.
- Fixed `data_seed` across paired runs.
- Learning-rate multipliers around the base LR: `{0.5, 0.75, 1.0, 1.5, 2.0}`.
- Short horizon: choose the largest whole-step token count that fits the agreed smoke budget.

This stage estimates seed variance, population landscape transfer and the compute needed for later stages. It
does not test same-path transfer; label it accordingly.

### Stage A-h: head-dimension dependence of depth transfer (H10, next after Stage A)

- Width 256 fixed; d_head in {16, 32, 64, 128} (16 / 8 / 4 / 2 heads). The d_head = 64 arm is Stage A
  (reuse its runs where the grid points coincide).
- alpha in {0.5, 1.0}; depths L in {8, 16, 32}, with L0 = 8 shared across alphas as in Stage A.
- LR grid: 7 points with factor sqrt(2) spacing, eta_base = 4e-3 x {0.35, ..., 2.83}. Stage A's 5-point grid
  (x0.5-x2) did not bracket every optimum.
- 4 init seeds, data_seed 0, the same 50M-token horizon and 32,768-token batch as Stage A.
- Cost: FLOPs do not depend on d_head at fixed width. The three new arms (16, 32, 128) need about 90 GPU-hours if
  every run gets a fast node (8.8 TFLOP/s), about 5x on slow nodes; without L = 32, about 35. Check SDPA throughput
  at d_head 16 and 128 before trusting this estimate.
- Report the optimum shift and regret against d_head with paired seed-bootstrap intervals, eta*(d_head, L0), and
  the seed sd against d_head per alpha.

### Stage B: coupling validation

Use depths `L0` and `2 * L0`, initially at fixed width. Run all four coupling modes at initialization and
after a very short training horizon. Advance only if `brownian_output` improves residual-path alignment.

### Stage C: seed-conditioned learning-rate transfer

Recommended first full design:

- `alpha in {0.5, 1.0}`;
- proxy depth `L0 = 8`, target depths `{16, 32}`;
- 12-16 seed families;
- five learning-rate multipliers;
- matched targets plus a balanced random sample of off-diagonal seed pairings;
- identical data order and token horizon within pairs.

Construct the full `S x S` matrix only after the smaller balanced design shows a diagonal effect.

### Stage D: seed selection transfer

Train 32-64 proxy seed families for a short horizon, rank them, and transfer the top, bottom and random
subsets. Compare rank correlation at `alpha = 0.5` and `alpha = 1.0`.

### Stage E: modulewise response and depth profiles

Run the functional-response probe, fit rank-1 through rank-3 factorizations, and compare global, type-only,
type-plus-depth and inverse-response-initialized searches under equal GPU-hour budgets.

### Stage F: separate branch exponents

Run the four `(alpha_attn, alpha_mlp)` combinations only after the common-alpha controls are understood.
Use the same seed families and transfer protocol, since the key outcome is which branch carries persistent
seed dependence.

### Stage G: completed transfer

Apply batch-size and token-horizon rules, first one axis at a time. The final campaign combines width, depth,
batch and token horizon only for the best two recipes from Stages E-F.

## Commands and launch discipline

For every generated config:

```bash
.venv/bin/python -m depthlab report --config CONFIG
.venv/bin/python -m depthlab budget --config CONFIG
```

Before cluster submission, run a shrunk CPU smoke test using the pattern in `docs/USER_GUIDE.md` section 3.2.
Then sync and submit chains:

```bash
bash cluster/sync_to_cluster.sh
ssh koubbi@cluster3.ceremade.dauphine.lan
cd ~/Run_Ceremade
export CLUSTER_CPUS=4 SBATCH_EXCLUDE='clust[3-12]' CLUSTER_TIME=2-00:00:00
bash cluster/submit_chain.sh CONFIG RUN_DIR N_JOBS
```

Do not launch two configs into the same run directory. A changed config is a new run, never a resume. Use
`--resume` only with the saved run configuration.

After training, run at least:

```bash
.venv/bin/python -m depthlab evaluate --run-dir RUN_DIR
.venv/bin/python -m depthlab probe --run-dir RUN_DIR
.venv/bin/python -m depthlab layers --run-dir RUN_DIR --device cuda
.venv/bin/python -m depthlab weights --run-dir RUN_DIR --device cuda
```

Run the new coupling and transfer analyses from the campaign manifest, then generate figures locally from
the downloaded raw reports.

## Decision gates

- Stop seed-conditioned expansion if Brownian coupling does not improve initialization path alignment.
- Stop the full `S x S` matrix if the balanced matched/off-diagonal design has a confidence interval centered
  near zero at `alpha = 0.5`.
- Continue to larger targets only when the matched-seed effect is larger at `alpha = 0.5` than at `alpha = 1`.
- Use rank-1 module-depth profiles only if the response spectrum and equal-budget search both support them;
  otherwise use rank 2, not one multiplier per tensor.
- Do not combine depth, batch and duration scaling until each marginal transfer test passes.

## Reporting

Every figure and table must state:

- model width, depth, heads and parameter count;
- `alpha` or branch-specific exponents;
- initialization coupling mode and seed family;
- data seed, batch tokens and training tokens;
- learning-rate grid and optimizer scaling rules;
- number of independent seed families;
- whether comparisons are paired;
- confidence interval method;
- actual GPU-hours and failed/diverged trials.

Separate three conclusions:

1. population hyperparameter transfer;
2. seed-conditioned transfer under a chosen coupling;
3. transfer of seed ranking.

None implies either of the others without a direct test.
