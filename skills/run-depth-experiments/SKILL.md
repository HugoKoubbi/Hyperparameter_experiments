---
name: run-depth-experiments
description: Run, budget and summarize the CMP25 depth-efficiency experiments (protocol §5.0-5.8 - noise floor, residual statistics, layer/iteration skip effects on current and future tokens, logit lens, local effects, residual erasure, depth score on MATH/MQuAKE, linear "stretching" maps) for standard and looped transformers in Depth_utility, then regenerate figures, hypothesis tables and REPORT.md. Use this whenever the user asks to run or rerun an experiment, add a model to the comparison, change sample sizes, estimate compute / GPU-hours, move runs to a GPU cluster, regenerate plots, or update the report - even if they only say "run 5.3 on Ouro" or "how long would Huginn r=64 take".
---

# Running the depth experiments

The protocol (`PROTOCOL_looped_vs_standard_depth copy.md`) asks for every experiment on every
model through one code path, with the official CMP25 code as the reference for every formula.
That code path is: `scripts/run_exp_*.py` → raw per-prompt arrays in `results/raw/<exp>/` →
`scripts/plot_all.py` and `scripts/make_tables.py` (no GPU) → `REPORT.md`. Keeping raw arrays
separate from plots is deliberate: figures and statistics can be redone without recomputing.

## Map of experiments

| Protocol | Script | Output (`results/raw/…`) | Cost driver |
|---|---|---|---|
| 5.0 noise floor | `run_exp_skip.py --variant floor` | `exp_5_0/<tag>.npz` | 1–2 passes |
| 5.1 residual stats | `run_exp_5_1_residual.py` | `exp_5_1` | 1 pass |
| 5.2 skip, all tokens | `run_exp_skip.py --variant current` | `exp_5_2` | Σ_k (U − end_k) steps |
| 5.3 skip, future tokens | `run_exp_skip.py --variant future` | `exp_5_3` | same × 4 cuts (batched) |
| 5.4 logit lens (+ Ouro gate, Huginn KL-convergence) | `run_exp_5_4_logit_lens.py` | `exp_5_4` | U+1 lens projections |
| 5.5 local effects | `run_exp_5_5_local.py --variant current/future` | `exp_5_5/<tag>_<variant>` | U²/2 steps |
| 5.6 erasure | `run_exp_5_6_erasure.py` | `exp_5_6` | U²/2 steps × T positions (batched) |
| 5.7 depth score | `run_exp_5_7_depth_score.py --dataset math/mquake` | `exp_5_7/<tag>_<dataset>` | like 5.3, long MATH sequences |
| 5.8 linear maps | `run_exp_5_8_linear_maps.py --src A --tgt B [--src_r --tgt_r --view iter]` | `exp_5_8/<src>__to__<tgt>_<view>` | state collection + ridge |

`<tag>` = model key, plus `__r<r>` for looped models. All scripts take `--model`, `--r`, `--n`
(override sample size), `--tag` (output suffix), `--dtype`, `--device`.
The exact semantics of every metric (and where they differ from the paper text) are in
`references/metrics.md`; read it before changing any intervention or aggregation.

## Budgeting (do this before launching anything long)

Cost is dominated by unrolled-step evaluations. Measure ms/step for the model (see the
`add-depth-model` skill), then estimate with `references/metrics.md` § Cost. Step-resolution
sweeps scale with U², so looped models at large r explode: Huginn at r=32 has U=166, so a
step-level future sweep is >1 h per prompt on the M4. That is why `configs/experiments.yaml` has
per-model `overrides` (iteration-resolution `units: [iter]`, fewer prompts, `max_tokens`,
`step_units_n`, `seed_mode: rotate`). Change sizes there, never inside scripts, so the reduction is
visible and documented. Every reduction must also be listed in NOTES.md §5 and REPORT.md.

## Launching

Use the queue runner so jobs run sequentially (one GPU), each with its own log, and keep the Mac
awake:
```bash
caffeinate -i scripts/queue.sh <name> "run_exp_skip.py --model ouro_1.4b --variant future" "..."
```
Logs: `logs/<name>_NN.log` (progress lines `[i/N] T=… cuts=… <seconds>s`) and
`logs/<name>_queue.log` (START/END with exit code). Run it in the background and wait for the
completion notification instead of polling. Do not run two GPU jobs at once on the 32 GB machine:
two fp32 models plus activations exceed the MPS working set.

## After runs finish

1. `python scripts/plot_all.py` → `results/figs/main/` (cross-model, relative-depth axis) and
   `results/figs/detail/` (per-model heatmaps). Look at the PNGs: check the noise floor in the
   titles, the upper-triangular structure, and boundary markers.
2. `python scripts/make_tables.py` → `results/summary.json` and `results/tables.md` (hypotheses
   H1–H6: effect sizes with bootstrap CIs per comparison).
3. Update `REPORT.md`: one figure per experiment, the hypothesis table (supported / not supported /
   inconclusive, effect size, CI, which comparison), confounds, and the compute actually used.
   State reduced sample sizes next to each result; never present a reduced run as the protocol's.

## Running on the CEREMADE cluster (SLURM)

The remaining work is packaged in `cluster/` (read `cluster/README.md`): `jobs.yaml` lists SLURM
jobs (node class `big` = 16 GB GPUs clust1-2 for Huginn and Qwen3-1.7B in fp32, `small` = 8 GB GPUs
for Ouro / retrofit), `make_jobs.py` renders `cluster/sbatch/*.sbatch` + `submit_all.sh`. Every
`run_exp_*` command gets `--skip_existing`, so syncing `results/raw` first avoids recomputation and
failed jobs are simply resubmitted. To add work: append commands to a job (or a new job) in
`jobs.yaml`, run `.venv/bin/python cluster/make_jobs.py`, sync, submit. Loop:
`cluster/sync_to_cluster.sh` (laptop) → `bash cluster/submit_all.sh` (cluster) →
`bash cluster/status.sh` → `cluster/fetch_results.sh` (laptop; also rebuilds figures/tables).

Memory rules that make the jobs fit: `load_model` sets `offload_states` (clean states on CPU) when
the weights exceed 45 % of GPU memory; output-probability changes are computed one sequence at a
time (`skip.prob_change`). Huginn in fp32 is 13.3 GiB, so it only fits the 16 GB nodes. Jobs run
with `HF_HUB_OFFLINE=1`; weights must be in `$REMOTE_HF_HOME` beforehand. The Sorbonne `gpu` /
`dgx` hosts need interactive password login; gated Llama-3.1 needs an `HF_TOKEN`.
