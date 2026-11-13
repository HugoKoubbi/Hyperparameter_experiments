# depthlab user guide

How to add an implementation, add a config, and launch a run on the CEREMADE cluster.
Written for whoever maintains this repository; every path is relative to the repository root.

Contents: [1 Layout](#1-layout) · [2 Local setup](#2-local-setup-and-checks) · [3 Configs](#3-configs) ·
[4 Adding implementations](#4-adding-implementations) · [5 Compute budget](#5-compute-budget) ·
[6 Cluster](#6-running-on-the-ceremade-cluster) · [7 Run directory](#7-anatomy-of-a-run-directory) ·
[8 Troubleshooting](#8-troubleshooting) · [9 Known limitations](#9-known-limitations-and-open-choices) ·
[10 Launch checklist](#10-launch-checklist)

---

## 1. Layout

| Path | What it is |
|---|---|
| `depthlab/config.py` | Config dataclasses, `--set` overrides, `validate()` (rejects unsupported options) |
| `depthlab/model.py` | Decoder-only transformer (RMSNorm, RoPE, SwiGLU, untied readout, no biases) |
| `depthlab/parameterization.py` | **All** width/depth scaling rules: `scaling_for(cfg)`, roles, init, per-tensor report |
| `depthlab/optim.py` | AdamW with one group per role, mixed Muon+AdamW, LR schedule |
| `depthlab/data.py` | `prepare` (streaming tokenization into shards + manifest), replayable `TokenStream` |
| `depthlab/train.py` | Training loop, evaluation, signal handling, W&B logging, resume |
| `depthlab/checkpoint.py` | Atomic checkpoints, `latest.json`, rotation, code/environment identity |
| `depthlab/probe.py` | Activation/parameter drift probe against the init snapshot |
| `depthlab/layers.py` | Residual norms and per-layer contributions (Csordás et al. Fig. 2), trained vs init (`layers`) |
| `depthlab/weights.py` | Distance between the laws of the units (MLP units, heads) of every pair of blocks, and between block functions (`weights`) |
| `depthlab/speculative.py` | Self-speculative decoding with a layer-skipping draft (`speculate`) |
| `depthlab/plots.py` | Figures from the saved analysis reports (`plot`; needs matplotlib) |
| `depthlab/compute.py` | Parameter count, FLOPs, optimal-token estimates (`budget` command) |
| `depthlab/__main__.py` | CLI: `prepare`, `report`, `budget`, `train`, `evaluate`, `probe`, `layers`, `weights`, `speculate`, `plot` |
| `configs/` | JSON run configs |
| `cluster/` | Scripts for the SLURM cluster (see section 6; some files are legacy) |
| `tests/` | pytest suite (CPU, a few seconds) |
| `docs/` | `parameterization_spec.md` (the maths), `configuration.md`, `reuse_and_departures.md`, this guide |
| `PROGRESS.md` | Status log and open scientific choices |
| `data/`, `runs/` | Generated; git-ignored |

`cluster/jobs.yaml`, `make_jobs.py`, `submit_all.sh`, `download_models.sh`, `status.sh`, `fetch_results.sh`,
`Configuration.md`, `sbatch/cpu_*.sbatch` and `skills/` belong to an older experiment project
(Depth_utility). They are not used by the depthlab workflow below.

## 2. Local setup and checks

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.8.* "numpy<2.4" tokenizers wandb pytest
uv pip install --python .venv/bin/python -e .
.venv/bin/python -m pytest -q          # must stay green before any cluster launch
```

A 20-second CPU smoke run (byte tokenizer, tiny model):

```bash
.venv/bin/python -m depthlab train --config configs/smoke_cpu.json --run-dir runs/smoke
```

Always do a CPU smoke run of a new config or implementation before sending it to the cluster
(section 3.3).

## 3. Configs

### 3.1 Structure

A config is a JSON file with six sections. Unknown keys are an error. The authoritative list
of keys and defaults is the dataclasses in `depthlab/config.py`.

| Section | Keys (default) |
|---|---|
| `model` | `vocab_size`, `context_length`, `d_model` (alias `width`), `depth`, `loop_count` (default 1; `> 1` runs the `depth` blocks that many times with shared weights, and depth scaling uses `depth * loop_count`), `head_dim`, `ffn_dim`, `attn_scale` (`inv_head_dim` \| `inv_sqrt_head_dim` \| `inv_width`), `attn_backend` (`sdpa` \| `reference`), `attn_gate` (`none` \| `headwise` \| `tokenwise`; sigmoid gate on attention, see `docs/configuration.md`), `attn_gate_position` (`sdpa_output` \| `dense_output` \| `query` \| `key` \| `value`; only with a gate), `rope_theta`, `norm_eps` |
| `param` | `preset` (`standard`, `sp_paper`, `mup`, `depth_mup_adamw`, `completep`, `alpha_family`), `alpha` (only `alpha_family`), `base_width`, `base_depth`, `init_std` |
| `optim` | `name` (`adamw` \| `muon`), `lr`, `beta1`, `beta2`, `eps`, `weight_decay`, `embedding_weight_decay`, `readout_weight_decay`, `grad_clip`, `warmup_tokens`, `decay` (`linear` \| `constant`), `min_lr_ratio`, `impl`, `muon_lr`, `muon_momentum`, `muon_weight_decay` |
| `data` | `manifest`, `microbatch_sequences`, `accumulation_steps`, `data_seed`, `val_sequences`, `probe_sequences`, `probe_length` |
| `train` | `seed`, `train_tokens`, `log_interval_steps`, `eval_interval_steps`, `checkpoint_interval_steps`, `keep_full_checkpoints`, `device`, `precision` (`fp32` \| `bf16_autocast`), `compile` |
| `logging` | `wandb`, `project`, `entity`, `name`, `mode` (`online` \| `offline` \| `disabled`), `save_checkpoints` |

Constraints enforced by `validate()` (a violation stops the run before it starts):

- `d_model % head_dim == 0`, `head_dim` even.
- `train_tokens` must be a multiple of the global batch:
  `global_batch_tokens = microbatch_sequences × context_length × accumulation_steps`
  (`total_steps = train_tokens // global_batch_tokens`).
- `warmup_tokens <= train_tokens`; `probe_length <= context_length`.
- `bf16_autocast` needs `device: cuda`; only `world_size = 1` is implemented.
- `model.vocab_size` must be at least the tokenizer's `vocab_size` in the dataset manifest
  (checked when training starts).

### 3.2 Creating a new config

1. Copy the closest existing config (`configs/fineweb_2b_v2_completep.json` is the reference for
   a cluster run, `configs/smoke_cpu.json` for CPU tests). The `fineweb_2b_v2_*` configs use the SwiGLU MLP width
   `ffn_dim = 1408` (8/3 × d_model) and, for CompleteP, the μP attention scale `inv_head_dim`; the `fineweb_2b_*`
   configs without `v2` (ffn_dim 1024, `inv_sqrt_head_dim` everywhere) record the first round of runs.
2. Edit the values. To compare presets, change **only** `param.preset` and the logging name, so
   the runs differ in one thing (as `fineweb_2b_standard.json` / `fineweb_2b_completep.json` do;
   `fineweb_2b_gated_completep.json` and `fineweb_2b_looped_completep.json` do the same for the attention gate and looping).
3. Pick `train_tokens` as `N_steps × global_batch_tokens`. Use `budget` (section 5) to see the
   parameters, FLOPs and how the token count compares to Chinchilla-style optima.
4. Print the resolved scaling table and check it by eye (multipliers, init std, per-role LR):
   ```bash
   .venv/bin/python -m depthlab report --config configs/my_config.json
   ```
5. Run a CPU smoke test of the real config with everything shrunk through overrides:
   ```bash
   .venv/bin/python -m depthlab train --config configs/my_config.json --run-dir runs/try \
     --set logging.wandb=false --set train.device=cpu \
     --set data.manifest=data/tinystories_bytes/manifest.json --set model.vocab_size=257 \
     --set model.context_length=128 --set model.d_model=128 --set model.depth=4 --set model.ffn_dim=256 \
     --set data.microbatch_sequences=8 --set data.accumulation_steps=1 --set data.probe_length=128 \
     --set data.val_sequences=16 --set train.train_tokens=40960 --set optim.warmup_tokens=2048
   ```
   `--set section.key=value` parses the value as JSON (`true`, `3e-4`, `"text"`), else as a string.
6. Commit the config. It is also copied into each run directory as `config.json`.

### 3.3 Changing a config of a run that already started

Do not. `--resume` reloads the saved config and refuses to continue if the config hash, the
parameterization report or the dataset manifest hash differ. A changed config is a new run
(a "fork"), not a resume.

### 3.4 Data

`data.manifest` points to a dataset made by `prepare`:

```bash
.venv/bin/python -m depthlab prepare --source corpus.txt --out data/my_corpus --val-every 50 \
  [--tokenizer bpe --vocab-size 4096 --min-frequency 2] [--bpe-train-docs 200000] [--max-docs N]
```

- The source is UTF-8 text with documents separated by `<|endoftext|>`.
- `prepare` streams the corpus: memory does not grow with its size.
- Every `val-every`-th document (by index after selection) goes to validation. The BPE is trained on
  training documents only; `--bpe-train-docs N` limits that to the first N.
- Output: `train.bin`, `val.bin` (uint16 for bytes, uint32 for BPE), `tokenizer.json` (BPE),
  `manifest.json`. The manifest records the source hash, split rule, tokenizer, counts and shard hashes.
- Set `model.vocab_size` to the manifest's `tokenizer.vocab_size` (bytes: 257).
- The training stream is a pure function of `(data_seed, cursor)`. If `train_tokens` exceeds the
  training split, the stream starts a new pass (see `data_passes` in the metrics): check
  `splits.train.tokens >= train_tokens` in the manifest if you want a single epoch.

## 4. Adding implementations

General rules, learned from how the code is built:

- **One place per concern.** Scaling rules live only in `parameterization.py`; validation only in
  `config.py`. Do not scatter special cases through the loop.
- **Reject, do not fall back.** An unsupported option must fail in `validate()` with a clear message.
- **Every parameter tensor needs exactly one role** (`role_of` raises otherwise).
- **Add a test with every change** (section 4.7) and keep `pytest` green.
- **Resume safety.** Checkpoints store the config, its hash, the parameterization report and the
  manifest hash; resume checks all three. The code hash is *recorded but not enforced*: if you change
  code on the cluster while a multi-job chain is running, later jobs silently run the new code.
  Do not edit `depthlab/` between the jobs of a chain.

### 4.1 A new parameterization preset (width/depth scaling)

1. Add the name to `PRESETS` in `depthlab/config.py`; if it has a fixed or free depth exponent, handle
   it in the `fixed_alpha` / `alpha_family` branch of `validate()`.
2. Implement the multipliers in `scaling_for()` (`parameterization.py`): `residual_multiplier`,
   `readout_multiplier`, `attn_scale`, and one `RoleRule(init_std, lr_mult, eps, weight_decay)` per role.
   The columns follow Table 1 of the CompleteP paper; document any departure in
   `docs/reuse_and_departures.md` and the maths in `docs/parameterization_spec.md`.
3. Add a test in `tests/test_parameterization.py` comparing the multipliers with hand-computed values
   at `m_w = 2`, `m_L = 4` (the existing tests show the pattern).
4. Check with `report`.

### 4.2 A new optimizer

1. Add the name to the `need(o.name in (...))` check in `validate()` and any new hyper-parameters to
   `OptimConfig`. Any new config key changes the config hash, so checkpoints written before the change
   can no longer be resumed (`--resume` refuses on a hash mismatch), unless you register the key in
   `_LATER_KEYS` (`config.py`) with the value older runs implicitly used, as `loop_count` and `attn_gate` are.
   Likewise, add a new field to the parameterization report only when it differs from that value.
2. Build it in `build_optimizer()` (`optim.py`). `_role_groups` gives one parameter group per role,
   already carrying `lr_mult`, `eps` and `weight_decay` from the preset.
3. Make `set_lr()` update your groups each step (it handles `muon` groups specially).
4. If your groups store extra keys, make sure `check_groups()` (used on resume) still compares the keys
   that define the experiment.
5. Test: a few steps reduce the loss, and a bitwise resume test (copy the pattern in
   `tests/test_training.py`).

Mind that the existing mixed Muon+AdamW path ignores the hidden-matrix `lr_mult` and overrides the
weight decay (section 9).

### 4.3 A model component (norm, activation, positional scheme, bias, tied embeddings)

1. Implement it in `model.py`.
2. Currently `validate()` rejects everything but `rmsnorm`, `swiglu`, `rope`, no bias, untied readout.
   Extend the corresponding `need(...)` line and the `ModelConfig` options.
3. New parameter tensors: add a regex to `_ROLE_PATTERNS` in `parameterization.py` (or a new role in
   `ROLES`, then give it a `RoleRule` in `scaling_for()` and a branch in `forward_multiplier()` if it
   rescales an output).
4. Update `parameter_counts()` and `flops_per_token()` in `compute.py`. The test
   `test_parameter_count_matches_the_model` fails if the closed form and the real model disagree.
5. Probes (`probe.py`) use the `trace` dict of the forward pass: record new intermediate activations
   with `_record(trace, name, tensor)`.

### 4.4 A new dataset or tokenizer

- New text corpus: produce a single UTF-8 file with `<|endoftext|>` between documents and run `prepare`
  (section 3.4). On the cluster use `cluster/download_dataset.sh URL OUT_DIR ...` (any URL) or
  `cluster/download_fineweb.sh` (FineWeb through Hugging Face).
- New tokenizer type: extend `prepare()` and `_bpe_tokenizer()` in `data.py`; add its metadata to
  `tokenizer_info` (the manifest hash then identifies it); extend `tests/conftest.py` with a fixture.
- A different corpus source (not a single text file): add a new downloader next to
  `cluster/download_fineweb.sh`. Keep the **resumable parts + stall watchdog** pattern used there.

### 4.5 A new precision mode or device

`precision_context()` in `train.py` and `PRECISIONS` / `DEVICES` in `config.py`. `bf16_autocast` exists
but T4/P4 GPUs have no efficient bf16: fp16 with a gradient scaler is *not* implemented. Treat every new
mode as untested on GPU until a cluster smoke run confirms it.

### 4.6 A new CLI command

Add a sub-parser and a branch in `depthlab/__main__.py` (see `budget` as a recent minimal example), and
put the logic in its own module so it can be tested without the CLI.

### 4.7 Tests

`tests/conftest.py` provides `make_cfg(**sections)`, a tiny config (width 64, depth 2, completep) and
fixtures for tiny byte and BPE datasets. Pattern:

```python
def test_my_feature():
    cfg = make_cfg(optim={"name": "my_optimizer"})
    model, scaling, optimizer = build(cfg, "cpu")
    ...
```

Run everything with `.venv/bin/python -m pytest -q`.

## 5. Compute budget

```bash
.venv/bin/python -m depthlab budget --config configs/fineweb_2b_standard.json
.venv/bin/python -m depthlab budget --config configs/my.json --tokens 5000000000 --json
```

`compute_budget(cfg)` in `depthlab/compute.py` returns exact parameter counts (total, non-embedding,
embedding, readout), training/forward FLOPs per token (6 FLOPs per matmul weight, plus 12·depth·width·context
for attention scores, no causal discount), the total training FLOPs, and several token budgets:
20 tokens/param (total and non-embedding), the Hoffmann et al. 2022 parametric fit, 100 tokens/param,
and the compute-optimal (params, tokens) for the FLOPs the run uses. The estimates disagree by design;
the Hoffmann constants were fitted on another corpus and tokenizer, so they are indicative only.

## 6. Running on the CEREMADE cluster

### 6.1 Facts about the cluster (checked 2026-10-30)

- Login: `koubbi@cluster3.ceremade.dauphine.lan` (lab network or Dauphine VPN). Password login.
- Project directory on the cluster: `~/Run_Ceremade` (`REMOTE_DIR` in `cluster/config.sh`). Always `cd` there and run `bash cluster/<script>.sh`; scripts are not on `PATH`.
- Partitions: `debug` (default, no CPU limit, 365 days), `gpu` (**max 4 CPUs per node**, 100 days), `ercextend` (CPU only).
- GPU nodes: `clust1-2` Tesla T4 15 GB; `clust3-8`, `clust11-12` Tesla P4 7.5 GB (per the older README; confirm with `sinfo -N -o "%N %G"` and `nvidia-smi` in a job); `clust9-10` have no GPU.
- Memory: a 50M-parameter model at microbatch 16 × context 512 in fp32 needs about 6 GB at peak (estimate), which is too tight for a P4. Restrict to T4 nodes with `SBATCH_EXCLUDE='clust[3-12]'`.
- Compute nodes may not reach the internet. FineWeb is downloaded on the login node.

### 6.2 One-time setup

```bash
# laptop, project root
bash cluster/sync_to_cluster.sh                 # code, configs, tests, docs (not data/)

# cluster
cd ~/Run_Ceremade
bash cluster/setup_env.sh                       # uv + Python 3.12 + CUDA torch + requirements, then an import test via srun
.venv/bin/wandb login                           # once; the key is stored in ~/.netrc, never in the repo
```

If NumPy fails with an `X86_V2` error: `uv pip install --python .venv/bin/python --force-reinstall "numpy<2.4"`.

W&B needs internet from the compute node. If it has none, set `logging.mode` to `"offline"` in the config and
later run `wandb sync runs/<run>/wandb/offline-run-*` from the login node.

### 6.3 Preparing a dataset on the cluster

FineWeb example (about 2.4B tokens, BPE 4096):

```bash
nohup env BPE_TRAIN_DOCS=200000 \
  bash cluster/download_fineweb.sh sample-10BT train 2600000 data/fineweb_2b 4096 \
  > prepare.log 2>&1 &
tail -f prepare.log        # Ctrl-c leaves the job running
```

Arguments: `CONFIG SPLIT MAX_DOCS OUT_DIR VOCAB_SIZE`. Environment: `VAL_EVERY` (50), `MIN_FREQUENCY` (2),
`BPE_TRAIN_DOCS` (all), `STALL_MINUTES` (20), `MAX_ATTEMPTS` (30), `RAW_ONLY=1` (stop after the raw corpus).

- The download is written as 100,000-document parts in `data/<out>/.raw/parts/` and restarted automatically
  if nothing is written for `STALL_MINUTES`. Parts are concatenated into `.raw/corpus.txt` and deleted at the end
  (temporarily needs about twice the corpus size on disk).
- `corpus.txt` already present means the download is skipped; the manifest present means tokenization is skipped.
  Delete the file to redo a step.
- Progress: `ls -lah data/<out>/.raw/parts/` during download; `.train.bin.tmp-<pid>` grows during tokenization
  (30–90 min for 2.4B tokens). Lower its priority with `renice +19 -p $(pgrep -u $USER -f "depthlab prepare")`.
- Check the result: `python3 -c "import json;m=json.load(open('data/fineweb_2b/manifest.json'));print(m['tokenizer']['vocab_size'], m['splits'])"`.
- If the cluster cannot resolve Hugging Face hosts: run with `HF_HUB_DISABLE_XET=1`, ask the administrators to allow
  `*.hf.co`, or download elsewhere with `RAW_ONLY=1` and `rsync` `.raw/corpus.txt` to the same path on the cluster.

### 6.4 Submitting a run

Single job:

```bash
bash cluster/submit_depth.sh configs/my_config.json runs/my_run
bash cluster/submit_depth.sh --resume runs/my_run          # continue from the latest checkpoint
```

Multi-day run as a chain (recommended for long runs):

```bash
export CLUSTER_CPUS=4 SBATCH_EXCLUDE='clust[3-12]' CLUSTER_TIME=7-00:00:00
bash cluster/submit_chain.sh configs/fineweb_2b_completep.json runs/fineweb_2b_completep 2
```

`submit_chain.sh CONFIG RUN_DIR N_JOBS` submits job 1 (new run) and `N_JOBS - 1` jobs that `--resume` after the
previous one ends successfully (`--dependency=afterok`). It is **one run**, not several: the extra jobs only add
safety. A job that finds the run already `completed` exits immediately. A failed job cancels the rest of the chain.

How a job ends cleanly: `submit_depth.sh` requests `--signal=B:USR1@300`, so SLURM sends SIGUSR1 five minutes before
the time limit. The training loop catches SIGUSR1/SIGTERM, writes a full checkpoint at the next step boundary,
sets `status.json` to `stopped` and exits 0, which lets the next chained job resume.

Environment variables read by `cluster/config.sh` and `submit_depth.sh` (defaults in parentheses):

| Variable | Meaning |
|---|---|
| `CLUSTER_USER`, `CLUSTER_HOST`, `REMOTE_DIR` | Login, host, project dir (`koubbi`, `cluster3.ceremade.dauphine.lan`, `Run_Ceremade`) |
| `CLUSTER_PARTITION` (`gpu`) | SLURM partition |
| `CLUSTER_GRES` (`gpu:1`) | GPU request; empty for CPU jobs |
| `CLUSTER_CPUS` (`4`) | CPUs per task; **the `gpu` partition caps this at 4** |
| `CLUSTER_TIME` (`2-00:00:00`) | Wall time, format `days-hh:mm:ss` (the `gpu` partition allows up to `100-00:00:00`) |
| `CLUSTER_DEVICE` (`cuda`) | Written into `train.device` for a new run |
| `CLUSTER_DEPENDENCY` | Job id to wait for (set by `submit_chain.sh`) |
| `SBATCH_EXCLUDE` | Native `sbatch` variable: nodes to avoid, e.g. `clust[3-12]` |
| `MAIL_USER` | Notification address |

CPU-only job: `CLUSTER_PARTITION=debug CLUSTER_GRES= CLUSTER_DEVICE=cpu CLUSTER_CPUS=40 bash cluster/submit_depth.sh ...`.

Hyper-parameters are not passed at submission: they live in the config. To launch a variant, create a new config
file (section 3.2) or edit a copy; the submission scripts do not accept `--set`.

Learning-rate sweep (one config and one chain per base config × LR; run on the cluster from the project root):

```bash
export CLUSTER_CPUS=4 SBATCH_EXCLUDE='clust[3-12]' CLUSTER_TIME=2-00:00:00
.venv/bin/python cluster/submit_lr_sweep.py --name gate_lr \
  --configs configs/fineweb_2b_completep.json configs/fineweb_2b_gated_completep.json \
  --lrs 1e-4 3e-4 1e-3 3e-3 --tokens 200000000           # dry run: writes + validates configs/sweeps/gate_lr/*.json
# same command + --submit [--jobs N]                       # queues runs/sweeps/gate_lr/<config>_lr<lr>
```

`--tokens` shortens each run to whole optimizer steps and keeps the base warmup fraction, so every run has a full
schedule. `--set section.key=value` applies to all runs (e.g. `--set train.eval_interval_steps=50` for denser
`attn_sink` curves). Existing run directories are skipped, so rerunning the command with more LRs only adds runs.

### 6.5 Monitoring

```bash
squeue -u $USER                                  # state; PENDING reasons: Resources, Priority, Dependency
tail -f logs/cluster/depthlab_<run>.<jobid>.out  # job log
tail -n 3 runs/<run>/metrics.jsonl               # last train/eval records
cat runs/<run>/status.json                       # running | stopped | completed | diverged | failed
sacct -j <jobid> --format=JobID,State,Elapsed,Timelimit
scancel <jobid> [<jobid> ...]                    # cancel (all jobs of a chain)
```

W&B shows `loss`, `val_loss`, `grad_norm`, `lr_scale`, `data_passes` and `elapsed_s` (use the latter to extrapolate
the total duration), plus `attn_sink` and `attn_sink/<block>` at each eval (see `docs/configuration.md`, "Attention
sinks"). The job log prints one `step … val_loss … attn_sink …` line per eval. GPU usage page: https://www.ceremade.dauphine.fr/affichage/cluster/cluster_gpu.html.

### 6.6 Getting results back

```bash
source cluster/config.sh
rsync -av "$CLUSTER_USER@$CLUSTER_HOST:$REMOTE_DIR/runs/my_run/" runs/my_run/
rsync -av "$CLUSTER_USER@$CLUSTER_HOST:$REMOTE_DIR/logs/cluster/" logs/cluster/
```

Checkpoints are large (`keep_full_checkpoints` full states, each holding model + optimizer state); exclude
`checkpoints/` with `--exclude checkpoints` if you only need metrics. Then evaluate or probe a downloaded run:

```bash
.venv/bin/python -m depthlab evaluate --run-dir runs/my_run
.venv/bin/python -m depthlab probe    --run-dir runs/my_run
```

### 6.7 Adding a new kind of cluster call

- A new sbatch resource profile: copy the pattern of `cluster/submit_depth.sh` (it builds an `SBATCH_ARGS`
  array and calls `sbatch cluster/sbatch/depth_train.sbatch`). Add the new option as an environment variable with a
  default in `cluster/config.sh`.
- A different entry point (benchmark, sweep, evaluation): create `cluster/sbatch/<name>.sbatch` modelled on
  `depth_train.sbatch` (it `cd`s to `SLURM_SUBMIT_DIR`, sets thread counts, runs `.venv/bin/python -m depthlab ...`)
  and a thin `cluster/submit_<name>.sh`.
- A learning-rate sweep: loop over `--set optim.lr=...` in a script that writes one config file per value, then
  submit one short job per config with distinct run directories and W&B names.
- Always `bash -n script.sh` before committing a shell script, and test the logic locally with a stub when it touches
  the network.

### 6.8 Layer analyses and self-speculative decoding

Three offline commands read a run's latest full checkpoint and its init snapshot, and write
`runs/<run>/analysis/<kind>_step_XXXXXXXX.json`. They work on a run that is still training.

| Command | What it measures |
|---|---|
| `layers` | Token norm ‖h‖ before each norm (median, mean, p05–p95), and Figure 2 of Csordás et al. (2025): ‖a_l‖/‖h_l‖, ‖m_l‖/‖h_l + a_l‖, ‖a_l + m_l‖/‖h_l‖ and the cosines of each update with the residual. Same definitions as `Transformers_experiments/Norm_evolution` (`l2_vs_depth`, `contributions/`), computed from the vectors on the probe windows, trained and at init. |
| `weights` | Are consecutive blocks close in law? Distance between the empirical laws of the units of every pair of blocks: MLP units (gate_j, up_j, down_j) and heads (W_qʰᵀW_kʰ and W_oʰW_vʰ), pre-norm gains folded in. Unbiased energy coefficient (0 for equal laws) and sliced W2 with a finite-N floor, against the init (i.i.d. blocks) and each block's drift from its init. Also the update of every block k applied to the input of block l. |
| `speculate` | Self-speculative decoding: a draft that applies only some layers (`stride:S`; `stride:S@K`, dense for the first K layers then every S-th, K a count or a fraction such as `0.25`; `first:K`; `skip:I,J`; or a list) proposes `--n-draft` tokens, the full model verifies them (exact greedy or speculative sampling). Reports acceptance, tokens per full forward, a cost-model speedup, the teacher-forced acceptance 1 − TV(p, q), and with `--scan` the effect of skipping each layer alone. `--rescale` multiplies the draft's branches by applied / kept. No KV cache: wall-clock time is not measured. |

On the cluster (GPU job, 4 h by default; any GPU node fits these models for inference):

```bash
bash cluster/submit_analysis.sh runs/fineweb_2b_completep runs/fineweb_2b_standard runs/fineweb_2b_looped_completep
```

Then on the laptop, fetch the reports (no checkpoints needed) and draw the figures:

```bash
source cluster/config.sh
for run in fineweb_2b_completep fineweb_2b_standard fineweb_2b_looped_completep; do
  rsync -av --include 'analysis/***' --include config.json --exclude '*' \
    "$CLUSTER_USER@$CLUSTER_HOST:$REMOTE_DIR/runs/$run/" "runs/$run/"
done
uv pip install --python .venv/bin/python -e ".[plot]"
.venv/bin/python -m depthlab plot --run-dir runs/fineweb_2b_completep --run-dir runs/fineweb_2b_standard \
  --run-dir runs/fineweb_2b_looped_completep --out figures/fineweb_2b
```

`plot` draws per run `fig2_<run>`, `norms_<run>`, `laws_<run>`, `functions_<run>`, and across runs
`compare_layers`, `compare_weights`, `compare_functions`, `compare_speculative` (PNG and PDF).

## 7. Anatomy of a run directory

```
runs/<run>/
├── config.json        # resolved config + run_id + config hash + overrides
├── param_report.json/.txt
├── metrics.jsonl      # events: train, eval, resume
├── status.json        # running | stopped | completed | diverged | failed
├── latest.json        # pointer to the newest full checkpoint
├── checkpoints/step_XXXXXXXX/state.pt   # last `keep_full_checkpoints` full states
├── snapshots/init     # weights at initialization (used by `probe`, `layers`, `weights`)
└── analysis/          # layers / weights / speculate reports (section 6.8)
```

Metrics are truncated back to the checkpoint step when a run resumes, so an interrupted segment is not double counted.
A full checkpoint is written every `checkpoint_interval_steps`, at the end, and when a stop signal arrives.

## 8. Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `setup_env.sh: command not found` / `cd: depthlab: No such file` | Scripts are not on `PATH`; the project dir is `~/Run_Ceremade`. Use `cd ~/Run_Ceremade && bash cluster/setup_env.sh` |
| `sbatch: error: Requested node configuration is not available` | Request exceeds the partition. On `gpu`, `--cpus-per-task` must be ≤ 4 (`CLUSTER_CPUS=4`); check time against `MaxTime` |
| Job `PENDING (Resources)` | The T4 nodes are busy; wait, or relax `SBATCH_EXCLUDE` only if the model fits a P4 |
| `CUDA out of memory` | Lower `data.microbatch_sequences` and raise `data.accumulation_steps` to keep the global batch (resume is not possible across this change: it is a new run) |
| `tokenizer vocab N exceeds model vocab` | Set `model.vocab_size` ≥ manifest `tokenizer.vocab_size` |
| `train_tokens ... is not a multiple of global batch tokens` | Recompute `train_tokens = steps × microbatch × context × accumulation` |
| W&B error at job start | Run `.venv/bin/wandb login` on the cluster, or set `logging.mode` to `offline` / `disabled` |
| `Failed to resolve 'us.aws.cdn.hf.co'` | Cluster DNS cannot reach the Hugging Face CDN; see section 6.3 (retries usually pass) |
| Download stuck, `corpus.tmp` not growing | Old non-resumable script: stop it, sync the current scripts and relaunch; the current one restarts itself |
| `ssh -v` stops after `Local version string` | The login node's `sshd` is not answering (overload). Wait, or contact the administrators; running jobs in `nohup`/`tmux` are not affected |
| `saved config does not reproduce its hash` / `parameterization report differs` on resume | Code or config changed since the checkpoint. Resume with the same code; otherwise start a new run |
| Status `diverged` | Non-finite loss or gradient norm. Lower the learning rate or add warmup/clipping and start a new run |
| NumPy `X86_V2` import error | `numpy<2.4` (see 6.2) |

## 9. Known limitations and open choices

- **Muon with the research presets.** The hidden-matrix groups under Muon use `muon_lr` directly and ignore the
  preset's `lr_mult`, and `muon_weight_decay` replaces the preset's weight decay. With `completep` and Muon, the depth-aware LR scaling is
  therefore **not** applied. The current cluster configs use AdamW for this reason.
- `muon_lr` and the AdamW `lr` in the shipped configs come from example files and were not swept. Do a short LR sweep at the base size
  (`base_width` × `base_depth`) before long runs, especially to test LR transfer.
- The Muon orthogonalization was fixed on 2026-10-31 (normalization + quintic Newton–Schulz); earlier Muon smoke runs are not comparable.
- Precision is effectively fp32 on the cluster's T4/P4 GPUs. `bf16_autocast` is untested on GPU and not efficient on these cards.
- DDP (`world_size > 1`), fork mode and the JVP nonlinearity probe are not implemented (see `PROGRESS.md`, "Next").
- The attention scale choice (`inv_head_dim` vs `inv_sqrt_head_dim`) and embedding/readout weight decay are open scientific choices (`PROGRESS.md`).
- Throughput on the cluster has not been measured; the 65-hour estimate for 2B tokens (50M parameters, fp32, T4) is a calculation, not a benchmark.

## 10. Launch checklist

1. `pytest` green; config reviewed with `report` and `budget`; CPU smoke run of the exact config succeeds.
2. Code committed; `bash cluster/sync_to_cluster.sh`.
3. On the cluster: environment installed, `wandb login` done, dataset manifest present and `splits.train.tokens` ≥ `train_tokens` (or multi-epoch is intended).
4. `vocab_size` matches the manifest; microbatch fits a T4 (about 6 GB for 16 × 512 on 50M parameters).
5. `export CLUSTER_CPUS=4 SBATCH_EXCLUDE='clust[3-12]' CLUSTER_TIME=<days>-00:00:00`, then `submit_chain.sh` (or `submit_depth.sh`).
6. Within the first minutes: `squeue`, then the job log (W&B connected, step timing). Extrapolate `elapsed_s` to decide the chain length.
7. Do not edit `depthlab/` on the cluster while the chain is running.
