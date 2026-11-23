# Running depthlab campaigns on Jean-Zay

The Ceremade pipeline (sync, set up, generate, submit an array, fetch, figure), adapted to IDRIS:

- every job carries an account, a GPU constraint and a QoS;
- the software comes from the IDRIS PyTorch module;
- data and runs live on `$SCRATCH`;
- compute nodes have no internet, so W&B runs offline and is synced from a login node.

The task logic is the same as on Ceremade (`cluster/sbatch/seed_transfer_array.sbatch`):

- a completed run is skipped;
- a run with a checkpoint resumes;
- the trainer checkpoints on `SIGUSR1`, 5 min before the time limit.

Resubmitting an array therefore continues it.

| where | script | what |
|---|---|---|
| laptop | `config.sh` | login, account, QoS, modules. The scripts refuse to run while a value is `CHANGE_ME`. |
| laptop | `sync.sh` | Copies the code to `$WORK/Hyperparameter_transfer`. |
| laptop | `stage_data.sh` | Streams the corpus Ceremade → laptop → Jean-Zay (nothing stored locally), then checks SHA-256 on both sides. |
| login node | `setup_env.sh` | Makes the `data/` and `runs/` symlinks to `$SCRATCH`. Builds a `.venv` on the PyTorch module and installs depthlab. |
| login node | `preflight.sh [--smoke]` | Lists your projects, QoS, quotas and PyTorch modules. With `--smoke`, submits the GPU check (`smoke.sbatch`). |
| login node | `submit_array.sh` | One array over any campaign's `runs_*.tsv`, one GPU per task. |
| login node | `wandb_sync.sh` | Uploads the offline W&B runs. |
| laptop | `fetch.sh` | Copies metrics, status files, configs and logs back (no checkpoints). |

## First time

1. Fill `cluster/jeanzay/config.sh` on the laptop: `JZ_USER`, and if you already know them `JZ_ACCOUNT`, `JZ_QOS`, `JZ_QOS_DEV`, `JZ_MODULES`. The preflight lists them.
2. On the laptop, from an IDRIS-registered IP:
   ```bash
   bash cluster/jeanzay/sync.sh
   ```
3. On a login node:
   ```bash
   ssh <login>@jean-zay.idris.fr
   cd $WORK/Hyperparameter_transfer
   bash cluster/jeanzay/preflight.sh      # read the lists, then fill config.sh (here or on the laptop + sync)
   bash cluster/jeanzay/setup_env.sh      # symlinks to $SCRATCH, .venv on the module
   ```
4. On the laptop (Ceremade VPN and an IDRIS-registered IP):
   ```bash
   bash cluster/jeanzay/stage_data.sh     # data/fineweb_2b_gpt2_32k
   ```
5. On a login node:
   ```bash
   bash cluster/jeanzay/preflight.sh --smoke
   ```
   The smoke job runs about 15 minutes on the dev QoS and checks:
   - GPU, modules and the CPU test suite;
   - the depth-24 run in bf16 + compile with offline W&B, stopped at step 100 and resumed to 300;
   - peak memory at depth 64.

   It prints `export JZ_TFLOPS=<measured>`. Use that value in the cost estimates below.

## LR-transfer figure (stage `xfer100m_w512_jz`)

This is the Ceremade grid (`cluster/hp_transfer.py`):

- depths 2 to 64, α = ½ and 1, 8 learning rates, seed 0: 152 runs;
- every depth on one GPU type (`JZ_GPU`, the constraint by default), bf16 + compile;
- the same microbatches as the A6000 curves.

Order: centre learning rate first, then outwards, deepest runs first. A partial array already brackets every depth's optimum.

```bash
# login node, from $WORK/Hyperparameter_transfer
export JZ_TFLOPS=<from the smoke job>
.venv/bin/python cluster/hp_transfer.py --cluster jeanzay            # dry run: configs, manifest, GPU-hours
.venv/bin/python cluster/hp_transfer.py --cluster jeanzay --submit   # one array, 16 tasks at a time (JZ_PARALLEL)
squeue --me
```

```bash
# laptop
bash cluster/jeanzay/fetch.sh
.venv/bin/python cluster/hp_transfer.py --cluster jeanzay --figure
.venv/bin/python cluster/hp_transfer_analysis.py --cluster jeanzay
```

Generate the configs on Jean-Zay, not on the laptop: run names contain `JZ_GPU`. If you change `JZ_GPU` before submitting, delete `configs/hp_transfer/xfer100m_w512_jz` and generate it again.

## Other campaigns

Any generator that writes a `<config>\t<run_dir>` runs file (`seed_transfer.py`, `seed_v2.py`) can be submitted with:

```bash
bash cluster/jeanzay/submit_array.sh <runs.tsv> <job-name> <time> [<parallel>] [<afterok job id>]
DRY_RUN=1 bash cluster/jeanzay/submit_array.sh ...    # print the sbatch command only
```

Size the microbatch for the card in the generator: for example, set `SEEDTR_GPU_MEMORY_GB` for `seed_transfer.py`. Set `logging.mode` to `offline` or `disabled`.

## Notes

- **Storage.** `$SCRATCH` is not backed up, and files left unused there are purged. Fetch the metrics back once a stage is done. Code, configs, logs and `.venv` are on `$WORK`.
- **Modules.** Changing `JZ_MODULES` needs a fresh `.venv`: `rm -rf .venv && bash cluster/jeanzay/setup_env.sh`.
- **CPUs.** Keep `JZ_CPUS` at or below the node's cores per GPU, or the job is billed as more GPUs.
- **Reference.** `docs/jean_zay_protocol.tex`, section *Jean-Zay execution and budget*, and the IDRIS pages listed in `Code/Jean_zay/CLAUDE_CODE_JEAN_ZAY.md`. Nothing here has run on Jean-Zay yet: the smoke job is the first check.
