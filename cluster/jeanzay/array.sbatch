#!/bin/bash
# One task of a campaign array on Jean-Zay, submitted by cluster/jeanzay/submit_array.sh (all Slurm options are given
# there). Loads the modules and the offline environment, then runs the same task logic as on Ceremade
# (cluster/sbatch/seed_transfer_array.sbatch: line SLURM_ARRAY_TASK_ID + 1 of $CAMPAIGN_RUNS; completed or diverged
# runs exit at once, a run with a checkpoint resumes, a new run starts). The exec chain keeps one process, so the
# --signal=B:USR1 sent before the time limit reaches the trainer, which checkpoints and stops; resubmitting resumes.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source cluster/jeanzay/config.sh
jz_modules
export WANDB_DIR="$PWD/runs/wandb_offline"   # on $SCRATCH; cluster/jeanzay/wandb_sync.sh uploads it from a login node
mkdir -p "$WANDB_DIR"
export CLUSTER_CPUS="${SLURM_CPUS_PER_TASK:-$JZ_CPUS}"
# Read the training split into memory once (3.6 GB, about 1-2 min): random reads from Lustre cost 0.2-0.6 s per batch
# and made every pilot of 25 Nov run at about 0.55 s per step whatever the model size (depthlab.data.TokenStream).
export DEPTHLAB_DATA_IN_RAM=1
exec bash cluster/sbatch/seed_transfer_array.sbatch
