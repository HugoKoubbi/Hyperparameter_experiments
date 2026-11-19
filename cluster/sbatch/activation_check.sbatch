#!/bin/bash
#SBATCH --job-name=activation_check
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH -c 4
#SBATCH --time=1-00:00:00
#SBATCH --exclude=clust1,clust2
#SBATCH --output=logs/cluster/%x.%A_%a.out
#SBATCH --error=logs/cluster/%x.%A_%a.out

# Activation scales of finished seed-transfer runs (cluster/activation_check.py), on CPU, next to the checkpoints.
# One array task per chunk of a stage; finished runs are skipped, so a resubmission only does what is missing.
# Submit from the project dir, with the number of chunks equal to the array size:
#   sbatch --array=0-9 cluster/sbatch/activation_check.sbatch stage_a 10
# Forward passes only (8 windows of 256 tokens, trained and initial network): a few seconds per run; memory as the
# theory checks (1.2-2.8 GB, memory-mapped checkpoints).
# Output: results/seed_transfer/activation_check/<stage>/<run>.json (fetched by cluster/fetch_seed_transfer.sh).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
STAGE="${1:?usage: sbatch --array=0-(N-1) cluster/sbatch/activation_check.sbatch STAGE N}"
CHUNKS="${2:?number of chunks (= array size)}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} (activation_check ${STAGE} chunk ${SLURM_ARRAY_TASK_ID}/${CHUNKS}) on $(hostname) at $(date)"
lscpu | grep -E "Model name"
.venv/bin/python cluster/activation_check.py --stage "$STAGE" --chunk "$SLURM_ARRAY_TASK_ID" --chunks "$CHUNKS" --threads 4
rc=$?
echo "finished at $(date) with exit code $rc"
exit $rc
