#!/bin/bash
#SBATCH --job-name=theory_checks
#SBATCH --partition=debug
#SBATCH --nodes=1
#SBATCH -c 4
#SBATCH --time=1-00:00:00
#SBATCH --exclude=clust1,clust2
#SBATCH --output=logs/cluster/%x.%A_%a.out
#SBATCH --error=logs/cluster/%x.%A_%a.out

# Theory checks of finished seed-transfer runs (cluster/theory_checks.py), on CPU, next to the checkpoints.
# One array task per chunk of a stage; finished runs are skipped, so a resubmission only does what is missing.
# Submit from the project dir, with the number of chunks equal to the array size:
#   sbatch --array=0-9 cluster/sbatch/theory_checks.sbatch stage_a 10
# Memory: no request here (partition default). Measured peaks (resident, mostly memory-mapped checkpoint pages):
# 1.2 GB for Stage A, 1.9 GB for var (width 512, depth 16), 2.8 GB for scale (width 512, depth 32). If the
# default is lower, add e.g. --mem=3G on the sbatch command line (it overrides this file).
# Output: results/seed_transfer/theory_checks/<stage>/<run>.json (fetched by cluster/fetch_seed_transfer.sh).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
STAGE="${1:?usage: sbatch --array=0-(N-1) cluster/sbatch/theory_checks.sbatch STAGE N}"
CHUNKS="${2:?number of chunks (= array size)}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
echo "job ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} (theory_checks ${STAGE} chunk ${SLURM_ARRAY_TASK_ID}/${CHUNKS}) on $(hostname) at $(date)"
lscpu | grep -E "Model name"
.venv/bin/python cluster/theory_checks.py --stage "$STAGE" --chunk "$SLURM_ARRAY_TASK_ID" --chunks "$CHUNKS" --threads 4
rc=$?
echo "finished at $(date) with exit code $rc"
exit $rc
