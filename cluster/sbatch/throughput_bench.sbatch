#!/bin/bash
#SBATCH --job-name=throughput_bench
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=0-02:00:00
#SBATCH --output=logs/cluster/%x.%j.out

# Throughput of the Stage A shape (width 256) at depths 4 and 16 under every microbatch and execution variant the
# GPU supports (cluster/throughput_bench.py). One job per GPU type, pinned with --nodelist, e.g.
#   sbatch --nodelist=clust3  cluster/sbatch/throughput_bench.sbatch    # Tesla P4
#   sbatch --nodelist=clust2  cluster/sbatch/throughput_bench.sbatch    # Tesla T4
#   sbatch --nodelist=clust12 cluster/sbatch/throughput_bench.sbatch    # RTX A6000
# Extra arguments go to throughput_bench.py (e.g. --variants ... --microbatches ...); TAG=_x in the environment
# suffixes the output names. Output: results/throughput/bench_<node>_L<depth><TAG>.json and the log.
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
node=$(hostname -s)
echo "node $node gpu $(nvidia-smi --query-gpu=name --format=csv,noheader) at $(date)"
for depth in 4 16; do
  .venv/bin/python cluster/throughput_bench.py --config configs/seed_transfer/stage_a/a1_L16_s0_x1.json \
      --set model.depth=$depth --warmup 3 --steps 10 --out "results/throughput/bench_${node}_L${depth}${TAG:-}.json" "$@"
done
echo "finished at $(date)"
