#!/bin/bash
#SBATCH --job-name=t4_bench
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=0-01:30:00
#SBATCH --output=logs/cluster/%x.%j.out

# T4 throughput at the LR-transfer shape (width 512, GPT-2 32k vocabulary), 21 Nov. 2026. Pin the node:
#   sbatch --nodelist=clust1 cluster/sbatch/t4_bench_w512.sbatch
# 1. cluster/throughput_bench.py at depths 8 and 24: fp32 (first and last: clock drift), fp16 autocast, compile + fp16;
#    13 steps per setting, so a short burst.
# 2. Sustained: depthlab train itself (train.precision = fp16_autocast with its GradScaler, train.compile) for 300 steps
#    of the depth-24 A6000 config, i.e. the code path a T4 run would use, under the card's steady temperature.
# GPU clock, temperature and throttle reasons are logged every 15 s (the T4s are passively cooled and throttle).
# RELEASE_JOB: a held job of ours to release when the last t4_bench job ends (abl_wd0 is held so that the T4s go to
# these benchmarks first).
set -uo pipefail
cd "${SLURM_SUBMIT_DIR}"
node=$(hostname -s)
out=results/throughput/t4_w512
mkdir -p "$out"
release() {
  if [ -n "${RELEASE_JOB:-}" ] && ! squeue -u "$USER" -n t4_bench -t PD -h | grep -q .; then
    scontrol release "$RELEASE_JOB" && echo "released $RELEASE_JOB"
  fi
  kill "$smi" 2>/dev/null
}
nvidia-smi --query-gpu=timestamp,utilization.gpu,clocks.sm,temperature.gpu,power.draw,clocks_throttle_reasons.active \
  --format=csv -l 15 > "$out/gpu_${node}.csv" &
smi=$!
trap release EXIT
echo "node $node gpu $(nvidia-smi --query-gpu=name --format=csv,noheader) at $(date)"

for depth in 8 24; do
  .venv/bin/python cluster/throughput_bench.py --config configs/hp_transfer/xfer100m_w512/p4_a1_L8_s0_x1.json \
      --set model.depth=$depth --variants fp32_ref fp16 compile_fp16 fp32_ref --microbatches 8 16 32 64 \
      --warmup 3 --steps 10 --out "$out/bench_${node}_L${depth}.json"
done

run=runs/t4_check/${node}_L24_fp16_compile
rm -rf "$run"
.venv/bin/python -m depthlab train --config configs/hp_transfer/xfer100m_w512/a6000_a1_L24_s0_x1.json --run-dir "$run" \
  --set train.precision=fp16_autocast --set train.compile=true --set data.microbatch_sequences=16 \
  --set data.accumulation_steps=4 --set train.train_tokens=9830400 --set optim.warmup_tokens=983040 \
  --set train.eval_interval_steps=300 --set train.checkpoint_interval_steps=1000 --set logging.wandb=false
.venv/bin/python - "$run" <<'EOF'
import json, sys
rs = [json.loads(l) for l in open(f"{sys.argv[1]}/metrics.jsonl") if l.strip()]
tr = [r for r in rs if r.get("event") == "train"]
a, b = next(r for r in tr if r["step"] >= 50), tr[-1]
print(f"sustained fp16_autocast + compile, L24 mb 16: {(b['tokens'] - a['tokens']) / (b['elapsed_s'] - a['elapsed_s']):,.0f} tok/s "
      f"over steps {a['step']}-{b['step']}; skipped steps {b.get('skipped_steps')}, loss scale {b.get('loss_scale')}, "
      f"loss {tr[0]['loss']:.3f} -> {b['loss']:.3f}")
EOF
echo "finished at $(date)"
