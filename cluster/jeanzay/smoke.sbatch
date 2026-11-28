#!/bin/bash
# Jean-Zay preflight job, submitted by `bash cluster/jeanzay/preflight.sh --smoke` on the development QoS (one GPU,
# under 30 min). Checks, before any campaign:
#   1. the node: GPU, CPUs, modules, torch / CUDA / bf16; the CPU test suite (tests/, ~1 min);
#   2. the real training path offline: the depth-24 config of the Jean-Zay LR-transfer stage (bf16 + compile, W&B
#      offline) for 100 steps, stopped by --stop-at-step, resumed to 300 steps from its checkpoint;
#   3. the sustained TFLOP/s of that run (the value to export as JZ_TFLOPS for the cost estimates), and the peak memory
#      of the deepest shape at its microbatch (cluster/throughput_bench.py, depth 64, microbatch 8 and 16).
# Output: logs/cluster/jz_smoke.<job>.out and results/throughput/jeanzay/.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source cluster/jeanzay/config.sh
jz_modules
export WANDB_DIR="$PWD/runs/wandb_offline" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
mkdir -p "$WANDB_DIR"
PY="$PWD/.venv/bin/python"
OUT=results/throughput/jeanzay
mkdir -p "$OUT"
echo "== job $SLURM_JOB_ID on $(hostname) at $(date)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
echo "cpus on the node: $(nproc --all), given to this job: ${SLURM_CPUS_PER_TASK:-?}, gpus on the node: $(nvidia-smi -L | wc -l)"
module list 2>&1 | tail -n +2
"$PY" -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0),
'bf16', torch.cuda.is_bf16_supported(), 'capability', torch.cuda.get_device_capability(0))"

echo "== CPU tests"
"$PY" -m pytest -q -x tests 2>&1 | tail -3

echo "== training path: depth 24, bf16 + compile, W&B offline; stop at step 100, resume to 300"
test -f data/fineweb_2b_gpt2_32k/manifest.json || { echo "corpus missing: cluster/jeanzay/stage_data.sh" >&2; exit 1; }
run=runs/jz_smoke/${JZ_GPU}_L24_${SLURM_JOB_ID}
cfg=$run.config.json
mkdir -p runs/jz_smoke
"$PY" - "$cfg" <<'EOF'
import json, sys
sys.path.insert(0, "cluster")
import hp_transfer as hx
raw = hx.make_config("jz_smoke", "jz", 1.0, 24, hx.CENTER_LR)
raw["train"].update(train_tokens=300 * 32768, eval_interval_steps=150, checkpoint_interval_steps=100)
raw["optim"]["warmup_tokens"] = 30 * 32768
raw["logging"]["project"] = "depthlab-jz-smoke"
json.dump(raw, open(sys.argv[1], "w"), indent=2)
EOF
"$PY" -m depthlab train --config "$cfg" --run-dir "$run" --stop-at-step 100
"$PY" -m depthlab train --run-dir "$run" --resume
"$PY" - "$run" "$cfg" "$OUT/smoke_${JZ_GPU}_${SLURM_JOB_ID}.json" <<'EOF'
import json, sys
sys.path.insert(0, ".")
from depthlab.compute import flops_per_token
from depthlab.config import load
run, cfg_path, out = sys.argv[1:]
rs = [json.loads(l) for l in open(f"{run}/metrics.jsonl") if l.strip()]
status = json.load(open(f"{run}/status.json"))["status"]
sessions = [r for r in rs if r.get("event") == "session"]
tr = [r for r in rs if r.get("event") == "train"]
ev = [r for r in rs if r.get("event") == "eval"]
last = [r for r in tr if r["step"] > 100]           # second session (elapsed_s restarts or continues: use differences)
a, b = next(r for r in last if r["step"] >= 150), last[-1]
tok_s = (b["tokens"] - a["tokens"]) / (b["elapsed_s"] - a["elapsed_s"])
tflops = tok_s * flops_per_token(load(cfg_path))["train"] / 1e12
res = {"status": status, "sessions": len(sessions), "steps": b["step"], "tokens_per_s": tok_s, "tflops": tflops,
       "val_loss": [(r["step"], r["val_loss"]) for r in ev], "loss_first_last": [tr[0]["loss"], b["loss"]]}
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res))
assert status == "completed" and len(sessions) == 2 and b["step"] == 300, "stop / resume did not complete"
print(f"sustained {tok_s:,.0f} tok/s = {tflops:.1f} TFLOP/s at depth 24  ->  export JZ_TFLOPS={tflops:.0f}")
EOF
ls -d "$WANDB_DIR"/wandb/offline-run-* 2>/dev/null | tail -1 | sed 's/^/W&B offline run: /'

echo "== memory at depth 64 (microbatch 8 = the stage's, 16 = margin)"
"$PY" cluster/throughput_bench.py --config "$cfg" --set model.depth=64 --variants compile_bf16 --microbatches 8 16 \
  --warmup 3 --steps 6 --out "$OUT/bench_${JZ_GPU}_L64_${SLURM_JOB_ID}.json"
echo "== smoke passed at $(date)"
