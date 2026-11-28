#!/bin/bash
# Run ON A JEAN-ZAY LOGIN NODE, from $WORK/$JZ_DIR. Read-only report of what config.sh needs, then (with --smoke) the
# preflight GPU job:
#   bash cluster/jeanzay/preflight.sh            # projects / accounts, QoS, quotas, PyTorch modules, local checks
#   bash cluster/jeanzay/preflight.sh --smoke    # + submit cluster/jeanzay/smoke.sbatch on JZ_QOS_DEV (1 GPU, 30 min)
set -uo pipefail
cd "$(dirname "$0")/../.."
source cluster/jeanzay/config.sh
section() { printf '\n== %s\n' "$1"; }
have() { command -v "$1" > /dev/null; }

section "projects and GPU allocations (JZ_ACCOUNT = <project>@a100 | @h100)"
if have idrproj; then idrproj; else echo "idrproj not found"; fi
if have idracct; then idracct 2>/dev/null | head -25; fi
section "Slurm associations: accounts and QoS you may use (JZ_QOS, JZ_QOS_DEV)"
sacctmgr -n -P show assoc where user="$USER" format=account,qos 2>/dev/null | tr ',' ' ' | sort -u
sacctmgr -n -P show qos format=name,maxwall,maxtrespu%40,maxsubmitpu 2>/dev/null | grep -i gpu | column -t -s '|'
section "GPU node types (JZ_CONSTRAINT; cores per GPU bound JZ_CPUS)"
sinfo -h -o '%f|%G|%c|%D' 2>/dev/null | grep -iE 'a100|h100' | sort -u | column -t -s '|' | head -20
section "quotas (\$WORK holds code and .venv; data/ and runs/ live on \$SCRATCH)"
if have idr_quota_user; then idr_quota_user; else echo "idr_quota_user not found"; fi
echo "WORK=$WORK  SCRATCH=$SCRATCH  STORE=${STORE:-}"
section "PyTorch modules (JZ_MODULES: arch module first, e.g. arch/a100 or arch/h100)"
( set +u; module avail pytorch-gpu 2>&1 | grep -i pytorch | tail -15 )

section "this checkout"
printf '%-14s %s\n' JZ_ACCOUNT "$JZ_ACCOUNT" JZ_CONSTRAINT "$JZ_CONSTRAINT" JZ_QOS "$JZ_QOS" JZ_QOS_DEV "$JZ_QOS_DEV" \
  JZ_MODULES "$JZ_MODULES" JZ_CPUS "$JZ_CPUS" JZ_GPU "$JZ_GPU"
for d in data runs; do
  if [ -L "$d" ]; then echo "$d -> $(readlink "$d")"; else echo "$d: not the \$SCRATCH symlink (run setup_env.sh)"; fi
done
if [ -x .venv/bin/python ]; then echo ".venv: ok"; else echo ".venv: missing (run setup_env.sh)"; fi
for m in data/fineweb_2b_gpt2_32k/manifest.json; do
  if [ -f "$m" ]; then echo "$m: ok"; else echo "$m: missing (cluster/jeanzay/stage_data.sh from the laptop)"; fi
done
grep -q CHANGE_ME <(printf '%s\n' "$JZ_ACCOUNT" "$JZ_QOS" "$JZ_QOS_DEV" "$JZ_MODULES") \
  && echo "-> fill the CHANGE_ME values in cluster/jeanzay/config.sh from the lists above"

if [ "${1:-}" = "--smoke" ]; then
  section "smoke job"
  jz_require JZ_ACCOUNT JZ_QOS_DEV JZ_MODULES
  test -x .venv/bin/python || { echo "no .venv" >&2; exit 1; }
  mkdir -p logs/cluster
  sbatch --job-name=jz_smoke --account="$JZ_ACCOUNT" -C "$JZ_CONSTRAINT" --qos="$JZ_QOS_DEV" --nodes=1 --ntasks=1 \
    --gres=gpu:1 --cpus-per-task="$JZ_CPUS" --hint=nomultithread --time=00:30:00 \
    --output=logs/cluster/%x.%j.out cluster/jeanzay/smoke.sbatch \
    && echo "follow: tail -f logs/cluster/jz_smoke.<job>.out"
fi
