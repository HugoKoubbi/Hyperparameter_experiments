#!/bin/bash
# Run ON YOUR LAPTOP (from a network whose IP is registered with IDRIS). Copies the code to $WORK/$JZ_DIR on Jean-Zay:
# depthlab, tests, configs, cluster, assets (the GPT-2 tokenizer files), pyproject.toml, docs. Not data/ or runs/
# (cluster/jeanzay/stage_data.sh copies the corpus), never deletes anything on Jean-Zay.
#   bash cluster/jeanzay/sync.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
source cluster/jeanzay/config.sh
jz_require JZ_USER
SOCKET="/tmp/jz-%C"   # one SSH connection for every command (one password / OTP prompt)
export JZ_SSH_OPTS="-o ControlMaster=auto -o ControlPath=$SOCKET -o ControlPersist=120"
DEST_DIR=$(jz_remote_dir)
[ -n "$DEST_DIR" ] && [ "$DEST_DIR" != "/$JZ_DIR" ] || { echo "could not read \$WORK on $JZ_HOST" >&2; exit 1; }
# shellcheck disable=SC2086
ssh $JZ_SSH_OPTS "${JZ_USER}@${JZ_HOST}" "mkdir -p '$DEST_DIR/logs/cluster'"
PATHS=()
for p in depthlab tests configs cluster assets pyproject.toml docs PROGRESS.md; do
  [ -e "$p" ] && PATHS+=("$p")
done
rsync -aR --update -e "ssh $JZ_SSH_OPTS" --exclude='__pycache__' --exclude='states' --exclude='*.nsys-rep' \
  --exclude='*.pdf' --exclude='*.synctex.gz' "${PATHS[@]}" "${JZ_USER}@${JZ_HOST}:${DEST_DIR}/"
# shellcheck disable=SC2086
ssh $JZ_SSH_OPTS -O exit "${JZ_USER}@${JZ_HOST}" 2>/dev/null || true
echo "done: synced to ${JZ_USER}@${JZ_HOST}:${DEST_DIR}"
echo "first time: ssh ${JZ_USER}@${JZ_HOST}, cd \$WORK/${JZ_DIR}, bash cluster/jeanzay/setup_env.sh"
