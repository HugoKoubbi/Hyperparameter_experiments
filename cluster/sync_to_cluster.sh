#!/bin/bash
# Run ON YOUR LAPTOP. Copy this project to the cluster.
# Needs the lab network or the Dauphine VPN.
# Use --with-data to also copy local data/; otherwise prepare the dataset on the cluster.
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/config.sh
check_user
DEST="${CLUSTER_USER}@${CLUSTER_HOST}"
WITH_DATA=0
if [ "${1:-}" = "--with-data" ]; then
  WITH_DATA=1
elif [ "$#" -gt 0 ]; then
  echo "usage: $0 [--with-data]" >&2
  exit 2
fi

ssh "$DEST" "mkdir -p ${REMOTE_DIR}/data ${REMOTE_DIR}/configs ${REMOTE_DIR}/runs ${REMOTE_DIR}/logs/cluster"
PATHS=()
for p in depthlab tests configs cluster assets pyproject.toml docs PROGRESS.md; do
  [ -e "$p" ] && PATHS+=("$p")                 # training/ only once you have added it
done
if [ "$WITH_DATA" = "1" ] && [ -e data ]; then
  PATHS+=(data)
fi
rsync -aR --update --exclude='__pycache__' --exclude='states' --exclude='*.nsys-rep' \
  "${PATHS[@]}" "$DEST:${REMOTE_DIR}/"
echo "done: synced to $DEST:${REMOTE_DIR}"
