#!/bin/bash
# Run ON THE CLUSTER login node, from the project dir:   bash cluster/download_models.sh
# Downloads, at the revisions pinned in configs/models.yaml, into $REMOTE_HF_HOME:
#   1. the model weights (~65 GB): only huggingface_hub is needed, so this runs on the login node.
#      The login VM's virtual CPU lacks x86-64-v2 (SSE4.2...), so NumPy / pyarrow / the hf_xet
#      binary must not be used there: Xet is disabled and plain HTTPS downloads are used instead.
#   2. the datasets (~170 MB): need NumPy + pyarrow, so they are fetched on a compute node (srun).
#      If the compute nodes have no internet, run `cluster/sync_to_cluster.sh --datasets` on the Mac.
set -euo pipefail
cd "$(dirname "$0")/.."
source cluster/config.sh
export HF_HOME="$(hf_home_abs)"
mkdir -p "$HF_HOME" logs

echo "== 1/2 model weights -> $HF_HOME (login node)"
HF_HUB_DISABLE_XET=1 .venv/bin/python scripts/download.py --models "$CLUSTER_MODELS"

echo "== 2/2 datasets (on a compute node)"
srun -c 2 -t 00:30:00 ${PARTITION:+--partition=$PARTITION} \
  env HF_HOME="$HF_HOME" .venv/bin/python scripts/download.py --datasets --models "" \
  || echo "!! dataset download failed on the compute node (no internet?): run cluster/sync_to_cluster.sh --datasets on the Mac"
du -sh "$HF_HOME"
