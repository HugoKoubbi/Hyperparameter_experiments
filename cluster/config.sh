# Settings for the CEREMADE cluster (sourced by every script in cluster/). Edit the first block.

# --- edit me -------------------------------------------------------------------------------
CLUSTER_USER="${CLUSTER_USER:-koubbi}"                 # your CEREMADE login
CLUSTER_HOST="${CLUSTER_HOST:-cluster3.ceremade.dauphine.lan}"
REMOTE_DIR="${REMOTE_DIR:-Run_Ceremade}"                  # project dir on the cluster, relative to $HOME
# Hugging Face cache on the cluster: ~65 GB of weights. Absolute path, or relative to $HOME.
REMOTE_HF_HOME="${REMOTE_HF_HOME:-hf_cache}"
MAIL_USER="${MAIL_USER:-hugo.koubbi@dauphine.psl.eu}"                                # e-mail for SLURM notifications (empty = none)
PARTITION="${PARTITION:-}"                                # SLURM partition (empty = cluster default)
CLUSTER_PARTITION="${CLUSTER_PARTITION:-gpu}"
CLUSTER_GRES="${CLUSTER_GRES:-gpu:1}"
CLUSTER_CPUS="${CLUSTER_CPUS:-4}"                         # the gpu partition allows at most 4 CPUs per node
CLUSTER_TIME="${CLUSTER_TIME:-2-00:00:00}"
CLUSTER_DEVICE="${CLUSTER_DEVICE:-cuda}"

# --- usually fine as is ----------------------------------------------------------------------
TORCH_VERSION="${TORCH_VERSION:-2.5.1}"                   # tested with this code (CPU, exact equivalence)
TORCH_CUDA="${TORCH_CUDA:-auto}"                          # cu121 (driver >= 525) | cu118 | auto
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"

hf_home_abs() {   # on the cluster
  case "$REMOTE_HF_HOME" in /*) echo "$REMOTE_HF_HOME" ;; *) echo "$HOME/$REMOTE_HF_HOME" ;; esac
}

# Models the remaining jobs need (keys of configs/models.yaml).
CLUSTER_MODELS="huginn,huginn_baseline,huginn_step10752,ouro_1.4b,retrofit_llama3.2_r4,llama3.2_1b_posttrained,qwen3_1.7b_base"

check_user() {
  if [ "$CLUSTER_USER" = "CHANGE_ME" ]; then
    echo "Set CLUSTER_USER in cluster/config.sh (or export CLUSTER_USER=<login>)." >&2
    exit 1
  fi
}
