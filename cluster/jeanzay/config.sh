# Settings for Jean-Zay (IDRIS), sourced by every script in cluster/jeanzay/. Fill the CHANGE_ME values once:
# `bash cluster/jeanzay/preflight.sh` on a login node prints your projects, QoS and PyTorch modules to choose from.
# Nothing here is guessed: the scripts refuse to run while a value they need is CHANGE_ME.
# Every value can also be overridden from the environment (export JZ_QOS=... before the command).

# --- edit me -------------------------------------------------------------------------------
JZ_USER="${JZ_USER:-ujc36dv}"                 # Jean-Zay login (e.g. uxx12ab)
JZ_HOST="${JZ_HOST:-jean-zay.idris.fr}"         # reachable only from IP addresses registered with IDRIS
JZ_ACCOUNT="${JZ_ACCOUNT:-AD011018455@a100}"           # sbatch --account, the GPU allocation: <project>@a100 or <project>@h100 (idrproj)
JZ_CONSTRAINT="${JZ_CONSTRAINT:-a100}"          # sbatch -C: a100 | h100 (must match the account's @ suffix)
JZ_QOS="${JZ_QOS:-CHANGE_ME}"                   # production QoS for that partition (preflight lists yours)
JZ_QOS_DEV="${JZ_QOS_DEV:-CHANGE_ME}"           # short development QoS, for the preflight smoke job
# Modules loaded by every job, in order: the architecture module first, then a PyTorch module
# (`module avail pytorch-gpu` after loading the arch module). Prefer a PyTorch >= 2.4 (depthlab's minimum).
JZ_MODULES="${JZ_MODULES:-CHANGE_ME}"           # e.g. "arch/a100 pytorch-gpu/py3/<version>"
# CPUs per GPU task. Keep at or below the node's cores per GPU (IDRIS hardware page; preflight prints the node shape):
# asking for more is billed as extra GPUs. The data loader is a memmap, 8 is plenty.
JZ_CPUS="${JZ_CPUS:-8}"
JZ_MAIL="${JZ_MAIL:-hugo.koubbi@dauphine.psl.eu}"                          # e-mail for Slurm END/FAIL notifications (empty = none)

# --- usually fine as is ----------------------------------------------------------------------
JZ_DIR="${JZ_DIR:-Hyperparameter_transfer}"     # code, configs, logs, .venv: $WORK/$JZ_DIR
JZ_SCRATCH_DIR="${JZ_SCRATCH_DIR:-Hyperparameter_transfer}"  # data/ and runs/: $SCRATCH/$JZ_SCRATCH_DIR (symlinked)
JZ_GPU="${JZ_GPU:-$JZ_CONSTRAINT}"              # GPU name in run names and figures (cluster/hp_transfer.py)
export JZ_GPU

jz_require() {   # jz_require VAR...: stop if any of them is still CHANGE_ME or empty
  local v missing=()
  for v in "$@"; do
    if [ -z "${!v:-}" ] || [ "${!v}" = "CHANGE_ME" ]; then missing+=("$v"); fi
  done
  if [ "${#missing[@]}" -gt 0 ]; then
    echo "set ${missing[*]} in cluster/jeanzay/config.sh (or export them); bash cluster/jeanzay/preflight.sh lists the choices" >&2
    exit 1
  fi
}

jz_remote_dir() {   # absolute project dir on Jean-Zay (asks the login node for $WORK); run from the laptop
  ssh ${JZ_SSH_OPTS:-} "${JZ_USER}@${JZ_HOST}" 'echo "$WORK"' | tr -d '\r' | sed "s|\$|/${JZ_DIR}|"
}

jz_modules() {   # on Jean-Zay: the job environment (login node, smoke job and every array task)
  jz_require JZ_MODULES
  local had_u=0
  case $- in *u*) had_u=1; set +u ;; esac   # the module scripts read unset variables
  module purge
  # shellcheck disable=SC2086
  module load $JZ_MODULES
  [ "$had_u" = 1 ] && set -u
  # Compute nodes have no internet: nothing may try to reach W&B or the Hugging Face hub.
  export WANDB_MODE=offline HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
  export PYTHONUNBUFFERED=1
}
