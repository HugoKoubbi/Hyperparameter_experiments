# Settings for Jean-Zay (IDRIS), sourced by every script in cluster/jeanzay/. Fill the CHANGE_ME values once:
# `bash cluster/jeanzay/preflight.sh` on a login node prints your projects, QoS and PyTorch modules to choose from.
# Nothing here is guessed: the scripts refuse to run while a value they need is CHANGE_ME.
# Every value can also be overridden from the environment (export JZ_QOS=... before the command).

# --- edit me -------------------------------------------------------------------------------
JZ_USER="${JZ_USER:-ujc36dv}"                 # Jean-Zay login (e.g. uxx12ab)
JZ_HOST="${JZ_HOST:-jean-zay.idris.fr}"         # reachable only from IP addresses registered with IDRIS
JZ_ACCOUNT="${JZ_ACCOUNT:-bjl@a100}"           # sbatch --account, the GPU allocation: <project>@a100 or <project>@h100 (idrproj)
JZ_CONSTRAINT="${JZ_CONSTRAINT:-a100}"          # sbatch -C: a100 | h100 (must match the account's @ suffix)
JZ_QOS="${JZ_QOS:-qos_gpu_a100-t3}"                   # production QoS for that partition (preflight lists yours)
JZ_QOS_DEV="${JZ_QOS_DEV:-qos_gpu_a100-dev}"           # short development QoS, for the preflight smoke job
# Modules loaded by every job, in order: the architecture module first, then a PyTorch module
# (`module avail pytorch-gpu` after loading the arch module). Prefer a PyTorch >= 2.4 (depthlab's minimum).
JZ_MODULES="${JZ_MODULES:-arch/a100 pytorch-gpu/py3/2.8.0}"   # `module avail pytorch-gpu`, 24 Nov 2026: 1.11.0 to 2.8.0
# CPUs per GPU task. Keep at or below the node's cores per GPU (IDRIS hardware page; preflight prints the node shape):
# asking for more is billed as extra GPUs. The data loader is a memmap, 8 is plenty.
JZ_CPUS="${JZ_CPUS:-8}"
JZ_MAIL="${JZ_MAIL:-hugo.koubbi@dauphine.psl.eu}"                          # e-mail for Slurm END/FAIL notifications (empty = none)
# W&B server the offline runs are uploaded to: the one Ceremade's runs use (its ~/.netrc entry); login once with
# `bash cluster/jeanzay/jz.sh wandb-login` (your API key goes from your terminal to Jean-Zay, nowhere else).
JZ_WANDB_HOST="${JZ_WANDB_HOST:-https://api.forge.coreweave.com}"

# --- usually fine as is ----------------------------------------------------------------------
JZ_DIR="${JZ_DIR:-Hyperparameter_transfer}"     # code, configs, logs, .venv: $WORK/$JZ_DIR
JZ_SCRATCH_DIR="${JZ_SCRATCH_DIR:-Hyperparameter_transfer}"  # data/ and runs/: $SCRATCH/$JZ_SCRATCH_DIR (symlinked)
JZ_GPU="${JZ_GPU:-$JZ_CONSTRAINT}"              # GPU name in run names and figures (cluster/hp_transfer.py)
export JZ_GPU
# Laptop side: every script and cluster/jeanzay/jz.sh share one SSH connection, so the password is typed once and
# then reused until the connection has been idle for JZ_PERSIST (`bash cluster/jeanzay/jz.sh close` ends it sooner).
JZ_PERSIST="${JZ_PERSIST:-8h}"
JZ_SSH_OPTS="${JZ_SSH_OPTS:--o ControlMaster=auto -o ControlPath=/tmp/jz-%C -o ControlPersist=$JZ_PERSIST -o ServerAliveInterval=60 -o ServerAliveCountMax=3 -o ConnectTimeout=20}"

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

jz_ssh() {   # laptop: ssh to the login node over the shared connection (same arguments as ssh after the host)
  # shellcheck disable=SC2086
  ssh $JZ_SSH_OPTS "${JZ_USER}@${JZ_HOST}" "$@"
}

jz_sh() {   # laptop: jz_sh '<shell command>' runs it in $WORK/$JZ_DIR on the login node (login shell: $WORK, module)
  local cmd="cd \"\$WORK/${JZ_DIR}\" && $*"
  jz_ssh "bash -lc $(printf '%q' "$cmd")"
}

jz_run() {   # laptop: like jz_sh, inside the job environment (modules, .venv/bin first on PATH)
  jz_sh "source cluster/jeanzay/config.sh && jz_modules && export PATH=\"\$PWD/.venv/bin:\$PATH\" && $*"
}

jz_remote_dir() {   # absolute project dir on Jean-Zay (asks the login node for $WORK); run from the laptop
  # $WORK is defined by the login profile, which a plain `ssh host cmd` does not read: ask a login shell, and tag the
  # line so banner text from the profile cannot be mistaken for the path.
  local out dir
  out=$(jz_ssh "bash -lc 'echo JZWORK=\$WORK'" </dev/null) \
    || { echo "ssh ${JZ_USER}@${JZ_HOST} failed (password, or an IP not registered with IDRIS?)" >&2; return 1; }
  dir=$(printf '%s\n' "$out" | tr -d '\r' | sed -n 's|^JZWORK=\(/.*\)$|\1|p' | tail -n 1)
  [ -n "$dir" ] || { echo "\$WORK is empty on ${JZ_HOST}; the login shell printed:" >&2; printf '%s\n' "$out" >&2; return 1; }
  echo "${dir}/${JZ_DIR}"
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
