#!/bin/bash
# Run ON YOUR LAPTOP (IDRIS-registered IP). Drives Jean-Zay without logging in: every command goes through one shared
# SSH connection (cluster/jeanzay/config.sh, JZ_PERSIST), so the password is asked once, at `open` or the first command.
#
#   bash cluster/jeanzay/jz.sh open              # type the password once; the connection stays up JZ_PERSIST (8 h) idle
#   bash cluster/jeanzay/jz.sh status            # your queued/running jobs, and the jobs of the last 24 h
#   bash cluster/jeanzay/jz.sh smoke             # sync, then submit the smoke job (preflight.sh --smoke)
#   bash cluster/jeanzay/jz.sh log [pattern]     # last 60 lines of the newest log matching (job id, name, ...)
#   bash cluster/jeanzay/jz.sh follow [pattern]  # same, live (Ctrl-C stops watching, not the job)
#   bash cluster/jeanzay/jz.sh xfer [args]       # sync, then cluster/hp_transfer.py --cluster jeanzay [args]
#                                                #   (no args: dry run with GPU-hours; --submit to launch)
#   bash cluster/jeanzay/jz.sh fetch [trees]     # metrics, status files, configs and logs back to the laptop
#   bash cluster/jeanzay/jz.sh sync              # code to $WORK/Hyperparameter_transfer
#   bash cluster/jeanzay/jz.sh run '<command>'   # any command in the project dir, with modules and .venv
#   bash cluster/jeanzay/jz.sh sh '<command>'    # same without modules (squeue, ls, ...)
#   bash cluster/jeanzay/jz.sh hours             # GPU-hours consumed on the allocation (idracct)
#   bash cluster/jeanzay/jz.sh cancel <job id>   # scancel
#   bash cluster/jeanzay/jz.sh wandb             # upload the offline W&B runs (login nodes reach the internet)
#   bash cluster/jeanzay/jz.sh wandb-login       # once: W&B login on Jean-Zay (type your API key there)
#   bash cluster/jeanzay/jz.sh wandb-watch [min] # upload every 15 (or min) minutes while the terminal is open
#   bash cluster/jeanzay/jz.sh shell             # interactive login shell in the project dir
#   bash cluster/jeanzay/jz.sh close             # end the shared connection now
set -euo pipefail
cd "$(dirname "$0")/../.."
source cluster/jeanzay/config.sh
jz_require JZ_USER

newest_log() {   # remote shell code: f = the newest logs/cluster/*<pattern>*.out
  local q; q=$(printf '%q' "${1:-}")
  echo "f=\$(ls -t logs/cluster/*${q}*.out 2>/dev/null | head -n 1); [ -n \"\$f\" ] || { echo 'no log in logs/cluster matching' ${q} >&2; exit 1; }; echo \"== \$f\""
}

cmd="${1:-help}"
shift || true
case "$cmd" in
  open)
    jz_ssh -O check 2>/dev/null && { echo "already open"; exit 0; }
    jz_ssh true </dev/null && echo "open: reused by every jz.sh / sync / fetch command until idle for $JZ_PERSIST"
    ;;
  close)
    jz_ssh -O exit 2>/dev/null && echo "closed" || echo "no open connection"
    ;;
  sync)
    bash cluster/jeanzay/sync.sh
    ;;
  status)
    jz_sh "squeue --me -o '%.14i %.16j %.2t %.10M %.10l %.5D %R'; echo; echo '== last 24 h'; \
           sacct -X -S now-1days -o JobID%-16,JobName%-16,State%-12,Elapsed,ExitCode | grep -v -E '^-+' | tail -n 25"
    ;;
  smoke)
    bash cluster/jeanzay/sync.sh
    jz_sh "bash cluster/jeanzay/preflight.sh --smoke 2>&1 | tail -n 25"
    ;;
  log|follow)
    find=$(newest_log "${1:-}")
    if [ "$cmd" = log ]; then
      jz_sh "$find; tail -n 60 \"\$f\""
    else
      jz_ssh -t "bash -lc $(printf '%q' "cd \"\$WORK/$JZ_DIR\" && $find && tail -n 40 -f \"\$f\"")"
    fi
    ;;
  xfer)
    bash cluster/jeanzay/sync.sh
    args=""; [ $# -eq 0 ] || args=$(printf '%q ' "$@")
    jz_run "python cluster/hp_transfer.py --cluster jeanzay $args"
    ;;
  fetch)
    bash cluster/jeanzay/fetch.sh "$@"
    ;;
  run)
    jz_run "$*"
    ;;
  sh)
    jz_sh "$*"
    ;;
  hours)
    jz_sh "idracct"
    ;;
  cancel)
    [ $# -gt 0 ] || { echo "usage: jz.sh cancel <job id>..." >&2; exit 1; }
    jz_sh "scancel $(printf '%q ' "$@") && squeue --me"
    ;;
  wandb)
    jz_sh "bash cluster/jeanzay/wandb_sync.sh"
    ;;
  wandb-login)  # interactive: paste your W&B API key at the prompt (it is typed into Jean-Zay directly)
    jz_ssh -t "bash -lc $(printf '%q' "cd \"\$WORK/$JZ_DIR\" && source cluster/jeanzay/config.sh && jz_modules && .venv/bin/python -m wandb login --relogin --host $JZ_WANDB_HOST")"
    ;;
  wandb-watch)  # upload the offline runs every ${1:-15} minutes while this terminal stays open (Ctrl-C to stop)
    while true; do
      date; jz_sh "bash cluster/jeanzay/wandb_sync.sh 2>&1 | tail -n 3" || true
      sleep $(( ${1:-15} * 60 ))
    done
    ;;
  shell)
    jz_ssh -t "bash -lc $(printf '%q' "cd \"\$WORK/$JZ_DIR\" && exec bash -l")"
    ;;
  help|-h|--help)
    sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'
    ;;
  *)
    echo "unknown command: $cmd (bash cluster/jeanzay/jz.sh help)" >&2; exit 1
    ;;
esac
