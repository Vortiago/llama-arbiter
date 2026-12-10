#!/usr/bin/env bash
# Swap the model on the card: the router (bin/router/models.py) runs this as
#
#   bin/swap-model.sh <old model set> <new model set>
#
# The router has parked the old model's conversations already. The router
# stays up.
#
# Each model has its own backend processes, which stay alive. cuda-checkpoint
# moves a process's card memory to RAM and back:
#
# 1. Checkpoint the old model's backends. That frees the card. The process
#    keeps its weights in RAM, so the next swap back reads nothing from disk.
# 2. Restore the new model's backends, if they are checkpointed. Otherwise
#    start them.
#
# Without cuda-checkpoint, or if a step fails, the old model stops and the new
# one starts fresh: the restart is the fallback. A fresh start reads the
# weights that left the page cache back from disk: 22 s when the model ran
# recently, 105 s after 4 hours unused (10 Dec 2026). The new model starts in
# the placement it already has: there is nothing to drop, nothing to place and
# nothing to prime (PRIME=0 saves about 20 s on Qwen3.8's 117 GiB).
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
old=$1 new=$2
CHECKPOINT=${CUDA_CHECKPOINT:-$ROOT/tools/bin/cuda-checkpoint}

# A clean environment: the router's own holds the old model's settings, and
# config.local.sh must read them again for each MODEL_SET.
clean_env() { env -i PATH="$PATH" HOME="$HOME" USER="${USER:-}" LANG="${LANG:-C.UTF-8}" ROOT="$ROOT" \
                CONFIG_LOCAL="${CONFIG_LOCAL:-}" "$@"; }
say() { echo "[$(date +%T)] $*"; }

# The model's RUN, from config.local.sh read for that model.
run_of() {
  clean_env MODEL_SET="$1" bash -c \
    'source "${CONFIG_LOCAL:-$ROOT/config.local.sh}" >/dev/null 2>&1; echo "${RUN:-$ROOT/run}"'
}

# The pids of the model's backends that run now. /proc must show a backend:
# a pid file goes stale, and Linux reuses pids.
backends_of() {
  local file pid
  for file in "$(run_of "$1")"/*.pid; do
    [[ -e $file && ${file##*/} != router.pid ]] || continue
    pid=$(cat "$file")
    kill -0 "$pid" 2>/dev/null || continue
    [[ $(tr '\0' ' ' < "/proc/$pid/cmdline" 2>/dev/null) == *llama-server* ]] && echo "$pid"
  done
  return 0
}

checkpoint() { [[ -x $CHECKPOINT ]] && "$CHECKPOINT" --action "$1" --pid "$2" "${@:3}" >/dev/null; }
stop() { clean_env MODEL_SET="$1" MODEL_SETS="$1" WITH_ROUTER=0 "$ROOT/stop-all.sh"; }

say "checkpointing $old"
for pid in $(backends_of "$old"); do
  # lock waits for the CUDA work that runs; the router has let none start.
  if checkpoint lock "$pid" --timeout 30000; then
    checkpoint checkpoint "$pid" && continue
    checkpoint unlock "$pid" || true
  fi
  say "cannot checkpoint $old (pid $pid): stopping it"
  stop "$old"
  break
done

say "restoring $new"
up=0
for pid in $(backends_of "$new"); do
  if [[ $("$CHECKPOINT" --get-state --pid "$pid" 2>/dev/null) == checkpointed ]] &&
     checkpoint restore "$pid" && checkpoint unlock "$pid"; then
    up=1
    continue
  fi
  # Not checkpointed, or the restore failed: it may hold the card. Start it fresh.
  say "cannot restore $new (pid $pid): restarting it"
  stop "$new"
  up=0
  break
done
if [[ $up == 0 ]]; then
  say "starting $new"
  clean_env MODEL_SET="$new" WITH_ROUTER=0 PLACE_COPIES=0 PRIME=0 "$ROOT/start-all.sh"
fi
say "$new is up"
