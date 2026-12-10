#!/usr/bin/env bash
# Stop what start-all.sh started.
set -uo pipefail
ROOT=${ROOT:-$(cd "$(dirname "$0")" && pwd)}
# Do not source the launch config here: a broken setting must not stop this
# script. Take only single settings from it: config NAME [MODEL_SET], in a
# clean environment, so this script's own RUN cannot leak into another model's.
config() {
  env -i PATH="$PATH" HOME="$HOME" ROOT="$ROOT" CONFIG_LOCAL="${CONFIG_LOCAL:-}" \
      MODEL_SET="${2:-${MODEL_SET:-}}" bash -c \
    'source "${CONFIG_LOCAL:-$ROOT/config.local.sh}" >/dev/null 2>&1; echo "${!1:-}"' _ "$1"
}
RUN=${RUN:-$(config RUN)}
RUN=${RUN:-$ROOT/run}
# With several models the router keeps its pid in ROUTER_RUN (bin/run-lib.sh).
ROUTER_RUN=${ROUTER_RUN:-$(config ROUTER_RUN)}
ROUTER_RUN=${ROUTER_RUN:-$RUN}
shopt -s nullglob

# Every model's backends: a model swap (bin/swap-model.sh) leaves the other
# model's processes alive, checkpointed. Each model keeps its pid files in its
# own RUN. MODEL_SETS from the environment limits the stop to those models.
runs=("$RUN")
sets=${MODEL_SETS-$(config MODEL_SETS)}
if [[ -n $sets ]]; then
  runs=()
  for set in $sets; do runs+=("$(config RUN "$set")"); done
fi

# Every pid file, not a fixed list. A backend started by hand, or from an
# older table, must stop too.
files=()
for run in "${runs[@]}"; do
  for file in "${run:-$ROOT/run}"/*.pid; do
    [[ ${file##*/} == router.pid ]] || files+=("$file")
  done
done

# Check /proc before a kill. A pid file goes stale when anyone starts a backend
# by hand, and Linux reuses pids. A stale file would SIGKILL an unrelated
# process and leave the real backend listening.
ours() {
  local cmd
  cmd=$(tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null) || return 1
  [[ $cmd == *llama-server* || $cmd == *-m\ router* || $cmd == *qwen-mtp* ]]
}

# The router stops first, while the backends are still up. It copies every
# live cache to disk, and no conversation re-reads its prompt after a restart.
# The copy takes time. The router gets 90 s, a backend 30 s.
# WITH_ROUTER=0: the backends only, for a model swap (bin/swap-model.sh).
[[ ${WITH_ROUTER:-1} == 1 ]] && files=("$ROUTER_RUN/router.pid" "${files[@]}")
for file in "${files[@]}"; do
  name=${file##*/}; name=${name%.pid}
  [[ -f $file ]] || continue
  pid=$(cat "$file")
  patience=30
  [[ $name == router ]] && patience=90
  if [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null && ours "$pid"; then
    echo "stopping $name"
    kill "$pid" 2>/dev/null
    # The launch scripts exec, and this pid is the server itself. It needs
    # time to release about 124 GiB.
    for _ in $(seq $patience); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -0 "$pid" 2>/dev/null && ours "$pid" && kill -9 "$pid" 2>/dev/null
  elif [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null; then
    echo "$name: pid $pid is something else now, leaving it alone" >&2
  fi
  rm -f "$file"
done
echo "stopped"
