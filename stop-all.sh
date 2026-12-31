#!/usr/bin/env bash
# Stop what start-all.sh started.
set -uo pipefail
ROOT=${ROOT:-$(cd "$(dirname "$0")" && pwd)}
source "$ROOT/bin/bash4.sh"
# Do not source the launch config here: a broken setting must not stop this
# script. Take only RUN from it, in a subshell.
RUN=${RUN:-$( (source "${CONFIG_LOCAL:-$ROOT/config.local.sh}" >/dev/null 2>&1; echo "${RUN:-}") )}
RUN=${RUN:-$ROOT/run}
shopt -s nullglob

# Every pid file, not a fixed list. A backend started by hand, or from an
# older table, must stop too, and so must a released one (bin/keep-lib.sh).
others=()
for file in "$RUN"/*.pid; do
  name=${file##*/}; name=${name%.pid}
  [[ $name == router ]] || others+=("$name")
done

# run-lib.sh reads no config. stop_backend checks the process (`ours`)
# before each kill.
source "$ROOT/bin/run-lib.sh"

# The router stops first, while the backends are still up. It copies every
# live cache to disk, and no conversation re-reads its prompt after a restart.
# The copy takes time. The router gets 90 s, a backend 30 s.
stop_backend router 90
for name in "${others[@]}"; do
  stop_backend "$name"
done
echo "stopped"
