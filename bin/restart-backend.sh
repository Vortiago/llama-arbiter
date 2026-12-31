#!/usr/bin/env bash
# Restart one backend without dropping the requests waiting for it.
#
#   bin/restart-backend.sh cpu
#
# The router stops sending it work, waits for running work to finish, and
# copies its caches to disk. Requests wait in the router. A client sees a slow
# reply, not an error.
set -uo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)

# A setting in the caller's environment wins over the table: a sweep restarts
# one backend with one knob moved. Read before common.sh runs config.local.sh,
# so a name the config sets does not pass for a knob and beat the row.
sweep=()
for name_of in BATCH UBATCH TB SLOTS PRIME CACHE_RAM CKPT_STEP CKPT_N NICE N_CPU_MOE CPU_MOE_DRAFT THREADS; do
  [[ -n ${!name_of:-} ]] && sweep+=("$name_of=${!name_of}")
done

source "$ROOT/bin/common.sh"
source "$ROOT/bin/run-lib.sh"
ROUTER=${ROUTER:-http://127.0.0.1:${ROUTER_PORT:-8090}}

name=${1:-}
row=$(backend_row "$name")
if [[ -z $row ]]; then
  echo "usage: $0 $(backend_names | paste -sd'|' -)" >&2
  exit 2
fi
read -r _ port script rest <<<"$row"
# `env` takes the last assignment of a name, so the sweep's knobs come last.
# shellcheck disable=SC2206  # rest is a list of VAR=value words, by design
env=($rest "${sweep[@]}")

# shellcheck disable=SC2086
row_on_card $rest
case $? in
  1) # A released backend serves no turns, so no drain. Its next swap takes
     # the card in this process: only a restart gives it the new build and row.
     if released "$name"; then
       restart_backend "$name" "$port" "$script" "${env[@]}" ||
         { echo "$name did not start again in RAM. The next swap starts it." >&2; exit 1; }
       exit 0
     fi
     echo "$name is not on the card ($(card_model) is). The next swap starts it from the table."
     exit 0 ;;
  2) die "no card model, so $name is left alone" ;;
esac

echo "draining $name (this waits for work already running)..."
# mktemp, not /tmp/drain.$$: curl -o follows a symlink planted at a guessable
# name, and the reply then lands wherever that link points.
answer=$(mktemp) || die "no temporary file"
# Every way out puts the backend back in service, unless KEEP_DRAINED says
# to leave it. The router waits without a limit for a drained backend: a
# drain is a restart, and it comes back. One left drained and down hung every
# turn only it can read. In service and down, those turns get a 503 at once.
keep=0
trap 'rm -f "$answer"; ((keep)) || curl -s -H "X-Router-Key: ${ROUTER_CONTROL_KEY:-}" \
  -X POST "$ROUTER/router/resume/$name" >/dev/null' EXIT
code=$(curl -s -o "$answer" -w '%{http_code}' \
  -H "X-Router-Key: ${ROUTER_CONTROL_KEY:-}" \
  -X POST "$ROUTER/router/drain/$name")
cat "$answer"; echo
if [[ $code != 200 ]]; then
  echo "not drained, leaving $name alone" >&2
  exit 1
fi

# run-lib stops it, places its copies and starts it. It refuses to start on
# a port something else holds.
if ! restart_backend "$name" "$port" "$script" "${env[@]}"; then
  echo "$name did not come up. See $RUN/$name.log" >&2
  if [[ ${KEEP_DRAINED:-0} == 1 ]]; then
    keep=1
    echo "it is still drained: its turns wait. Start it, or resume it yourself" >&2
  else
    echo "it is back in service and down: its turns get a 503" >&2
  fi
  exit 1
fi

if [[ ${KEEP_DRAINED:-0} == 1 ]]; then
  keep=1
  echo "$name is up but still drained, resume it yourself"
  exit 0
fi

echo "$name is back in service"
