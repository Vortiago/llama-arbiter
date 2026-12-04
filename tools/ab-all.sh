#!/usr/bin/env bash
# A/B of two settings of the whole stack, every backend, path by path (memory: full verification).
#
#   tools/ab-all.sh OUT 'SETTINGS_A' 'SETTINGS_B' [ORDER]
#   tools/ab-all.sh run/exp/ab-x 'SERVER_MTP_AB=/a/llama-server' 'SERVER_MTP_AB=/b/llama-server'
#   tools/ab-all.sh run/exp/ab-y 'CTX_AB=130000' 'DRAFT_TYPE_AB=dflash2 CTX_AB=230000'
#
# A setting is a list of VAR=value words, '' for none, put in the environment of
# bin/restart-backend.sh. config.local.sh reads the *_AB names
# (config.local.example.sh). ORDER is a string of A and B (default ABBAAB). Each
# round moves every backend to that round's settings (bin/restart-backend.sh
# drains it first), then runs path-bench contend (2 rounds), read on gpu0_0
# (3 rounds) and route. The first round of contend and of read after a restart
# pays page faults: drop it. All backends move together, because the router
# carries a read from a reader to gpu0_0 in a slot file, and a slot file of one
# build or draft type does not load whole in the other.
# At the end every backend is back on the settings of config.local.sh.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OUT=$1 A=$2 B=$3 ORDER=${4:-ABBAAB}
BACKENDS=(gpu0_0 cpu1_0 cpu0_0)
mkdir -p "$OUT"
cd "$ROOT"
log() { echo "[$(date '+%F %T')] $*"; }

# two quiet minutes in a row
wait_quiet() { local n=0; while (( n < 4 )); do
  if run/exp/quiet.sh >/dev/null 2>&1; then n=$((n+1)); else n=0; fi; sleep 30; done; }

port_of() { awk -v n="$1" '$1==n {print $2}' < <(grep -E "^$1 " config.local.sh); }
# the command line of the server on a port: what each round records
cmd_on() { local pid; pid=$(ss -ltnp "sport = :$1" | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
  [[ -n $pid ]] && tr '\0' ' ' < "/proc/$pid/cmdline"; }

# switch_to SETTINGS: restart every backend not already on them. The settings a
# backend runs are not visible from outside, so the run keeps its own record.
declare -A on=()
switch_to() { local set=$1 name settings
  # shellcheck disable=SC2206  # a list of VAR=value words, by design
  settings=($set)
  exec 9>run/exp/bench.lock; flock 9
  for name in "${BACKENDS[@]}"; do
    if [[ ${on[$name]+x} && ${on[$name]} == "$set" ]]; then continue; fi
    wait_quiet
    log "restart $name with '${set}'"
    if env "${settings[@]}" bin/restart-backend.sh "$name" 9>&-; then on[$name]=$set
    else unset "on[$name]"; log "restart of $name failed"; fi
  done
  flock -u 9; exec 9>&-; }

i=0
for (( k=0; k<${#ORDER}; k++ )); do
  x=${ORDER:k:1}; set=$A; [[ $x == B ]] && set=$B
  i=$((i+1)); tag="r$i-$x"
  log "round $i: $x ($set)"
  switch_to "$set"
  for name in "${BACKENDS[@]}"; do echo "$name $(cmd_on "$(port_of "$name")")"; done > "$OUT/$tag.cmdlines"
  wait_quiet; python3 tools/path-bench.py contend --out "$OUT/contend-$tag" --rounds 2 > "$OUT/contend-$tag.log" 2>&1 || log "contend failed"
  wait_quiet; python3 tools/path-bench.py read --out "$OUT/read-$tag" --rounds 3 > "$OUT/read-$tag.log" 2>&1 || log "read failed"
  wait_quiet; python3 tools/path-bench.py route > "$OUT/route-$tag.log" 2>&1 || log "route failed"
done
# no setting: config.local.sh alone. A backend a round left on '' stays.
switch_to ""
log "done, every backend on the settings of config.local.sh"
