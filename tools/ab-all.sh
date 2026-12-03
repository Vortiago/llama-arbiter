#!/usr/bin/env bash
# A/B of two llama-server builds on every backend, path by path (memory: full verification).
#
#   tools/ab-all.sh OUT BUILD_A BUILD_B [ORDER]
#
# ORDER is a string of A and B (default ABBAAB). Each round moves every backend
# to that round's build (bin/restart-backend.sh drains it first), then runs
# path-bench contend (2 rounds), read on gpu0_0 (3 rounds) and route. The first
# round of contend and of read after a restart pays page faults: drop it.
# All backends move together because a slot file of one build does not load in
# the other, and the router carries a read from a reader to gpu0_0 in a slot file.
# At the end every backend is back on BUILD_A.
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
exe_on() { local pid; pid=$(ss -ltnp "sport = :$1" | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
  [[ -n $pid ]] && readlink "/proc/$pid/exe"; }

switch_to() { local bin=$1 name port
  exec 9>run/exp/bench.lock; flock 9
  for name in "${BACKENDS[@]}"; do
    port=$(port_of "$name")
    if [[ $(exe_on "$port") == "$bin" ]]; then continue; fi
    wait_quiet
    log "restart $name on $bin"
    SERVER_MTP_AB=$bin bin/restart-backend.sh "$name" 9>&- || log "restart of $name failed"
  done
  flock -u 9; exec 9>&-; }

i=0
for (( k=0; k<${#ORDER}; k++ )); do
  x=${ORDER:k:1}; bin=$A; [[ $x == B ]] && bin=$B
  i=$((i+1)); tag="r$i-$x"
  log "round $i: $x ($bin)"
  switch_to "$bin"
  for name in "${BACKENDS[@]}"; do echo "$name $(exe_on "$(port_of "$name")")"; done > "$OUT/$tag.builds"
  wait_quiet; python3 tools/path-bench.py contend --out "$OUT/contend-$tag" --rounds 2 > "$OUT/contend-$tag.log" 2>&1 || log "contend failed"
  wait_quiet; python3 tools/path-bench.py read --out "$OUT/read-$tag" --rounds 3 > "$OUT/read-$tag.log" 2>&1 || log "read failed"
  wait_quiet; python3 tools/path-bench.py route > "$OUT/route-$tag.log" 2>&1 || log "route failed"
done
switch_to "$A"
log "done, every backend on $A"
