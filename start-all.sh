#!/usr/bin/env bash
# Start every backend the table launches (bin/common.sh), then the router on :8090.
# Send requests to the router.
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "$0")" && pwd)}
source "$ROOT/bin/common.sh"
mkdir -p "$RUN"
source "$ROOT/bin/run-lib.sh"

for name in $(backend_names) router; do
  alive "$name" && { echo "$name is already running. Run ./stop-all.sh first." >&2; exit 1; }
done

# The kernel places a page on first read and never moves it. A stale cache
# keeps the weights on the wrong node.
drop_cache() {
  python3 - "$@" <<'PYEOF'
import glob, os, sys
count = 0
for pattern in sys.argv[1:]:
    for path in glob.glob(pattern):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            count += 1
        finally:
            os.close(fd)
print(f"  dropped cache for {count} model files")
PYEOF
}

# Only to place the copies again: a swap or a quick restart (PLACE_COPIES=0)
# starts in the placement the pages already have. Dropping them read Qwen3.8's
# 350 GiB from disk again, a 7 minute start (11 Dec 2026).
if [[ ${PLACE_COPIES:-1} == 1 ]]; then
  echo "dropping stale page cache..."
  drop_cache "$MODELS/*/*.gguf" "$MODELS2/*/*.gguf"
  place_copies
fi

# Mirror copies in RAM that a crash left. Nothing runs now.
drop_ram_copies

# With CARD_TURNS=1 the models take turns on one card: only the loaded
# model's backends start, and the router swaps (bin/swap-model.sh).
if [[ ${CARD_TURNS:-0} == 1 ]]; then
  # Its own line: set -e stops at a failed assignment, not at a failed
  # argument, and an empty model starts every row.
  loaded=$(card_model)
  start_backends "$loaded"
else
  start_backends
fi

echo "starting router..."
start_router

# `|| true`: neither command is needed to serve, and under `set -e` a missing
# one must not end the script here.
lan=$(hostname -I 2>/dev/null | awk '{print $1}' || true)
tailnet=$(tailscale ip -4 2>/dev/null | head -1 || true)

echo
echo "ready. Send requests to:"
if [[ -n $tailnet ]]; then
  echo "  http://$tailnet:$ROUTER_PORT   (tailscale)"
fi
echo "  http://${lan:-127.0.0.1}:$ROUTER_PORT   (lan)"
echo "  dashboard: http://${tailnet:-${lan:-127.0.0.1}}:$ROUTER_PORT/router"
