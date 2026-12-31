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

# Mirror copies in RAM that a crash left. Nothing runs now.
drop_ram_copies

# The models take turns on one card: only the loaded model's backends
# start, and the router swaps (bin/swap-model.sh). Its own line: set -e
# stops at a failed assignment, not at a failed argument, and an empty model
# starts every row.
loaded=$(card_model)
start_backends "$loaded"
# Rows of the other models with KEEP=1 and START_RELEASED=1 load into RAM,
# without the card, so their first swap only takes the card. Before the
# router: a swap to one that still loads would stop it and start it again.
start_released_backends "$loaded"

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
