#!/usr/bin/env bash
# Swap the model on the card: the gate (bin/gate) runs this as
#
#   bin/swap-model.sh <old model set> <new model set>
#
# The old model's router parks its conversations into that model's RUN as it
# stops, and its gpu instance frees the card. The new model starts in the
# placement it already has: both models' weights stay in the page cache, on
# their nodes, so there is nothing to drop, nothing to place and nothing to
# prime (PRIME=0 saves about 20 s on Qwen3.8's 117 GiB).
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
old=$1 new=$2
echo "[$(date +%T)] stopping $old"
MODEL_SET=$old KEEP_GATE=1 "$ROOT/stop-all.sh"
echo "[$(date +%T)] starting $new"
MODEL_SET=$new PLACE_COPIES=0 PRIME=0 "$ROOT/start-all.sh"
echo "[$(date +%T)] $new is up"
