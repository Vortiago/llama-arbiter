#!/usr/bin/env bash
# Swap the model on the card: the gate (bin/gate) runs this as
#
#   bin/swap-model.sh <old model set> <new model set>
#
# The old model's router parks its conversations into that model's RUN as it
# stops, and its gpu instance frees the card. The new model starts in the
# placement it already has: both models' weights stay in the page cache, on
# their nodes, so there is nothing to drop and nothing to place.
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
old=$1 new=$2
MODEL_SET=$old KEEP_GATE=1 "$ROOT/stop-all.sh"
MODEL_SET=$new PLACE_COPIES=0 "$ROOT/start-all.sh"
