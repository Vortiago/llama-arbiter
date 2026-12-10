#!/usr/bin/env bash
# Swap the model on the card. With CARD_TURNS=1 the router runs this as
#
#   bin/swap-model.sh <old model> <new model>
#
# with the models as the ALIAS of their rows in BACKENDS. The router has
# parked the old model's conversations already, and stays up. This stops the
# old model's backends, which frees the card, and starts the new model's.
#
# PRIME=0: the weights are not read ahead, the backend reads what it maps. A
# row that sets PRIME wins. The weights read from disk are what the page cache
# lost: both models mirrored need more RAM than koishi has. On koishi a swap
# took 17-29 s when the other model ran recently and 105 s after 4 hours unused
# (10 Dec 2026).
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
source "$ROOT/bin/common.sh"
source "$ROOT/bin/run-lib.sh"
old=$1 new=$2
export PRIME=${PRIME:-0}
echo "[$(date +%T)] stopping $old"
stop_backends "$old"
echo "[$(date +%T)] starting $new"
start_backends "$new"
echo "[$(date +%T)] $new is up"
