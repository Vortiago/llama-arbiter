#!/usr/bin/env bash
# Swap the model on the card: the router (bin/router/models.py) runs this as
#
#   bin/swap-model.sh <old model set> <new model set>
#
# The router has parked the old model's conversations already. This stops the
# old model's backends, which frees the card, and starts the new model's. The
# router stays up. The new model starts in the placement it already has, so
# there is nothing to drop, nothing to place and nothing to prime (PRIME=0
# saves about 20 s on Qwen3.8's 117 GiB). Its weights are read again from
# disk where they left the page cache: both models mirrored need 424 GiB of
# 376 GiB RAM. A swap took 22 s when the other model ran recently and 105 s
# after 4 hours unused (10 Dec 2026).
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
old=$1 new=$2
echo "[$(date +%T)] stopping $old"
# A clean environment: the router's own holds the old model's settings, and
# config.local.sh must read them again for each MODEL_SET.
clean_env() { env -i PATH="$PATH" HOME="$HOME" USER="${USER:-}" LANG="${LANG:-C.UTF-8}" ROOT="$ROOT" "$@"; }
clean_env MODEL_SET="$old" WITH_ROUTER=0 "$ROOT/stop-all.sh"
echo "[$(date +%T)] starting $new"
clean_env MODEL_SET="$new" WITH_ROUTER=0 PLACE_COPIES=0 PRIME=0 "$ROOT/start-all.sh"
echo "[$(date +%T)] $new is up"
