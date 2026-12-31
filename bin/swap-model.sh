#!/usr/bin/env bash
# Swap the model on the card. With two models or more the router runs this as
#
#   bin/swap-model.sh <old model> <new model>
#
# with the models as the `model` of their rows in the table. The router has
# parked the old model's conversations already, and stays up. This takes the
# old model's backends off the card and puts the new model's on it: a row
# with KEEP=1 releases and takes the card and stays in RAM
# (bin/keep-lib.sh). Every other row stops and starts.
#
# The new model's backends prime their weights, every mirror copy included:
# both models mirrored need more RAM than the test machine has, so the page cache lost
# some of them. Unprimed, the model read them a page at a time while it
# generated: Qwen3.8 at 3 tok/s after a swap (11 Dec 2026). A row that sets
# PRIME=0 skips it.
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "$0")/.." && pwd)}
# The router's environment holds what its own start was told: PRIME=0 there
# made every swap skip the prime. The rows and the config decide here.
unset PRIME
source "$ROOT/bin/common.sh"
source "$ROOT/bin/run-lib.sh"
old=$1 new=$2
echo "[$(date +%T)] taking $old off the card"
stop_backends "$old"
echo "[$(date +%T)] starting $new"
start_backends "$new"
echo "[$(date +%T)] $new is up"
