#!/usr/bin/env bash
# A generate-only backend for a single-node CPU machine. It never reads a
# prompt, so it is always free to answer one that another instance has read.
#   PORT=8082 CPUSET=0-31 THREADS=16 SLOTS=2 STRICT=0 PIN_BATCH=0 ./cpu-generate.sh
#
# At two slots the KV is unified (kv_args in common.sh says why). That costs
# nothing on a 32-core EPYC: split 17.88 tok/s against unified 18.12 with both
# active. It costs 0.82x only at six.
#
# Unpinned by default (STRICT=0): a reply is seconds of work against the
# readers' tens of minutes, so it takes their cores briefly. No --prio: it can
# fail with "Permission denied", and a real-time priority on threads that spin
# at a barrier can starve the machine. NICE on a reader row is the way to rank.
set -euo pipefail
source "$(dirname "$0")/common.sh"

SERVER=$SERVER_MTP
MODEL=${MODEL:-$MODEL_Q8}
ALIAS=${ALIAS:-qwen3.8-flash-next-mtp-generate}

mapfile -t VISION_ARGS < <(vision_args "$MMPROJ")
mapfile -t TOOLS_ARGS  < <(tools_args)

SLOTS=${SLOTS:-2}
mapfile -t KV_ARGS < <(kv_args "$SLOTS")

# Two strict generators without a CPUSET would both pin to the first cores.
STRICT=${STRICT:-0}
if [[ $STRICT == 1 && -z ${CPUSET:-} ]]; then
  die "STRICT=1 needs CPUSET: without it every strict generator pins to cpus 0-31"
fi
mapfile -t PIN_ARGS < <(batch_pin_args "${CPUSET:-0-31}" "$STRICT")

ARGS=(
  --device none
  "${MTP_ARGS[@]}"
  "${VISION_ARGS[@]}"
  "${TOOLS_ARGS[@]}"
  --parallel "$SLOTS"
  "${KV_ARGS[@]}"
  --cpu-range "${CPUSET:-0-31}" --cpu-strict "$STRICT"
  "${PIN_ARGS[@]}"
  --batch-size "${BATCH:-512}"
  --ubatch-size "${UBATCH:-512}"
  --threads-batch "${TB:-$THREADS}"
)

launch
