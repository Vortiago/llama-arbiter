#!/usr/bin/env bash
# Backend on node 1, CPU only. PORT=8081 SLOTS=1 ./qwen-mtp-cpu.sh
#
# Node 1 runs two of these, one slot each. A slot reading a long prompt blocks
# every other slot on its instance. A second slot only queues behind the
# first. Both instances get every core on the node. The scheduler splits the
# socket when both have work.
set -euo pipefail
# Before common.sh, which defaults NODE to 0 and binds and counts threads
# against whatever NODE holds then.
NODE=${NODE:-1}        # 1 is the socket without the GPU
source "$(dirname "$0")/common.sh"

# Each node reads its own copy of the weights. Its page cache is then local.
# A row that sets MODEL names its own files, on any node.
if [[ -n ${MODEL:-} || $NODE == 0 ]]; then
  MODEL=${MODEL:-$MODEL_Q8}; MMPROJ_FILE=$MMPROJ
else
  MODEL=$MODEL2_Q8; DRAFT=$DRAFT2; MMPROJ_FILE=$MMPROJ2
fi
mapfile -t MTP_ARGS < <(draft_args "$DRAFT")
SERVER=$SERVER_MTP
ALIAS=${ALIAS:-qwen3.8-flash-next-mtp-cpu}

# Upstream #33007 reads the QSA selection through K/V row lists on any 1-slot
# backend. Measured with its port core/0049 on 94c8dd337: on the card that
# saves 230 MiB of VRAM; on a CPU reader it reads 14.7k tokens 5.1% slower.
# Off, a reader runs the graph rel8 ran. The KV layout is the same, so a copy
# still moves to the card. The server logs "LLAMA_KV_ROWS_DISABLE set,
# disabling kv_rows" when it takes effect.
export LLAMA_KV_ROWS_DISABLE=1

mapfile -t VISION_ARGS < <(vision_args "$MMPROJ_FILE")

# CTX must match the GPU backend.
mapfile -t KV_ARGS < <(kv_args "${SLOTS:-1}")

ARGS=(
  --device none        # keep the GPU free for the other backend
  "${MTP_ARGS[@]}"
  "${VISION_ARGS[@]}"
  # Quoted: these values come from the caller's environment through
  # bin/restart-backend.sh. An unquoted empty one leaves its flag without a
  # value.
  --parallel "${SLOTS:-1}"
  "${KV_ARGS[@]}"
  --batch-size "${BATCH:-512}"
  --ubatch-size "${UBATCH:-512}"
                       # Each expert sees UBATCH rows at a time. Two instances
                       # on one socket, aggregate tokens/s: 43.6 at 512 against
                       # 41.0 at 2048 reading 8192 tokens; 35.0 against 34.3
                       # at 32768. Never worse at any length measured.
  --threads-batch "${TB:-$THREADS}"
                       # Prefill only. THREADS is the physical cores on the
                       # socket.
)

launch
