#!/usr/bin/env bash
# Backend with `arbiter serve` in place of llama-server. One slot.
# A row launches it with SERVER_ARBITER, MODEL (the first shard), DRAFT (the
# file of the draft block, or none), DRAFT_HEAD, DRAFT_N_MAX, CTX, UBATCH, EFFORT,
# NEED_GIB, KEEP, START_RELEASED and the sampling. KEEP and START_RELEASED are
# for bin/keep-lib.sh.
set -euo pipefail
source "$(dirname "$0")/common.sh"

: "${SERVER_ARBITER:?the arbiter program}" "${MODEL:?the first shard}"
# arbiter opens the card only where ARBITER_VK_ALLOW is set. The row decides
# that, not this script.
[[ -n ${ARBITER_VK_ALLOW:-} ]] || die "the row has no ARBITER_VK_ALLOW=1, so arbiter would refuse the card"
# NEED_GIB is the memory the model needs to start. With too little free, stop
# here with a clear message, not later out of memory. Unset: no check.
if [[ -n ${NEED_GIB:-} ]]; then
  free=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' "${MEMINFO:-/proc/meminfo}")
  (( free >= NEED_GIB )) || die "the model needs $NEED_GIB GiB of memory, and $free GiB are available"
fi

slots=$(slot_dir)
mkdir -p "$slots"

args=(serve "$MODEL"
  --backend vulkan
  --host "${HOST:-127.0.0.1}" --port "$PORT"
  --alias "${ALIAS:-arbiter}"
  --ctx "${CTX:-150000}"
  --slot-save-path "$slots"
  "${SAMPLING[@]}"
  --no-web)
if [[ $DRAFT_TYPE != none && ${DRAFT:-none} != none ]]; then
  args+=(--draft "$DRAFT${DRAFT_HEAD:+,$DRAFT_HEAD}" --spec-k "${DRAFT_N_MAX:-2}")
fi
# EFFORT is how long the model thinks where a request does not say it.
[[ -n ${EFFORT:-} ]] && args+=(--effort "$EFFORT")
# The model loads into RAM and leaves the card free. Its first take puts it
# on the card. Only a start off the card passes it (start_released_backend).
[[ ${START_RELEASED:-0} == 1 ]] && args+=(--released)
# UBATCH is how many tokens of a prompt one pass reads, as for llama-server. The
# line has llama.cpp's name, so the config page shows it.
if [[ -n ${UBATCH:-} ]]; then
  args+=(--vk-chunk "$UBATCH")
  echo "n_ubatch = $UBATCH" >&2
fi

# The kernels are for subgroups of 32 lanes.
export ARBITER_VK_WAVE32=${ARBITER_VK_WAVE32:-1}
# No prime and no numactl: arbiter copies the experts to both sockets at the
# start, and pins one thread to each core.
exec "$SERVER_ARBITER" "${args[@]}"
