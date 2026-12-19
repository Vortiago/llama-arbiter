#!/usr/bin/env bash
# Shared settings for the launch scripts. A script sets MODEL, SERVER, ALIAS
# and ARGS, then calls launch. A row's launch line may set MODEL, DRAFT,
# DRAFT_TYPE, CTX and the sampling for its backend. ARGS comes last: a flag
# there overrides a default here. LAYOUT.md has the measurements behind these
# choices.

ROOT=${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}
source "$ROOT/bin/bash4.sh"

# Per-machine settings. Not tracked. See config.local.example.sh.
# CONFIG_LOCAL names another file; the tests use it to read no machine config.
CONFIG_LOCAL=${CONFIG_LOCAL:-$ROOT/config.local.sh}

# The row wins over the config file: it is the more specific of the two. The
# start and restart scripts hand the row's VAR=value words over in
# BACKEND_ROW, and in the environment, where the last word of a name wins.
# They are set again here, after the config has run.
declare -A row_value=()
for word in ${BACKEND_ROW:-}; do
  [[ $word =~ ^[A-Za-z_][A-Za-z0-9_]*= ]] ||
    { echo "${0##*/}: a row holds VAR=value words, got '$word'" >&2; exit 1; }
  name=${word%%=*}
  row_value[$name]=${!name-}
done
[[ -f $CONFIG_LOCAL ]] && source "$CONFIG_LOCAL"

# Before rows named a model the config won, so each row value the config
# changes is said. start_backend shows the line.
for name in "${!row_value[@]}"; do
  [[ ${!name-} == "${row_value[$name]}" ]] ||
    echo "${0##*/}: row value $name=${row_value[$name]} wins over $name=${!name-} from $CONFIG_LOCAL" >&2
done

# Only a row sets these. Before rows named a model every script set them
# itself, so one from the shell or the config changes no backend: a shell
# may export TEMP for its temporary files.
unset MODEL ALIAS SLOT_DIR TEMP TOP_P TOP_K MIN_P

for word in ${BACKEND_ROW:-}; do
  export "${word?}"
done
unset word name row_value

# The table reader below and the router read DEFAULT_MODEL. Unexported, the
# rows would name other slot folders than the router reads.
if [[ -n ${DEFAULT_MODEL:-} ]]; then export DEFAULT_MODEL; fi

# Everything a run writes: logs, pids, saved slots, cache events. The router
# reads RUN too, so config.local.sh must export it.
RUN=${RUN:-$ROOT/run}

# One copy of the weights per NUMA node, as separate files. Two processes that
# map the same file share one page cache. That cache stays on the node that
# faulted it first, and the other node reads every expert over the
# interconnect. A hard link or a reflink shares the same pages.
#
#   MODELS=/mnt/nvme/models MODELS2=/mnt/nvme/models-node1 ./start-all.sh
MODELS=${MODELS:-$ROOT/models}
MODELS2=${MODELS2:-$MODELS}

# DRAFT_TYPE is the draft model, one for each model. A slot file carries the
# draft's state, and a backend with another draft type drops it: a conversation
# moved from a reader would then draft from nothing.
#   mtp      ggml-org's MTP GGUF, which carries its own token_embd. The unsloth
#            "shared" draft does not load on llama.cpp master.
#   dflash2  incoai's DFlash2 GGUF (upstream #30927). On koishi its draft KV
#            costs 2.6 GiB less VRAM than MTP's at ctx 130000. With rel8.1
#            that buys ctx 262144, the model's full context. It generates
#            about 3 tok/s (9 to 11%) slower at 64k-127k.
#   none     no draft, for a model that has none.
DRAFT_TYPE=${DRAFT_TYPE:-mtp}
case $DRAFT_TYPE in
  mtp)     DRAFT_FILE=MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf ;;
  dflash2) DRAFT_FILE=DFlash2/Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf ;;
  none)    DRAFT_FILE= ;;
  *) echo "${0##*/}: DRAFT_TYPE must be mtp, dflash2 or none, got '$DRAFT_TYPE'" >&2; exit 1 ;;
esac

# Override these in config.local.sh for a model with other filenames.
MODEL_Q8=${MODEL_Q8:-$MODELS/Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf}
MODEL_Q6=${MODEL_Q6:-$MODELS/UD-Q6_K_XL/Qwen3.8-Flash-Next-UD-Q6_K_XL-00001-of-00006.gguf}
MODEL2_Q8=${MODEL2_Q8:-$MODELS2/Q8_0/Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf}

# --no-mmproj-offload keeps the image encoder in RAM. The gpu backend has under
# 1 GiB of VRAM spare at ctx 150000, and the encoder runs once per image.
# VISION=0 starts without it.
#
# A row that sets MODEL names the files that go with it, the draft and the
# image encoder, on every node. The defaults are the files of the model under
# MODELS, and another model's draft beside it fails or drafts nonsense.
if [[ -z ${MODEL:-} ]]; then
  DRAFT=${DRAFT:-$MODELS/$DRAFT_FILE}
  DRAFT2=${DRAFT2:-$MODELS2/$DRAFT_FILE}
  MMPROJ=${MMPROJ:-$MODELS/mmproj-F16.gguf}
  MMPROJ2=${MMPROJ2:-$MODELS2/mmproj-F16.gguf}
else
  [[ $DRAFT_TYPE == none || -n ${DRAFT:-} ]] ||
    { echo "${0##*/}: a row that sets MODEL sets DRAFT too, or DRAFT_TYPE=none" >&2; exit 1; }
  DRAFT=${DRAFT:-} DRAFT2=${DRAFT:-} MMPROJ=${MMPROJ:-} MMPROJ2=${MMPROJ:-}
fi

SERVER_MAIN=${SERVER_MAIN:-$ROOT/qwen/llama.cpp/build/bin/llama-server}
SERVER_MTP=${SERVER_MTP:-$ROOT/llama.cpp-mtp/build/bin/llama-server}

PORT=${PORT:-8080}
NODE=${NODE:-0}        # 0 is the node with the GPU

# The backends this machine starts: the router's table (ROUTER_BACKENDS,
# bin/router/backends.py), one "name port script [VAR=value…]" line for each
# row with a `launch`. start-all.sh starts them in this order, and
# bin/restart-backend.sh restarts one by name. Read once, here: a table the
# router refuses stops the script now, and not silently in a loop that reads
# no rows. BACKENDS was the scripts' own table: a config that still sets it
# would start none of its rows.
[[ -z ${BACKENDS+set} ]] || {
  echo "${0##*/}: BACKENDS is gone. Give each row a \"launch\" in the table ROUTER_BACKENDS names (config.local.example.sh), and unset BACKENDS" >&2
  exit 1
}
BACKEND_ROWS=$(RUN=$RUN PYTHONPATH="$ROOT/bin${PYTHONPATH:+:$PYTHONPATH}" python3 -m router.rows) ||
  exit 1

backend_rows() { [[ -z $BACKEND_ROWS ]] || printf '%s\n' "$BACKEND_ROWS"; }

backend_names() { backend_rows | awk '{print $1}'; }

backend_row() { backend_rows | awk -v n="$1" '$1 == n'; }

source "$ROOT/bin/cores.sh"
THREADS=${THREADS:-$(cores_on_node "$NODE")}

# --preferred, not --membind: spill to the other node instead of failing.
# NODE may list nodes (0,1) for a backend that runs on both sockets with
# --numa distribute; --preferred takes one, so the first.
NUMACTL=(--cpunodebind="$NODE" --preferred="${NODE%%,*}")

# macOS has one memory and no numactl, so it starts with no NUMA work: no
# numactl, and no reading of the weights to place them (PRIME, PLACE_COPIES).
# On unified memory that read only fills RAM the GPU needs, and the page
# dropping that PLACE_COPIES starts with is a Linux call. The config sets any
# of them back.
if [[ $(uname) == Darwin ]]; then
  NUMA_MODE=${NUMA_MODE:-off}
  PRIME=${PRIME:-0}
  PLACE_COPIES=${PLACE_COPIES:-0}
fi

# NUMA_MODE=off on a single-node machine. There is no remote node to bind away
# from, and `--numa` is not free: llama.cpp then sets MADV_RANDOM and skips
# MAP_POPULATE. launch() and prime() run through NUMA_PREFIX, which is empty
# when there is nothing to bind.
NUMA_MODE=${NUMA_MODE:-numactl}
if [[ $NUMA_MODE == off ]]; then
  NUMA_ARGS=()
  NUMA_PREFIX=()
else
  NUMA_ARGS=(--numa "$NUMA_MODE")
  NUMA_PREFIX=(numactl "${NUMACTL[@]}" --)
fi

# This build is GGML_OPENMP=ON, so --poll is never read and an idle worker
# spins for GOMP_SPINCOUNT instead. Three instances on one 32-core socket spin
# 48 threads, which takes cores from the one that has work. PASSIVE makes an
# idle worker sleep. Exported, so the llama-server that launch() execs reads it.
export OMP_WAIT_POLICY=${OMP_WAIT_POLICY:-PASSIVE}
export GOMP_SPINCOUNT=${GOMP_SPINCOUNT:-0}

# The sampling a model's card asks for. A row of another model sets its own.
SAMPLING=(--temp "${TEMP:-1.0}" --top-p "${TOP_P:-0.95}" --top-k "${TOP_K:-20}"
          --min-p "${MIN_P:-0.0}")
# draft_args <draft-file>: the speculative flags, empty for DRAFT_TYPE=none.
# DRAFT_N_MAX drafted tokens (default 3) for both draft types: a verify step
# runs at most 4 tokens fast (QSA); a row whose 3-token step is much cheaper,
# such as Bonsai's, sets 2. DRAFT=none: no draft file. The MTP draft then uses the head
# inside the model, if the model holds one (Qwen4 does). A separate file put
# the same tensors on the card again.
#
# NGRAM_N_MAX > 0 drafts from the context first (ngram-mod: the last 24
# tokens seen before), between NGRAM_N_MIN and NGRAM_N_MAX tokens; else the
# model draft runs. Upstream's 48 to 64 drafted far more than was accepted.
draft_args() {
  [[ $DRAFT_TYPE == none ]] && return 0
  [[ $1 == none ]] || printf '%s\n' --model-draft "$1"
  local spec=draft-$DRAFT_TYPE
  (( ${NGRAM_N_MAX:-0} > 0 )) && spec=ngram-mod,$spec
  printf '%s\n' --spec-type "$spec" --spec-draft-n-max "${DRAFT_N_MAX:-3}"
  (( ${NGRAM_N_MAX:-0} > 0 )) && printf '%s\n' --spec-ngram-mod-n-min "${NGRAM_N_MIN:-4}" \
    --spec-ngram-mod-n-max "$NGRAM_N_MAX"
  return 0
}
mapfile -t MTP_ARGS < <(draft_args "$DRAFT")

# vision_args <mmproj-file>: empty if the file is absent or VISION=0
vision_args() {
  [[ ${VISION:-1} == 1 && -f $1 ]] && printf '%s\n' --mmproj "$1" --no-mmproj-offload
}

# kv_args <slots>: the KV flags for that many slots. A state file records
# n_stream (src/llama-kv-cache.cpp, n_stream = unified ? 1 : n_seq_max), and a
# restore refuses a file that disagrees. One slot needs nothing; more than one
# must be unified, or its states will not move between backends.
kv_args() {
  if (( $1 > 1 )); then
    printf '%s\n' --kv-unified --kv-unified-per-slot "${CTX:-150000}"
  else
    printf '%s\n' --ctx-size "${CTX:-150000}"
  fi
}

# batch_pin_args <cpus> <strict>: with PIN_BATCH=1, the flags that pin the
# batch pool as well. Given --threads-batch, llama.cpp copies neither the cpu
# mask nor the strictness to that pool (postprocess_cpu_params), and it runs
# every prefill batch and every MTP verify step. Empty without PIN_BATCH=1.
batch_pin_args() {
  [[ ${PIN_BATCH:-0} == 1 ]] || return 0
  printf '%s\n' --cpu-range-batch "$1" --cpu-strict-batch "$2"
}

# tools_args: a podman sandbox for the tool calls --agent makes, and the MCP
# servers in MCP_CONFIG. Empty when TOOLS_CONTAINER is unset or not running.
# A backend that answers without tools is worth more than one that will not
# start: a unit that made this fatal restarted 6448 times.
TOOLS_CONTAINER=${TOOLS_CONTAINER:-}
MCP_CONFIG=${MCP_CONFIG:-}
tools_args() {
  [[ -n $TOOLS_CONTAINER ]] || return 0
  if ! podman container inspect "$TOOLS_CONTAINER" \
       --format '{{.State.Running}}' 2>/dev/null | grep -qx true; then
    echo "${0##*/}: container '$TOOLS_CONTAINER' is not running," \
         "starting without a tools sandbox" >&2
    return 0
  fi
  printf '%s\n' --tools-runtime "podman-container:$TOOLS_CONTAINER"
  [[ -n $MCP_CONFIG && -f $MCP_CONFIG ]] && printf '%s\n' --mcp-servers-config "$MCP_CONFIG"
  return 0
}

# --agent gives any client shell and file access, and there is no API key.
# The backends listen on localhost. Only the router is public.
COMMON=(
  "${NUMA_ARGS[@]}"
  --parallel 1
  --flash-attn auto
  --jinja
  --agent
  --metrics            # the router reads these for its dashboard
  --fit off            # the rows set the layers and the context. The fit pass
                       # changed nothing on any row (17 Dec) and took 1.5-2.5 s
                       # of every start.
  --cache-ram "${CACHE_RAM:-0}"
                       # llama.cpp's own RAM copy of idle conversations. Off:
                       # the router parks every slot to disk instead. Two days
                       # of logs: 5 hits in 394 reads on the cpu instances,
                       # against 39 s of "updating prompt cache" pauses. It
                       # costs its full size in anonymous memory.
  # A slot steps back to a checkpoint. This model's recurrent state cannot be
  # rewound without one at or below the point where a prompt stops matching.
  # At the default 8192, a 49,533 token prompt held four, the lowest at 17,271.
  # A turn sharing 17,270 tokens found none below it and re-read all 49,533.
  # At 2048 it re-reads at most 2048. CKPT_STEP and CKPT_N move both for a
  # sweep through bin/restart-backend.sh.
  --checkpoint-min-step "${CKPT_STEP:-2048}"
  # Keep the list short, because llama.cpp only applies the spacing above when
  # the list is full (server-context.cpp, create_checkpoint). Held at 64 it
  # never filled, so nothing was ever spaced: every prompt leaves a pair 4 and
  # 4 + n_ubatch from its end, and they piled up. Measured on this model, one
  # checkpoint is about 113 MiB whatever it covers, so 60 of them made 6.8 GiB
  # of a 12 GiB saved slot, all inside one kilotoken.
  # 23,713 restores in the logs: 99.6% took the 3rd checkpoint or newer, and
  # the deepest walk went back 2,552 tokens. Eight at 2048 apart spans 16k.
  --ctx-checkpoints "${CKPT_N:-8}"
  --no-cache-idle-slots  # Otherwise llama.cpp copies every idle slot into its
                         # RAM cache when a task starts and, under --kv-unified,
                         # CLEARS the slot the router has just restored.
                         # Measured: a strictly extended opening re-read all
                         # 609 tokens on a kv-unified backend, 10 without it.
                         # Since rel8 a request gets the slot back from that
                         # RAM cache, but the copy still runs at each task
                         # start (tests/live/README.md).
  -lv 4                # trace: checkpoint reuse shows in the log
  --host "${HOST:-127.0.0.1}"
  --port "$PORT"
)
# KV_TYPE, a row value, quantizes the KV cache. Unset, it stays f16. Quantized KV
# hurt the Qwen models' answers, so their rows leave it alone. A dense model
# that must fit on the card with its whole cache may set q8_0 as a trial.
if [[ -n ${KV_TYPE:-} ]]; then
  COMMON+=(--cache-type-k "$KV_TYPE" --cache-type-v "$KV_TYPE")
fi

die() { echo "${0##*/}: $*" >&2; exit 1; }

# Read the weights once, so the server maps pages already in memory: under
# --numa it never does this itself (see NUMA_MODE above). The files are the
# model's shards, its draft, and each file LLAMA_ARG_SHARD appends (--shard,
# comma separated): Nano's weights are all in such files. PRIME_SKIP names
# shards not worth reading. The default is the shard with the 50 GiB
# per_layer_token_embd tensor of the model under MODELS, which --lazy-mode
# leaves on disk. A row that sets MODEL skips nothing unless it says so. Best
# effort: a missing DRAFT or oddly named shards must not stop a backend from
# starting.
if [[ -z ${MODEL:-} ]]; then PRIME_SKIP=${PRIME_SKIP:-'*00003-of-00006.gguf'}; fi
prime() {
  local shard keep=() head=${MODEL%%-[0-9][0-9][0-9][0-9][0-9]-of-[0-9][0-9][0-9][0-9][0-9].gguf} appended=()
  local -A seen=()
  IFS=, read -ra appended <<< "${LLAMA_ARG_SHARD:-}"
  shopt -s nullglob
  for shard in "$head"*.gguf "$MODEL" "$DRAFT" "${appended[@]}"; do
    [[ -f $shard && -z ${seen[$shard]:-} ]] || continue
    seen[$shard]=1
    # shellcheck disable=SC2053  # PRIME_SKIP is a pattern, by design
    [[ -n ${PRIME_SKIP:-} && $shard == $PRIME_SKIP ]] || keep+=("$shard")
  done
  shopt -u nullglob
  (( ${#keep[@]} )) || { echo "${0##*/}: nothing to prime for $MODEL" >&2; return 0; }
  # Each copy goes onto its own node: the first onto the first of NODE, then
  # each LLAMA_NUMA_MIRROR copy (node:from=to, comma separated) onto its node.
  # place-pages.py reads what is not cached and moves what another node holds:
  # a read alone leaves a page where it was first read. A mirror copy that is
  # missing, such as one in /dev/shm, copy-pages.py makes from the first copy,
  # once that is placed: else the copy reads its missing pages onto the wrong
  # node. The mirror copies run in parallel.
  local entry node from to target entries=() copies=() pids=()
  on_node() { # on_node <node> <script> <args ...>: run a bin/ script bound to a node
    local at=$1 script=$2; shift 2
    if [[ $NUMA_MODE != off ]] && command -v numactl >/dev/null; then
      numactl --cpunodebind="$at" --membind="$at" -- python3 "$ROOT/bin/$script" "$at" "$@"
    else
      python3 "$ROOT/bin/$script" "$at" "$@"
    fi > /dev/null 2>&1
  }
  local began=$SECONDS
  on_node "${NODE%%,*}" place-pages.py "${keep[@]}" || true
  echo "${0##*/}: prime placed the first copy on node ${NODE%%,*} in $((SECONDS - began)) s" >&2
  began=$SECONDS
  IFS=, read -ra entries <<< "${LLAMA_NUMA_MIRROR:-}"
  for entry in "${entries[@]}"; do
    [[ $entry =~ ^([0-9]+):([^=]+)=(.+)$ ]] || continue
    node=${BASH_REMATCH[1]} from=${BASH_REMATCH[2]} to=${BASH_REMATCH[3]} copies=()
    for shard in "${keep[@]}"; do
      [[ $shard == "$from"* ]] || continue
      target=$to${shard#"$from"}
      if [[ -f $target && $(stat -c %s "$target") == $(stat -c %s "$shard") ]]; then
        copies+=("$target")
      else
        on_node "$node" copy-pages.py "$shard" "$target" &
        pids+=($!)
      fi
    done
    if (( ${#copies[@]} )); then on_node "$node" place-pages.py "${copies[@]}" & pids+=($!); fi
  done
  for pid in "${pids[@]}"; do wait "$pid" || true; done
  (( ${#entries[@]} )) && echo "${0##*/}: prime made and placed the mirror copies in $((SECONDS - began)) s" >&2
  return 0
}

# slot_dir: where this backend writes its slot files. Its row's SLOT_DIR is
# the folder the router reads (store_for in bin/router/store/files.py).
# llama-server refuses a folder in a slot file name, so the folder is the
# whole --slot-save-path.
slot_dir() { printf '%s\n' "${SLOT_DIR:-$RUN/slots}"; }

launch() {
  local slots
  slots=$(slot_dir) || exit 1
  mkdir -p "$slots"
  # Without this check the backend exits 127 in a log nobody reads yet.
  [[ $NUMA_MODE == off ]] || command -v numactl >/dev/null ||
    die "numactl is not installed, and every backend is started through it. NUMA_MODE=off skips it."
  [[ -x $SERVER ]] || die "no llama-server at $SERVER (set SERVER_MTP in config.local.sh)"
  [[ -f $MODEL  ]] || die "no model at $MODEL (set MODELS, or MODEL_Q8, in config.local.sh)"

  # `if`, not `[[ ... ]] && prime`: under `set -e` a false `&&` list as the
  # last statement of a function returns 1 from it.
  if [[ ${PRIME:-1} == 1 ]]; then prime; fi

  # NICE, a row variable, lowers the backend's priority. Unset, it runs at 0.
  # A NICE that is not a number makes nice exit 125, and the unit restarts in a loop.
  local nice_prefix=()
  if [[ -n ${NICE:-} ]]; then
    [[ $NICE =~ ^-?[0-9]+$ ]] || die "NICE must be a whole number, got '$NICE'"
    nice_prefix=(nice -n "$NICE")
  fi

  exec "${nice_prefix[@]}" "${NUMA_PREFIX[@]}" "$SERVER" \
    --model "$MODEL" \
    --alias "$ALIAS" \
    --threads "$THREADS" \
    "${COMMON[@]}" \
    --slot-save-path "$slots/" \
    "${SAMPLING[@]}" \
    "${ARGS[@]}"
}
