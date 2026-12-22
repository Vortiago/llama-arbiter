#!/usr/bin/env bash
# Process control shared by the start and restart scripts. Source it after
# bin/common.sh.

RUN=${RUN:-$ROOT/run}
ROUTER_PORT=${ROUTER_PORT:-8090}

# Keep the last run's log. A restart is when it is needed, and the tools that
# read these logs read whole files.
keep_log() { [[ -f $RUN/$1.log ]] && mv -f "$RUN/$1.log" "$RUN/$1.log.prev"; return 0; }

alive() { [[ -f $RUN/$1.pid ]] && kill -0 "$(cat "$RUN/$1.pid")" 2>/dev/null; }

# Is this pid still what we started? A pid file goes stale when anyone starts
# a server by hand, and Linux reuses pids.
ours() {
  local cmd
  # macOS has no /proc: it asks ps. PROCFS is a seam for the tests.
  if [[ -e ${PROCFS:-/proc}/self/cmdline ]]; then
    cmd=$(tr '\0' ' ' < "${PROCFS:-/proc}/$1/cmdline" 2>/dev/null) || return 1
  else
    cmd=$(ps -p "$1" -o command= 2>/dev/null) || return 1
  fi
  [[ $cmd == *llama-server* || $cmd == *-m\ router* || $cmd == *qwen-mtp* ]]
}

# Who holds a port, from the kernel rather than a file. macOS has no ss: lsof
# lists the listener.
pid_on_port() {
  if command -v ss >/dev/null; then
    ss -ltnp 2>/dev/null | grep ":$1 " | grep -o 'pid=[0-9]*' | cut -d= -f2 | head -1
  else
    lsof -nP -iTCP:"$1" -sTCP:LISTEN -t 2>/dev/null | head -1
  fi
}

wait_for() { # wait_for <port> <name> <seconds> [path]
  local port=$1 name=$2 limit=$3 path=${4:-/health} end=$((SECONDS + $3)) pid=
  # The caller wrote the pid file just before. Read it once: no fork a poll.
  { read -r pid < "$RUN/$name.pid"; } 2>/dev/null
  # A swap waits here: check 4 times a second, not every 3 s.
  while (( SECONDS < end )); do
    kill -0 "$pid" 2>/dev/null || { echo "$name stopped. See $RUN/$name.log" >&2; return 1; }
    # -m: a server that takes the connection and never answers must not hang
    # the wait.
    curl -sf -m 3 "http://127.0.0.1:$port$path" >/dev/null 2>&1 && { echo "  $name ready on :$port"; return 0; }
    sleep 0.25
  done
  echo "$name did not start within ${limit}s" >&2; return 1
}

# row_wins <name>: show the row values that won over config.local.sh, which
# common.sh writes to the backend's log. Before rows named a model, the
# config won.
row_wins() {
  grep -h ': row value .* wins over ' "$RUN/$1.log" >&2 2>/dev/null
  return 0
}

# port_free <name> <port>: nothing listens on the port. A second server on
# a held port dies at bind, after its prime read the whole model.
port_free() {
  local holder
  holder=$(pid_on_port "$2")
  [[ -z $holder ]] || { echo "$1: port $2 is held by pid $holder, not starting" >&2; return 1; }
}

# The one place a backend starts. The trailing arguments are the VAR=value
# words of its row's launch line in the table (python3 -m router.rows).
start_backend() { # start_backend <name> <port> <script> [VAR=value ...]
  local name=$1 port=$2 script=$3; shift 3
  port_free "$name" "$port" || return 1
  echo "starting $name..."
  local began=$SECONDS
  keep_log "$name"
  # `env`, not prefix assignments: a prefix assignment on a shell function
  # stays set for every later call.
  # BACKEND_ROW too: common.sh sets the row again after config.local.sh, so
  # the row wins over the config file.
  # stop_backend drops these: stop-all.sh reads no config.
  ram_dirs "$@" > "$RUN/$name.ram"
  echo "$port" > "$RUN/$name.port"
  env PORT="$port" BACKEND_ROW="$*" "$@" nohup "$ROOT/bin/$script" > "$RUN/$name.log" 2>&1 &
  echo $! > "$RUN/$name.pid"
  local ready=0
  wait_for "$port" "$name" 2400 && ready=1
  row_wins "$name"
  (( ready )) || return 1
  echo "    took $((SECONDS - began))s"
  # A backend that turns the prefill split on pays a one-time expert pin on
  # its first split. Every start does it now, before the readers start and
  # take the memory bus. Set WARM_MOE_SPLIT=0 to let the first prompt pay.
  if [[ ${WARM_MOE_SPLIT:-1} == 1 && " $* " =~ \ LLAMA_MOE_SPLIT=[1-9] ]]; then
    warm_moe_split "$port"
  fi
}

# row_model <VAR=value ...>: the model a row serves, its ALIAS, or nothing for
# a table that names no model.
row_model() {
  local word model=
  for word in "$@"; do [[ $word == ALIAS=* ]] && model=${word#ALIAS=}; done
  echo "$model"
}

# start_backends [model]: start the rows of one model, or every row, in table
# order. One at a time: each backend reads its weights to warm its page cache,
# and a second instance on the same socket maps what the first one read.
# Stops at the first backend that does not come up. A model that no row
# launches fails: a row with no launch runs on another machine, and a swap
# would wait for a backend nobody starts.
start_backends() {
  local want=${1-} name port script rest started=0
  while read -r name port script rest; do
    [[ -n $name ]] || continue
    # shellcheck disable=SC2086  # rest is a list of VAR=value words, by design
    [[ -z $want || $(row_model $rest) == "$want" ]] || continue
    # shellcheck disable=SC2086
    start_backend "$name" "$port" "$script" $rest || return 1
    started=1
  done < <(backend_rows)
  [[ -z $want ]] || (( started )) || { echo "no row of the table launches model $want" >&2; return 1; }
}

# stop_backend <name> [patience]: stop one backend and drop the RAM copies
# its start recorded.
stop_backend() {
  stop_server "$@"
  drop_recorded_ram_copies "$1"
}

# restart_backend <name> <port> <script> [VAR=value ...]: stop one backend,
# place its copies, start it again. The RAM copies stay: prime reuses a copy
# that is there. The port is the row's, also when no start recorded one.
restart_backend() {
  local name=$1 port=$2 word dir nodes=()
  echo "$port" > "$RUN/$name.port"
  # 60 s: llama-server can take that long to release 124 GiB.
  stop_server "$name" 60
  port_free "$name" "$port" || return 1
  # start_backend records the copies of the new launch. A copy only the old
  # record names would stay in RAM with no record of it.
  if [[ -f $RUN/$name.ram ]]; then
    while read -r dir; do drop_ram_dir "$dir"; done < <(
      comm -23 <(sort -u "$RUN/$name.ram") <(ram_dirs "${@:4}" | sort -u))
  fi
  # The gpu backend's --preferred=0 puts a page it faults in the mirrored
  # copy on node 0, so place the copies this backend reads first. A row with
  # no NODE is no instruction to place anything. Set PLACE_COPIES=0 to skip.
  for word in "${@:4}"; do [[ $word == NODE=* ]] && IFS=, read -ra nodes <<< "${word#NODE=}"; done
  [[ ${PLACE_COPIES:-1} == 1 ]] && (( ${#nodes[@]} )) && place_copies "${nodes[@]}"
  start_backend "$@"
}

# stop_server <name> [patience]: stop one backend's server by its pid file
# and its port. The launch scripts exec, so the pid is the server itself, and
# it needs time to release its memory: `patience` seconds (30), then SIGKILL.
# Check `ours` before each kill: a pid file goes stale when anyone starts a
# backend by hand, and Linux reuses pids.
stop_server() {
  local name=$1 patience=${2:-30} file=$RUN/$1.pid pid port pids=()
  # The pid file and the port start_backend recorded: the file goes stale
  # when a launch dies or anyone starts a backend by hand, and a server still
  # on the port then keeps the card (11 Dec 2026). Ask the kernel too.
  [[ -f $file ]] && pids+=("$(cat "$file")")
  [[ -f $RUN/$name.port ]] && port=$(cat "$RUN/$name.port") &&
    pids+=("$(pid_on_port "$port")")
  for pid in $(printf '%s\n' "${pids[@]}" | grep -E '^[0-9]+$' | sort -u); do
    if kill -0 "$pid" 2>/dev/null && ours "$pid"; then
      echo "stopping $name ($pid)"
      kill "$pid" 2>/dev/null
      for _ in $(seq $((patience * 5))); do kill -0 "$pid" 2>/dev/null || break; sleep 0.2; done
      if kill -0 "$pid" 2>/dev/null && ours "$pid"; then
        kill -9 "$pid" 2>/dev/null
        # The socket closes after the memory is released: a start now
        # finds the port still held.
        for _ in $(seq 150); do kill -0 "$pid" 2>/dev/null || break; sleep 0.2; done
      fi
    elif kill -0 "$pid" 2>/dev/null; then
      echo "$name: pid $pid is something else now, leaving it alone" >&2
    fi
  done
  rm -f "$file" "$RUN/$name.port"
  return 0
}

# stop_backends <model>: stop the rows of one model.
stop_backends() {
  local name port script rest
  while read -r name port script rest; do
    [[ -n $name ]] || continue
    # shellcheck disable=SC2086
    [[ $(row_model $rest) == "$1" ]] && stop_backend "$name"
  done < <(backend_rows)
  return 0
}

# ram_dirs <VAR=value ...>: the row's LLAMA_NUMA_MIRROR folders in tmpfs, one
# a line. Copies there are RAM the kernel cannot evict, which prime makes
# again at the next start. A folder that does not exist yet counts by the
# nearest folder above it.
ram_dirs() {
  local word entry to up entries=()
  for word in "$@"; do
    [[ $word == LLAMA_NUMA_MIRROR=* ]] || continue
    IFS=, read -ra entries <<< "${word#LLAMA_NUMA_MIRROR=}"
    for entry in "${entries[@]}"; do
      to=${entry#*=}; to=${to%/}
      up=$to
      while [[ -n $up && ! -d $up ]]; do up=${up%/*}; done
      [[ -n $to && -n $up && $(stat -f -c %T "$up") == tmpfs ]] && echo "$to"
    done
  done
  return 0
}

# drop_ram_dir <folder>: remove a folder of RAM copies. Never a tmpfs mount
# itself, and never a folder on disk.
drop_ram_dir() {
  local dir=${1%/}
  [[ -n $dir && -d $dir && $(stat -f -c %T "$dir") == tmpfs ]] || return 0
  [[ $(stat -c %m "$dir") != "$dir" ]] || return 0
  rm -rf -- "$dir"
}

# drop_recorded_ram_copies <name>: the folders start_backend recorded.
drop_recorded_ram_copies() {
  local file=$RUN/$1.ram dir
  [[ -f $file ]] || return 0
  while read -r dir; do drop_ram_dir "$dir"; done < "$file"
  rm -f "$file"
}

# drop_ram_copies: every row's. start-all.sh runs it while nothing runs, for
# the copies a crash left.
drop_ram_copies() {
  local name port script rest dir
  while read -r name port script rest; do
    [[ -n $name ]] || continue
    # shellcheck disable=SC2086
    while read -r dir; do drop_ram_dir "$dir"; done < <(ram_dirs $rest)
  done < <(backend_rows)
  return 0
}

# card_model: with CARD_TURNS=1, the model whose backends start: the one the
# router loaded last (RUN/card-loaded), else the default. The router's own
# rule (card_loaded in bin/router/backends.py) answers.
card_model() {
  RUN=$RUN PYTHONPATH="$ROOT/bin${PYTHONPATH:+:$PYTHONPATH}" python3 -m router.rows card-model
}

# row_on_card <VAR=value ...>: may the row's backend run? With CARD_TURNS=1
# only the rows of card_model may: a row of another model puts two models on
# the card. bin/swap-model.sh starts those. Status 2: no card model.
row_on_card() {
  [[ ${CARD_TURNS:-0} == 1 ]] || return 0
  local card
  card=$(card_model) || return 2
  [[ $(row_model "$@") == "$card" ]]
}

# The one place the router starts. Source common.sh first: it reads
# config.local.sh, which exports ROUTER_BACKENDS.
start_router() {
  keep_log router
  # -m router, not a file: bin/router is a package now. PYTHONPATH names the
  # directory it sits in, in front of whatever the operator already set:
  # `python3 bin/router.py` inherited that, and overwriting it here took it
  # away from the router alone, while the backends kept it.
  PYTHONPATH="$ROOT/bin${PYTHONPATH:+:$PYTHONPATH}" \
        nohup python3 -m router --host "${ROUTER_HOST:-::}" \
        --port "$ROUTER_PORT" > "$RUN/router.log" 2>&1 &
  echo $! > "$RUN/router.pid"
  wait_for "$ROUTER_PORT" router 60 /router/json
}

# warm_moe_split <port>: make a backend pin its expert memory now, not on the
# first real turn.
#
# The prefill split (LLAMA_MOE_SPLIT) only engages once one prompt reads that
# many tokens or more, so this reads a prompt longer than the threshold. The
# first split of a fresh process registers the model's expert pages as pinned
# (cudaHostRegister through GGML_CUDA_REGISTER_HOST), which for this model takes
# about a minute; paying it here keeps it off the first turn a client sends.
# The slot is erased afterwards, so the router finds a backend with an empty
# slot. Best effort: if the call fails, the first prefill pins instead.
warm_moe_split() { # warm_moe_split <port>
  local port=$1 began=$SECONDS
  local body='{"prompt":"The router keeps every conversation warm, so the card computes the experts that many tokens route to while the sockets read and compute the rest. This line is deliberately long enough that the prefill engages the expert split, because the split only begins once one prompt reads at least as many tokens as the threshold names. The first split of a fresh process registers the host memory of the model as pinned once, and that registration takes about a minute for a model of this size, so paying it here at startup keeps it off the first real turn that a client sends.","n_predict":1,"cache_prompt":false,"temperature":0}'
  echo "warming the experts on :$port (one-time pin; this can take a minute)..."
  if ! curl -sf --max-time 300 -H 'Content-Type: application/json' -d "$body" \
       "http://127.0.0.1:$port/completion" >/dev/null; then
    echo "  :$port did not answer the warmup; the first prompt will pin instead" >&2
    return 0
  fi
  # Leave the slot as the router expects to find a freshly started backend.
  curl -sf --max-time 30 -X POST "http://127.0.0.1:$port/slots/0?action=erase" >/dev/null 2>&1 || true
  echo "    took $((SECONDS - began))s"
}

# place_copies [node ...]: read each model copy once, bound to its own node, so
# the kernel faults its pages there.
#
# A page lives on the node that faults it first, and the kernel never moves it.
# The gpu backend maps the other node's copy (LLAMA_NUMA_MIRROR) so its node-1
# threads read locally, but it runs with --preferred=0: a page it faults in that
# copy lands on node 0, not node 1. Reading the copy here first puts the pages
# where they belong; the backends' own prime then finds them. With no node
# argument every node with a copy is read. Set PLACE_COPIES=0 to skip.
place_copies() { # place_copies [node ...]
  command -v numactl >/dev/null || return 0
  local -a nodes=("$@")
  (( ${#nodes[@]} )) || nodes=(0 1)
  local node dir f pid
  local -a pids=()
  for node in "${nodes[@]}"; do
    [[ -d /sys/devices/system/node/node$node ]] || continue
    dir=$MODELS; [[ $node == 1 ]] && dir=$MODELS2
    [[ -d $dir ]] || continue
    [[ $node == 1 && $MODELS2 == $MODELS ]] && continue
    local -a keep=()
    shopt -s nullglob
    for f in "$dir"/*/*.gguf; do
      # shellcheck disable=SC2053  # PRIME_SKIP is a pattern, by design
      [[ $f == ${PRIME_SKIP:-'*00003-of-00006.gguf'} ]] || keep+=("$f")
    done
    shopt -u nullglob
    (( ${#keep[@]} )) || continue
    echo "placing $dir on node $node (${#keep[@]} files)..."
    # One reader per node, in parallel. The copies live in separate memory
    # banks, so the placement is the same; they may share the disk, in which
    # case the gain is only what a single reader leaves on the table.
    numactl --cpunodebind="$node" --membind="$node" -- \
      cat -- "${keep[@]}" >/dev/null &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid" || true; done
}
