#!/usr/bin/env bash
# Kept rows: a row with KEEP=1 stays in RAM across a swap. The swap releases
# the card and takes it again in the same process, and stops and starts the
# backend when either fails. run-lib.sh sources this.
#
# A released backend keeps its pid file and port. RUN/<name>.released says
# when it gave the card back and which model it serves.

# The engine's card routes and states. One place: a rename is one edit here.
CARD_RELEASE=/card/release
CARD_TAKE=/card/take
CARD_RELEASED='"released"'
CARD_RELEASE_LIMIT=${CARD_RELEASE_LIMIT:-60}
CARD_TAKE_LIMIT=${CARD_TAKE_LIMIT:-60}
# A model loads into RAM at the start: as long as a start for the card.
RELEASED_START_LIMIT=${RELEASED_START_LIMIT:-2400}

# row_word <name> <VAR=value ...>: the row's value of a name. The last word
# wins, as in the environment.
row_word() {
  local want=$1 word value=; shift
  for word in "$@"; do [[ $word == "$want="* ]] && value=${word#*=}; done
  echo "$value"
}

row_keeps() { [[ $(row_word KEEP "$@") == 1 ]]; }

# card_call <port> <route> <seconds>: POST a card route. Prints the status,
# 000 for no answer in time. The empty body makes curl send a Content-Length:
# arbiter answers 411 to a POST without one.
card_call() {
  local code
  code=$(curl -s -o /dev/null -w '%{http_code}' -m "$3" -X POST -d '' "http://127.0.0.1:$1$2" 2>/dev/null) || :
  echo "${code:-000}"
}

# release_backend <name> <port> <model>: give the card back and stay in RAM.
# Fails for any answer but 200: 404 is a model with no card adapter.
release_backend() {
  local name=$1 port=$2 began=$SECONDS code
  echo "releasing $name..."
  code=$(card_call "$port" "$CARD_RELEASE" "$CARD_RELEASE_LIMIT")
  if [[ $code != 200 ]]; then
    echo "$name: the release answered $code, so it stops" >&2
    return 1
  fi
  mark_released "$name" "$3"
  echo "    released in $((SECONDS - began))s"
}

# take_backend <name> <port>: take the card again. Done when /health is 200.
take_backend() {
  local name=$1 port=$2 began=$SECONDS code
  echo "taking the card for $name..."
  code=$(card_call "$port" "$CARD_TAKE" "$CARD_TAKE_LIMIT")
  if [[ $code != 200 ]]; then
    echo "$name: the take answered $code" >&2
    return 1
  fi
  rm -f "$RUN/$name.released"
  wait_for "$port" "$name" 10 || return 1
  echo "    took the card in $((SECONDS - began))s"
}

# off_card <name> <port> [VAR=value ...]: a swap's old row leaves the card. A
# kept row that runs releases it. Every other row stops.
off_card() {
  local name=$1 port=$2; shift 2
  if row_keeps "$@" && alive "$name" && release_backend "$name" "$port" "$(row_model "$@")"; then
    return 0
  fi
  stop_backend "$name"
}

# on_card <name> <port> <script> [VAR=value ...]: a swap's new row comes onto
# the card. A kept row that runs takes it. Every other row starts, and so
# does a kept row whose take failed, after its stop.
on_card() {
  local name=$1 port=$2
  if row_keeps "${@:4}" && alive "$name"; then
    take_backend "$name" "$port" && return 0
    echo "$name stops and starts again" >&2
    stop_backend "$name"
  fi
  start_backend "$@"
}

mem_available_gib() {
  awk '/^MemAvailable:/ {print int($2 / 1048576)}' "${MEMINFO:-/proc/meminfo}" 2>/dev/null
}

# mark_released <name> <model>: the backend gave the card back now.
mark_released() { echo "$(date +%s) $2" > "$RUN/$1.released"; }

# released <name>: the backend runs and has given the card back.
released() { alive "$1" && [[ -f $RUN/$1.released ]]; }

# released_oldest [model to spare]: the released backend that runs and was
# released longest ago. A mark whose process ended goes.
released_oldest() {
  local file name since model
  for file in "$RUN"/*.released; do
    [[ -f $file ]] || continue
    name=${file##*/}; name=${name%.released}
    alive "$name" || { rm -f "$file"; continue; }
    { read -r since model < "$file"; } 2>/dev/null || :
    [[ -n ${1-} && $model == "$1" ]] && continue
    echo "${since:-0} $name"
  done | sort -n | awk 'NR == 1 {print $2}'
}

# make_room <GiB> [model to spare]: stop released backends, the one released
# longest ago first, until MemAvailable covers the GiB. With none left, the
# launch says what is short.
make_room() {
  local need=$1 spare=${2-} free name
  [[ -r ${MEMINFO:-/proc/meminfo} ]] || return 0
  while free=$(mem_available_gib) && (( ${free:-0} < need )); do
    name=$(released_oldest "$spare")
    [[ -n $name ]] || return 0
    echo "$name gives its RAM back: $need GiB needed, $free GiB available"
    stop_backend "$name"
  done
}

# start_released_backends <card model>: start in RAM, without the card, every
# row of another model with KEEP=1 and START_RELEASED=1. Its first swap takes
# the card. One that fails is said and left: the card model serves.
start_released_backends() {
  local card=$1 name port script rest
  while read -r name port script rest; do
    [[ -n $name ]] || continue
    # shellcheck disable=SC2086  # rest is a list of VAR=value words, by design
    [[ $(row_model $rest) != "$card" ]] && row_keeps $rest &&
      [[ $(row_word START_RELEASED $rest) == 1 ]] || continue
    # shellcheck disable=SC2086
    launch_backend ram "$name" "$port" "$script" $rest ||
      echo "$name did not start in RAM. Its first swap starts it." >&2
  done < <(backend_rows)
  return 0
}
