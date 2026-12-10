#!/usr/bin/env bash
# Start every backend in BACKENDS (bin/common.sh), then the router on :8090.
# Send requests to the router.
set -euo pipefail
ROOT=${ROOT:-$(cd "$(dirname "$0")" && pwd)}
source "$ROOT/bin/common.sh"
mkdir -p "$RUN"
source "$ROOT/bin/run-lib.sh"

# WITH_ROUTER=0: the backends only. A model swap (bin/swap-model.sh) runs
# this while the router stays up.
procs=$(backend_names); [[ ${WITH_ROUTER:-1} == 1 ]] && procs+=" router"
for name in $procs; do
  alive "$name" && { echo "$name is already running. Run ./stop-all.sh first." >&2; exit 1; }
done

# The kernel places a page on first read and never moves it. A stale cache
# keeps the weights on the wrong node.
drop_cache() {
  python3 - "$@" <<'PYEOF'
import glob, os, sys
count = 0
for pattern in sys.argv[1:]:
    for path in glob.glob(pattern):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            count += 1
        finally:
            os.close(fd)
print(f"  dropped cache for {count} model files")
PYEOF
}

# PLACE_COPIES=0 (a model swap, bin/swap-model.sh) keeps the cache: the copies
# are already on their nodes, and dropping them would read them all again.
if [[ ${PLACE_COPIES:-1} == 1 ]]; then
  echo "dropping stale page cache..."
  drop_cache "$MODELS/*/*.gguf" "$MODELS2/*/*.gguf"
  place_copies
fi

# One at a time, in table order. Each backend reads about 124 GiB to warm its
# page cache. A second instance on the same socket needs no prime: it maps the
# file the first one has already read.
while read -r name port script rest; do
  [[ -n $name ]] || continue
  # shellcheck disable=SC2086  # rest is a list of VAR=value words, by design
  start_backend "$name" "$port" "$script" $rest
  # A backend that turns the prefill split on pays a one-time expert pin on its
  # first split. Do it now, before the readers start and take the memory bus.
  # Set WARM_MOE_SPLIT=0 to skip it and let the first prompt pay instead.
  if [[ ${WARM_MOE_SPLIT:-1} == 1 && $rest =~ LLAMA_MOE_SPLIT=([1-9][0-9]*) ]]; then
    warm_moe_split "$port"
  fi
done < <(backend_rows)

[[ ${WITH_ROUTER:-1} == 1 ]] || exit 0
echo "starting router..."
start_router

# `|| true`: neither command is needed to serve, and under `set -e` a missing
# one must not end the script here.
lan=$(hostname -I 2>/dev/null | awk '{print $1}' || true)
tailnet=$(tailscale ip -4 2>/dev/null | head -1 || true)

echo
echo "ready. Send requests to:"
if [[ -n $tailnet ]]; then
  echo "  http://$tailnet:$ROUTER_PORT   (tailscale)"
fi
echo "  http://${lan:-127.0.0.1}:$ROUTER_PORT   (lan)"
echo "  dashboard: http://${tailnet:-${lan:-127.0.0.1}}:$ROUTER_PORT/router"
