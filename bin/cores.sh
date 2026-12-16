#!/usr/bin/env bash
# cores_on_node <node[,node...]> -- physical cores on these NUMA nodes.
#
# One thread per hyperthread puts two threads on one core, which is slower
# than one. Without lscpu this falls back to nproc: right on a single-node
# machine, too high on any other. Set THREADS there.
#
# macOS has neither lscpu nor nproc, and one node. There it asks sysctl for the
# performance cores of an Apple silicon Mac, else for the physical cores: an
# efficiency core in the thread pool only slows the rest.
cores_on_node() {
  local count
  count=$(lscpu -p=Core,Node 2>/dev/null |
          awk -F, -v n="$1" 'BEGIN { split(n, l, ","); for (i in l) want[l[i]] = 1 }
                             !/^#/ && ($2 in want) { seen[$1] = 1 } END { print length(seen) }')
  if (( ${count:-0} > 0 )); then echo "$count"; return; fi
  if [[ $(uname) == Darwin ]]; then
    count=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null ||
            sysctl -n hw.physicalcpu 2>/dev/null)
    if (( ${count:-0} > 0 )); then echo "$count"; return; fi
  fi
  nproc
}
