# One-off tools

Run once, or not at all. `get-llama.sh` is the exception: it builds the
server the rest of this repository is a router for.

| file | purpose |
|---|---|
| `get-llama.sh` | Clone llama.cpp at the commit in `patches/llama-ref`, apply `patches/`, `patches/cpu/core/` and the optional CPU sets that `CPU_OPTIONAL` names, build `llama-server`. Safe to re-run. |
| `export-cpu-patches.sh` | Write `patches/cpu/` again from a llama.cpp branch: core, and one directory for each optional set. |
| `perf-ab.py` | Measure one llama.cpp build at a time for an A/B, and compare the results. |
| `depth-bench.py` | Generate speed at long context, one test backend or two in an A/B: restores a saved slot at each depth (default 4k to 64k), asks a fixed question, and reports each generate step part in ms per step at each depth and its growth per 1000 tokens. The backends need their own `--slot-save-path`, never `run/slots`. |
| `gencap.py` | The `gencap` and `gencap-list` tests of `perf-ab.py`: K backends with S slots restore a depth state, C streams generate at once, and readers read beside them. `gencap` measures one cell. `gencap-list` measures a list of cells, round 1 of every cell before round 2. `gencap_cell.py`, `gencap_readers.py`, `gencap_pinning.py` and `gencap_memory.py` hold its parts. |
| `gencap-example.cells` | An example cell list for `gencap-list`, with a comment on its syntax. |
| `setup-nvme.sh` | Partition and format the NVMe disk. Run once, as root. Erases the disk. |
| `numa-ab.sh`    | Compare NUMA settings. |
| `qwen.sh`       | The old non-MTP backend. Slower. Kept for reference. |
| `watch.sh`      | Follow every backend log at once, filtered to the timings. |
| `cache-report.py` | What the cache did, from `run/cache-events-*.jsonl`. |
| `prefill-rates.py` | Prefill tokens/s per backend, from the backends' own logs. |

## The CPU speed patches

`get-llama.sh` applies the core CPU patches by default. To add optional sets,
name them in `CPU_OPTIONAL`, separated by spaces:

    CPU_OPTIONAL="I1 Q1" tools/get-llama.sh

The script applies the sets in name order, whatever order `CPU_OPTIONAL` gives.
A name with no directory in `patches/cpu/optional/` stops the script. The
script also stops when the checkout holds an optional set that `CPU_OPTIONAL`
does not name. To drop that set, remove every patch and run the script again:

    git -C llama.cpp-mtp checkout -- . && git -C llama.cpp-mtp clean -fd

Some core patches add files, and `checkout` alone leaves them. The next run
then takes core as partly applied, skips most of it, and still exits 0.
`LLAMA_REF` works as before.

To write `patches/cpu/` again, give `export-cpu-patches.sh` the branch and one
`-o <name>=<pattern>` for each optional set:

    LLAMA=<llama.cpp checkout> tools/export-cpu-patches.sh \
        -o 'I1=sigmoid|dsv4_hc_pre' -o 'Q1=top-k|argsort' perf/stack4

The pattern is an extended regular expression. It matches the subject of each
commit between the base and the branch. Each commit that no pattern matches
goes to `core/`. The commits that a pattern matches go to `optional/<name>/`,
numbered from 0001. A test commit goes with the patch it tests, so the pattern
must match its subject too. That is the command for the patches in this
repository.

The branch may hold an optional commit before a core one. The script then
replays the commits in memory with `git merge-tree`: core first, and each
optional set on top of core alone. It writes no ref and does not change the
llama.cpp checkout. Before it writes `patches/cpu/`, it checks four things:

- The base is `patches/llama-ref` plus the server patches. The default base is
  `perf/base`, and a second argument names another one.
- Core applies in order and gives the tree it was replayed to.
- Each combination of the optional sets applies on top of core, in name order.
- Core plus every optional set gives the tree of the branch.
