# One-off tools

Run once, or not at all. `get-llama.sh` is the exception: it builds the
server the rest of this repository is a router for.

| file | purpose |
|---|---|
| `get-llama.sh` | Clone llama.cpp at the commit in `patches/llama-ref`, apply `patches/`, `patches/cpu/core/` and every set in `patches/cpu/optional/` (`CPU_OPTIONAL` names fewer), build `llama-server`. Safe to re-run. |
| `export-cpu-patches.sh` | Write `patches/cpu/` again from a llama.cpp branch: core, and one directory for each optional set. |
| `perf-ab.py` | Measure one llama.cpp build at a time for an A/B, and compare the results. |
| `depth-bench.py` | Generate speed at long context, one test backend or two in an A/B: restores a saved slot at each depth (default 4k to 64k), asks a fixed question, and reports each generate step part in ms per step at each depth and its growth per 1000 tokens. The backends need their own `--slot-save-path`, never `run/slots`. |
| `replay-bench.py` | Replay a recorded agent conversation against one server, turn by turn, from the files the router's `CAPTURE` writes. One row a turn: read and generate rates, draft tokens and accepted tokens a step, thinking tokens, tool calls, context depth and memory. `summary` pairs two settings on the same turns. |
| `gencap.py` | The `gencap` and `gencap-list` tests of `perf-ab.py`: K backends with S slots restore a depth state, C streams generate at once, and readers read beside them. `gencap` measures one cell. `gencap-list` measures a list of cells, round 1 of every cell before round 2. `gencap_cell.py`, `gencap_readers.py`, `gencap_pinning.py` and `gencap_memory.py` hold its parts. |
| `gencap-example.cells` | An example cell list for `gencap-list`, with a comment on its syntax. |
| `quality-bench.py` | Model quality: send the fixed tasks in `quality-tasks/` to an OpenAI-compatible endpoint, score each reply, and write a scorecard (`report`). `quality_scorers.py` holds the scoring rules and the sandbox that runs code from replies. See docs/QUALITY.md. |
| `slot-token-counts.py` | Count the tokens in saved slot files, most frequent first: the input of `gguf-add-d2t.py` and `gguf-d2t-shard.py`. |
| `gguf-add-d2t.py` | Copy a qwen35 MTP GGUF and add a draft head cut to the most used tokens (`d2t`), so each MTP draft step reads a smaller output head. Needs P1 0003 to load. |
| `gguf-d2t-shard.py` | Write only the cut draft head and its token list (`d2t`) as a small GGUF shard, for `--shard`. The model file stays as downloaded. For Qwen4 (`core/0052`) and Nano (`core/0065`). |
| `setup-nvme.sh` | Partition and format the NVMe disk. Run once, as root. Erases the disk. |
| `numa-ab.sh`    | Compare NUMA settings. |
| `qwen.sh`       | The old non-MTP backend. Slower. Kept for reference. |
| `watch.sh`      | Follow every backend log at once, filtered to the timings. |
| `cache-report.py` | What the cache did, from `run/cache-events-*.jsonl`. |
| `prefill-rates.py` | Prefill tokens/s per backend, from the backends' own logs. |

## Replaying a recorded conversation

`replay-bench.py` measures a server on the prompts an agent really sends. A
coding agent copies tool calls, JSON and code from its context, so a draft
model accepts more tokens a step on these turns than on prose.

The source is a capture. With `CAPTURE=<directory>` set, the router writes
each request body to `<time_ns>-<conversation>.json` before it changes the
body. The router reads the setting at its start, and keeps the last 24
bodies of each conversation (`capture_keep` in `bin/router/settings.py`).
A capture holds the text the client sent, so it stays on the machine that
made it. List what a capture holds:

    python3 tools/replay-bench.py list <capture>

Each line gives a conversation tag, its turns and its size. To replay one:

1. Start one server with one slot (`--parallel 1`) on a spare port. Give it
   its own `--slot-save-path`, never `run/slots`.
2. Replay a conversation against it:

       python3 tools/replay-bench.py run --url http://127.0.0.1:<port> \
           --capture <capture> --conversation <tag> --label <setting> \
           --round 1 --out turns.tsv --max-new 1024 --pid <server pid> \
           --save-slot replay-<setting>-1.bin

3. Stop the server, and delete the saved slot from its `--slot-save-path`.

Each turn sends the recorded body of that turn: the full history with the
recorded assistant turns and tool results. The reply is measured and thrown
away. The tool adds four keys: `id_slot` 0 and `cache_prompt`, so that the
server reads only what is new since the turn before, a fixed `seed`, and a
`max_tokens` capped at `--max-new`. Sampling and streaming stay as recorded.
By default a body also gets the two changes the router makes before a backend
sees it (`hoist_system` and `with_template_effort`). `--as-sent` turns them off.
The router itself sends a turn twice: a read pass with `max_tokens` 0 and
`id_slot`, then the generate request with the body as changed, which relies
on the server's default `cache_prompt` and its one slot. The replay sends one
request a turn, so `ttft_s` holds the read and the first token together.

A stock `/v1/messages` route does not read `id_slot`, so the server must have
one slot. The router also saves and restores a slot between turns, when
another conversation takes it. A replay holds one conversation on one server,
so it needs neither.

The first turn of a replay reads its whole prompt, and a deep prompt takes
minutes. `prime` reads one turn's prompt, generates nothing and saves the
slot. A later `run --restore <name> --first-turn <next turn>` loads that state
and starts from the next turn, so only the first round pays the cold read.
A slot file holds the draft's state too, so prime once for each setting.

    python3 tools/replay-bench.py prime --url http://127.0.0.1:<port> \
        --capture <capture> --conversation <tag> --turn 1 --save prime-<setting>.bin

The row of a turn holds the counts the server reports. A figure the server
does not report stays empty: a build without the step timings has no
`ms_per_step`, and a stream is the only source of `ttft_s`. The router keys a
conversation on the client's session header, so a side request of the client
lands under the same tag. The tool skips a body that is not a messages request
or does not continue the thread of the turn before, because it would evict
the thread from the slot. `skipped` counts the bodies skipped before a turn.
A turn keeps its number in the capture. `reread` counts
the tokens a turn read beyond what is new since the turn before: the part of
the cache the server could not use. `--flag-cmd` runs
a command after each turn with the start and end epochs of the turn. What it
prints goes into `flag`, and the summary leaves a flagged turn out.

`summary` pairs two labels round by round, on the turns both ran. A rate in
a round is a sum over the turns: generated tokens over generate time, accepted
tokens over steps. A turn that generates fewer than 16 tokens does not count
for a generate rate. A win is a mean difference of 5% or more whose standard
error does not cross zero. Each
label is then shown by context depth.

    python3 tools/replay-bench.py summary turns.tsv --x <setting> --y <other>

## The CPU speed patches

`get-llama.sh` applies the core CPU patches and every optional set by default.
To apply only some sets, name them in `CPU_OPTIONAL`, separated by spaces. For
core alone, make it empty:

    CPU_OPTIONAL="I1 Q1" tools/get-llama.sh
    CPU_OPTIONAL= tools/get-llama.sh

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
        -o 'I1=sigmoid|dsv4_hc_pre' -o 'P1=PTQ1_0|Bonsai|d2t|MMVF|Hadamard|gated norm|MUL_MAT_CHAIN' \
        -o 'Q1=top-k|argsort' perf/stack4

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
