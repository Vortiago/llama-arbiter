# One-off tools

Run once, or not at all. There are two exceptions. `get-llama.sh` builds the
server the rest of this repository is a router for. `check-build.py` checks a
new build before it goes live.

| file | purpose |
|---|---|
| `get-llama.sh` | Clone llama.cpp at the commit in `patches/llama-ref`, apply `patches/`, `patches/cpu/core/` and every set in `patches/cpu/optional/` (`CPU_OPTIONAL` names fewer), build `llama-server`. Safe to re-run. |
| `export-cpu-patches.sh` | Write `patches/cpu/` again from a llama.cpp branch: core, and one directory for each optional set. |
| `check-build.py` | Check a new llama.cpp build against the live one, for each model: token scores, tool calls and speed. One command, no attention needed. `check_build/` holds its parts. See "Checking a new build". |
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

## Checking a new build

    python3 tools/check-build.py run --new <folder> [--new-rows <file>] [--models <row>,<row>]
    python3 tools/check-build.py report <results folder>

`--new` is the folder with the new `llama-server` and `llama-perplexity`. The
folder of the live server needs both programs too. `get-llama.sh` builds only
the server. This command builds the other one:

    cmake --build <llama.cpp>/build --target llama-perplexity -j

The check needs a router whose models take turns on the card. It does this
for each model:

1. It waits until no request runs. Then it holds the card and stops the live server.
2. It scores a fixed text with both builds. The live build also runs with
   another batch size. That difference is rounding only, and it sets the limit
   for the new build.
3. It starts the live build and then the new build as a test server. Each one
   answers 48 tool requests and a short speed run.
4. It starts the live server again and releases the card.

A chat that comes during the check waits in the router. The check sees it within
seconds, also while a server starts. It gives the card back and waits until the
card is quiet. Then it goes on with the next step that has no result. After five
holds in a row without a finished step, it goes to the next model.

Some requests for the model under test get a 503:

- `/v1/messages/count_tokens`, `/tokenize`, `/props` and `/health` do not wait
  in the router. They get a 503 while the live server is down.
- When three starts of the live server fail, the check puts the backend back in
  service and prints the command to start it. The chats that wait get a 503.

Ctrl-C, Ctrl-\\ and `kill` are safe: the live server comes back first. A closed
terminal is safe too. `kill -9` is not safe. After it, run
`bin/restart-backend.sh <row>`.

The first real run took 14 minutes for Bonsai 2.5 27B. From the times of the
single parts, all four models take about 105 minutes. Do not run a build or a test suite at the same time. They make the
speed run wrong.

### Options

- `--new-rows`: a table with the rows for the new build. Without it, the new
  build gets the live rows. `SERVER_MTP` always comes from `--new`.
- `--new-lib`: the folder of the libraries, for a build that was copied. A copied
  program can load the libraries of its first folder. The check refuses to start
  then, and names this option.
- `--score-model <row>=<file>`: another file with the same model, when
  `llama-perplexity` cannot load the file of the row. You can give it again for
  another row. To give it once and for all, write `"score_model": "<file>"` in
  the row of the live table, beside `launch`. The router does not read this key.
- `--root`: the checkout that the live router runs from. The default is the main
  checkout, also when you start the tool in a worktree. Both builds start with
  the launch scripts of that checkout. If only a newer script sets a variable,
  write the variable in `--new-rows`.
- `--out`: the folder for the results. The default is one folder in
  `run/check-build/` for each build and its rows.
- `--rows`, `--router`, `--port` and `--lock` have defaults for this repository.
  `--help` shows them.

### The result

The table has one line for each model and check, with the reason. The result
below it is `PASS` only when every check ran and passed.

- `FAIL`: the new build is worse than the limit, or a program stopped with an error.
- `NOT RUN`: the check has no result yet.
- `Not checked`: the rows of the table that `--models` left out.

Run the same command again to do only the steps without a result. The exit code
is 0 for `PASS`, 1 for `FAIL`, and 2 when the command could not start.

### When the long quality tasks are needed

The long tasks of `quality-bench.py` take many hours. Run them only in these cases:

- A score check or a tool-call check failed. The report then prints the command.
- A patch changes the sampling, the acceptance of drafts or the chat template.
  The scores cannot see these parts.

The command needs the new build on the test port. The check does not keep a
server running for it.

Limits of the statistics: about one good build in 20 fails one of the 24 score
checks of four models by chance. This is an estimate.

### What the check can see

Four copies of a good build got a fault on purpose. In a batch of 3 tokens,
the CPU set one block of 256 values of an expert to zero, at random. The check
scored them with Qwen4-35B-A3B:

| blocks set to zero | KLD (live 0.0183, limit 0.0209) | result |
|---|---|---|
| none | 0.0181 | PASS |
| 1 in 10,000 | 0.0181 | PASS |
| 1 in 1,000 | 0.0209 | PASS, just below the limit |
| 1 in 100 | 0.0299 | FAIL |
| 1 in 10 | 0.0918 | FAIL |

So a rare fault passes. A fault that needs a special case, such as two tensors
in the same memory, can pass too: a build with such a fault gave the same
scores as the fixed one. A review found that fault, and a unit test now has the
case. Review the patches and run the unit tests before this check.

### What the check cannot see

- A small loss in tool calls. When live has 43 of 48 right, the new build fails
  at 35 or fewer. One more invalid call than live always fails.
- Wrong results that need more than 8192 tokens of context. The speed run reads
  32768 tokens, but nothing checks the answer.
- Another `MODEL` or `N_CPU_MOE` in the new rows, in the scores. The scores use
  the model flags of the live server. The test servers use the new rows.
- A small loss in accepted drafts. The new build fails when all speed tasks
  together give 15 % fewer tokens a round than live.
- A slower read of short prompts, or slower rounds in a short answer. The other
  text of a new build changes these times too. They count in the mean, but only
  a task with 200 rounds or a prompt of 4096 tokens can fail a build alone.
- Slot files. The check does not load a file that the live build saved.
- Images, two requests at the same time, and faults that come after hours.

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
