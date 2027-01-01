# llama-arbiter

A router that keeps a conversation's prompt cache warm.

llama.cpp already caches a prompt, but only while the conversation stays in a
slot. A second conversation takes that slot, and the first one must read its
whole prompt again. A long prompt takes about an hour to read. A cached one
continues in seconds.

So the built-in cache serves as many conversations as you have slots. Work on
more than that, and every switch back costs a full read.

This router gives a cache to every conversation, not only to the ones that fit:

- It copies each cache to disk before anything can displace it.
- It restores that cache when the conversation comes back.
- It sends each turn to the slot that already holds its cache, when that
  slot is free. Else any free backend recalls the copy.
- It saves the system prompt that every new session starts from.

On the machine these defaults came from, 4 slots serve 47 conversations. The
prefilling backends reuse 95.6% of all prompt tokens.

![The dashboard's Now view: a gate with the model on the card in its middle, the turns that wait on its left, the models on its right, and the running turn below.](docs/dashboard.png)

The dashboard's **Now** view. The gate is the graphics card: one model can be on
it at a time. Its chevrons lock one by one while a swap runs, and each falling
mark is one token written.

The **Flow** view shows one turn at a time on its way through the gate: its
cache loads from the disk, the new part of the prompt is read, the reply is
written, and the conversation is saved. Below it, a time axis shows what each of
the last turns waited, read and wrote.

![The dashboard's Flow view: marks rise from a conversation's file into the prompt on the left, a gate stands in the middle, and the reply has its place on the right. The time axis is below.](docs/flow.png)

    ./start-all.sh      start the backends and the router
    ./stop-all.sh       stop them

    http://<host>:8090/v1            openai
    http://<host>:8090/v1/messages   anthropic
    http://<host>:8090/v1/systemone  typed questions
    http://<host>:8090/router        dashboard

## Typed questions

Not every question needs a reply written out. `/v1/systemone` takes a state and
one or more typed questions, and answers each one with a single token and the
probabilities behind it. The field names are TypeSafe's Jev, so a client
written for that API reaches this router by changing the base URL.

    POST /v1/systemone
    {
      "state": "cpu1_0 read 150000 tokens in 94 minutes",
      "questions": {
        "kind": {
          "type": "choice",
          "instructions": "What happened to this turn?",
          "criteria": {"warm": "it reused a cache",
                       "cold": "it read from the start",
                       "lost": "it never reached a backend"}
        }
      }
    }

    {
      "answers": {
        "kind": {"type": "choice", "choice": "cold",
                 "probabilities": {"warm": 0.04, "cold": 0.93, "lost": 0.03},
                 "confidence": 0.93, "mass": 0.88}
      },
      "usage": {"input_tokens": 88, "output_tokens": 1},
      "router": {"backend": "cpu1_0", "read": 12, "reused": 76, "took": 1.9,
                 "questions": [{"question": "kind", "read": 4, "reused": 84}]}
    }

Three types of question:

| `type` | `criteria` | what comes back |
|---|---|---|
| `choice` | an object of answer name to what it means | `choice`, the name that won |
| `score` | a list of levels, lowest first | `score`, the expected level, so it lands between them |
| `noul` | none | `noul`, the probability that the answer is yes |

The router gives every answer a letter, asks for one token, and maps the letter
back to the name. One token carries 26 answers at most, and it refuses more.

`state` is text, or any json value. A client usually holds a record rather than
a paragraph, so an object is rendered once and every question is asked about
the same rendering. A `noul` may carry `criteria` as well: it still answers yes
or no, and the two entries say what yes and no stand for.

`confidence` is the top probability, scaled so the answers sum to one. It is
not calibrated: a higher number has not been shown to mean a higher chance of
being right. Read it as a margin against the runner-up, not as a percentage.

`mass` is what those answers held **before** that scaling. The grammar decides
which token is written, but the probabilities llama.cpp reports are a plain
softmax taken before it, over the whole vocabulary. So they include words no
answer stands for, and the router drops those and scales up what is left.

Read `mass` first. Near 1 the model was answering the question. Near 0 it was
going to write something else, the grammar made it write a letter anyway, and
the probabilities above are the little that was left. How near either end a
given model sits is the model's own business; what moves it most is whether
the chat template is reasoning. The router asks for thinking off, and a model
whose template ignores that will report a mass near zero.

A call may carry several questions. The state is read once, and each question
is asked against the slot that already holds it, so a question costs its own
words and one token rather than another reading of the state.
`router.questions` says what each one cost, by the backend's own count, which
is the number to look at rather than any figure written here.

Try them on the dashboard's **Ask** view first (`/router/ask`).

Two things to know before sending a large state:

- The reply is not streamed, and nothing is sent until every question is
  answered. A state of a hundred thousand tokens reads for as long as any other
  prompt of that size, so give the client a long timeout.
- The turn queues like any other. It is not allowed to skip ahead, because how
  long it will take is not knowable before its state is read.

## Reasoning effort

The router honours the effort field of the API it serves. On
`/v1/messages` that is `output_config.effort`. In Claude Code it is
`CLAUDE_CODE_EFFORT_LEVEL` or `/effort`. With no setting, Claude Code sends
`high`. On the openai routes it is the top-level `reasoning_effort`.

The router writes the level into the model template's `reasoning_effort`
as the client asked it, every level from `none` to `max`. On the openai
routes `none` turns thinking off. arbiter-engine maps each level to a level
of its model itself, and `/arbiter/state` says how.

A llama.cpp template refuses a level it does not know, and answers every
turn that asks for it with HTTP 400. A model's `effort_map` in the table
gives such a template another level, as `level=level` pairs, comma
separated: `{"models": {"alpha": {"effort_map": "medium=high"}}, ...}`.
`default` is no level: the template's own default. A Qwen template knows
`low` and `medium`, and its default is its highest level, so its row takes
`high=default,xhigh=default,max=default`. The router writes the level the
map gives as it stands, and sends a level the map does not name as it came.
Each pair applies once, to the level the client asked: with
`medium=high,high=xhigh`, `medium` becomes `high` and `high` becomes
`xhigh`. On `/v1/messages` the mapped level replaces `output_config.effort`
too, because the server copies that field over the template's level. A
request with no effort stays with no effort. A value the router cannot read
stops it at start.

A `reasoning_effort` that the client sets in `chat_template_kwargs` wins on
`/v1/messages`, and the map does not change it. The template writes the
effort into the first system line, so sessions of a different effort share
no opening and no copy. The request event records the effort in effect as
`reasoning_effort`, and the level the client asked for as `asked_effort`
when the map changed it. `tools/effort-report.py` compares sessions by
both.

The dashboard's **Settings** view has an **Effort** table for each model
whose engine says its levels (see `/arbiter/state` above). It shows the levels
with the default marked, and the level that each client level ends as: first
the model's `effort_map`, when it has one, then the engine's own map.

A client that wants a hard cap on its thinking sends the API's own
`thinking: {"type": "enabled", "budget_tokens": N}`, which the router
passes on untouched.

## What it needs

### A patched llama.cpp

The backends run ggml-org llama.cpp master `28c8a81a9` (18 December 2026),
the commit that `patches/llama-ref` names, with two sets of patches.

The server patches in `patches/` change `llama-server`. One of them is
required. The router does not work without it:

| patch | what it makes possible |
|---|---|
| `slots-report-the-prompt-size` | The dashboard can compute "still to read". |

The router also needs two features that were patches here and are upstream
now: checkpoints in a slot file (#26004), so that a restored slot can be
extended without a re-read, and `id_slot` on `/v1/messages` (#28554), so that
the router can name a slot.

The CPU speed patches in `patches/cpu/` make the CPU backend faster. The
router does not need them. They come in two tiers. Both apply by default:

- **Core**: X1, X3, I4A, I4B, M3, W1, W2, K3, U4 and K1.
  Each gives the same output bits as the base, except U4, whose batch-1 decode
  attention sums in another order.
- **Optional**, which `CPU_OPTIONAL` can leave out: I1, a SIMD sigmoid, Q1, a
  partial sort for the MoE router, and P1, which Bonsai's PTQ1_0 file needs.
  I1 and Q1 each move the output a little, with no measurable loss in
  perplexity.

The machine is a 32-core EPYC with no GPU. There, core plus I1 and Q1 read an
8k prompt at 59.4 to 60.9 tok/s, against 44.0 without the patches. After a restore of a saved
128k slot they read on 32 threads at 38.4 and 38.9 tok/s, against 19.2 and
19.8. `patches/README.md` says what each
patch does, what it gains, and whether its output is exact.

To clone llama.cpp, check out that commit, apply all the patches, and build
the server, run:

    tools/get-llama.sh

The script builds `llama-server` at the path that `SERVER_MTP` uses by default.
A machine with an nvidia card needs no further configuration for it. The CPU
patches change the CPU backend, which a CUDA build compiles too, so a CUDA
build takes them as well. These variables change what the script does:

- `CPU_OPTIONAL="I1 Q1"` applies only the optional sets it names. An empty
  `CPU_OPTIONAL` applies none.
- `BUILD=0` stops before cmake.
- `CUDA=0` and `CMAKE_ARGS` build it another way.
- `LLAMA_REF=<commit>` checks out another commit. An empty `LLAMA_REF` keeps
  the commit that the checkout is on.

Run the script again at any time. It skips a patch that is already applied.
To write `patches/cpu/` again from a llama.cpp branch, run
`tools/export-cpu-patches.sh`. `tools/README.md` says how to name the
optional sets.

The launch scripts also pass `--agent`, `--no-cache-idle-slots`,
`--ctx-checkpoints`, `--checkpoint-min-step`, `--n-cpu-moe` and `--spec-type
draft-mtp`. A build that is too old for these flags does not start.

### Weights

Keep the weights anywhere. Name them with `MODELS` and `MODEL_Q8` in
`config.local.sh`. By default those names point to Qwen3.8-Flash-Next at Q8,
with an F16 mmproj and ggml-org's MTP draft model,
`mtp-Qwen3.8-Flash-Next-Q8_0.gguf`. That draft carries its own `token_embd`.
The unsloth "shared" draft does not load on llama.cpp master. Nothing else in
this repository depends on that model.

## Running it elsewhere

Copy `config.local.example.sh` to `config.local.sh`. Git does not track that
file, and every launch script reads it first. Set what differs on your machine:

- where llama-server is
- where the weights are, and what they are called
- how much context each slot gets (`CTX`)
- how the model divides between card and RAM (`NGL`, `N_CPU_MOE`)
- threads per backend
- which disk holds the saved openings (`BLOCK_DIR`)
- where a run writes (`RUN`)

Check `CTX` first. The default of 150000 fits 16 GiB of VRAM at f16 KV. Every
backend of one model must use the same number, because a conversation that
outgrows one backend can never move back to it.

By default the router starts one `llama-server` on :8080. A single instance
needs no further configuration.

For more than one instance, set one table. `ROUTER_BACKENDS` in
`config.local.sh` names a JSON file with a row for each instance:

- `name` and `url` name the instance and the address of its server.
- `launch` tells `start-all.sh` and `bin/restart-backend.sh` how to start the
  instance: its script, then `VAR=value` words. A row with no `launch` runs
  on another machine. The port is the url's, so a launch does not set
  `PORT`.

A backend does not have to be `llama-server`. `bin/arbiter-nano.sh` starts
`arbiter serve`, which answers the same slot and chat paths. The two cannot
read each other's slot files, and the router deletes a file that a backend
refuses. Before you change the program of a row, hold the card for its model,
drain the row, stop the backend, and move the folders of that model under
`run/slots` and `run/blocks` away.

Every backend reads the prompt of a turn and writes the reply in the same
slot. A turn never moves to another backend. A turn goes to the backend whose
free slot holds its conversation. Else it goes to the backend with the fewest
busy turns, and on a tie to the first one in the table. There the router
recalls the parked copy of the conversation, if it has one.

The router ignores the keys of an older table: `pref`, `prefill`, `generate`,
`reads` and `node`. It refuses a row without `name` or `url` at startup,
rather than at the turn that first needs it.

`NODE` in a launch binds the backend to its NUMA nodes. When the backend
comes up, the router reads the nodes from the cpus its process may run on
(`RUN/<name>.pid`). The machine gauges use them. A backend that runs on
another machine has none.

Each poll also asks every backend for `GET /arbiter/state`. arbiter-engine
answers it in every card state. llama-server and an older arbiter do not, and
work as before. The answer gives:

- the state of the engine: `ready`, `working`, `failed`, or the card's
  `releasing`, `released` or `taking`.
- the build, the last failure and the settings of the last take. The router
  keeps the settings while the engine does not answer.
- the model's effort levels, its default, and what each level a client asks
  for becomes.

An engine that says it failed gives the reason that the dashboard shows.

At startup the router prints which table it loaded, and where it read it from.

The backends run with `--agent`. That flag gives any client shell access and
file access, and there is no API key. Therefore the backends listen on
localhost only. The router is the public port. It serves the two chat APIs and
a short list of endpoints that a client asks about itself, and it refuses the
rest. `PASS_THROUGH` adds to that list. Do not put a backend on a public
address.

A page may chat only when it is the router's own dashboard. Open the dashboard
by an IP address, by `localhost`, or by the machine's host name. For any other
name, put the name in `ROUTER_NAMES`, comma separated.

### On a Mac

An Apple silicon Mac runs one backend, on its GPU. It has one memory and no
NUMA nodes, so `numactl`, the RAM mirror copies and the placement of pages do
not apply.

You need the Xcode Command Line Tools (`xcode-select --install`), `cmake`, and
Homebrew's `bash` first in PATH: the scripts use bash 4, and macOS ships 3.2.
Then run `tools/get-llama.sh`. cmake turns Metal on by itself, and the CPU
patches compile for arm64.

On macOS these change by themselves:

- `NUMA_MODE` and `PRIME` start off. A value in
  `config.local.sh` still wins.
- `THREADS` is the number of performance cores.
- `stop-all.sh` and the port check find a process with `ps` and `lsof`, where
  Linux has `/proc` and `ss`.
- The router does not drop a parked copy from the page cache. macOS cannot.
- The dashboard shows no CPU or GPU load. The router reads `/proc`, `/sys` and
  `nvidia-smi` for it.

What a Mac needs in `config.local.sh`:

    NGL=99                  # every layer on the GPU
    N_CPU_MOE=0             # and the experts with it
    CPU_MOE_DRAFT=0

A model with its own MTP head, such as Qwen4, sets `DRAFT=none`. One with no
draft sets `DRAFT_TYPE=none`. Set `CTX` to what fits: the cache shares its
memory with the weights.
`KV_TYPE=q8_0` makes it smaller, but read the caveat on `KV_TYPE` in
`bin/common.sh` first.

macOS lets the GPU wire only part of the memory. To raise that until the next
reboot, run `sudo sysctl iogpu.wired_limit_mb=<megabytes>`.

Tried on an M2 MacBook Air with one backend, serving Qwen4-35B-A3B at
UD-IQ3_XXS. Not tried: an Intel Mac, the CPU backends, a second backend.
`LLAMA_NUMA_MIRROR`, `bin/place-pages.py` and `bin/copy-pages.py` are for Linux
only.

## Two models

The router can serve two models or more from one checkout. Each model has its
own pool: its own backends, conversations, openings and store. A turn, a
parked copy or an opening never moves from one model to another. A router
with one model needs none of this, and behaves as before.

- Each row names its `model`. The backend starts with that name as its
  `ALIAS`, so a launch does not set `ALIAS`. The router keeps a backend out
  of service while it reports another name, and the dashboard says why.
- A row's `launch` sets the rest of its model: `MODEL`, `DRAFT`,
  `DRAFT_TYPE`, `CTX` and the sampling. A launch that sets `MODEL` also sets
  `DRAFT` (or `DRAFT_TYPE=none`) and `MMPROJ` (or `VISION=0`). Only a row
  sets `MODEL`, `ALIAS`, `TEMP`, `TOP_P`, `TOP_K` and `MIN_P`: the shell and
  `config.local.sh` do not.
- A launch value wins over the same name in `config.local.sh`. The start
  and restart scripts print each one that wins over a different value in
  the config.
- `DEFAULT_MODEL` names the model the router serves first. A request whose
  `model` field names no model the router serves goes to the model on the
  card. Clients send names of their own, so most requests go there.
- A request for a model whose backends are all down gets the same answer as
  today. The router never sends it to another model.
- `/v1/models` lists every model. `/tokenize`, `/apply-template` and
  `/v1/messages/count_tokens` go to a backend of the model the body names,
  and by the same rule as a chat when it names none.
- `config.local.example.sh` shows a table for two models, and the settings
  that each model may set for itself.

The default model owns the files in `RUN/slots`, and the file
`RUN/slots/default-model` names it. A backend of another model refuses a
copy, and the router deletes each copy a backend refuses. So:

- The first start that names a model writes the mark. The copies with no
  mark that are there become the default model's. If another model made
  them, move them away first: a backend of the default model refuses them,
  and each refusal deletes one.
- A later start with another `DEFAULT_MODEL` stops and says how to go on: set
  the old default back, or move the files away.
- A router with one unnamed model writes no mark.

A model name is letters, numbers, `.`, `_` and `-`. It is not
`default-model`, does not end in `.park`, `.json` or `.new`, and does not
differ from another model's name by case alone.

Two models at once cost memory. These rules hold on any machine:

- Each backend keeps its own memory: its KV cache, its draft and its compute
  buffers. A second model adds its backends' memory to the first model's.
- The weights of one model are mapped once and shared by every backend of
  that model, through the page cache. Two models need room for both sets of
  weights.
- When both sets do not fit in RAM, the kernel's page cache decides which
  weights stay. The model that is used less loses its pages first, and its
  next turn reads them from disk again. The models take turns on the card
  (below), so only the model on the card has backends that run.
- Each model spends its own disk budgets, so the disk must hold the sum.
- Backends of two models on one socket can slow each other. The router does
  not count the work of another model.

## Two models on one card

When the table names two models or more, the models take turns on the card.
The card holds one model at a time. Everything in "Two models" still holds:
one table, one pool per model, the default model's files in `RUN/slots`.

- The file `RUN/card-loaded` names the model on the card. Without it, or
  when no row serves the model it names, the model is `DEFAULT_MODEL`.
- `start-all.sh` starts only the rows of that model. `stop-all.sh` stops
  every backend.
- A request for the loaded model goes on at once to wait for a slot. A
  request whose `model` names another served model waits in that model's
  queue. Any other name goes to the loaded model: it does not cause a swap.
  It counts as running from the start, so it never goes back to the queue.
- A request counts as running only once it has a slot. A request of the
  loaded model that waits for a slot is queued.
- When no request runs and another model has requests waiting, the router
  swaps. The model whose oldest request waited longest goes first.
- Each model keeps the card for a card time of `CARD_TIME` seconds (default
  900), counted from when it came on. During its card time it hands the
  card over as soon as it has nothing running or queued, also between two
  turns of one task: several sessions each get progress.
- When its card time is over and another model has requests waiting, the
  card is closed to it:
  - Its requests on a slot finish. Then the router swaps.
  - Its requests with no slot take none. They go back to the card's queue
    with their first arrival time. They wait in arrival order with the
    other models' requests.
  - The dashboard shows each of them as a turn that waits for the card.
- A request waits for its model with no deadline, as it does for a slot.
  When its client leaves, it leaves the queue.
- `POST /router/hold/<model>?seconds=N` takes the card for one model at
  once, for a benchmark, until `POST /router/release` or N seconds (default
  1800).
- A swap:
  1. parks the old model's conversations;
  2. takes the old model's backends out of service;
  3. runs `SWAP_CMD OLD NEW` (default `bin/swap-model.sh`), which stops the
     old model's backends and starts the new model's. Each start first reads
     the row's weight files into RAM (`prime` in `bin/common.sh`: the
     model's shards, its draft and each `LLAMA_ARG_SHARD` file), then waits
     up to 2400 s for the backend's `/health`. A slow start fits in that.
     A row with `KEEP=1` stays in RAM instead (see below);
  4. waits until the router sees every backend of the new model up, at most
     `SWAP_UP_TIMEOUT` seconds (default 600) after `SWAP_CMD` returns;
  5. writes the new model into `RUN/card-loaded`.
- The swap event says the park apart, as `park_seconds`. Its `seconds` is
  the rest: what the swap adds.
- A row with `KEEP=1` (`bin/keep-lib.sh`) is for a backend that can give
  the card back and keep its model in RAM, in the same process:
  - The old model's kept row releases the card (`POST /card/release`) and
    stays in RAM. A release that fails, or a model with no such route
    (404), stops the backend.
  - The new model's kept row that runs takes the card again (`POST
    /card/take`), then answers `/health`. A take that fails stops the
    backend and starts it again.
  - A start of a row with `NEED_GIB` first stops released backends, the one
    released longest ago first, until `MemAvailable` covers `NEED_GIB`.
  - With `START_RELEASED=1` too, `start-all.sh` starts the row in RAM
    without the card when its model is not on the card. Its first swap
    takes the card.
  - `stop-all.sh` stops released backends too.
- A swap that fails swaps back, and tries the swap back a second time when
  it fails too. The requests that waited for it get 503. Later requests for
  that model wait one card time before the next try: each try costs a swap
  and a swap back.
- `/v1/models` gives each model `status.value`: `loaded` or `unloaded`.
- The dashboard's **Now** view shows the model on the card, the requests that
  wait for another one, and how far a swap is. A model off the card is
  **In RAM**, **Unloading** or **Loading** as its engine says, and **Off**
  only when no engine of it answers. **Reserve** there is `POST
  /router/hold/<model>`. The **Stats** view shows each model over time, from
  the event log (`GET /router/stats?range=hour|day|week|month`). The
  **Benches** view shows the test runs of card holds, which bench a test server
  on its own port and so are not in Stats: it reads
  `RUN/exp/<experiment>/e2e/<run>/` (`GET /router/bench-runs`). It compares
  configs by the first round of their gen-bench, real-bench and depth-bench
  rows, each counted as `tools/gen-bench.py` counts a step.
- `GET /router/live` streams the status in parts, each as a named event when
  it changes: `now`, `turns`, `machine`, `history`, `caches`, `settings`.
  In `now`, each backend has `state`, the engine's state word or null, and
  each model has `effort`. In `settings`, a backend whose engine answers has
  its settings under `engine`, and no settings from its log.
  `?parts=now,turns` asks for those alone. `/router/events` streams the whole
  status in one event.
- The event log has a `swap` event per swap. A `sample` event names its
  model and how many of its backends were up.

## Text log

The router can keep the text of each request and its answer, as training
data for draft models. It is off by default.

- `TEXT_LOG_DIR` turns it on. It names a folder. The router makes the folder
  if it is missing.
- To turn it off, unset `TEXT_LOG_DIR` and restart the router.
- To delete all of it, remove the folder.
- `TEXT_LOG_LIMIT_GB` is the most the folder holds, 50 by default. Over the
  limit, the oldest files go first. There is no age limit.

What it keeps:

- One file a day, `texts-YYYYMMDD.jsonl`. The files of the days before are
  packed with gzip when the day changes.
- One `turn` line a request: the time, the conversation, the model, the
  engine build, the reasoning effort, the new messages and the whole answer.
  The answer has its content, reasoning, tool calls, finish reason, and
  `cut` when it did not end well (`client_left`, `error` or `length`).
- A `turn` line keeps only the messages that are new since the last line of
  its conversation. `after` names that line, and `keep` says how many of its
  messages come first. A client that changes an earlier message gets a line
  from the first message that differs.
- The system prompt of `/v1/messages` and the tool definitions go in a line
  of their own, once a file. A `turn` line names them by hash.
- Each file stands alone. `bin/router/textlog/rebuild.py` reads the files
  and gives each request back whole.

What it does not keep:

- Request headers and API keys.
- Image data. An image part becomes a note that it was there.
- Requests whose User-Agent starts with `curl/` or `Python-urllib/`. These
  are test requests.
- Requests with no `messages` list, and typed questions.

The log never slows or fails an answer. A writer thread writes each record
after the answer ends. When its queue is full, or a write fails, the record
is dropped with one log line.

## Tests

    python3 -m unittest discover -s tests -p "test_*.py"

That runs the tests in `tests/` and the ones in `bin/router/`, which are beside
the code they test. One file of those, from `bin/`:

    python3 -m unittest router.pool.copies.test_recall

    cd bin/web && npm install       # once: typescript, for the type gate
    node tools/check.mjs

`tests/live/` starts real `llama-server` processes instead of a test double. It
asserts only on what a backend reports about itself. Its README says why, and
lists what those tests found.

## How it behaves

- A conversation has one record, one slot and one copy on disk. One turn runs
  at a time, and the next turn waits, because two turns move the same three
  things.
- A turn waits for a free slot, never for one backend. The conversation's
  slot comes first when it is free. Else the best free backend recalls the
  parked copy: the backends of one model share one folder of copies.
- A save goes to a new file. The last copy is deleted after the save succeeds.
  A save that fails leaves the last copy as it was.
- The write of a saved copy to the disk waits until no copy is being loaded.
  The two use one disk, and a turn waits for the load.
- A prompt under `park_min_tokens` (1024 by default) is read again rather than copied. A copy
  costs about the same however little it holds, so a short one buys seconds
  and spends hundreds of megabytes. A copy still carries a turn to the
  instance that generates it, whatever its size: that copy is transport.
- A copy fewer than `park_min_new_tokens` tokens behind its conversation is
  kept, not written again. A prompt that went back is always written again.
  0 by default: always write it again.
- The copies share one budget. When it is full, the ones that go are the ones
  earning least: the tokens a copy saves reading again, times the turns that
  have asked for them, over its size. A question asked once and never returned
  to goes before a conversation in daily use, however recently it was written.
  The copy just written is never the one dropped.
- A copy is deleted when its conversation has not run for
  `park_max_age_days`, 7 by default. The copy just written, a copy being written and the copy of an
  open turn stay. 0 turns this off.
- Requests that wait for a slot get it oldest first. Two rules come before
  that. A conversation whose cache is still in the slot goes first, because
  that saves a copy out and a load. An older request that cannot use the slot
  does not hold it back from a younger one.
- A read sends nothing for tens of minutes. The router holds the stream open
  with the keep-alive of that protocol: a comment for OpenAI, a `ping` event
  for anthropic.
- The router names a conversation from `x-claude-code-session-id` or
  `prompt_cache_key`. If a request carries neither, it hashes the start of the
  prompt.
- `SIGTERM` parks every live cache first. `stop-all.sh` stops the router while
  the backends still run, so that the router can read from them.
- The router writes each cache decision to `run/cache-events-*.jsonl`. Read
  them with `tools/cache-report.py`. `CACHE_LOG=0` turns them off.
- To restart one backend, run `bin/restart-backend.sh <name>`. To restart the
  router, run `bin/restart-router.sh`. Both read `config.local.sh` first. A
  server that you start by hand does not read it, and it uses the built-in
  defaults instead.
- If the router is slow, read `run/*.log` or run `tools/watch.sh`. A backend
  that re-reads its weights from disk stays in D state, at a tenth of its
  speed.

The dashboard builds Claude Code and OpenCode configuration files under
**Settings**. It uses the address that you reached the dashboard on.

`bin/router/` is the router, and its docstrings are the reference. Start at
`__init__.py`: it lists the modules in the order a turn meets them.
`docs/LAYOUT.md` gives the measurements behind the defaults above. It also says
which of those defaults are properties of llama.cpp, and which are properties
of one machine.
