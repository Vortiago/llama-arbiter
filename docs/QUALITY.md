# Model quality bench

`tools/quality-bench.py` asks a model fixed tasks and scores each reply by a
fixed rule. It answers one question: does a model, build or setting give
worse answers? Speed is measured elsewhere (docs/PERF.md).

## What it measures

The tasks are in `tools/quality-tasks/<set>/<id>.toml`, one file per task.

| set | tasks | what | status |
|---|---:|---|---|
| `s1` | 40 | math (12), logic (8), Python functions (12), writing in English, Bokmål and Nynorsk (8) | ceiling: the strong models score 98 to 100% |
| `h` | 22 | harder math (11), Python functions (6), writing (5) | ceiling: 96 to 98% |
| `x2` | 51 | coding (31) and PO/PM work (20), in English and Bokmål | the main set |
| `top` | 13 | harder coding (12, 8 of them long-context on a second router corpus) and one spec, in English | for the strongest models |

Set `x2`, coding:

- `feature` (6): add a feature to a module. Hidden checks run on the reply.
- `bugfix` (5): a module and a failing test. The fix must hold in every case
  the docstring names, not only in the failing test.
- `refactor` (3): the same behaviour on fixed inputs, and a structure rule
  (for example: at most 3 `if` statements, or no `global`).
- `tests` (3): write unit tests. They are run against mutants of the code.
- `review` (4): a diff with exactly one line that adds a bug. Name the line.
- `longctx` (4): five files of this repository's router source (about
  180 000 characters), and a question whose answer is in the code.

Set `x2`, PO/PM:

- `stories` (3): turn a request into user stories with Given/When/Then.
- `backlog` (3): pick a sprint under a capacity, or order a backlog by rules.
- `spec` (3): find the planted conflicts and gaps in a requirements list.
- `notes` (3): customer release notes or a stakeholder update, under rules.
- `tradeoff` (4): choose an option from given facts. One answer is right.

Every task is written for this bench. No task holds personal data or text
from a real conversation. Task `k01` uses synthetic Norwegian ID numbers
(month + 80), which no person has.

## How to run

The bench sends one chat request at a time to an OpenAI-compatible
endpoint: the router (`http://127.0.0.1:8090`) or a test server.

First record the model's quant, once per model file:

    python3 tools/quality-bench.py quant /models/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf > q4-quant.json

It reads the GGUF header of every shard (and of `--draft`, a separate MTP
draft file), and writes the file name, the size in GB, and the quant type
of each tensor group: experts, attention (including the linear-attention
`ssm_` tensors), shared expert, embeddings, output and MTP draft. A group
of mixed types lists each type with its share of the elements.

Then run:

    python3 tools/quality-bench.py run --url http://127.0.0.1:8090 \
        --model qwen4-35b-a3b-mtp --out q4-x2.jsonl --sets x2 --runs 3 \
        --quant q4-quant.json --effort '{"reasoning_effort": "high"}'

- `--sets`: comma separated, default `x2`.
- `--runs`: runs of each task, default 3. Run 1 of every task comes before
  run 2.
- `--max-tokens`: default 32768, the same for every model. Thinking counts
  against it. Sets `s1` and `h` first ran at 16384.
- `--sampling`: JSON added to every request, for example
  `{"temperature": 0.6}`. Without it, no sampling field is sent, and the
  backend row's own sampling applies: `bin/common.sh` for the Qwen and
  Bonsai rows, the row's own `TEMP`, `TOP_P`, `TOP_K` and `MIN_P` for Nano.
  The row records what was sent: `null` for the backend's own.
- `--effort`: JSON added to every request as given: `reasoning_effort`,
  `chat_template_kwargs` (for example `{"enable_thinking": false}`), a
  thinking budget, or any other key the server reads. Without it, nothing
  is sent and the server's default applies.
- `--quant`: the JSON file of `quant`. It is recorded, not sent.
- `--only`: comma separated task ids.

The run writes one JSON line per task run: `id`, `set`, `category`, `kind`,
`rep`, `model`, `sampling`, `effort`, `max_tokens`, `quant`, `score`,
`finish`, `wall_s`, `queue_ms`, `swap_ms`, `wait_ms`, `model_s`,
`reasoning_len` (characters of thinking), `content`, and the server's
`usage` and `timings` as it sent them. llama-server's
`usage.completion_tokens` include the thinking. A request that fails
writes a row with `error`. Rows of older runs also hold copies of some
`usage` and `timings` fields; nothing reads them.

The time fields:

- `wall_s`: seconds from the request to the last token, as the bench
  measures it.
- `queue_ms`, `swap_ms`, `wait_ms`: what the router says the request waited
  for before a backend took it, from its reply headers `X-Router-Queue-Ms`,
  `X-Router-Swap-Ms` and `X-Router-Wait-Ms`. `swap_ms` is the time a model
  swap ran while the request waited. `queue_ms` is the rest of the wait: for
  its model's turn on the card, and for a slot. `wait_ms` is the sum. `null`
  without the router.
- `model_s`: `wall_s` less `wait_ms`. `null` without the router.
- `timings.prompt_ms`, `timings.predicted_ms`: the server's own prompt
  and generate time. Through the router the reply is a second request: the
  router reads the prompt in a request of its own first. So `prompt_ms`
  leaves most of the prompt out, and `model_s` is the better time.

A task run is one model, effort, task and run. Run the same command again
to resume: it skips every task run that has a row without an error, and
retries the rest.

The scorecard:

    python3 tools/quality-bench.py report q4-x2.jsonl q38-x2.jsonl \
        --build rel10-one --settings "router :8090, card turns"

- The report scores every row again by the current rules. A rule fixed
  after a run thus counts for old rows too.
- First, one line per model: `max_tokens`, sampling, effort, quant file,
  size and quant types, as the rows recorded them. Several values are
  joined by `/`.
- Then one line per model, set and category. `--by kind` splits the
  categories.
- `mean %`: the mean score of all task runs.
- `spread pp`: the highest run mean minus the lowest, in percentage points.
  `-` with one run.
- `n`: task runs scored.
- `cut-offs`: task runs that stopped at `max_tokens` (`finish` is `length`).
  They are scored as they are; most score 0.
- `errors`: task runs whose request failed. They are not scored.
- `time s median` and `time s p90`: seconds per task run, from `model_s`:
  the time from the request to the last token, less the router's wait. A
  row without `model_s` (no router, or a run before the router reported its
  wait) counts its `wall_s`, and a `*` marks the group. p90 is the nearest
  rank.
- `out tok median`, `p90`, `max` and `sum`: completion tokens per task run,
  thinking included. `sum` is the total for the set.
- `gen tok/s`: the server's generated tokens over its generation time
  (`timings.predicted_n` / `predicted_ms`), pooled over the group's rows.
  Prompt reading is left out. `-` where no row has the server's timings.
- `draft acc %`: accepted over drafted tokens (`timings.draft_n_accepted` /
  `draft_n`), pooled the same way.
- When a task run has more than one row, the last one counts.

Time per task depends on more than the model: the build, the knobs (draft
depth, context, placement) and the state of the card (a swap to the other
model, other requests in the queue). `--build` and `--settings` put them on
the scorecard. `time s` leaves out the router's wait for a swap or the
queue. It still includes the router's own work for the request: a cache
copied back from disk, a prompt moved to the generating backend. Compare
time only between runs with the same build and knobs.

## Scoring rules

Each task file has a `[scoring]` table. Its `method` picks the rule. Every
score is from 0 to 1.

A tag line such as `ANSWER: 42` is read the same way in every method:

- The tag starts its line. Markup before it (`-`, `*`, `#`, `>`, backticks)
  and around it (`**Answer:**`) does not count, nor does case.
- `*` and backticks around the value do not count.
- A Norwegian tag counts wherever its English tag does: `SVAR` for
  `ANSWER`, `VALGT` for `SELECTED`, `KONFLIKT` for `CONFLICT`, `MANGLER`
  for `MISSING`.

| method | used by | score |
|---|---|---|
| `answer` | math, logic, `longctx` | 1 if the last `ANSWER:` line equals one of `want`. Case, spaces, commas and markup (`` ` ``, `*`, `.`) do not count; a number may end in `s` or `seconds`; a name may end in `()`. |
| `checks` | Python functions, `feature`, `bugfix`, `refactor` | The share of `checks` that hold. Each check is a Python expression, run after the reply's longest Python code block. No code block: 0. |
| `mutants` | `tests` | The share of `mutants` that the reply's tests catch. A mutant replaces the last match of a text in `source`. 0 if no `test...` function runs, or if one fails on the correct code. |
| `review_line` | `review` | 1 if the last `ANSWER:` line is the bug line. A `+` sign, backticks and spacing do not count. |
| `choice` | `tradeoff` | 1 if the last `ANSWER:` line starts with the right letter. |
| `selected` | `backlog` | 1 if the last `SELECTED:` line names exactly the right items. |
| `order` | `backlog` | 1 for the exact order. Else 0.5 times the share of items in the right place. |
| `spec_f1` | `spec` | F1 of the issues found against the planted ones. `CONFLICT: Rx, Ry` names a pair. `MISSING: Rx` names a gap. |
| `stories` | `stories` | 0.2 for the format: at least three story blocks, each with As, Given, When and Then. 0.6 times the share of requirements covered. 0.2 if no Given/When/Then/And line names a term the request rules out. Under 20 words: 0. |
| `notes` | `notes` | 0.5 times the share of `must` items covered, plus 0.5 times the share of rules met: at most `max_words` words, no ticket IDs, no `must_not` term, and (with `bokmal`) written in Bokmål: common Bokmål words are over 12% of the words, with at most one common English word, as the `norwegian` constraint checks. Under 10 words: 0. |
| `constraints` | writing, one `notes` task | The mean of the `constraints` met. Some give a share, such as an acrostic. A reply under `min_words` words scores 0. |

Each `checks` task can give `setup` code, which runs before the reply, and
`source`, the module as given in the prompt. The checks see the original
as `_orig` and the reply's text as `_SRC`. Helpers: `_raises(f, exc)`,
`_msg(f)`, `_eq(got, want)` (a tuple equals a list), `_same(f, g, argsets)`,
`_count_ifs(src)`, `_calls(src, f, callee)` and `_func_lines(src, f)`.

The rules and the answers are fixed before a run. A change to a rule goes in
its own commit, and the report then scores all rows by it.

## The blind judge

The script score checks what a rule can check: a test passes, a line is
named, an item is picked. It cannot rate how good the answer is to read
and use. The judge is a second score for that. It never replaces the
script score: `report` shows it as its own column.

What the judge rates, by the rubric of the task's kind
(`tools/quality-tasks/rubrics/<kind>.md`, fixed before any judging):

- PO/PM kinds (`stories`, `backlog`, `spec`, `notes`, `tradeoff`):
  correct facts, scope discipline (no invented scope), clarity, testable
  acceptance criteria, use to a dev team.
- Code kinds (`feature`, `bugfix`, `refactor`, `tests`, `review`,
  `longctx`): correctness of the reasoning, edge cases, fit to the spec,
  design, readability.
- Every rubric says: "Do not reward length; a shorter answer that covers
  the same is better."

By default the judge sees only the kinds with text to rate: `feature`,
`bugfix`, `refactor`, `tests`, `stories`, `backlog`, `spec`, `notes`,
`tradeoff`. `review` and `longctx` have one exact answer, which the
script already scores; `--kinds` adds them.

### Packets

    python3 tools/quality-bench.py judge-pack q4-x2.jsonl q38-x2.jsonl \
        --set x2 --out judge-x2 --seed 1

- A contestant is one model, effort and run. A row with an error is left
  out. The last row of a task run counts.
- Blinding: the thinking is dropped. A line where the answer names itself
  as a model ("As an AI language model", "I am Qwen") is dropped. Model
  and vendor names (`quality_judge.NAMES`: Qwen, Alibaba, Mistral, Nano,
  Bonsai, NVIDIA and others) become `[model]`. Prose formatting is made
  plain: no heading markers, bold or rules, one bullet sign, no runs of
  blank lines. Code keeps its formatting.
- Each answer gets a random label: A, B, C and on.
- Calibration: each packet also holds two answers that the key marks.
  - The reference: the task's `reference`, a reply that scores 1.0 by
    its rule (a test checks this). A task without one is refused.
  - A planted weak answer, made from the reference by a fixed rule. A
    task with a `source` gets the source unchanged (the task not done).
    `stories` lose every Given/When/Then/And line. Any other kind keeps
    the first half of the reference's lines (of its sentences if it has
    one line); a code block cut open is closed.
- The pairs: every two labels, in both orders (A-B and B-A), shuffled.
  With n answers that is n(n-1) verdicts: 3 runs of 4 models and the 2
  calibration answers give 182.
- `judge-x2/packets/<id>.md`: one packet per task. It holds the task
  prompt, the rubric, the labelled answers, the pairs and the verdict
  format. `judge-x2/key.json`: the label of each contestant, the answer
  lengths, the pairs and the seed. Never give the key to a judge.

### Running the judges

- One fresh subagent per packet, with no other context: not this
  repository, not the scorecard, not other packets.
- Give it only the packet file and this instruction: "Judge the packet in
  FILE. Follow its instructions. Write the verdicts as JSON lines to
  VERDICTS/<id>.jsonl and nothing else."
- One verdict line per pair:
  `{"pair": "A-B", "winner": "A", "reason": "<one sentence>"}`. `winner`
  is a label of the pair or `tie`.

### Scores

    python3 tools/quality-bench.py judge-score judge-x2 judge-x2/verdicts

- Each verdict file must judge every pair of its packet once, with a
  winner from the pair or `tie`. A file that does not is reported and not
  scored. A packet without a file is reported as missing.
- Both orders: a pair is a win only when its two orders name the same
  winner. Else it is a tie. This cancels a judge's preference for the
  first or the second answer.
- Calibration: a packet whose verdicts make the weak answer win against
  the reference is dropped. The output says how many were dropped.
- The key then names the contestants. The calibration answers are left
  out of the scores.
- Per model, effort and run, and per model and effort with runs pooled,
  by category and by kind:
  - win %: (wins + half the ties) / comparisons with other contestants;
  - BT: a Bradley-Terry strength, mean 1 within the group.
- Length bias: the Spearman correlation of each answer's win % in its
  packet with its length, per category. Near 0 is good. A clear positive
  value says the judge rewards length.
- The JSON goes to `judge-x2/judge.json` (or `--out`). Then:

      python3 tools/quality-bench.py report q4-x2.jsonl q38-x2.jsonl --judge judge-x2/judge.json

  adds a `judge %` column (runs pooled) next to `mean %`.

Known biases:

- Length: judges tend to prefer longer answers. The rubric says not to,
  and the length check measures what is left.
- Family style: a judge can prefer the style of its own model family.
  Blinding removes names and plain formatting, not style. Judge with a
  model that is not one of the contestants, and read a judge % gap
  between families with that in mind.
- Position: removed by the both-orders rule.
- The references are short and terse (they were written to score 1.0,
  not to read well). They anchor the calibration only. They are not in
  the scores.

## Code from a reply

Code from a reply runs only in `quality_scorers.run_sandboxed`:

- its own user, network, mount, IPC and PID namespace (`unshare`), so it has
  no network, not even localhost;
- every mount read-only, except a fresh temporary directory, which is also
  its working directory;
- a minimal environment (`PATH`, `HOME`, `TMPDIR`, `LANG`) and `python3 -I`;
- limits: 4 GiB of memory, 64 MiB per file, CPU time;
- a timeout of 30 s per run. The timeout kills the run and every process it
  started.

The bench checks that the sandbox works before it starts. Without user
namespaces it stops, because every code task would score 0.

## The long-context corpus

The `longctx` prompts hold five files of `bin/router/` at commit
`cd765cce09129d6e9b81e66a1e594991caea3eb7`. A frozen copy is in
`tools/quality-tasks/x2/corpus/router-cd765cce.txt`, so a plain checkout
runs these tasks without git. The bench checks the file's SHA-256 against
the task file. Never change the file: a new corpus is a new file.
Set `top` reads a newer corpus, `tools/quality-tasks/top/corpus/router-532a3c8e.txt`.

## Changing the tasks

- Edit or add a TOML file in `tools/quality-tasks/<set>/`. The file name is
  the task id. Ids are unique across sets.
- In a prompt, `{source}` stands for `scoring.source` (stripped) and
  `{corpus}` for the corpus.
- `python3 -m unittest tests.test_quality_bench` checks that every task
  loads, uses a known method, and that every mutant applies.
- Change a task before its runs, never between the runs of one comparison.

## First scorecard

Sets `s1` and `h`, 18 December 2026. These runs used the pilot of this bench
with the same tasks and rules. `report` scores them the same.

- Qwen3.8, Qwen4 and Bonsai ran through the live router, with both models
  of the card in turn. The config of that day ran them on the one build
  (rel10-one). Their `wall s` includes any swap and queue wait.
- Nano ran on a test server with an upstream llama.cpp build, not on the
  router.
- `max_tokens` 16384. The bench sent each model's production sampling:
  temperature 1.0, top_p 0.95, top_k 20, min_p 0.0 for Qwen3.8, Qwen4 and
  Bonsai; 1.0, 1.0, 0 and 0.005 for Nano. No effort setting was sent: each
  server's default applied.
- Set `s1`: one run of each model.
- Set `h`: two runs of Qwen3.8, Qwen4 and Bonsai. Nano: one run of 5 of the
  22 tasks (h01 to h05, math), cut short by its time slot. Its `h` line is
  not comparable.
- Set `x2`: pending. A pilot on Qwen3.8 comes first, then 3 runs per model,
  at `max_tokens` 32768.

The models, read from the GGUF headers with `quant`. These rows predate
`--quant`, so the table is written here, not by `report`. The Qwen4 row
also loads a separate shard with a cut MTP output head, not listed.
`-`: the model has no such group.

| model | max_tokens | effort | quant file | GB | experts | attention | shared_expert | embeddings | mtp |
|---|---:|---|---|---:|---|---|---|---|---|
| qwen3.8-flash-next-mtp | 16384 | none sent | Qwen3.8-Flash-Next-Q8_0-00001-of-00006.gguf + mtp-Qwen3.8-Flash-Next-Q8_0.gguf | 192.4 | Q8_0 | Q8_0 | Q8_0 | Q8_0 | Q8_0 |
| qwen4-35b-a3b-mtp | 16384 | none sent | Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf | 60.0 | Q8_0 | Q8_0 | Q8_0 | Q8_0 | Q8_0 |
| bonsai-2.5-27b-mtp | 16384 | none sent | Ternary-Bonsai-2.5-27B-PTQ1_0-mtp-d2t32k.gguf | 6.3 | - | PTQ1_0 | - | PTQ1_0 | Q4_0 72%, PTQ1_0 28% |
| nano | 16384 | none sent | NemoChonk-Nano-95B-A7B-Preview-BF16-MXFP4-00001-of-00002.gguf + mtp-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf | 63.1 | MXFP4 | BF16 | BF16 | BF16 | MXFP4 66%, BF16 34% |

Per set:

| model | set | all | mean % | spread pp | runs | n | cut-offs | errors | wall s median | wall s p90 | out tok median | out tok p90 | out tok max | out tok sum |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bonsai-2.5-27b-mtp | h | h | 83.3 | 3.0 | 2 | 44 | 6 | 0 | 34.1 | 190.9 | 2864 | 16384 | 16384 | 238492 |
| bonsai-2.5-27b-mtp | s1 | s1 | 85.6 | - | 1 | 40 | 2 | 0 | 17.0 | 185.6 | 1102 | 11857 | 16384 | 147452 |
| nano | h | h | 100.0 | - | 1 | 5 | 0 | 0 | 53.0 | 109.5 | 1086 | 2401 | 2401 | 6051 |
| nano | s1 | s1 | 100.0 | - | 1 | 40 | 0 | 0 | 28.6 | 125.7 | 468 | 2378 | 4321 | 37599 |
| qwen3.8-flash-next-mtp | h | h | 98.1 | 0.8 | 2 | 44 | 0 | 0 | 62.1 | 204.9 | 2192 | 6474 | 9690 | 131280 |
| qwen3.8-flash-next-mtp | s1 | s1 | 99.4 | - | 1 | 40 | 0 | 0 | 19.8 | 345.7 | 456 | 7512 | 12038 | 79822 |
| qwen4-35b-a3b-mtp | h | h | 96.6 | 4.5 | 2 | 44 | 0 | 0 | 15.2 | 43.5 | 1220 | 3916 | 10313 | 77626 |
| qwen4-35b-a3b-mtp | s1 | s1 | 98.1 | - | 1 | 40 | 0 | 0 | 7.7 | 34.0 | 605 | 1768 | 3531 | 35054 |

Per category:

| model | set | category | mean % | spread pp | runs | n | cut-offs | errors | wall s median | wall s p90 | out tok median | out tok p90 | out tok max | out tok sum |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| bonsai-2.5-27b-mtp | h | code | 66.7 | 33.3 | 2 | 12 | 4 | 0 | 97.5 | 194.4 | 6558 | 16384 | 16384 | 101166 |
| bonsai-2.5-27b-mtp | h | math | 90.9 | 18.2 | 2 | 22 | 1 | 0 | 22.8 | 167.2 | 2156 | 10031 | 16384 | 99737 |
| bonsai-2.5-27b-mtp | h | writing | 86.7 | 13.3 | 2 | 10 | 1 | 0 | 20.1 | 110.6 | 1522 | 9914 | 16384 | 37589 |
| bonsai-2.5-27b-mtp | s1 | code | 81.2 | - | 1 | 12 | 2 | 0 | 83.6 | 193.3 | 7192 | 16384 | 16384 | 91221 |
| bonsai-2.5-27b-mtp | s1 | logic | 75.0 | - | 1 | 8 | 0 | 0 | 11.1 | 137.8 | 924 | 12397 | 12397 | 20113 |
| bonsai-2.5-27b-mtp | s1 | math | 100.0 | - | 1 | 12 | 0 | 0 | 7.2 | 22.2 | 642 | 2074 | 2313 | 11146 |
| bonsai-2.5-27b-mtp | s1 | writing | 81.2 | - | 1 | 8 | 0 | 0 | 18.6 | 125.6 | 1650 | 10287 | 10287 | 24972 |
| nano | h | math | 100.0 | - | 1 | 5 | 0 | 0 | 53.0 | 109.5 | 1086 | 2401 | 2401 | 6051 |
| nano | s1 | code | 100.0 | - | 1 | 12 | 0 | 0 | 53.8 | 173.8 | 1128 | 3322 | 4321 | 19564 |
| nano | s1 | logic | 100.0 | - | 1 | 8 | 0 | 0 | 17.6 | 137.1 | 310 | 2378 | 2378 | 6983 |
| nano | s1 | math | 100.0 | - | 1 | 12 | 0 | 0 | 28.0 | 64.7 | 444 | 1106 | 1531 | 7122 |
| nano | s1 | writing | 100.0 | - | 1 | 8 | 0 | 0 | 18.9 | 52.5 | 382 | 1066 | 1066 | 3930 |
| qwen3.8-flash-next-mtp | h | code | 95.8 | 8.3 | 2 | 12 | 0 | 0 | 144.1 | 204.9 | 5519 | 8336 | 9690 | 64718 |
| qwen3.8-flash-next-mtp | h | math | 100.0 | 0.0 | 2 | 22 | 0 | 0 | 67.0 | 242.8 | 2094 | 5435 | 9658 | 61600 |
| qwen3.8-flash-next-mtp | h | writing | 96.7 | 6.7 | 2 | 10 | 0 | 0 | 14.3 | 19.8 | 489 | 697 | 806 | 4962 |
| qwen3.8-flash-next-mtp | s1 | code | 100.0 | - | 1 | 12 | 0 | 0 | 167.9 | 2032.5 | 3956 | 10091 | 12038 | 55304 |
| qwen3.8-flash-next-mtp | s1 | logic | 100.0 | - | 1 | 8 | 0 | 0 | 11.1 | 101.2 | 378 | 3771 | 3771 | 8572 |
| qwen3.8-flash-next-mtp | s1 | math | 100.0 | - | 1 | 12 | 0 | 0 | 21.6 | 345.7 | 453 | 1319 | 2012 | 8928 |
| qwen3.8-flash-next-mtp | s1 | writing | 96.9 | - | 1 | 8 | 0 | 0 | 11.4 | 1023.2 | 272 | 4444 | 4444 | 7018 |
| qwen4-35b-a3b-mtp | h | code | 95.8 | 0.0 | 2 | 12 | 0 | 0 | 17.1 | 39.4 | 1430 | 3147 | 3404 | 19577 |
| qwen4-35b-a3b-mtp | h | math | 95.5 | 9.1 | 2 | 22 | 0 | 0 | 16.5 | 59.9 | 1448 | 5186 | 10313 | 51935 |
| qwen4-35b-a3b-mtp | h | writing | 100.0 | 0.0 | 2 | 10 | 0 | 0 | 8.6 | 19.8 | 544 | 1135 | 1251 | 6114 |
| qwen4-35b-a3b-mtp | s1 | code | 100.0 | - | 1 | 12 | 0 | 0 | 9.0 | 34.0 | 732 | 2866 | 3531 | 13563 |
| qwen4-35b-a3b-mtp | s1 | logic | 100.0 | - | 1 | 8 | 0 | 0 | 5.8 | 35.8 | 462 | 3118 | 3118 | 6570 |
| qwen4-35b-a3b-mtp | s1 | math | 100.0 | - | 1 | 12 | 0 | 0 | 8.2 | 239.8 | 696 | 1755 | 2611 | 11780 |
| qwen4-35b-a3b-mtp | s1 | writing | 90.6 | - | 1 | 8 | 0 | 0 | 4.4 | 13.9 | 290 | 830 | 830 | 3141 |

What it shows:

- Qwen3.8, Qwen4 and Nano are at the ceiling of `s1` and `h`. These sets
  cannot rank them. Set `x2` is for that.
- Bonsai scores 12 to 15 points lower. 8 of its 84 task runs stopped at
  `max_tokens`; 4 of them are `h` code tasks.
- One run of 40 tasks moves a set mean by 2.5 points per task. Differences
  of a few points between the strong models are within that.
- Qwen4 has the lowest median time per task of the router models (7.7 s
  on `s1`, 15.2 s on `h`). Output per task is mixed: Qwen3.8 writes fewer
  tokens on `s1` (median 456 against 605) and more on `h` (2192 against
  1220).
- Some task runs waited for the card. The rows' `timings` give the
  server's own prompt and generate time; `wall s` minus that is the wait.
  Ten task runs waited over 60 s, up to 2825 s (Qwen3.8 `c06`: 3182 s wall,
  357 s on the server). A p90 can be such a wait: Qwen3.8 `s1` math has a
  p90 of 346 s, and its `m01` waited 337 s. Such a p90 does not measure the
  model.
