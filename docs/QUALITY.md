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
| `x2` | 41 | coding (25) and PO/PM work (16), in English and Bokmål | the main set; results pending |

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

    python3 tools/quality-bench.py run --url http://127.0.0.1:8090 \
        --model qwen4-35b-a3b-mtp --out q4-x2.jsonl --sets x2 --runs 3

- `--sets`: comma separated, default `x2`.
- `--runs`: runs of each task, default 3. Run 1 of every task comes before
  run 2.
- `--max-tokens`: default 16384, the same for every model. Thinking counts
  against it.
- `--sampling`: JSON. Without it, the model's production sampling is sent:

  | model | temperature | top_p | top_k | min_p |
  |---|---:|---:|---:|---:|
  | qwen3.8-flash-next-mtp, qwen4-35b-a3b-mtp, bonsai-2.5-27b-mtp | 1.0 | 0.95 | 20 | 0.0 |
  | nano | 1.0 | 1.0 | 0 | 0.005 |

  A model not in the table needs `--sampling`.
- `--only`: comma separated task ids.

The run writes one JSON line per task run: `id`, `set`, `category`, `kind`,
`rep`, `model`, `sampling`, `max_tokens`, `score`, `finish`, `content`,
`reasoning_len`, `usage`, `timings`, `wall_s`. A request that fails writes a
row with `error`. Run the same command again to resume: it skips every task
run that has a row without an error, and retries the rest.

The scorecard:

    python3 tools/quality-bench.py report q4-x2.jsonl q38-x2.jsonl \
        --build rel10-one --settings "max_tokens 16384, production sampling"

- The report scores every row again by the current rules. A rule fixed
  after a run thus counts for old rows too.
- One line per model, set and category. `--by kind` splits the categories.
- `mean %`: the mean score of all task runs.
- `spread pp`: the highest run mean minus the lowest, in percentage points.
  `-` with one run.
- `n`: task runs scored.
- `cut-offs`: task runs that stopped at `max_tokens` (`finish` is `length`).
  They are scored as they are; most score 0.
- `errors`: task runs whose request failed. They are not scored.
- When a task run has more than one row, the last one counts.

## Scoring rules

Each task file has a `[scoring]` table. Its `method` picks the rule. Every
score is from 0 to 1.

| method | used by | score |
|---|---|---|
| `answer` | math, logic, `longctx` | 1 if the last `ANSWER:` line equals one of `want`. Case, spaces, commas and markup (`` ` ``, `*`, `.`) do not count; a number may end in `s` or `seconds`; a name may end in `()`. |
| `checks` | Python functions, `feature`, `bugfix`, `refactor` | The share of `checks` that hold. Each check is a Python expression, run after the reply's longest Python code block. No code block: 0. |
| `mutants` | `tests` | The share of `mutants` that the reply's tests catch. A mutant replaces the last match of a text in `source`. 0 if no `test...` function runs, or if one fails on the correct code. |
| `review_line` | `review` | 1 if the last `ANSWER:` line is the bug line. A `+` sign, backticks and spacing do not count. |
| `choice` | `tradeoff` | 1 if the last `ANSWER:` or `SVAR:` line starts with the right letter. |
| `selected` | `backlog` | 1 if the last `SELECTED:` or `VALGT:` line names exactly the right items. |
| `order` | `backlog` | 1 for the exact order. Else 0.5 times the share of items in the right place. |
| `spec_f1` | `spec` | F1 of the issues found against the planted ones. `CONFLICT: Rx, Ry` (or `KONFLIKT`) names a pair. `MISSING: Rx` (or `MANGLER`) names a gap. |
| `stories` | `stories` | 0.2 for the format: at least three story blocks, each with As, Given, When and Then. 0.6 times the share of requirements covered. 0.2 if no Given/When/Then/And line names a term the request rules out. Under 20 words: 0. |
| `notes` | `notes` | 0.5 times the share of `must` items covered, plus 0.5 times the share of rules met: at most `max_words` words, no ticket IDs, no `must_not` term, and (with `bokmal`) written in Bokmål. Under 10 words: 0. |
| `constraints` | writing, one `notes` task | The mean of the `constraints` met. Some give a share, such as an acrostic. A reply under `min_words` words scores 0. |

Each `checks` task can give `setup` code, which runs before the reply, and
`source`, the module as given in the prompt. The checks see the original
as `_orig` and the reply's text as `_SRC`. Helpers: `_raises(f, exc)`,
`_msg(f)`, `_eq(got, want)` (a tuple equals a list), `_same(f, g, argsets)`,
`_count_ifs(src)`, `_calls(src, f, callee)` and `_func_lines(src, f)`.

The rules and the answers are fixed before a run. A change to a rule goes in
its own commit, and the report then scores all rows by it.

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
`cd765cce09129d6e9b81e66a1e594991caea3eb7`. The bench reads them from git
and checks their SHA-256 against the task file, so the repository does not
store a copy. A clone without that commit cannot run these tasks: fetch it
first with `git fetch origin cd765cce09129d6e9b81e66a1e594991caea3eb7`.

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

- Qwen3.8, Qwen4 and Bonsai ran on the live router. The config of that day
  ran them on the one build (rel10-one).
- Nano ran on a test server with an upstream llama.cpp build, not on the
  router.
- Settings: `max_tokens` 16384, production sampling (table above).
- Set `s1`: one run of each model.
- Set `h`: two runs of Qwen3.8, Qwen4 and Bonsai. Nano: one run of 5 of the
  22 tasks (h01 to h05, math), cut short by its time slot. Its `h` line is
  not comparable.
- Set `x2`: pending. A pilot on Qwen3.8 comes first, then 3 runs per model.

Per set:

| model | set | mean % | spread pp | runs | n | cut-offs |
|---|---|---:|---:|---:|---:|---:|
| qwen3.8-flash-next-mtp | s1 | 99.4 | - | 1 | 40 | 0 |
| qwen4-35b-a3b-mtp | s1 | 98.1 | - | 1 | 40 | 0 |
| bonsai-2.5-27b-mtp | s1 | 85.6 | - | 1 | 40 | 2 |
| nano | s1 | 100.0 | - | 1 | 40 | 0 |
| qwen3.8-flash-next-mtp | h | 98.1 | 0.8 | 2 | 44 | 0 |
| qwen4-35b-a3b-mtp | h | 96.6 | 4.5 | 2 | 44 | 0 |
| bonsai-2.5-27b-mtp | h | 83.3 | 3.0 | 2 | 44 | 6 |
| nano | h | 100.0 | - | 1 | 5 | 0 |

Per category (`report` output):

| model | set | category | mean % | spread pp | runs | n | cut-offs | errors |
|---|---|---|---:|---:|---:|---:|---:|---:|
| bonsai-2.5-27b-mtp | h | code | 66.7 | 33.3 | 2 | 12 | 4 | 0 |
| bonsai-2.5-27b-mtp | h | math | 90.9 | 18.2 | 2 | 22 | 1 | 0 |
| bonsai-2.5-27b-mtp | h | writing | 86.7 | 13.3 | 2 | 10 | 1 | 0 |
| bonsai-2.5-27b-mtp | s1 | code | 81.2 | - | 1 | 12 | 2 | 0 |
| bonsai-2.5-27b-mtp | s1 | logic | 75.0 | - | 1 | 8 | 0 | 0 |
| bonsai-2.5-27b-mtp | s1 | math | 100.0 | - | 1 | 12 | 0 | 0 |
| bonsai-2.5-27b-mtp | s1 | writing | 81.2 | - | 1 | 8 | 0 | 0 |
| nano | h | math | 100.0 | - | 1 | 5 | 0 | 0 |
| nano | s1 | code | 100.0 | - | 1 | 12 | 0 | 0 |
| nano | s1 | logic | 100.0 | - | 1 | 8 | 0 | 0 |
| nano | s1 | math | 100.0 | - | 1 | 12 | 0 | 0 |
| nano | s1 | writing | 100.0 | - | 1 | 8 | 0 | 0 |
| qwen3.8-flash-next-mtp | h | code | 95.8 | 8.3 | 2 | 12 | 0 | 0 |
| qwen3.8-flash-next-mtp | h | math | 100.0 | 0.0 | 2 | 22 | 0 | 0 |
| qwen3.8-flash-next-mtp | h | writing | 96.7 | 6.7 | 2 | 10 | 0 | 0 |
| qwen3.8-flash-next-mtp | s1 | code | 100.0 | - | 1 | 12 | 0 | 0 |
| qwen3.8-flash-next-mtp | s1 | logic | 100.0 | - | 1 | 8 | 0 | 0 |
| qwen3.8-flash-next-mtp | s1 | math | 100.0 | - | 1 | 12 | 0 | 0 |
| qwen3.8-flash-next-mtp | s1 | writing | 96.9 | - | 1 | 8 | 0 | 0 |
| qwen4-35b-a3b-mtp | h | code | 95.8 | 0.0 | 2 | 12 | 0 | 0 |
| qwen4-35b-a3b-mtp | h | math | 95.5 | 9.1 | 2 | 22 | 0 | 0 |
| qwen4-35b-a3b-mtp | h | writing | 100.0 | 0.0 | 2 | 10 | 0 | 0 |
| qwen4-35b-a3b-mtp | s1 | code | 100.0 | - | 1 | 12 | 0 | 0 |
| qwen4-35b-a3b-mtp | s1 | logic | 100.0 | - | 1 | 8 | 0 | 0 |
| qwen4-35b-a3b-mtp | s1 | math | 100.0 | - | 1 | 12 | 0 | 0 |
| qwen4-35b-a3b-mtp | s1 | writing | 90.6 | - | 1 | 8 | 0 | 0 |

What it shows:

- Qwen3.8, Qwen4 and Nano are at the ceiling of `s1` and `h`. These sets
  cannot rank them. Set `x2` is for that.
- Bonsai scores 12 to 15 points lower. 8 of its 84 task runs stopped at
  `max_tokens`; 4 of them are `h` code tasks.
- One run of 40 tasks moves a set mean by 2.5 points per task. Differences
  of a few points between the strong models are within that.
