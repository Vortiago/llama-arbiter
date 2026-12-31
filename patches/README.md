# Patches to llama.cpp

Two sets of patches change llama.cpp for this router. Both are made against
ggml-org master `28c8a81a9` (18 Dec 2026, `b13464`), the commit that
`llama-ref` names. "Moved to 28c8a81a9" below says what the move changed.
The series on `e14727229` is in git history at `a9904da`, the series on
`94c8dd337` at `e2136b9`, the series on `dd3417bdc` at `22d206c`, the
series on `ee4671584` at `eb04539`, and the series on `8e1642198` at
`44ed6ca`.

- The server patches in this directory change `llama-server`. One of them
  is required.
- The speed patches in `cpu/` make Qwen3.8-Flash-Next faster on the CPU
  backend; from `core/0019` on, some change the scheduler and the CUDA backend. None of them is required. `cpu/core/` and every
  set in `cpu/optional/` apply by default. `CPU_OPTIONAL` names fewer sets,
  or none when it is empty.

`tools/get-llama.sh` checks out that commit and applies the server patches in
name order. It then applies `cpu/core/` in number order, and then the optional
sets in name order. To apply one server patch by hand, run
`git apply <name>.patch` from inside that checkout. A CPU patch applies only on
top of the one before it, and an optional set applies only on top of core.

## The server patches

Each server patch is a separate change, so that each one can be read on its
own and offered upstream on its own. Each applies to `28c8a81a9` on its own.

One of them is required: the router does not work without
`slots-report-the-prompt-size`. It also needs two features that were patches
here and are upstream now: checkpoints in a slot file (#26004) and `id_slot`
on `/v1/messages` (#28554).

### slot-state-carries-checkpoints.patch, removed

Upstream #26004 writes the context checkpoints into a slot file, after an
`SCKP` marker, and counts them in `n_bytes`. This patch wrote them after
`QCKP`. A rel7 slot file therefore restores on rel8 without its checkpoints:
upstream ignores the `QCKP` block. To read the patch, run
`git show 44ed6ca:patches/slot-state-carries-checkpoints.patch`.

### slots-report-the-prompt-size.patch

**Required.**

`/slots` reported `n_prompt_tokens` as what the slot holds *now*. That number
grows while the prompt is read, and it grows again with every token generated.
Nothing outside the server could say how much was left to read. Subtracting the
cached and processed counters measures what is done, not what remains.

Watched on one slot over 40 seconds, on the same task throughout:

    n_prompt=117317  cache=114301  processed=2560
    n_prompt=117753  cache=114301  processed=3016

The patch adds `n_prompt_tokens_total`. That is the task's own prompt size, and
it does not move. `n_prompt_tokens` keeps its existing meaning.

### anthropic-pass-id-slot.patch, removed

Upstream #28554 passes `id_slot` through the anthropic endpoint. To read the
patch, run `git show 44ed6ca:patches/anthropic-pass-id-slot.patch`.

### moe-sum-where-the-experts-run.patch

Not required. It speeds up a backend that keeps its experts in RAM and the
rest on a card.

The weighting of the expert outputs by the router and their sum have no
weight, so the scheduler places them by their neighbours, and its
expand-gpu-up pass put them on the card. Every layer then copied all the
used experts' rows over PCIe: at 512 tokens and 10 experts, 50 MB, where
the sum is 5 MB. The patch puts them on the backend that runs the experts'
matmul. A backend with its experts on the card, or op offload of a large
batch, keeps them there.

Measured with an RTX A4000 on PCIe gen3 x8, experts in RAM and op offload
off, three alternating rounds: prompt 8.38 / 8.39 / 8.47 ms a token
against 7.48 / 7.55 / 7.51 (+10.7%); a 4-token verify step 134.5 to 131.6
ms, within noise. Over 20 chunks the outputs moved by mean KLD 0.045
against the unpatched GPU run, less than a CPU-only run of the same model
(0.047): the size of any change of summation order on this model. PPL
ratio 0.998 ± 0.005.

`weight_op_backend` repeats the rule of pass 1 of
`ggml_backend_sched_split_graph`. If upstream changes that rule, this
copy must follow it.

### sched-reserve-keeps-the-scheduler.patch, removed

Upstream #32009 re-reserves on the existing scheduler. Core 0042 of the
rel7 series, which kept the previous graph result on a re-reserve, is gone
too: upstream #32089 does it. To read the patch, run
`git show 44ed6ca:patches/sched-reserve-keeps-the-scheduler.patch`.

### slot-state-carries-the-draft-kv.patch, removed

Upstream #30574 saves and restores the draft context's state with the slot,
and #30141 keeps the MTP hidden state. To read the patch, run
`git show 44ed6ca:patches/slot-state-carries-the-draft-kv.patch`.

### anthropic-apply-template.patch

`/apply-template` reads openai-shaped messages only. A `/v1/messages` client
that writes `tool_use` and `tool_result` blocks got `unsupported
content[].type`. It had no way to ask what its prompt renders to.

The patch adds `/v1/messages/apply-template`. It is built the way
`/v1/messages/count_tokens` is already built: one handler takes the response
type, converts the body, then applies the template. `/apply-template` is
unchanged.

Verified against a running server. The rendered prefix tokenizes to the same
count that the real call reports, so a prompt prefilled from it is a true
prefix.

### mtp-fit-ctx-other.patch, removed

This patch gave the memory-fit pass a `ctx_other`, so that the pass could
measure a draft model that reads `token_embd` from the target model. It does
not apply to master `8e1642198`, and this model no longer needs it. The
`qwen4exp` graph creates its own `token_embd`, and the ggml-org MTP draft
carries one. The patch is therefore gone from this directory. To read it, run
`git show 37dc46b:patches/mtp-fit-ctx-other.patch`.

### grammar-probs.patch

Not required. `/v1/systemone` uses it, and answers without it less exactly.

A grammar decides what is written. It does not decide what is reported, and
neither existing readout gives the distribution over the answers a grammar
constrained the model to. Before the sampler the probabilities cover the whole
vocabulary and the grammar is not in them, so a caller picks an `n_probs` big
enough to catch its own answers and renormalises by hand. When the model
wanted to write something else, the answers are not in the top n at all. After
the sampling chain the grammar and the sampler have already chosen: one token,
at 1.0, and on the OpenAI chat route nothing at all.

`grammar_probs` reports every token the grammar allows, scaled to sum to one.
A classification allows a handful, so they all fit and `n_probs` does not
enter into it.

`grammar_mass` goes with them: what those tokens held of the distribution
before the scaling. It tells an answer from a letter the grammar forced out of
a model that was going to write something else, which the scaled numbers alone
cannot. Measured on Qwen3-0.6B, one prompt, changing only the chat template's
thinking flag:

| | wrote | `grammar_mass` |
|---|---|---|
| `enable_thinking: true` | A | 0.000000 |
| `enable_thinking: false` | A | 0.999618 |

Both wrote the same letter, and both distributions looked like answers.

The readout also moves above `common_sampler_accept`. Accepting advances the
grammar past the token just chosen, so applying the grammar after it asks what
may follow the answer: for a one-token grammar, end of string. Only counters
sit between the two. Three gates on `n_probs` had to learn about a request that
asks for none: the call to `populate_token_probs`, and the partial and final
result builders.

`tests/live/` covers it. Without the patch the router falls back to the older
readout: llama.cpp ignores a field it does not know.

### anthropic-reports-generation.patch

Not required. Without it a `/v1/messages` turn still reports its generation
numbers, but not how much of the reply was thinking.

Upstream puts the `timings` object of the OpenAI route on the final
`message_delta` event of a stream and on a reply that does not stream, and
`core/0043` adds the step timings to it. The patch adds two fields that no
route reports:

- `usage.output_tokens_details.thinking_tokens` counts the emitted tokens
  between the thinking tags. The rest of `output_tokens` is the answer and the
  tags. With a budget it can be more than the budget: after the budget, the
  sampler lets a thought finish its last UTF-8 character.
- `timings.reasoning_budget_hit` is true when the reasoning budget sampler
  forced a token in this reply.

The server counts the thinking tokens in `process_token`, which every emitted
token passes once. A rejected draft token never gets there. A budget sampler
with no budget follows the tags, outside every sampler chain, so it cannot
change a sampled token. The other choice was a budget sampler always on in the
chain. `common_sampler_init` turns backend sampling off for a chain that holds
one, so that choice would change how every request samples.

Verified on `ee4671584` with the server patches and core, on a tiny random
model with the Qwen3.5 vocabulary and the Qwen3.5 chat template, through the
real server binary on a bench port. Each request asks for 48 tokens:

| request | `output_tokens` | `thinking_tokens` | `reasoning_budget_hit` |
|---|---|---|---|
| no budget, reply and stream | 48 | 48 (no end tag) | false |
| `budget_tokens: 8`, reply and stream | 48 | 8, or 9 (see below) | true |

With the same model as a draft model, which drafted 132 to 134 tokens for
each request and had all but one rejected, the counts are 48 and 8 with the
same flags. Of 80 budget 8 streams with the server trace on, 79 counted 8 and
one counted 9. The trace of that one says `budget exhausted, waiting for
UTF-8 completion`: its eighth thinking token ended inside a UTF-8 character,
and the sampler let the ninth finish it. The router removes `timings` before
the client sees an event.

The patch applies to `dd3417bdc` as it is. The gate below ran with it.

## The CPU speed patches

The patches come in two tiers. On `94c8dd337` they were branch `rel/9.1` in
`llama.cpp-rel91`, which holds core, I1 and Q1. They began as the CPU stack
`perf/stack4`; later patches added the GPU layout's scheduler and CUDA
changes. The measurements in the table are from the base each patch was made
on, not from rel8; `docs/GPU-FOLLOWUPS.md` has rel8's own A/B.

- **Core**, in `cpu/core/`, is 102 patches. It applies by default. Every
  change in it gives the same bits as the base, except U4, core/0064 and
  some of core/0065 to 0102. The last column of the table says which.
  U4 changes the order in which batch-1 decode attention sums, so its output
  is numerically close, not the same. core/0064 changes no op, but the
  server now ends a prompt batch at some user turns of a Nano prompt, so
  the batch bounds of such a prompt read change. core/0049 changes only
  which tokens the draft proposes after an image; the target checks each
  one, so the output is the same. The QSA row lists (#33007) were core/0049 on `94c8dd337`; upstream
  has them now.
- **Optional**, in `cpu/optional/<name>/`, is one directory for each change
  that moves the model's output a little: I1 and Q1. Each set is made on top
  of core alone. The sets apply in any combination, always in name order.
- **P1**, in `cpu/optional/P1/`, adds CUDA support for the PTQ1_0 format that
  Bonsai 2.5's smallest files use. The format and its CPU side are upstream
  (#29672). 0001 is upstream PR #29676 (CUDA) as of 14 Dec 2026; drop it when
  it is merged. 0002 is our fix
  for it: its PTQ1_0 mat-vec ran only the first matrix of our mmvq multi
  groups (core), so MTP drafts were 3.6% accepted and logits went NaN.
  test-backend-ops MUL_MAT_MULTI covers it: 9 cases fail without 0002.
  It changes nothing for other types. 0003 reads `d2t` (upstream #29143)
  from a GGUF that holds the whole model, not only from an MTP-only file, so
  `tools/gguf-add-d2t.py` can cut Bonsai's draft head to the 32k most used
  tokens. The draft step reads 35 MB of head in place of 278 MB: 5.1 to
  3.5 ms a step, +4-6% tok/s, the same greedy replies. 0004 adds
  test-backend-ops perf cases at Bonsai's matrix shapes.
  0005-0019 make Bonsai's MTP verify step (4 columns) faster:
  - 0006 extends upstream #34348, which the pin has: MMVF for F32 matrices
    that MMF can not tile, up to 8 columns (ssm_alpha/ssm_beta: 9.8 to
    6.9 us). It is not bit-exact against cuBLAS.
  - 0008 folds the Hadamard sign multiply into the FWHT launch. 0009 runs
    two MMVF products of one activation (ssm_alpha and ssm_beta) as one
    launch. 0011 fuses gate + up + SwiGLU at 2-4 columns, not only at 1.
    0014 lets the signed FWHT also write the q8_1 input of its PTQ1_0
    mat-vecs. These four are bit-identical.
  - 0005, 0007, 0010, 0012 and 0013 are test-backend-ops cases for them.
  - 0017 is upstream PR #34808 (open, author Chris Swenor): the GDN gated
    norm and its SiLU gate in one launch; 0015-0016 hold its test cases and
    the Bonsai cases. Drop 0015-0017 when the pin has it. 0018 folds the
    PTQ1_0 sub-block sums without int-to-float conversions. 0019 splits the
    K=17408 FFN-down mat-vec into waves at 4 and 8 columns (92.8 to 73.8 us
    at 4). All three are bit-identical.
    0015-0019 together: 29.8 to 28.9 ms a step at draft count 3.
  Together, end to end at 129k context: 31.3 to 29.8 ms a step, gen-bench
  72.8/75.1 to 77.6/80.5 tok/s (temp 0/1), depth 4k/32k 73.9/62.5 to
  77.3/64.3 tok/s (run/exp/bonsai-opt/e2e), and with 0015-0019
  80.4/84.3 and 79.9/66.2. These figures are from `94c8dd337`, where the
  set had two more patches (upstream #34348 and #34046, both in the pin
  now) and 0006-0019 were 0007 and 0009-0021.
  0020-0024 (batch7) fuse more of the verify step. 0020 holds their
  test-backend-ops cases. 0021 runs a group of PTQ1_0 mat-vecs on one
  activation as one launch, also across a reshape. 0022 runs RMS_NORM, MUL
  and the signed Hadamard transform as one launch. 0023 runs the GET_ROWS
  of one index vector (the GDN replay gathers) as one launch. 0024 runs
  the grouped-head permute CONT and the signed Hadamard transform as one
  launch. All keep the sum order. Measured on `94c8dd337` in two runs in
  reverse order: 25.45 to 25.2 ms a step at draft count 2, gen-bench
  81.4/86.5 to 82.1/87.1, depth 4k/32k 85.6/71.1 to 86.5/71.8 tok/s, the
  same temp-0 replies (run/exp/bonsai-opt/e2e/batch7-r*). 0023 and the
  grouping rule of 0021 also run for Q8_0 models.
  Since 17 Dec 2026 the test machine builds one tree, `CPU_OPTIONAL="I1 P1 Q1"`, for
  every model. Since 23 Dec 2026 `get-llama.sh` applies all three sets by
  default.

To build without P1, run:

    CPU_OPTIONAL="I1 Q1" tools/get-llama.sh

On `28c8a81a9` the server patches and core give tree
`afbe7b4055c038a27cb3386c2a78cdeca2a27bb5`; with I1 and Q1,
`eb062a4619596c27b4e019b60309388bc9ed6a19`; with I1, P1 and Q1,
`39a0bec4a799449b7bb3d2fd5e302b5ebb721446`.

The series before `core/0065`, at `5a02a2b` in git history, gives
`39437596` for core, `5c7315fd` with I1 and Q1, and `d8ecfc61` with I1, P1
and Q1, the tree of branch `nano-delim` (`04e3778f1`). I1 of today does not
apply to it, because it needs core/0066.
In that series, without `core/0063` and `0064`, I1 P1 Q1 gives
`433f1aa0`, the tree of `nano-core59` (`d373f3cf4`). Without `core/0059` to
`0064`, it gives `ad2993fa`, the tree of Nano's build `exp-nano-rsr` (branch
`nano-rsr`, `220115f5a`). Without `core/0053` to `0064`, it gives `ff41f608`. On `e14727229`, the test machine's one
build (core, I1, P1 0001-0024 and Q1) gave
`3f1fcc5abeea6bd3abcf6c9c90522b0a06d846ea`. To get the branch back for
`tools/export-cpu-patches.sh`, check out `28c8a81a9`, `git apply` the server
patches and commit them as one base commit (`export-cpu-patches.sh` takes
that commit as its base; the server patches are plain diffs, so `git am`
rejects them), then `git am` `cpu/core/` and the optional sets in name
order. On `94c8dd337`, core, I1 and Q1 on the server patches without
`anthropic-reports-generation` gave the tree of `rel/9.1` exactly.
`tools/README.md` says how `get-llama.sh` finds a patch already applied, and
how to write `cpu/` again from a branch with `tools/export-cpu-patches.sh`.

The patches change the CPU backend and its tests, with two exceptions in
`ggml.c`, which every backend shares. U4's 0010 aligns a host buffer of 4 MiB
or more to 2 MiB and asks Linux for transparent huge pages. Q1 adds a top-k
hint to `ggml_argsort_top_k`. The CUDA argsort reads only the sort order, so it
ignores the hint.

The sections from here to "What each one does" give each patch the number
it had on its own pin.

### Dropped in rel8

Upstream has these now, so rel8 uses upstream's version. Numbers are rel7's.

- `core/0005` (I4B, GDN snapshots written into the cache): upstream's GDN
  replay (#31669) replaces the snapshots.
- `core/0007` (W1, CPU `concat`): upstream #31179.
- `core/0022`, host-to-card half: upstream `fast_async_host_input` (#30685).
- `core/0042` (keep the graph result on a re-reserve): upstream #32089.
- `core/0043` (CPU split as a host function): replaced by 0044 already;
  ported as one commit.
- `core/0047`, `0052` (CUDA radix top-k): upstream's radix top-k.

### Dropped on dd3417bdc

The move from `ee4671584` to `dd3417bdc` dropped one patch, and the core
numbers from 0022 on moved down by one.

- `core/0022` of `ee4671584` (CUDA `concat` of a non-contiguous source, one
  thread per element): upstream #33389 does the same for a row of up to 128
  elements, the size of the DeltaNet conv-state row at decode.

Five patches needed a port. Each one conflicted with an upstream change beside
it, not with its own logic:

- `core/0016`, `0017`, `0018` and `0049`: both sides added lines in the same
  place, and the port keeps both.
- `core/0042` (`GGML_OP_STATS`): upstream's MoE cache can now upload an
  expert range itself. The counters count only the range that the plain copy
  uploads.

`core/0050` (DFlash fills the draft cache up to the target's position) was
`core/0051` on `ee4671584`. Upstream has no change to `common/speculative.cpp`
between the two pins, so it applies as it is.

### Moved to 28c8a81a9

The move from `e14727229` to `28c8a81a9` (64 upstream commits) picks up
upstream #35028 (Mistral NemoChonk Nano and Flash), #34462 (the NextN hidden
state width apart from `n_embd_out`), #35001 (merged `qkv_gate` and
`ssm_beta_alpha` for qwen35moe) and #34318 (`--moe-cache-fit`).

- The five server patches apply as they are, each on its own.
- No patch is dropped. Upstream merged neither #29676 (`optional/P1/0001`)
  nor #34808 (`optional/P1/0015` to `0017`).
- Every other patch has the same `git patch-id --stable` as on
  `e14727229`. Only line numbers and index lines changed. Two patches
  changed:
  - `optional/P1/0001`: new code. Upstream #33019 reads the gate of a
    small-K MMVQ in a loop of its own after the main loop. The gate dot of
    the PTQ1_0 branch now runs only for `has_fusion && !small_k`, as
    upstream's generic loop does. Without that guard the gate is added
    twice.
  - `optional/P1/0017`: context only. Upstream #34896 added
    `[[maybe_unused]]` to a context line in `norm.cu`.
- #35001 changes the graph of qwen35moe only, and only for a GGUF that
  holds the merged tensors. No model on the test machine is qwen35moe: Qwen3.8 and
  Qwen4 are qwen4exp, Bonsai is qwen35. Upstream changed no graph op of
  qwen4exp or qwen35 between the two pins, so the P1 fusions see the
  same graph.
- `tools/export-cpu-patches.sh` wrote `cpu/` with
  `-o 'I1=sigmoid|dsv4_hc_pre' -o 'P1=PTQ1_0|Bonsai|d2t|MMVF|Hadamard|gated norm|MUL_MAT_CHAIN|GET_ROWS of one index vector'
  -o 'Q1=top-k|argsort'` and checked every combination of the optional
  sets. P1/0001 and P1/0017 have their upstream authors in their `From:`
  lines, set by hand.
- `core/0053` to `0058` are new. They came with Nano (`gpu_nano`, arch
  nemochonk) on its own build, `exp-nano-rsr`. Each is a test written
  first and seen failing, then its fix. All three fixes go in core: none
  changes the output of a model that does not use it.
  - 0053, 0054: the repacked MUL_MAT_ID experts split by NUMA node. Only
    a CPU repack buffer with `--numa distribute` on two or more nodes
    runs the new code. The Qwen and Bonsai rows read their experts from
    the mapped files, so they do not.
  - 0055, 0057: draft rollback (rs replay) for nemochonk. A token runs
    `ssm_householder_count` GDN steps there. Every other model has one
    step a token, and its graph and buffers are the same as before.
  - 0056, 0058: the CPU sampler leaves out the -inf logits that the
    backend samplers left. Such a token has probability 0, so the pick
    is the same. It only makes a chain without top-k cheaper.
- `get-llama.sh BUILD=0` with `CPU_OPTIONAL="I1 P1 Q1"` on a fresh clone
  gives the tree of `exp-nano-rsr`: `git diff --stat` between the two
  trees is empty.
- `core/0059` to `0062` are new (22 Dec 2026). They make the repacked
  MXFP4 MUL_MAT_ID faster, for Nano's experts. 0059 is the test. The
  outputs are the same bits as before, so all four go in core.
  - 0060: the 8x8 gemv (Q4_0, IQ4_NL and MXFP4 repacks) prefetches 4 KiB
    ahead. The rows of a thread are one run of memory, and the hardware
    prefetcher stops at each 4 KiB page.
  - 0061: the MXFP4 gemv reads its E8M0 scales by vector, with the same
    bits as the table.
  - 0062: MUL_MAT_ID reads a repacked MXFP4 expert's rows once for up to 4
    tokens (MTP verify, prompt reads), with the same operations in the same
    order for each token.
- `tools/export-cpu-patches.sh` wrote `cpu/` again from `nano-core59`
  (`nano-rsr` plus these four commits) with the same `-o` patterns. In the
  optional sets only the first line of each patch and one hunk offset
  changed. The `From:` lines of P1/0001 and P1/0017 and the note in P1/0001
  were set by hand again.
- `get-llama.sh BUILD=0` with `CPU_OPTIONAL="I1 P1 Q1"` on a checkout of
  `28c8a81a9` gives `433f1aa0`, the tree of `nano-core59`.
- `core/0063` and `0064` are new (22 Dec 2026). The Ministral 3 parser
  (Ministral 3, NemoChonk) now sets message delimiters: `[INST]` for a user
  turn, `[TOOL_RESULTS]` for a tool result and `[SYSTEM_PROMPT]` for the
  system turn, as the other parsers name their turns. 0063 is the test.
  - Without them the server found no user turn in a Nano prompt. A recurrent
    model then had checkpoints only at the start of a prompt and near its
    end. When a next prompt dropped more than n_batch tokens of the tail,
    Nano read the whole prompt again from the start checkpoint. An agent
    client that adds about 700 tokens to the last user turn for a side
    request, and drops them on the next turn, did this each turn: one
    conversation read 164k to 199k tokens again a turn.
  - With them the server places checkpoints at user turns: the last one, and
    others at least `--checkpoint-min-step` apart. It ends a prompt batch at
    each such turn, so the batch bounds of a prompt read change. No op
    changes.
  - Upstream has no PR or issue for this (checked 22 Dec 2026). Drop the
    pair when upstream's Ministral 3 parser sets the delimiters.
- `tools/export-cpu-patches.sh` wrote `cpu/` again from `nano-delim`
  (`nano-core59` plus these two commits) with the same `-o` patterns. In the
  optional sets only the first line of each patch changed. The `From:` lines
  of P1/0001 and P1/0017 and the note in P1/0001 were set by hand again.
- `git am` of core, I1, P1 and Q1 on the base commit (`28c8a81a9` plus the
  server patches) gives `d8ecfc61`, the tree of `nano-delim`.

- `core/0065` to `0102` are new (23 Dec 2026). The table below has a row for
  each of them.
  - They are one line of commits: core first, then I1, P1 and Q1. The
    optional sets are therefore made again on the new core. I1/0001 uses the
    row function that core/0066 adds. P1/0023 holds the part of the
    core/0091 test that needs P1.
  - `core/0074` to `0078` and `0088` have their upstream authors in their
    `From:` lines, set by hand, as P1/0001 and P1/0017 have. An export writes the
    author of this repository there.
  - `core/0074` (#35314) and `0075` (#34386) are merged upstream after our
    pin. Drop both when the pin moves.
  - An earlier form of core/0099 was wrong: the allocator can give the down
    rows the memory of the gate and up rows, and a thread wrote over rows
    that another thread still read. The patch here keeps them apart, and
    `test-cpu-moe-ffn` has the case (111 cases failed before).
- `get-llama.sh BUILD=0` on a fresh clone gives the trees above, with
  `CPU_OPTIONAL="I1 P1 Q1"` and without a set.

### Moved to e14727229

The move from `94c8dd337` to `e14727229` picks up upstream #33695 (DFlash2 for
Qwen4-35B-A3B), #34202 (a draft context shares the target's compute
buffers), #34164 (PLE conv) and #34789 (Metal FA `kv_rows` gather).

- The five server patches apply as they are.
- `core/0049` of `94c8dd337` (QSA through K/V row lists) is dropped: upstream
  #33007 merged it, as the internal custom op `ggml_internal_top_k_rows` in
  place of `GGML_OP_TOP_K_ROWS`. `core/0050` to `0052` are now `0049` to
  `0051`.
- Upstream #34725 split `ggml-cuda/common.cuh`. The hunks of `core/0019`,
  `0037`, `0038`, `0039` and `0042` for the CUDA context now go to
  `common-context.cuh`, and the MMVQ fusion arguments of `core/0023` to
  `mm.cuh`.
- Ports where the intent needed new code, not only new context:
  - `core/0007`, `optional/I1/0002`: #34062 made `dsv4_hc_post` and
    `dsv4_hc_pre` templates over F32 and BF16. The row walk and the SIMD
    gated path run for F32 only; BF16 keeps upstream's scalar loop.
  - `core/0012`: #33664 lets the tiled flash attention path take quantized
    and mixed K/V. The sparse prefill kernel packs K and V both as F16 or
    both as F32, so its gate and the plan's work buffer now ask for that
    (`ggml_fa_sparse_kv_types_ok` in `common.h`); the rest stay on the tiled
    path. Without it, 2 of upstream's sparse-mask cases (#28098: Q8_0 and
    F8_E4M3 K/V, `n_kv_max` 512, 64 rows) failed on the CPU with NaN and
    garbage; unpatched `e14727229` passes them because its CPU ignores the
    hint. Two new cases (F16 K with Q8_0 or F32 V) test the same-type half.
  - `core/0020`, `0039`: #33256 gives each split its own host weight copy.
    `copy_input` takes the input's index, and the late-split check reads
    `inputs[i].tensor`, `split_input_requires_copy` and `split_input_copy`.
  - `core/0023`: #33024 lets MMVQ write a BF16 result; #32159 bounds rows
    with `nrows_dst`. A multi launch sets `nrows_dst` per matrix and stays F32.
  - `core/0024`: #34513 builds the CDNA MMF tiles on HIP only. The 16-row
    tiles build on CUDA only; only Turing and later pick them.
  - `core/0025`: after #33024 the MMVQ launcher passes `dst` as `void *`. The
    warp-per-row-pair kernel writes F32, so it runs for an F32 `dst` only; a
    BF16 `dst` takes `mul_mat_vec_q`. The patch applied without a conflict and
    failed only in the CUDA compile.
  - `core/0034`: #34202 syncs the contexts that share buffers at the top of
    `sched_reserve`; the sampler-key check follows it.
  - `core/0039`: `ggml_cuda_graph_ready` repeats the test of
    `ggml_cuda_graph_update_required`, which now also compares the convert
    scratch pointer (`extra_data`, from the convert-scratch change). Without
    it the gate never engaged for a graph with such a scratch. Found by
    reading the code, not on a card.
  - `optional/P1`: 0001 is now #29676 alone, at its head `2067fd224`, taken
    as its diff against its base `ca230f755`. #29676's base predates #32159,
    so its PTQ1_0 case in `mul_mat_vec_q_switch_type` gains the `nrows_dst`
    argument. 0002 applies its loop to the PR's new dedicated kernel, which
    writes F32 only.
- `optional/P1` 0003-0021 came with the verify-step work on `94c8dd337`.
  0006 (upstream #34348) and 0008 (upstream #34046) are dropped: the pin has
  both, and each had the same `git patch-id --stable` as its upstream commit
  (`87fc32a54`, `4b6414fa9`). 0007 and 0009-0021 are now 0006-0019.
  Thirteen apply as they are. Four needed new code:
  - 0009 (was 0011, two MMVF products as one launch): #33024 gave
    `ggml_cuda_should_use_mmvf` a dst type. The patch applied without a
    conflict and failed only in the compile; it now passes the MUL_MAT's
    own type.
  - 0011 (was 0013, gate + GLU at 2-4 columns): #29676 at `2067fd224` runs
    its kernel only for an F32 `dst` and builds it only for CUDA, so
    `ggml_cuda_mmvq_ptq1_0_can_fuse_mc` asks the same and is false on HIP.
    The PTQ1_0 path now runs before the convert-scratch lookup
    (`TAG_CONVERT_SCRATCH`, new since `94c8dd337`). Otherwise, with q8_1
    rows from a fused RMS_NORM -> MUL, a fused 2-4 column launch would reach
    the generic MMVQ kernel, which fuses at one column only and asserts.
    The PT kernel now runs for every column count from 1 to 8, with or
    without a convert scratch, as on `94c8dd337` (no scratch there); #29676
    alone sends a mat-vec that has a scratch to the generic MMVQ kernel.
    Found by reading the code: no test builds RMS_NORM -> MUL -> fused
    PTQ1_0 at 2-4 columns. The convert scratch is made in `graph_optimize`,
    which only the scheduler calls, so `test-backend-ops` cannot reach it.
  - 0014 (was 0016, FWHT writes the q8_1 input): the registry moves to
    `common-context.cuh` (#34725). Only F32 consumers count, and on HIP the
    transform writes no q8_1 rows, since nothing there reads them.
  - 0017 (was 0019, #34808): its `From:` is now Chris Swenor, the PR's
    author (it was Vortiago, who ported the PR), and its `Date:` is the
    PR commit's. The port note and the trailers are Vortiago's. The kernel
    part is the PR's own diff at its head `13a11692a`. The PR is made on a
    master with upstream's q8_1 convert path, so `do_gate` follows
    `T_convert`; the `94c8dd337` port had put it after `T_add`. 0015 gains a
    `Co-authored-by` for Chris Swenor (message only); its diff and 0016 are
    unchanged.
- `core/0039` also fixes a bug that was already on `94c8dd337`, which the Metal
  run found: `test-backend-sched-host` freed the scheduler twice on a GPU
  backend without a pinned host buffer type. The test now clears the pointer
  after the free.
- The other conflicts were lists both sides added to (tests, metrics, the
  fallback table, `llama_model_has_encoder`); the port keeps both.
- #33007 is an internal custom op upstream. `core/0044` keeps a split with a
  custom op out of the host gate, but CUDA runs `ggml_internal_top_k_rows`
  itself, so the selection stays in the GPU split, where the old
  `GGML_OP_TOP_K_ROWS` ran. `LLAMA_KV_ROWS_DISABLE=1`, which
  `bin/qwen-mtp-cpu.sh` sets for the CPU readers, works as before.
- `tools/export-cpu-patches.sh` wrote `cpu/` with
  `-o 'I1=sigmoid|dsv4_hc_pre' -o 'P1=PTQ1_0|Bonsai|d2t|MMVF|Hadamard|gated norm|MUL_MAT_CHAIN'
  -o 'Q1=top-k|argsort'`, `PATCH_FROM` set to the series' author, and
  checked every combination of the optional sets. Q1 applies as it is.
  P1/0001 (bri-prism) and P1/0017 (Chris Swenor) have their upstream authors
  in their `From:` lines, set by hand.
- Checks on the tree with core, I1, P1 and Q1 (`5f68f9cb`), none on a
  CUDA or AMD card:
  - `get-llama.sh BUILD=0` on fresh clones of `e14727229`, every
    combination of the optional sets: all patches apply. Trees: core
    `a3d2c8b0`, I1 `da5bf419`, P1 `7cb78ffe`, Q1 `3134be42`, I1 P1
    `de48058b`, I1 Q1 `dd03742b`, P1 Q1 `f9668b40`, I1 P1 Q1 `5f68f9cb`.
  - CUDA 12.8 for sm_86, from a clean build dir: ggml-cuda, `llama-server`,
    `test-backend-ops` and the other tests the series adds or changes
    compile and link. One warning, the same as on HIP below.
  - HIP for gfx1030 (ROCm 7.2.4): ggml-hip, `llama-server`,
    `test-backend-ops`, sched-host and stats compile and link. One warning:
    the deprecated `ggml_flash_attn_ext_add_sinks` call in `core/0015`'s
    test, the same on `94c8dd337`.
  - CPU on a Zen 3: every x86 variant compiles. The full
    `test-backend-ops -b CPU` passes (29270/29270), as do
    `test-backend-sched-gate`, `test-spec-pick` and the CPU case of
    `test-backend-stats`. `test-backend-sched` and `-sched-host` need a GPU
    and skip.
  - CPU runtime on the Zen 3 (`-ngl 0`, no GPU): `test-backend-sampler`
    with Qwen3-0.6B Q8_0, 19 checks PASSED. `llama-server` with Qwen4-35B-A3B
    UD-IQ3_XXS, temp 0, 64 tokens, built from tree `5f68f9cb`: `draft-mtp`
    accepts 44/57 (44/54 on `94c8dd337`), `draft-dflash2` 43/60 (`94c8dd337`
    has no #33695, so no old DFlash2 run). Without a draft the text is the
    same on both builds. With a draft it leaves the plain text: MTP at
    plain token 34 on both builds (top-2 0.307 against 0.296 on the new
    build, a near-tie), DFlash2 at token 13 (0.483 against 0.380; the same
    prefix as a prompt batch gives 0.426 against 0.406), and new MTP leaves
    old MTP at about token 40 (not explained by a near-tie; see the PR
    text). A verify batch does not give the bits of batch-1 decode.
  - Metal on an M2: `test-backend-ops -b MTL0` passes for RMS_NORM_GATE
    (24), CONT_UNARY_MUL (24), MUL_MAT_HADAMARD_SIGNED (14),
    MUL_MAT_VEC_PAIR (11), MUL_MAT_MULTI (45), MUL_MAT (3243) and
    FLASH_ATTN_EXT (5922). Metal has no PTQ1_0, so HADAMARD_PTQ1_MATVEC
    runs no case there. `-b CPU` on the M2 passes the same ops, with
    HADAMARD_PTQ1_MATVEC 22/22 and FLASH_ATTN_EXT 6419/6419.
  - No runtime on CUDA: P1's kernels and the ports above are compiled, not
    run. The full `test-backend-ops -b CUDA0`, `test-backend-sched`,
    `test-backend-sched-host`, `test-backend-stats` and `test-backend-sampler`
    on the card cover them:
    `MUL_MAT_MULTI` (core/0023, P1 0002), `MUL_MAT` (core/0024, 0025),
    `MUL_MAT_FUSION` (P1 0011, with 0010's cases), `MUL_MAT_VEC_PAIR` (P1 0009),
    `MUL_MAT_HADAMARD_SIGNED` and `HADAMARD_PTQ1_MATVEC` (P1 0014),
    `RMS_NORM_GATE` and `CONT_UNARY_MUL` (P1 0017), and the three sched and
    stats tests core/0020, 0039 and 0042. No test covers P1 0011's
    reorder (above).

### Moved to 94c8dd337

The move from `dd3417bdc` to `94c8dd337` dropped no CPU patch. The core numbers
0001 to 0050 stay the same.

- The five server patches apply to `94c8dd337` as they are. `rel/9.1` was
  built without `anthropic-reports-generation`, so the build on the test machine
  reports no thinking tokens on `/v1/messages`. A build from this
  directory does.
- Each core and optional patch changed only its context lines, except
  `core/0017`: it adds one empty line fewer.
- `core/0051` and `core/0052` are new.
- `tools/export-cpu-patches.sh` wrote `cpu/` from `rel/9.1`, with
  `-o 'I1=sigmoid|dsv4_hc_pre' -o 'Q1=top-k|argsort'`. It checked every
  combination of the optional sets.

This directory has no gate record for `94c8dd337`. The gate below is the one
on `dd3417bdc`.

### The gate on dd3417bdc

The series was checked on `dd3417bdc` with the server patches here, core
without `core/0050`, I1 and Q1. The check ran CPU only, against
plain `dd3417bdc`, on a model of the newer family at Q8_0:

- `test-backend-ops -b CPU` passes 27800 of 27800 cases.
- At a context of 512, over 20 chunks of wikitext: KLD 0.0205, same top
  token 94.4%, PPL ratio 0.9989 ± 0.0037. Stack4 gives the same on the model
  the table below measures, where I1 and Q1 account for it.
- At a context of 8192, over 2 chunks, which reaches the QSA selection above
  2048 tokens: KLD 0.0166, same top token 94.9%, PPL ratio 1.0037 ± 0.0025.
- At temperature 0, greedy replies part from upstream after 59 and 70
  tokens. U4, I1 and Q1 all change the output a little, so a greedy reply
  can part. The MTP draft and the DFlash2 draft both draft and have tokens
  accepted.
- A slot state saved on `ee4671584` restores on `dd3417bdc`, and one saved
  on `dd3417bdc` restores on `ee4671584`: 5727 tokens and their
  checkpoints, and the next turn reads only its new tokens.

Core alone has not been measured on the newer family. The gated tree and a
tree of this directory differ only in `core/0050`, which touches only
`common/speculative.cpp`.

### What each one does

The machine is one EPYC 7502P with 32 cores and no GPU, and the model is
Qwen3.8-Flash-Next at Q8_0. Every number is from
`~/llama-arbiter-bench/perf-results.tsv`. A change with no mark is a
single run of the patch alone against master plus the server patches
(`B-main`). A change marked *paired* is against the stack named, in
alternating rounds. Repeated runs of `B-main` alone spread 3.0% on 8k prefill
and 12.2% on tg128, so a smaller single-run change is not a result.
`docs/PERF.md` gives the method and every run.

- **pp512**, **pp2048** and **tg128** are `llama-bench` at 32 threads.
- **8k prefill** is one backend at 32 threads, strict (`--cpu-strict 1`),
  batch and ubatch 512, reading 8192 tokens.
- **generate** is one backend at 16 threads, not strict, batch and ubatch
  512, with the MTP draft, writing a reply to each of three prompts.
- **depth** restores a saved slot of 32k or 128k tokens, reads about 1800 more
  and writes 256.
- **bit-exact** means `test-backend-ops` gives the same bits as the base CPU
  backend for every op the patch touches. **KLD** is the mean KL divergence of
  `llama-perplexity` on wikitext against `B-main`.

| patches | id | what it does | measured | exactness |
|---|---|---|---|---|
| `core/0001, 0002` | X1 | A Q8_0 expert with 4 or more routed rows runs through the llamafile sgemm kernel that dense Q8_0 matmuls use, not one dot product per output. | pp512 +13.7%, 8k prefill +7.2% | bit-exact (947 cases), KLD 0 |
| `core/0003` | X3 | At generate an expert gets 1 to 4 rows. The small experts share one work list, so a thread reads longer runs, and a late thread hands its share on. | generate +4.2 to +8.2%. *Paired* on stack4, with and without X3: generate +6.1 to +7.3% | bit-exact (953 cases) |
| `core/0004` | I4A | `get_rows` and the strided copy split a wide row over all threads. One or two threads copied the 3 MiB recurrent state of each layer. | tg128 +20.1%, generate +3.5 to +7.0% | bit-exact (1388 cases) |
| `core/0005` | M3 | A run of tiny row-wise ops runs on thread 0, with one barrier after the run, not one per op. `GGML_CPU_SERIAL_BYTES` sets the limit: 32768 by default, 0 turns it off. | generate +4.6 to +7.7%, tg128 +1.0% | bit-exact (5662 cases) |
| `core/0006, 0007` | W2 | The norms split rows over every dimension. `dsv4_hc_post` walks one stream row at a time, without three integer divides per element. | pp512 +7.3%, 8k prefill +6.6% | bit-exact (464 cases) |
| `core/0008` | K3 | The MoE weighted reduction runs as one kernel, not one multiply and one add per expert, each with a barrier. A port of the CUDA fusion. | *paired* on stack2: pp512 +2.6%, pp2048 +3.2%, 8k prefill +0.7% | bit-exact (306 cases) |
| `core/0009 to 0011` | U4 | Batch-1 flash attention decode scores KV cells in blocks of 32, with one vectorised softmax for each block. 0010 aligns large host buffers to 2 MiB for huge pages. 0011 adds test cases. A port of upstream #27478. | tg128 +1.7% | numerically close: 4574 of 5317 cases differ. KLD 0 at 8192, but the perplexity test reads in batches and does not run this path. Greedy replies differ. |
| `core/0012 to 0015` | K1 | A long prefill honours the `n_kv_max` sparse hint: each group of 8 query tokens reads only the 64-cell KV tiles in which one of its rows sees a cell. CUDA, Vulkan and Metal already do this. | on U4: 32k depth read 30.7 tok/s against 24.0 (+27.6%) | bit-exact against U4 (5338 cases, 32 and 16 threads). KLD 0, PPL ratio 1.0001 at 8192 |
| `core/0016` | N0 | `ggml_is_numa()` is true on any machine with two nodes, and matmul, `mul_mat_id`, repack, flash attention and `gated_delta_net` then split work in fixed slices per thread. A backend that numactl binds to one node lost the balance for nothing, and X3's flat work list never ran. The split now asks whether the process's own CPUs span nodes. | The test machine, one node of a 2x Xeon Gold 6150: verify step of 4 tokens 322 and 317 ms against 304 and 305 (about +5% generate) idle, and about +9% on a busy box. Prompt unchanged when idle. | the same rows by other threads. PPL identical to the last printed digit (3 chunks of 512), old against new |
| `core/0017` | | `test-backend-ops` perf cases at Qwen3.8-Flash-Next's expert shapes (512 experts, 10 used, 2560 and 640 wide, 1, 4 and 512 tokens), and `GGML_TEST_THREADS` for the CPU backend's thread count. | | tests only |
| `core/0018` | N2 | A Q8_0 expert with 1 to 4 rows reads each weight row once for all its rows, with a software prefetch 4 KiB ahead, instead of once per row. | The test machine, node 0: 4-token expert matmul +9 to 10%; verify step 310.9 to 305.5 ms mean (+1.7 to 2.8%, beyond the spread in two of three A/Bs) | bit-exact (27000 outputs; PPL identical) |
| `core/0019` | | upstream #29796 rebased: on one device, a stream synchronize returns at once when nothing was submitted since the last one. | no gain alone on the test machine | exact |
| `core/0020` | N3 | The scheduler queues a copy from a backend's own buffer into host memory on that backend's stream, and waits once before the split computes. The host-to-card half is gone: upstream's `fast_async_host_input` (#30685) queues those copies now. | with 0019, a 4-token verify step about 2% faster on the test machine (both halves, on rel7) | exact. Tested on one card only |
| `core/0021` | | `test-backend-ops` cases for the GPU verify path at the model's shapes: GDN with 3 value heads per q/k head, the dense Q8_0 weights, the indexer at kv 256, 8192 and 32768. | | tests only |
| `core/0022` | | The CUDA vector lightning indexer reads its keys once for all the batches of a block (Strata #187). | kv 32768 (about 128K context): 190 to 115 us; the same at short context | exact |
| `core/0023` to `0027` | N4 | CUDA, for a 4-token verify step: up to 4 MMVQ products of one input run as one launch on one q8_1 quantization (0023); MMF uses 16-row tiles for matrices of few row tiles, so the router runs 32 blocks, not 16 (0024); a warp per row pair for MMVQ at K of 1024 or less (0025); 0026 drops perf cases that timed the wrong node; qwen4exp builds the hyper-connection inject product where it is made, so all 96 down+inject pairs fuse (0027). | The test machine: card kernel time a verify step 23.26 to 20.92 ms; verify step 111.3 to 108.7 ms mean (clean A/B) | exact: the logits of a 4-token run are bit-identical; MUL_MAT 2127 OK |
| `core/0028` to `0030` | N5 | `ggml_barrier` spins on an atomic with OpenMP too (0028): under `OMP_WAIT_POLICY=PASSIVE` every `omp barrier` slept in the kernel, and 34% of a CPU verify step's thread time was barrier wait. Idle workers still sleep between graphs. Below 64 routed rows, gate, up, SWIGLU, the Q8_0 quantize and down run as one op with 3 barriers instead of 7, threads taking row blocks from a counter (0029), 128/256-row blocks (0030). | The test machine: CPU verify step 313 to 261 ms (-15%), CPU prompt about -7%, GPU verify step 118 to 110 ms (-6%). Two busy instances on one node: both faster (about 367 to 330 ms) | exact: PPL identical at ub 512 and 4, CPU and GPU runs |
| `core/0031`, `0032` | G1 | The dist sampler picks by the Gumbel-max trick, its noise a hash of (seed, accepted count, token id), and the MTP drafter picks with a copy of the target's sampler chain, so a draft and the target agree more often when sampling (Strata #1281). dist runs on the CPU, after the backend's top-k. 0032 updates `test-backend-sampler`. | The test machine, temperature 1.0: generate 20.61 to 22.10 tok/s (+7.2%, rounds 2-4 of 4, order alternated), acceptance 0.555 to 0.611; temperature 0 unchanged | the output distribution is the same; a fixed seed gives other text than before. Greedy output byte-identical |
| `core/0033` to `0035` | G2 | `set_sampler()` stores a key of the chain's backend sampling graph per sequence and no longer asks for a reserve; `sched_reserve()` runs only when the keys differ from the last reserve. With `--backend-sampling` every request re-reserved, because the slot reset detaches the sampler and the next request attaches a new chain with the same graph. | The test machine, on top of 0031-0032: time to first token of a plain request 876 / 894 to 824 / 837 ms (-52, -57 ms); reserves per 10 requests 10 to 1 | identical outputs; `test-backend-sampler` passes on GPU and CPU |
| `core/0036` | | A backend bound to both sockets reads each expert from a copy of the model files on its own socket (`LLAMA_NUMA_MIRROR`). | The test machine, gpu backend on both sockets against node 0 alone: generate +10.9%, prompt +29% | exact (the same bytes from another file) |
| `core/0037`, `0038` | | A CUDA graph is keyed by its first node and the shapes of its first and last node, so it survives a prompt. Upstream still keys by the first node only. | about 30 ms a request (with the dropped 0042, on rel7) | exact |
| `core/0039` | | The CPU split between two GPU splits is computed after the next GPU split is queued behind a host gate on the card, which the host opens when the CPU split is done. One commit since rel8: rel7's 0043 (a host-function step) and 0044, which replaced it. The gated split's host inputs must take upstream's fast copy path; they are waited for with an event at the end of the call. | +1.0% generate on rel3 | exact |
| `core/0040`, `0041` | | `LLAMA_MOE_SPLIT=n`: a prefill ubatch's routed experts are split between the card and the CPU; the experts merged on the card are pinned. | gpu prompt +37% with `GGML_CUDA_REGISTER_HOST=1` | KLD 0.045, same top 89.1% (calibration line 0.047) |
| `core/0042` | | `GGML_OP_STATS=1` counts scheduler splits, copies, syncs, CUDA graph replays and gate waits, with a report at request end and in /metrics. | off by default | exact |
| `core/0043` | | The server times each generate step in parts (gap, prep, yield, draft, ckpt, decode, sync, spec, sample, emit) and sends `gen_steps` and `gen_<part>_ms` / `_per_step_ms` in `timings`. | about 12 clock reads a step | exact |
| `core/0044` | | A split with a custom op is never computed behind a host gate: the op can call into the card, and a whole-device sync then waits on the gated stream (a hang with `LLAMA_MOE_SPLIT`). | prefill ubatches with the split lose the overlap; decode keeps it | exact |
| `core/0045` | | The fused CPU MoE FFN skips an expert id of -1 and zeroes its row, as `MUL_MAT_ID` does. `LLAMA_MOE_SPLIT` below 7 aborted at a verify step. | | exact (fused against unfused, bit for bit) |
| `core/0046` | | The AVX-512 Q8_0 multi-column dot (0018) puts two expert rows in one 512-bit register, so 4 tokens of one expert also use port 5. | The test machine gpu backend, 4 alternating rounds, greedy: generate code 30.93-31.15 to 33.60-34.02 tok/s, prose 27.46-27.69 to 29.88-30.11 (+8.7 to +8.8%); prompt unchanged. CPU-only verify step: no change (the union there is larger and bandwidth-bound) | bit-exact (108.8M outputs, 1-16 tokens, fused and lone MUL_MAT_ID); PPL identical |
| `core/0047` | | DFlash2 picks each drafted token from its 16 candidates with a copy of the target's sampler chain, as the MTP draft does (core/0031-0035). The copy draws the same Gumbel noise as the verify row, so a draft matches the target's pick whenever that pick is a candidate. Upstream's default greedy pick and its probabilistic pick (#30663) draw no such noise. | The test machine gpu0_0, rel8, DFlash2 n-max 3, production sampling at temperature 1, depth-bench in 2 windows each: acceptance 36%/37% (probabilistic) to 36%/43% at 64k/127k, the same as its own temperature 0 (39%/42%); 127k 25.7 to 27.8 tok/s, 64k unchanged. MTP in the same windows: 29.1/30.4 and 29.0/30.6 | lossless: the target still samples every token; `tests/test-spec-pick.cpp` |
| `core/0048` | | Upstream #33537 (author LLLeix): the DFlash draft graph computes only the output rows it uses, so the reserved buffer is smaller. | The test machine gpu0_0, ctx 230000, DFlash2 n-max 3: 424 MiB more VRAM free after a generate (1905 against 1481) | lossless: greedy text equal to rel8 on 4 prompts, same draft counts |
| `core/0049` | | DFlash fills its draft cache up to the target's position with zero features. An M-RoPE image moves the target's position on by its span, and #28587 skips the image in the draft, so the next batch failed with `failed to process speculative batch` (upstream issue #27408; PR #30220 closed unreviewed). A draft state restored behind the target left the same hole, and every later turn of that conversation failed. | The test machine: an image request on a CPU test server with DFlash2: HTTP 500 before, 200 after, with drafts accepted on both turns (35/79, 43/57). No change on text: the fill runs only when there is a hole. |
| `core/0050` | | `test-cpu-moe-ffn` checks the fused CPU MoE FFN (core/0029, 0030) against the same ops one by one. It runs the expert shapes of Qwen4-35B-A3B and Qwen3.8-Flash-Next at Q8_0, every token count below 64 routed rows, on 1, 4 and 13 threads. | | tests only |
| `core/0051` | | Each thread of the fused MoE op quantizes all of the op's input into its own copy. Before, the threads split the quantization and then every thread read all of it, so threads on both sockets wrote each cache line. | from the commit message, not measured here: the test machine, 4-token verify step, gpu backend layout, Qwen4-35B-A3B 37.69 / 37.45 to 30.03 / 30.07 ms (-20%), Qwen3.8-Flash-Next 68.01 / 67.65 to 62.23 / 62.21 ms (-8%); CPU only on one node, no change | bit-exact: Q8_0 quantizes each block on its own (`test-cpu-moe-ffn`) |
| `core/0052` | | qwen4exp: when the model has a `d2t` map, the MTP draft reads a head of only the mapped tokens and scatters its logits back to the full vocabulary, as upstream #29143 does for qwen35/qwen35moe. The map comes in a separate shard (`--shard`, `LLAMA_ARG_SHARD`), so the model file stays as downloaded. A model without `d2t` reads `output.weight` as before. | The test machine gpu_q4, Qwen4-35B-A3B Q8_0, CTX 307200, 32768-token map, ABBA against rel9.2: gen-bench +5.8% / +5.4% (temp 0/1), depth 4k/32k +8.7% / +6.6%, draft 6.5 to 3.2 ms a step, acceptance 0.57 to 0.53-0.54, prefill within the spread, about +60 MB of VRAM (run/exp/qwen-opt/e2e/q4-d2t-r1) | same temp-0 replies |
| `core/0053`, `0054` | | With `--numa distribute` on n nodes, the threads of node k compute share k of the rows of each repacked MUL_MAT_ID expert, and the repack buffer binds those pages to node k before the first touch. One copy of the weights; no thread reads an expert across nodes. One node, or no `--numa`: unchanged. 0053 is its test. | The test machine gpu_nano (MXFP4 experts on the CPU), repacked with `--load-mode none --no-host` against the mapped file and its mirror: real tasks c01/r01/q01 29.4/30.2/31.2 to 36.0/33.7/34.3 tok/s, step 73 to 63 ms, prefill +8%; a load takes 65 s against 20 s | the same rows by other threads. `test-repack-numa`: each share on its node, and the result equals the plain path |
| `core/0055`, `0057` | | nemochonk rolls a rejected draft back by rs replay, not by a state checkpoint each step and a second decode. The replay knows the GDN steps of a token (`n_gdn_steps`: the Householder steps) and a value padded to the key size. 0055 is its test. | The test machine gpu_nano with 0056 and 0058, through the router, real tasks c01/r01/q01: 19.7/19.6/19.6 to 29.6/31.5/33.3 tok/s. The step loses the checkpoint (about 14 ms) and the CPU sampling fill (about 13 ms) of about 95 ms | `test-llama-archs` draft rollback check: nmse at most 1e-4 |
| `core/0056`, `0058` | | The CPU sampler leaves out a candidate with a -inf logit, a token the backend samplers dropped. With top-k 0 and min-p on the backend, the CPU dist got all 262144 tokens. 0056 is its test. | see 0055: about 13 ms a step on gpu_nano (4.4 ms a row) | the same pick: such a token has probability 0. `test-backend-sampler` |
| `core/0059` to `0062` | | The repacked 8x8 gemv prefetches 4 KiB ahead (0060) and reads the MXFP4 E8M0 scales by vector (0061). MUL_MAT_ID reads a repacked MXFP4 expert's rows once for up to 4 tokens (0062). 0059 is their test. | The test machine gpu_nano, hold h9, step ms c01/r01/q01: 58.05/59.56/59.18 to 55.91/57.07/56.65 (the base again after: 58.25/59.34/58.71), gen 38.75/36.00/36.59 to 40.23/37.57/38.23 tok/s, prefill +26-28%. 0060 and 0061 alone: 56.04/57.19/56.84. Measured on `exp-nano-mxfp4`, which also holds a plain-layout kernel that the repack buffer does not run | the same tokens at seed 4242. `test-repack-mmid-mxfp4`: each token's outputs equal those of the token alone, bit for bit, and those of the plain buffer within NMSE 1e-10 |
| `core/0063`, `0064` | | The Ministral 3 parser (Ministral 3, NemoChonk) names its user, tool and system turns (`[INST]`, `[TOOL_RESULTS]`, `[SYSTEM_PROMPT]`), so the server places context checkpoints at the user turns of a Nano prompt. Before, a next prompt that dropped more than n_batch tokens of the tail was read again from the start. 0063 is its test. | not measured yet. Before it, one gpu_nano conversation read 164k to 199k tokens again each turn | no op changes; a prompt read ends a batch at those user turns. `test-chat`, `test-chat-peg-parser`, `test-chat-auto-parser` and `test-chat-template` pass |
| `core/0065` | | nemochonk: the MTP draft reads a head of only the most used tokens (`d2t`), from its own shard (`--shard`, `LLAMA_ARG_SHARD`), as core/0052 does for qwen4exp. `tools/gguf-d2t-shard.py` writes the shard. Without it the graph is as before. | see "All of core/0065 to 0102" below | changes only which tokens the draft proposes. `test-llama-archs --mtp-d2t`: the mapped ids match the full head, all others are -inf |
| `core/0066` to `0068` | | Nano's expert activation (scale, tanh, scale, relu, sqr) is one pass over the data with one barrier, not five passes. tanh runs 16 values at a time with AVX-512. With `--numa` a thread sets its CPU mask only when the mask changes, not at the start of every graph. | micro-benchmark, 36 threads: 30 rows of 4096: 131 to 14 us; 5120 rows: 18.2-19.0 to 3.1-3.2 ms. A small graph with `--numa distribute`: 58 to 41 us | bit-exact. tanh is correctly rounded: the same as tanhf of glibc 2.41 for all 2^32 inputs. An older libm can differ in the last bit |
| `core/0069` to `0071` | | A MUL_MAT_ID of a split prefill ubatch: all threads zero the rows that the card computes (thread 0 did it alone), the input rows of these slots are not converted (as #35105), and each thread converts whole rows (from #29308). | not measured one by one | bit-exact (`test-cpu-mmid-skip`) |
| `core/0072` | | The repacked MXFP4 MUL_MAT_ID kernel takes two instructions for each 32-byte product, not five. It reads an expert's rows once for up to 8 routed rows, not 4. | see below | bit-exact (`test-repack-mmid-mxfp4`) |
| `core/0073` | | A row that is sampled on the CPU becomes an array of only what the first sampler keeps, when that is a top-k of at most 128 or a min-p. Before, it was an array of every token. | see below | the same bytes (`test-sampler-candidates`, `test-common-sampler-candidates`) |
| `core/0074` | | Upstream #35314 (KI3P): a CUDA kernel for matrix products with a very small K. Merged upstream after our pin. Drop it when the pin has it. | see below | not compared bit for bit with cuBLAS, which ran these products before. The NMSE limits of the MUL_MAT tests hold |
| `core/0075` | | Upstream #34386 (itsdestin): the fused conv state of the delta net runs a prompt ubatch in groups of 64 tokens. Before, it took at most 32 tokens. Merged upstream after our pin. Drop it when the pin has it. | see below | the same operations in the same order for each token. `test-backend-ops` SSM_CONV compares with the CPU, within its NMSE limit |
| `core/0076` | | Upstream #35124 (Sifr-Dev, open): the gated delta net kernel reads 4 rows with one load. We added asserts for the alignment it needs, and test cases. | see below | not bit-exact: it adds up the rows in another order. The NMSE limits of the GATED_DELTA_NET tests hold |
| `core/0077` to `0079` | | Upstream #34166 (BaderA, open): the restore of a slot file reads the next MiB while the last one uploads. Upstream #34252 (ibondarenko1, open): context checkpoints use page-locked memory again, up to `--ctx-checkpoints-pinned` MiB. 0079 is ours: the pool also reuses blocks when the state size changes, and keeps at most 16 free pageable blocks. | not measured one by one | the same state and logits (`test-state-upload`) |
| `core/0080`, `0081`, `0101` | | The card computes the part of a layer that does not need the CPU split, while the CPU split runs. Before, it waited. 0081 builds Nano's routed experts before the mixer, so the mixer and the shared expert run beside the experts. 0101 fixes 0080 for a CPU output that the card reads twice. | see below | the same bits (`test-backend-sched-gate`, `test-llama-archs --host-gate`) |
| `core/0082` to `0084` | | Less work for each decode at long contexts: the first mask row looks only at the cells near the batch, the k-pool lists stay between decodes, and the drafters read the prompt in place. | micro-benchmark at 260k cells: mask 604 to 42 us, k-pool lists 531 to 115 us, prompt copy 399 to below 1 us | the same values (`test-kv-mask`, `test-kpool-inputs`) |
| `core/0085`, `0086` | | The MTP draft decodes the last verify batch together with its next token: one decode less a round. 0085 also fixes the row that the masked `h_nextn` extraction reads. | see below | the same drafts; the draft logits within 1e-4, because the batch shape changes the rounding (`test-llama-archs --mtp`) |
| `core/0087` | | The graphs of up to 8 shapes of small ubatches (at most 8 tokens) are kept. Before, each change of shape built and allocated the graph again. After #31156. | see below | no op changes (`test-llama-archs --graph-reuse`) |
| `core/0088` to `0090` | | Upstream #35176 (orangedude27, open): nemochonk tells flash attention how many cells the indexer keeps, so the card reads only these cells. 0089 holds test cases. 0090 adds a constant in `src/llama-graph.cpp`, `N_KV_MAX_ROWS`, off by default. Set it to 4 and build again if `test-backend-ops -o FLASH_ATTN_EXT` fails on your card: #35232 reports wrong results of the kernel for wide batches. | see below | the same cells; the order of the sums can differ |
| `core/0091` to `0094` | | The replay rollback has room for the longest draft of all drafters. An n-gram draft of up to 16 tokens no longer saves and restores the whole recurrent state. A step copies and a slot file holds only the pending tokens in use. 0093 is a test. A file that this build writes does not load in an older build. The router then reads that conversation again. | see below | the logits after a rollback stay within the NMSE limit of `test-llama-context` (draft_depth, draft_state, draft_window) |
| `core/0095`, `0096` | | `GGML_MOE_AHEAD=N` (off in the build; `bin/qwen-mtp.sh` sets 8): while the card computes, the second hardware thread of each core reads the N experts that the next op will probably use into its L2 cache. 0096 predicts them from the experts of the op before. The idea is from Niko1221/Strata#6550. | recorded routing trace of a 512-expert model: 6.9 of 8 experts read ahead are used, 5.3 without 0096 | bit-exact (`test-moe-ahead`) |
| `core/0097`, `0098` | | A request with tools, a grammar or a reasoning budget keeps its samplers on the card. The CPU checks the picked token, and samples again from the raw logits when the token does not fit. After #31672. | see below, the column with tools | the same tokens with and without backend sampling (`test-tool-sampling`) |
| `core/0099` | | The down rows of an expert in the fused MoE op wait only for the gate and up rows of that expert, not for all threads. | see below | bit-exact (`test-cpu-moe-ffn`) |
| `core/0100` | | The threads of a node take the rows of a repacked MUL_MAT_ID expert from one counter. Before, the same threads always got more rows. | see below | bit-exact (`test-repack-mmid-mxfp4`) |
| `core/0102` | | The backend logit bias adds up the biases of a token that is listed twice, and ignores a token outside the vocabulary. The CPU version does both. | a fix | changes the pick only for a request with such a bias (`test-sampling`) |
| `optional/I1/0001, 0002` | I1 | A SIMD sigmoid, which the gated `dsv4_hc_pre` now uses row by row. | *paired* on stack2: pp512 +2.4%, 8k prefill +1.7% | at most 1.2e-7 per op. KLD 0.020, same top token 96.0%, PPL ratio 0.9972 ± 0.0037 at 512 |
| `optional/Q1/0001, 0002` | Q1 | `ggml_argsort_top_k` passes k as a hint, and the CPU kernel sorts only the top k of a row. The MoE router sorted 512 ids to read 10. | *paired* on stack2: generate +0.9 to +3.2%, tg128 +1.3% | bit-exact (1047 cases). KLD 0.002, same top token 99.5%, PPL ratio 0.9984 ± 0.0015 at 512 |

The PPL ratio is the perplexity of the patch over that of `B-main`. For I1 and
Q1 it is below 1, by about one uncertainty or less, so neither shows a
measurable loss. They are optional because they change the output, not because
the output got worse.

The gains overlap, so they do not add. All of them together, `perf/stack4`,
measure against `B-main`:

| measure | stack4 | `B-main` |
|---|---|---|
| 8k prefill, tok/s | 59.4 to 60.9 | 44.0 |
| read at 128k depth, 32 threads, tok/s | 38.4 and 38.9 | 19.2 and 19.8 |
| tg128, tok/s | 11.7 (+29.4%) | 9.07 |
| KLD at 512 and 8192 | 0.020 and 0.019 | 0 |
| PPL ratio at 512 and 8192 | 0.9992 ± 0.0037 and 1.0045 ± 0.0028 | 1 |

At 128k depth, stack3 (stack4 without K3, U4 and K1) read 22.4 and 22.7
tok/s. Stack2 has a KLD of 0, and stack4 has the KLD of stack3 at both
contexts. On this test, I1 and Q1 therefore account for all of it. Core alone has not
been built and measured yet.

### All of core/0065 to 0102

Measured on the test machine on 23 Dec 2026 with exactly these patches, against the
build before them (I1 P1 Q1 on both), with production sampling. Each model ran
both builds in one card hold, one after the other. One round is one draft and
one verify step. The time of a round shows what the patches do. The tok/s also
depend on how many draft tokens the model accepts, and the two builds write
different texts.

Time of a round in ms, for two real tasks (c01 and q01) with a context of
less than 8,000 tokens, without and with tools in the request:

| model | c01 | q01 | c01, tools | q01, tools | rounds a second |
|---|---|---|---|---|---|
| Mistral 5 Nano | 56.9 to 31.3 | 57.8 to 31.4 | 64.5 to 32.9 | 61.5 to 31.9 | +82 to +96% |
| Qwen4-35B-A3B | 35.6 to 29.8 | 35.6 to 30.0 | 38.6 to 30.0 | 38.8 to 31.7 | +19 to +29% |
| Qwen3.8-Flash-Next | 68.9 to 61.7 | 71.1 to 63.9 | 88.0 to 65.7 | 74.9 to 62.5 | +11 to +34% |
| Bonsai 2.5 27B | 24.6 to 24.1 | 26.3 to 24.8 | 30.2 to 26.9 | 26.8 to 24.9 | +2 to +12% |

Generated tok/s of the same runs:

| model | c01 | q01 | c01, tools | q01, tools |
|---|---|---|---|---|
| Mistral 5 Nano | 40.0 to 67.7 | 39.0 to 68.7 | 41.9 to 74.1 | 36.1 to 69.0 |
| Qwen4-35B-A3B | 96.4 to 114.0 | 76.9 to 85.8 | 93.4 to 120.2 | 68.5 to 91.4 |
| Qwen3.8-Flash-Next | 42.7 to 53.9 | 36.0 to 41.2 | 41.2 to 51.8 | 33.1 to 40.0 |
| Bonsai 2.5 27B | 97.5 to 91.1 | 85.5 to 94.7 | 100.5 to 116.8 | 92.1 to 99.1 |

At a context of 32k tokens, two short answers for each build:

| model | time of a round, ms | tok/s | tokens a round | prefill of the 32k tokens, tok/s |
|---|---|---|---|---|
| Mistral 5 Nano | 62.0 to 35.0 | 33.6 to 69.6 | 2.1 to 2.4 | 273 to 586 |
| Qwen4-35B-A3B | 44.2 to 40.7 | 67.5 to 97.1 | 3.0 to 4.0 | 482 to 505 |
| Qwen3.8-Flash-Next | 80.0 to 67.3 | 32.2 to 35.4 | 2.6 to 2.4 | 222 to 249 |
| Bonsai 2.5 27B | 40.3 to 35.2 | 74.5 to 86.9 | 3.0 to 3.1 | 657 to 657 |

- Bonsai is slower in c01 because the model accepted fewer drafts in the new
  text (0.60 against 0.70). A round is not slower.
- Most of the gain of Qwen4 in tok/s at 32k is luck with the drafts. The
  patches give the 8% in the time of a round.
- Two prefill rounds of one build differed by up to 6%, so the prefill of
  Bonsai and Qwen4 at 32k is the same as before.
- Settings that these numbers use: `GGML_MOE_AHEAD=8` for Qwen3.8 and Qwen4,
  and for Nano the shard from `tools/gguf-d2t-shard.py` (32768 tokens) in
  `LLAMA_ARG_SHARD`.
- A slot file that the build before saved loads in the new build, for all four
  models. The follow-up read only its 15 or 16 new tokens.

Token scores against the build before them, with exactly these patches. The
reference is the build before at batch 512. "Rounding" is the build before with
another batch size: 256 at context 8192, and 3 at context 2048. A batch of 3
has the shape of a draft check. PPL is the perplexity:

| model | context, batch | KLD, new build | KLD, rounding | same top token, new and rounding | PPL, new and rounding |
|---|---|---|---|---|---|
| Qwen3.8-Flash-Next | 8192, 512 | 0.0000 | 0.0175 | 100% and 95.4% | 3.039 and 3.044 |
| | 2048, 3 | 0.0290 | 0.0303 | 91.8% and 91.9% | 6.549 and 6.531 |
| Qwen4-35B-A3B | 8192, 512 | 0.0000 | 0.0117 | 100% and 96.4% | 3.063 and 3.064 |
| | 2048, 3 | 0.0181 | 0.0183 | 93.9% and 93.6% | 6.259 and 6.306 |
| Bonsai 2.5 27B | 8192, 512 | 0.0000 | 0.0001 | 100% and 99.6% | 3.750 and 3.749 |
| | 2048, 3 | 0.0002 | 0.0001 | 99.5% and 99.5% | 8.028 and 8.028 |
| Mistral 5 Nano | 8192, 512 | 0.0011 | 0.0010 | 98.9% and 98.9% | 3.192 and 3.191 |
| | 2048, 3 | 0.0015 | 0.0015 | 98.4% and 98.2% | 7.306 and 7.305 |

The new build differs from the build before as much as rounding does, or less.

48 tool calls and 51 quality tasks, new build and the build before:

| model | valid tool calls | right tool calls | 51 tasks, mean |
|---|---|---|---|
| Qwen3.8-Flash-Next | 48 and 48 | 37 and 36 | not run |
| Qwen4-35B-A3B | 48 and 48 | 42 and 43 | 91.9% and 91.9% |
| Bonsai 2.5 27B | 48 and 48 | 42 and 43 | 94.0% and 92.9% |
| Mistral 5 Nano | 48 and 48 | 41 and 41 | 95.8% and not run |

- One run of 51 tasks shows only a difference of more than about 4 to 6
  points. The tasks of Qwen4 ran before the last small fixes.
- Qwen4: the three tasks that write tests (t01 to t03) passed 2 of 12 runs
  against 5 of 12. 36 fresh runs on each build did not repeat that: 10
  against 11.
- Nano: the seven tasks that lost points ran three more times on each build.
  Six of them scored 89% on both. The seventh, a count in a long file, was
  right in 2 of 4 runs against 3 of 3 (p 0.29).
- The kernels and the state tests also pass on the card with these patches.
  `test-checkpoint-memory` and `test-state-upload` use a fake card. Run them
  with `CUDA_VISIBLE_DEVICES=`: with a real card in sight they fail.
- `test-llama-context` fails one check (draft_depth) for the small
  `kimi-k31-moe` test model on the card, also without the rollback that it
  tests. No model here has that architecture.
