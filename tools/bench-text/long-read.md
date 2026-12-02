# Future work

Open questions about CPU throughput, and what would settle them. Written after a
review found several conclusions resting on a misread number — read the
corrections at the bottom first.

**Since:** each instance runs one slot, node 1 runs two, generation is on the
gpu. That is the *shape* of step 3 but not step 3: both node 1 instances take
every core (`--threads $(cores_on_node)`, no `taskset`), which is 36 OpenMP
threads on 18 cores — the oversubscription step 3 warns against. So step 3 is
still open. The fairness problem is not live, because no backend runs two slots;
it returns the moment one does.

## The problem

One slot reading a long prompt stops the others on that backend: generation
falls to 0.02-0.06 tokens/s for the 55-65 s a 2040-token chunk takes. The cause
is mechanical — `tools/server/server-context.cpp:3625` fills the batch with one
slot's prompt tokens up to `n_batch`, with no per-slot cap and no fairness term,
and `:2971` walks that batch one chunk at a time, one `llama_decode` each
(`:3783`). So every generating slot gets one step per iteration: three tokens
per 55 s is 0.05 tokens/s, which is what we measure. `--batch-size` is the
first lever.

## What is measured

CPU backend, node 1, Q8, MTP, 18 threads:

| | |
|---|---|
| generation, 1 stream | 6.30 tokens/s |
| generation, 3 streams | 4.05 each, 12.15 total |
| prefill, alone | 30-37 tokens/s (26.6 ms/token) |
| generation during another slot's prefill | 0.02-0.06 tokens/s |

1 to 3 streams scales 1.9x, per-stream falls 36%. A batched row is not free.

From the GGUF headers: one expert is 5.22 MB, 512 experts across 48 layers =
128.3 GB. A 512-token prefill ubatch selects 5120 experts, touching nearly all
of them — 128 GB in 13.6 s, about 9.4 GB/s. A solo decode step moves ~16.6 GB in
~0.5 s, and the marginal decode row works out near 60-80 GB/s, close to what
this socket can do. So prefill is limited per core, decode is near bandwidth
bound at the margin, and part of each step is unaccounted for.

## Next, in order

**1. Measure the shape of a pass.** Socket must be quiet.

    build/bin/llama-bench --device none -t 6,9,12,18 -p 1,4,8,16,64,256,512 -n 16

Again with `--model-draft` to separate the three MTP draft passes. That gives
pass time against token count and thread count, which every question here needs.

**2. Is a flag enough?** Compare `--batch-size 2048` against `512` and `128
--ubatch-size 128`, measuring both prefill and the other slot's generation
during a 2k prefill. Predicted: generation rises from 0.05 to ~0.4 tokens/s at
256, prefill falls ~13%. `n_ubatch` is clamped to `n_batch`, so `-ub` stops
mattering below 512.

**3. More instances per socket, if 2 disappoints.** Three servers, six threads
each, pinned with `taskset` (`numactl` binds the node, not the cores). Three
schedulers, so one prefill cannot block the others. ~18 GB more anonymous memory
against 29.5 GB free, and it gives up batched weight reuse. The router takes any
number of backends, so no code. Do **not** run three at 18 threads each: 54
OpenMP threads on 18 cores with a barrier per graph node
(`ggml/src/ggml-cpu/ggml-cpu.c:583`) is slower than what we have.

**4. Fuse decode rows into prefill ubatches. Large, and last.** They never share
one today: `src/llama-memory-hybrid.cpp:67-90` uses `split_equal` and
`src/llama-batch.cpp:510-600` ends the ubatch as soon as any sequence runs out,
so the 12 decode tokens form their own and wait. Nothing mathematical requires
it — `src/llama-memory-recurrent.cpp:440-445` says "TODO: non-sequential equal
split can be done if using unified KV cache". What enforces it is the
rectangular tensor `ggml_ssm_conv` takes, the scalar `n_seq_tokens` in
`llama_ubatch`, and the multi-stream mask when `kv_unified` is false. Dense
models with `--kv-unified` already fuse through `split_simple`. A patch touches
the splitter, the recurrent memory and the qwen4exp graph builder — several
hundred lines, for fairness and some throughput, not peak prefill or decode.

## Ruled out

**Prefill on one backend, generation on the other.** Ruled out then, done now:
worth its cost once the gpu stopped reading prompts. Of the original objections
only one still holds — `SLOT_SAVE` does not save the draft context, so MTP
acceptance drops after a move.

**Synchronising two prefills.** They already share ubatches under `split_equal`,
so the work is unchanged, and running them in sequence serves the first
conversation sooner.

## Corrections

- **"1 stream gives 4.05 tokens/s."** No — that is the per-stream mean of the
  3-stream run. Solo is 6.30, in the table above. Scaling is 1.9x, not 3x, and
  everything built on "a batched row is nearly free" followed from this.
- **"Bytes double from 1 to 3 streams but time does not."** Time rises 40-60%.
- **"Decode rows ride a prefill pass nearly free."** Separate ubatch; they wait.
- **"18 to 36 threads made generation worse, so decode is barrier bound."** No
  results file records a 36-thread run. The two figures match a `dio` run with
  spilled weights and a Q6 run, so the comparison is probably mislabelled. 36
  threads also spans both sockets, and remote weights cost ~30%.
- **"Three instances need only 3.7 GB more each."** Measured `RssAnon` is 24.9
  GB against ~15.7 GiB of KV, so non-KV anonymous memory is nearer 9 GB.
- **"Prefill is compute bound."** Only bandwidth was checked, and compute is
  15-20% of peak. "Limited per core" is what the evidence supports.
# Speed work to test on the GPU box

This page lists the speed ideas for Qwen3.8-Flash-Next (`qwen4exp`, Q8_0) that
need a card to test. The CPU box (llm-lab, one EPYC 7502P, no card) found them
and could not measure them. That box measured the CPU backend only: the result
is the patch series in `patches/cpu/`, reported in `docs/PERF.md` and
`patches/README.md`. `tools/get-llama.sh` builds llama.cpp with that series,
and `tools/perf-ab.py` is the A/B harness. The reader is whoever tests on the
GPU box, a person or a Claude agent.

The GPU box runs the arbiter at about 130k context on one 16 GiB card, with
`-ngl 99 --n-cpu-moe 48`. The launch default in `bin/qwen-mtp.sh` is
`CTX=150000`, which `docs/LAYOUT.md` sizes for this card. Attention, the
recurrent state and the KV cache are on the card. All 48 expert layers are in
RAM. The CPU box runs about 250k context.

## Results on koishi

koishi is the GPU box: two Xeon Gold 6150 sockets of 18 cores, an RTX A4000
16 GiB, ctx 150000. Measured on 7 October 2026 with the pin, core CPU
patches only. Generate is three chat prompts of 256 tokens at temperature
0, through one test server on node 0, in alternating rounds.

- **The link is PCIe gen3 x8**, about 8 GB/s, not the 25 GB/s this page
  plans with. Every upload costs three times more than estimated below.
- **The ggml-org draft must be the 30 September upload.** The 9 September
  file gives the MTP layer a compress ratio of 0, so it runs dense, reads
  none of the k-pool inputs, and the server aborts at load with
  `GGML_ASSERT(buffer) failed`. The new file gives it 4.
- **The draft does not fit on the card with its experts at ctx 150000.**
  Its output head adds 644 MiB. `bin/qwen-mtp.sh` now passes
  `--cpu-moe-draft`, which frees 2.5 GiB. That costs 4 to 5% of generate,
  measured at ctx 130000 where both fit (14.4/19.0/17.0 against
  15.1/19.8/17.8 tok/s, the same acceptance).
- **N1, #29887, loses by ten times.** The free VRAM gave a 1500 MiB cache,
  about 6 experts a layer against 10 used a token. The hit rate was 0.00%,
  it uploaded 1.5 TB in the test, and generate fell from 15 to 20 tok/s to
  about 2. A cache that hits needs about 64 experts a layer, about 15 GB at
  Q8_0. The build with the cache off matched the pin within drift. Not
  worth keeping on this card. #29887 needs upstream 6753a033f first now: it
  was rebased after this page checked it.
- **CPU prefill, old fork against the pin**, one CPU-only server on an idle
  node 0, 18 threads: 120-token prompts 26.9 to 37.1 tok/s (+38%), 2000-token
  prompts 35.4 to 50.3 (+42%). A /v1/systemone call of 16 questions went
  from about 37 s a case to about 26 s, with the router fixes of the same
  day in it.
- **Prefill uploads the experts, and on this link that is the whole cost.**
  The same prompts on the GPU backend: 9.8 and 30 tok/s with the default
  `GGML_OP_OFFLOAD_MIN_BATCH` of 32, against 68 and 112 with it at 1000000,
  where the experts run on the CPU and the rest on the card. That is about
  twice a CPU-only reader on the same socket. `bin/qwen-mtp.sh` now sets it.
  This settles N3 and N4 for koishi: a larger ubatch or a prefetch only
  hides an upload it is cheaper not to make. X1 is the CPU patch that gains.
- **N6, `--backend-sampling`:** +2 to +5% generate at temperature 1.0, the
  same acceptance. A grammar request falls back to the CPU sampler, and a
  /v1/systemone readout came back the same. On in `bin/qwen-mtp.sh`.
- **H3, `--spec-draft-p-min 0.5`:** 2 to 5% slower. Acceptance rose, but
  the draft ran less. Off.

## Sizes that decide most of this

These come from the model header: 48 layers, 512 experts, 10 used, an expert
width of 640 over an embedding of 2560.

| quantity | at Q8_0 |
|---|---|
| one expert (gate, up and down) | about 4.98 MiB |
| the experts of one layer | about 2.49 GiB |
| all experts | about 119.5 GiB |
| expert weights one generated token reads (10 x 48) | about 2.33 GiB |
| KV cache at 130k, f16 (36.5 KiB a token, `docs/LAYOUT.md`) | about 4.5 GiB |

Of the 36.5 KiB a token, 24 KiB is K and V: 12 layers hold KV, each with 2 KV
heads of 256 dimensions. The rest is probably the QSA indexer keys. QSA is
the sparse attention of `qwen4exp`.

Two facts about llama.cpp at the pin `8e1642198` follow from these sizes:

- **Prefill uploads the experts.** A `MUL_MAT_ID` with 32 or more tokens runs
  on the card (`GGML_OP_OFFLOAD_MIN_BATCH`, default 32). The scheduler copies
  only the experts a ubatch uses. At ubatch 512 that is nearly all 119.5 GiB,
  so each ubatch moves about 128 GB over PCIe. PCIe 4.0 x16 moves at most
  about 25 GB/s, so prefill stays near or below 100 tok/s, before any
  compute. A larger ubatch moves the same bytes for more tokens.
- **Generate runs the experts on the CPU.** An MTP verify is 4 tokens, below
  32, so the experts stay in RAM. Speed is bound by how fast the CPU reads
  about 2.33 GiB a token.

These estimates are for planning. Measure before you trust them.

## Before anything else

No branch of the CPU series was built with `-DGGML_CUDA=ON`. Do the steps
below in order, before you test any item on this page.

### Build two trees

1. Build the patched tree (the `stack4` of `docs/PERF.md`, core plus both
   optional sets): `CUDA=1 CPU_OPTIONAL="I1 Q1" tools/get-llama.sh`.
2. Build the extra targets in that tree:
   `cmake --build llama.cpp-mtp/build -j --target llama-bench llama-perplexity test-backend-ops`.
3. Clone and patch a second tree for the reference (`B-main`):
   `BUILD=0 DIR=$PWD/llama.cpp-main tools/get-llama.sh`.
4. Remove the core CPU patches from it, last patch first:
   `for p in $(ls -r patches/cpu/core/*.patch); do git -C llama.cpp-main apply -R "$PWD/$p"; done`.
5. Configure it: `cmake -S llama.cpp-main -B llama.cpp-main/build -DGGML_CUDA=ON`.
6. Build it:
   `cmake --build llama.cpp-main/build -j --target llama-server llama-bench llama-perplexity test-backend-ops`.

### Check the ops the series touches

A CUDA build compiles the CPU backend too, and Q1 and U4 change `ggml.c`, which
every backend shares. `test-backend-ops` compares the card against the CPU backend,
so a mismatch here means the patched CPU backend and the card disagree.

    llama.cpp-mtp/build/bin/test-backend-ops test -b CUDA0 \
      -o 'MUL_MAT_ID,GET_ROWS,CPY,DUP,GATED_DELTA_NET,CONCAT,NORM,RMS_NORM,DSV4.*,SIGMOID,ARGSORT,TOP_K'

Run the same command with the `llama.cpp-main` build. A case that fails in
both is upstream's. A case that fails only in the patched build is ours.

### See where each op runs

Start one backend with `GGML_SCHED_DEBUG=2` and read which backend each node
of a generate step and a prefill ubatch gets. The last section depends on
this: a CPU patch can only gain where its op runs on the CPU.

### Take a baseline

`tools/perf-ab.py` is written for the CPU box. Change these at the top of it,
on the GPU box only:

- `BENCH` (or the `BENCH_DIR` variable), `MODELS`, `MODEL` and `DRAFT`, to that
  box's paths. Copy `prompt-8k.txt` and `wiki.test.raw` from
  `/home/atle/llama-arbiter-bench` on llm-lab into `BENCH`.
- `CTX`, to the backend's own context, about 131072.
- In `COMMON`, `--device none` becomes `-ngl 99 --n-cpu-moe 48` (or that box's
  `NGL` and `N_CPU_MOE`).
- In `ROLE_FLAGS`, threads, `--cpu-range` and ubatch, to the GPU backend's
  launch flags (`bin/qwen-mtp.sh`).
- In `run_kernel`, the thread count and the CPU mask, and add
  `-ngl 99 -ncmoe 48`. `llama-bench` has no `--device none` there, and its
  default offloads every layer.
- In `run_quality`, the thread count, and `--device none` the same way as
  `COMMON`.

Then measure each build:

    tools/perf-ab.py prefill  --label B-main --build llama.cpp-main/build
    tools/perf-ab.py generate --label B-main --build llama.cpp-main/build
    tools/perf-ab.py depth    --label B-main --build llama.cpp-main/build --depth 131072
    tools/perf-ab.py quality  --label B-main --build llama.cpp-main/build --base

Repeat the first three with `--label stack4 --build llama.cpp-mtp/build`, and
`quality` without `--base`. The first `depth` run reads 131072 tokens and parks
a copy of the slot. Later runs recall that copy. A change to the KV type (N2)
cannot recall it, so move `BENCH/slots/depth128k.bin` aside before you
measure one.

### Keep the A/B honest

The method of `docs/PERF.md` holds here too:

- **Drift.** Run `B-main` again every few hours. On the CPU box it moved up to
  6.2% between rounds. A single-run change smaller than the drift is not a
  result.
- **Paired A/B.** For a gain near the drift, run the candidate and its base in
  two or more alternating rounds.
- **KLD gate.** Write base logits with `B-main` on the GPU box. Before you keep
  a change, check its mean KL divergence (KLD) and same-top-token rate. A
  change to attention or to the KV type needs the check at context 8192 too:
  a small numeric change can flip a QSA or router pick, and then the reply
  changes.
- **Same mode.** Compare MTP with MTP, and the same `--spec-draft-p-min` with
  the same. The verify batch sums in another order than a one-token step.

## The candidates that need a card

Each upstream state was read from the GitHub API on 6 October 2026. "Applies"
means `git apply --check` of the PR diff passed on the pin `8e1642198`. For
#29887, #28785, #29797 and #27478 it also passed on top of `patches/cpu/`.
Strata items are at Strata `6f32ec0`, an MIT engine for this one model on
consumer NVIDIA or AMD cards. Its HEAD is now `1735d64`. Unless a row says
otherwise, Strata measured on an RTX 5070 12 GB with a Ryzen 5 7600. A Strata
figure that its docs and PR pages at `6f32ec0` do not hold is left out.

The priority is for a 130k-context arbiter backend on this card, with Q8_0
experts in RAM. The rows are in order of priority.

| id | what | source | claimed gain, and where | how to test | priority |
|---|---|---|---|---|---|
| N1 | VRAM expert cache: hot experts of a RAM layer live in VRAM, misses are uploaded. Batches over 32 tokens skip it. | upstream #29887 (open, applies), `--moe-cache-mib N`. Related: #27861 (open draft, does not apply), #28414, issue #29949 (open), Discussion #24528. Strata `src/core/expert_cache.cpp`. | #29887: Q4_0, RTX 4090 1.57x to 1.62x at 72 to 77% hits, RTX 5090 up to 2.20x. #27861: +31% on 2x RTX 3090. Strata: 72% of the Coder's expert reads hit a 12 GB card. | Cherry-pick #29887. Measure generate and the hit rate at the VRAM that f16 KV leaves. | **high**, but the gain here is doubtful: see the note below the table |
| N2 | KV cache at q8_0 | Strata KV int8, K8V4 (#120). In llama.cpp: `-ctk`, `-ctv`. | Strata K8V4: 85 to 99 tok/s (RTX 3090, the Coder at 198K). Rotated q4_0 (#21): +4% at 128K, perplexity +8 to 12%. | `-ctk q8_0 -ctv q8_0`. The default build has the `q8_0-q8_0` flash-attention kernels. A mixed K8V4 needs `-DGGML_CUDA_FA_QUANTS='q8_0-q8_0;q8_0-q4_0'`. `GGML_CUDA_FA_ALL_QUANTS` is a deprecated alias for all pairs. Gate with KLD at 8192. | **excluded**: a q8_0 KV cache has given poor output quality on this model in the owner's own use, so the arbiter keeps f16 KV |
| N3 | prefill in larger ubatches | Strata `--prefill auto`, `src/prefill/prefill.cpp` | Q2_0 at a chunk of 4096: 791, 6144: 878, 8192: 973 tok/s | `-ub 2048`, `4096`, `8192` with `-b` as large. Watch VRAM: the compute buffer grows with the ubatch. | **low**: the owner has tested larger prefill ubatches several times with no worthwhile gain and often a loss. Test only if N1 or N4 changes the upload cost, and only in the deployed layout |
| N4 | upload the next split's experts while this split computes | upstream #28414 (open draft, does not apply), `--prefetch-experts-slots 3`. Strata expert ring sized in bytes (#583). | #28414: time to first token -11 to -22% on 42k-token prompts, 24B and 35B A3B models, RTX 5070 Ti. Strata ring: 1130 to 1290 tok/s (Q2_0). Byte-sized ring: IQ3_XXS +18.5% at 32K. | Rebase #28414 on the pin. A/B on 8k prefill at each ubatch of N3. | **medium**: it hides the upload behind compute, but only while compute is as long as the upload |
| N5 | split the misses of N1: some copied over PCIe, some computed on the CPU | Strata `--pcie-frac`, `src/core/expert_source.cpp`, `src/core/remote_expert_opt.cu` | no figure in Strata's docs. They say `--pcie-frac 0`, all misses on the CPU, costs decode speed. | Needs a port on top of #29887, which uploads every miss. | **medium**, only if N1 shows the uploads are the limit |
| N6 | sampling on the card | Strata GPU top-k sampler (#197, `src/kernels/cuda/sampler.cu`). Upstream #29797 (open, applies): greedy for temperature-0 chains. | Strata: sampled decode +4 to +42%, by top-k. #29797: +6.6% on an RTX PRO 6000 with a dense 27B. | `--backend-sampling` and `--spec-draft-backend-sampling` are in the pin. Cherry-pick #29797 for temperature 0. | **medium**: cheap to try. Check that grammar turns (`/v1/systemone`, `grammar-probs.patch`) still answer. |
| N7 | fewer synchronisations in the output getters | upstream #29796 (open, does not apply) | +12.0% for an earlier version of the PR, on an RTX PRO 6000, dense 27B with a 7-token draft | Rebase on the pin. It bumps the backend API version. | **low**: it helps when the card sets the pace. Here the CPU experts set it. |
| N8 | skip the CPU threadpool for a graph with no CPU node | upstream #28785 (open, applies) | tg128 1.22x on an Apple M3, full offload | Cherry-pick. It can only help a graph with no CPU node, such as a draft fully on the card. | **low** |
| N9 | one CUDA graph per verify window, a pinned doorbell, fewer launches | Strata #646, `src/core/graph.cpp`, `verify.cpp` | Strata 0.1.39 took it: decode +2 to +11%, where the one-graph path does not run and the gain is its per-layer kernels. The PR claims +39 to +72% with every expert in VRAM on 2x RTX 3090. | Needs a port. First check whether llama.cpp uses CUDA graphs for the split graphs of a verify. | **low**: the one-graph path needs every expert in VRAM, which never holds here |
| N10 | Strata kernels: grouped expert launches (#372), DeltaNet 3 heads a thread (#413), GDN input prefetch (#188), QSA scores read once (#187), q4_0 KV on tensor cores (#452), per-warp histogram top-k (#603) | Strata `src/kernels/cuda/` | +2 to +26% each, on several cards. #603 gains only past about 135K tokens of context. | Needs a port each. Profile first: port one only if its op is a real share of a generate step on the card. | **low** |
| N11 | KV streaming: only the last 32768 positions stay in VRAM | Strata `--kv-resident`, `src/kernels/cuda/kv_stream.cu` | 50.9 to 62.6 tok/s at 262K | Needs a port. | **low**: at 130k the KV cache fits |
| N12 | block select and argmax with thread-block clusters | Strata `src/kernels/cuda/qsa_select.cu` | 64.5 to 76.4 tok/s at 128K, RTX 50 | Needs a port and compute capability 9.0 or later. | **low**: check the card's generation first |
| N13 | int8 tensor-core matmul for prefill, not FP16 with cuBLAS | Strata 0.1.13 and 0.1.36, `src/prefill/moe_mmq.cu`, `moe_fused*.cu` | MMQ: 1052 to 1130 tok/s (Q2_0). Fused int8 (0.1.36): +16 to 22%. | llama.cpp already uses MMQ for Q8_0. Check only that the build does not set `GGML_CUDA_FORCE_CUBLAS`. | **low**: nothing to port |
| N14 | the per-layer embedding (PLE) block as two GEMMs per chunk | Strata `src/prefill/kernels.cu` | 981 to 1053 tok/s | Needs a port. Test H2 first. | **low** |
| N15 | pinned RAM for the experts | Strata pins every expert in RAM (`docs/HOW_IT_WORKS.md`), and copies an expert it could not pin through pinned buffers | IQ3_S prefill at a chunk of 4096: 551 to 652 tok/s from the pinned copies | `--load-mode none` (the pin has no `--no-mmap`) puts the experts in pinned `CUDA_Host` buffers, about 120 GiB. The loader itself suggests it when experts are overridden to the CPU with mmap on. The lazy PLE stays mapped from the file, because the loader maps any lazy tensor. A/B the 8k prefill of N3 with and without it. | **low to medium**, but only a flag to try, not a port. Pageable copies are slower than pinned ones, which matters for N3. |
| N16 | router lookahead with `MADV_WILLNEED`, a RAM budget of hot experts | Strata `--resident-budget-gib`, `--mmap-experts` | UD-Q4_K_XL: from 3 to 7 or 8.5 tok/s | Needs a port. | **low**: the model fits RAM with `--lazy-mode auto` |
| N17 | layers split over cards, `--remote-expert-opt`, `--trim-stage-weights` | Strata `docs/MULTI_GPU.md`, `docs/SECOND_GPU.md`, `docs/BATCHING.md` | `--remote-expert-opt`: up to +132% code decode on 2x RTX 4090, over the plain helper path | | **none**: one card |
| N18 | batch slots | Strata | -11 to -24% total on a 12 GB card: each slot takes VRAM from the expert cache, and a request in a slot decodes without MTP drafts. 120 to 360 tok/s on 4 cards. | | **none**: the arbiter runs one slot a backend |

**Why N1 is high, and why it may still lose here.** The VRAM expert cache is
the largest gain in every source, and #29887 applies to the pin as it is. On
this box, the sizes work against it:

- #29887 advises a cache of 10% of the expert bytes. At Q8_0 that is about
  12 GiB. After the weights on the card and a 130k KV cache, this card has
  room for perhaps 2 to 3 GiB with a q8_0 KV cache, and less with the f16 KV cache the arbiter keeps (N2 is excluded). That is about 400 to 600 experts, or 8
  to 13 a layer, against 10 used a token.
- #27861 measured the routing of this model. A cache of 64 experts a layer
  hits about 67%, and 128 hits about 81%. A cache of 8 to 13 a layer hits far
  less. #27861 caches only a one-token decode, so an MTP verify bypasses it.
- #29887 runs every small `MUL_MAT_ID` on the card, and uploads every miss.
  At 4.98 MiB an expert and about 25 GB/s, 400 misses a token cost about
  80 ms. The CPU may read the same experts from RAM faster.

Test it, because a measured hit rate replaces these estimates. If it loses at
Q8_0, N5 is the fix: Strata computes a share of the misses on the CPU. A
smaller quant also changes the sums: #29887 itself measured at Q4_0.

### Upstream state, as verified

| item | state on 6 October 2026 | applies to `8e1642198` |
|---|---|---|
| #29887 MoE expert cache, `--moe-cache-mib` | open | yes, also on top of `patches/cpu/` |
| #27861 VRAM LRU cache for experts in RAM | open, draft | no |
| #28414 `--prefetch-experts-slots` | open, draft | no |
| #29949 issue: expert cache with VRAM LRU | open | not a PR |
| Discussion #24528: RFC, VRAM caching of hot experts | not verified: the page exists, but the REST API gives no state for a discussion | not a PR |
| #29796 fewer syncs in output getters | open | no |
| #28785 skip the threadpool without CPU work | open | yes, also on top of `patches/cpu/` |
| #29797 greedy for temperature-0 chains | open | yes, also on top of `patches/cpu/` |
| #27478 batch-1 CPU attention, 2 MiB alignment | open | yes, also on top of `patches/cpu/` |
| #20596 faster `--n-cpu-moe` generate | open | no |
| #29030 PLE rows by direct reads | open | no |
| #29599 `llama_prefetch_rows` | merged 30 September 2026, in the pin | in the pin |
| #29359 exact -128 in the x86 int8 dot | open | no. Watch it, do not take it: its q8_0 by q8_0 dot costs +23% time on AVX2 without VNNI. |

## Hybrid items: dropped on the CPU box, worth a retest

On the GPU box the CPU runs the experts and little else. A gain that was a
small share of a CPU-only step can be a larger share there.

| id | what | why it was dropped | why to retest | how |
|---|---|---|---|---|
| H1 | #20596: a fast gated path for one token (`n_tokens=1`) in the CPU experts | estimated at +0.2 to +0.4% on the CPU box from a profile, not measured | it targets `--n-cpu-moe` exactly. Note that an MTP verify is 4 tokens, so only a one-token step takes the path. | Rebase on the pin. It conflicts in `ggml-cpu.c`, beside X3 and M3. A/B generate with and without the MTP draft. |
| H2 | #29030: PLE rows by direct reads, not mmap | the CPU box holds all weights in RAM | the GPU box leaves the 50.66 GiB PLE on disk (`--lazy-mode auto`), the case it was made for. Claimed pp512 +121%, pp8192 +65% on Strix Halo, against `-lzm on` without #29599. #29599 is in the pin and took pp512 from 177 to 383 tok/s on Strix Halo by itself, so expect much less. | Rebase on the pin. A/B 8k prefill and 130k depth. |
| H3 | the MTP draft gate: draft only while its confidence is 0.5 or more | `--spec-draft-p-min 0.5` gave -2.0 to +5.1% on stack2 and changed the greedy replies | Strata gates at 0.5 (`--spec-min-p 0.5`) and measures 1.6 to 1.8x, with 2.4 to 3.2 tokens a verify pass. The cost of a verify differs on the card. | Paired A/B of generate. Compare greedy only in the same mode. |
| H4 | adaptive draft depth (U5) | -0.2 to +2.3%: a fixed n-max 3 was as fast | the ratio of draft cost to verify cost differs | Branch `perf/U5-adaptive-mtp-depth` on llm-lab. Test only if H3 gains. |
| H5 | a reduced draft vocabulary (S1) | acceptance -1.9 to -18.1% | Strata gains +15 to 38% for CJK text only | **low**: retest only for a CJK workload |
| H6 | flags: `--spec-draft-n-max` 2 to 4, `--spec-type ngram-mod,draft-mtp`, generate threads, `-ub` | n-max 3 best, no gain from the n-gram chain, 16 threads best, `-ub 2048` +6.6% for one backend alone, inconclusive with both prefill backends at once (+4.6% and -0.8% in two rounds), so 512 stays | each result measured the CPU box | Run each flag against stack4 on the GPU box. `-ub` is N3. |
| H7 | the split between card and RAM, `--n-cpu-moe` | not applicable | one expert layer on the card is 2.49 GiB. With f16 KV (N2 is excluded) there may be no room for one. The CPU series also changes how fast a RAM layer runs. | Try 47 and 46 if VRAM allows with f16 KV, against N1 with the same VRAM. |
| H8 | X2: four accumulators in the AVX2 `vec_dot_q8_0` | 8k prefill +0.6%, pp512 -3.5%: no gain past drift. Generate was not measured. Not bit-exact. | the CPU experts use this dot at generate, which is all the CPU does there. It applies only if the GPU box's CPU takes the AVX2 path. | Branch `perf/s2-X2-vec-dot-q8_0-4acc` on llm-lab. Paired A/B of generate, then the KLD gate. |

These do not apply on the GPU box, because their ops run on the card: K1, M5,
Q2 and I4C. S3 applies on neither box: the MTP layer of the ggml-org draft is
QSA, so its attention window does not apply.

## Our CPU patches, retested there

The patches in `patches/cpu/` change the CPU backend and its tests. Outside
them, two change shared code. Q1 changes `ggml_argsort_top_k` in `ggml.c`, and
a comment in `ggml.h`. U4's `core/0012` changes the alignment of large
allocations in `ggml-base`. With `--n-cpu-moe 48` the CPU still runs every
expert at generate. Read the
scheduler output from "Before anything else" before you judge a row: a patch
gains nothing when its op runs on the card.

| patch | id | runs on the CPU there? | watch for |
|---|---|---|---|
| `core/0003` | X3 | yes: each expert gets 1 to 4 rows a verify | the main gain to expect at generate. Retest the generate thread count with it. |
| `core/0006` | M3 | yes, between the expert matmuls | `GGML_CPU_SERIAL_BYTES=0` turns it off for a paired A/B |
| `core/0001`, `0002` | X1 | rarely: prefill experts run on the card at 32 tokens or more | A/B prefill with `--no-op-offload` (experts on the CPU with X1) against the upload of N3 |
| `optional/Q1` | Q1 | no: the router's argsort runs on the card | `ggml.c` changed for every backend. The CUDA argsort reads only the sort order. Check `ARGSORT` and `TOP_K` in `test-backend-ops`, a greedy hash equal to `B-main`, and no generate loss (the CUDA top-k MoE fusion must still fire). |
| `core/0004` | I4A | only if the recurrent state is in RAM | no change expected with `-ngl 99` |
| `core/0005` | I4B | only if `GATED_DELTA_NET` runs on the CPU | no change expected with `-ngl 99` |
| `core/0007` to `0009`, `optional/I1` | W1, W2, I1 | no, with `-ngl 99` | no change expected. I1 is not bit-exact, on the CPU only. |
| `core/0010` | K3 | only if the weighted sum of the experts runs on the CPU | retest if the scheduler output puts the sum on the CPU |
| `core/0011` to `0013` | U4, #27478 | its attention part does not. Its 2 MiB alignment and `MADV_HUGEPAGE` touch the CPU buffers of a CUDA build | resident memory, load time and generate. The experts are file-backed with mmap. `--load-mode none` puts them in pinned `CUDA_Host` buffers instead, so the alignment reaches them only with `GGML_CUDA_NO_PINNED=1` as well. |
| `core/0014` to `0017` | K1 | no: prefill attention runs on the card | no change expected |

### The removed fit patch

`patches/mtp-fit-ctx-other.patch` fixed the VRAM fit for a draft that
borrows tensors of the target. To read it, run
`git show 37dc46b:patches/mtp-fit-ctx-other.patch`. On the pin, `qwen4exp`
creates its own `token_embd` and the ggml-org MTP draft carries one, so the
patch should no longer be needed. Start the GPU backend with the ggml-org
draft and check that the log does not print `failed to measure the memory of
the extra model`. If it does, the fit runs without the draft, and the backend
can run out of VRAM at full context.
# What the defaults are based on

The numbers in the launch scripts and in `bin/router/settings.py` are measured,
not guessed. They are also not laws. This page gives the measurement behind
each one, in three groups: properties of llama.cpp, properties of Linux, and
figures that belong to one machine. That machine has two Xeon sockets and an
A4000.

## llama.cpp and the model

**Generated tokens are not prefilled again.** The server wrote their KV while
it decoded them. A 600-token reply, fed back as history, cost **24** prompt
tokens rather than 600.

Only injected content is prefilled: tool results, file reads and pasted code.
Each piece is prefilled once. What limits usable context is therefore cache
survival, not throughput:

| what breaks the prefix cache | cost |
|---|---|
| compaction or truncating history | reprocess from the divergence |
| a system prompt that changes (a timestamp will do) | reprocess, every turn |
| more concurrent conversations than slots | LRU evicts a slot |
| a conversation moved to another backend | reprocess everything |

Pinning prevents the last two. That table is why this router exists.

**A slot that reads a long prompt stops every other slot on its instance.**
Those slots run at 0.02 to 0.06 tokens a second, for the 55 to 65 seconds that
a 2040-token chunk takes. A second slot buys a queue, not a second prefill. Two
instances are two schedulers. That is why each backend runs `--parallel 1`, and
why a socket gets its own backend rather than a second slot.

**Every backend must offer the same context size.** A conversation that
outgrows one backend can never move back to it. Reading a full context again is
one unavoidable pass: 150k tokens at 26.6 tokens a second takes 94 minutes.

**A draft model does not change output quality.** The target model verifies
every drafted token, so a smaller draft can only change the acceptance rate.
Measured over three runs each: Q8 reached 18.64 tokens a second, Q4 reached
18.33, and the Q4 range contained the Q8 range entirely. KV quantisation is a
separate question, and stays at f16.

**`--agent` limits CORS to localhost**, unless `--cors-origins` is set
(`common/arg.cpp:935`). This affects browser origins only. API clients send no
`Origin` header.

## Linux, on any two-socket machine

**Linux keeps one page cache per file. It places those pages on whichever
node faults them first.** Two servers that map one weights file therefore share
one cache, and one socket reads every expert over the interconnect.

Memory policy cannot fix this, because the second mapper allocates nothing. A
hard link cannot fix it either, and neither can a reflink: both share the same
pages. Only a separate copy per node works:

```
one shared file      gpu N0=62.8GiB(83%)  cpu N0=63.3GiB(82%)   <- 82% remote
a copy per node      gpu N0=76.0GiB(100%) cpu N1=76.4GiB(99%)
```

Measured at 2k prompts and ctx 150000, a copy per node gained 14% on the GPU
alone, 35% across three CPU streams, and **25% for the whole machine**.

One instance spread across both nodes loses about 30% of its generation speed.
The node distance is 21, against 10 for local memory. That is why each instance
binds to one socket.

**A stale page cache undoes all of this, and says nothing.** Linux decides
placement at the first fault and never revisits it. Priming a file that is
already in the cache therefore moves nothing.

Two measurement runs were lost to this. Node 1 held about 40 GiB of stale
cache. The prime evicted what it had just loaded. The server then sat in D
state at 100 MB/s. The symptom to watch for is a prime that finishes in 31
seconds instead of 247.

`start-all.sh` avoids this in two ways. It drops the cache for every model file
before it starts anything. It then starts the backends one at a time, because
each one reads about 125 GiB, and together they only queue on the disk.

To check a binding, do not read `/proc/<pid>/status`. It reports the main
thread only, and on an instance with a GPU it reads `0-71`, because the CUDA
driver widens its own threads. Read every task instead:

```sh
P=$(ss -ltnp | awk '/:8080 /{match($0,/pid=[0-9]+/); print substr($0,RSTART+4,RLENGTH-4); exit}')
for t in /proc/$P/task/*; do awk '/Cpus_allowed_list/{print $2}' $t/status; done | sort | uniq -c
#  95 0-17,36-53     <- node 0, correct
#   2 0-71           <- CUDA driver threads, harmless

awk '/file/ && /N[01]=/ { for (i=1;i<=NF;i++) {
       if ($i ~ /^N0=/) { split($i,a,"="); n0 += a[2] }
       if ($i ~ /^N1=/) { split($i,a,"="); n1 += a[2] } } }
     END { t = n0+n1; printf "N0=%.1fGiB(%.0f%%) N1=%.1fGiB(%.0f%%)\n",
           n0*4/1048576, 100*n0/t, n1*4/1048576, 100*n1/t }' /proc/$P/numa_maps
```

## Sized to one machine, so yours will differ

**`CTX=150000`** fits 16376 MiB of VRAM at f16 KV. That model costs about 36.5
KiB a token, so multiply your own card by that rate. 160000 also loads, at
15701 MiB, but it leaves only 675 MiB. That is not enough for the compute
buffers at full context.

**`N_CPU_MOE=48`** puts attention and KV on the card, and the experts in RAM.
It gains about 2.7 times on generation, and nothing on prefill. VRAM is the
limit here, not RAM.

**One socket per instance.** Q8 is 175 GiB resident, against a node of 187 GiB.
`--lazy-mode auto` leaves the 50.66 GiB `per_layer_token_embd` tensor on disk,
which gives a working set of about 125 GiB.

**The disk changes startup, not speed.** Three streams measured 12.15 tokens a
second on SATA, against 12.24 on NVMe. A 2048-token prompt plus 192 generated
tokens reads only 6.7 MiB. NVMe pays for itself in priming instead: 85 seconds
against 247.

**`PARK_BUDGET_GB` is 256 and `BLOCK_BUDGET_GB` is 64.** Both are sized to a
large SATA disk, with the saved openings moved to NVMe. Set either one too low
and the cost is a full re-read.

## Typed questions, on this machine

`/v1/systemone` asks one question with one generated token. What that costs is
a property of the model and the box, so the numbers are here rather than in
the README. Qwen3-Next at Q8, three cpu backends and an A4000.

**A question costs its own words, not another reading of the state.** A state
of 348 tokens with three questions, by the backend's own prompt evals:

| | tokens read |
|---|---|
| the state, once | 351 |
| each question after it | 4, 42, 37 |
| the whole call again, warm | 46, 4, 42, 37 |

**The read pass has to carry the first question.** Reading the state alone
cost the first question a full re-read: 351 tokens of a state of 348, and 778
tokens for the call against 434. Why is an open question in
`tests/live/README.md`; neither small model there reproduces it.

**`mass` depends on the chat template, not on the question.** Qwen3-0.6B, one
prompt, changing only the thinking flag: 0.000000 with thinking on, 0.999618
with it off. Both wrote the same letter. This is why the router sends
`enable_thinking: false`, and why `mass` is worth reading.

**A typed turn answers where it read.** One token is not worth a park and a
recall of the whole slot. Measured against the same question on
`/v1/chat/completions`, which still migrates: 0.8 s against 2.3 s warm.
# CPU speed patches for llama.cpp

This page reports the work to make Qwen3.8-Flash-Next (`qwen4exp`, Q8_0) faster
on the CPU backends. The machine is one EPYC 7502P with 32 cores and no GPU.
The numbers are from bench queues 1 to 9, on 5 and 6 October 2026. Rows marked
**pending** wait for a later run.

On this box the core set reads an 8k prompt 37% faster than `B-main`, in one
backend with the server's flags, at KLD 0. Stack4, which is core with I1 and
Q1, reads a restored slot about twice as fast at 128k and 240k. Stack2, the
bit-exact part of core, generates 20 to 24% faster with MTP.

## What was asked, and what we found

The ask had two parts. Port the speed ideas of Strata to llama.cpp as patches
and measure each one. Check upstream for work that overlaps.

| question | finding |
|---|---|
| Is Strata a llama.cpp fork we can merge from? | No. Strata is its own engine for one NVIDIA or AMD GPU. We ported ideas, not code: the adaptive draft depth of U5 follows its controller. |
| Does mainline run the model? | Yes. Mainline gained the `qwen4exp` graph (#27742) and official multi-token prediction (MTP) drafting (#29761). |
| What about our old fork? | danielhanchen's `qwen4exp/mtp` branch (`B-old`) is a dead end. Mainline has both of its features. |

We therefore based the work on ggml-org master `8e1642198` (5 October 2026)
plus our server patches, and built the CPU patches on top of that.

The final stack is `perf/stack4`. `patches/cpu/` holds it in two tiers. Core
applies by default: X1, X3, I4A, I4B, M3, W1, W2, K3, U4 and K1. Optional sets
apply only when `CPU_OPTIONAL` names them: I1 and Q1. `patches/README.md`
gives each patch with its tier.

| branch, in `/home/atle/local_llm/llama.cpp` | holds |
|---|---|
| `perf/base` | master `8e1642198` and the arbiter's server patches (`B-main`) |
| `perf/stack` | `perf/base` + X1, X3, I4A, I4B, M3 (stack1) |
| `perf/stack2` | `perf/base` + X1, X3, I4A, I4B, M3, W1, W2 |
| `perf/stack3` | `perf/stack2` + I1, Q1 |
| `perf/stack4` | `perf/stack3` + K3, U4, K1: the final stack |
| `perf/stack4-noX3` | `perf/stack4` without X3, for the paired X3 test |
| `perf/stack4-noU4dec` | `perf/stack4` without U4's batch-1 decode attention, for the U4 test of queue 9 |
| `perf/s2-<id>-*` | `perf/stack2` + one candidate, for a paired test or its quality alone |
| `perf/K1-sparse-fa-tiled-prefill` | `perf/U4-batch1-decode-attn` + K1, with the bit-exact fix |

Each candidate has its own `perf/<id>-*` branch and worktree
`/home/atle/local_llm/llama.cpp-perf-<id>-*`.

## Method

`tools/perf-ab.py` measures one build at a time and appends every rep to
`/home/atle/llama-arbiter-bench/perf-results.tsv`. Each run starts its own
process, so two builds never share the CPU.

| test | what it runs | metric |
|---|---|---|
| kernel | `llama-bench`, 32 threads, flash attention on: prompts of 512 and 2048 tokens (pp512, pp2048), 128 generated tokens (tg128) | tok/s |
| prefill | one backend with the prefill backend's flags (32 threads, ubatch 512) reads an 8k prompt | prompt tok/s |
| pair | two prefill backends on the same cores, as pre0 and pre1 run, each read their own 8k prompt at the same moment | prompt tok/s of each, and of both over the slower one's time |
| generate | one backend with the generator's flags (16 threads) and the MTP draft, n-max 3, writes 512 or 256 tokens for 3 prompts, or for the 16 prompts of `prompts-16.json` | tok/s, acceptance, hash of a greedy reply |
| depth | a backend restores a saved slot of 32k, 128k or 240k tokens, reads about 1800 more and writes 256. At 128k and 240k it reads on 32 threads (`--threads-batch 32`), as the prefill backends do. Since the end of queue 7 the reply ignores the end-of-generation token, so each rep writes all 256. | prompt tok/s, tok/s |
| quality | `llama-perplexity` on wikitext against the logits of `B-main`, contexts 512 and 8192 | mean KL divergence (KLD), same top token %, perplexity (PPL) ratio |

Five rules keep the numbers honest:

- **Drift.** `B-main` runs again every few hours. Its reps spread 8.6% on
  pp512, 3.0% on 8k prefill and 12.2% on tg128. A single-run change smaller
  than that is not a result.
- **Paired A/B.** A small candidate runs against its own base in two or three
  alternating rounds, so drift hits both sides alike.
- **Load.** Other containers share this machine. Since queue 4 each rep records
  the load average and the CPU time of other processes. A slow rep can then be
  traced to its neighbours.
- **Op exactness.** A dump harness (`perf/harness`) runs `test-backend-ops` once
  with the base libraries and once with the candidate's. It compares every
  output bit for the ops the patch touches.
- **Smoke.** Each candidate runs the real model greedy, with and without MTP,
  and must match the base build.

KLD measures how far a build moves from the base, not whether it got worse. A
rounding change on this model flips hard top-k choices and shows up as KLD.
Since queue 4b the quality test therefore also records PPL, the base PPL and
their ratio, with its uncertainty.

To print the summary, run this command:

```sh
python3 tools/perf-ab.py report --ref B-main
```

## Results

### The stacks against `B-main`

| build | pp512 | pp2048 | tg128 | 8k prefill | 32k depth read | 128k depth read | 240k depth read | quality |
|---|---|---|---|---|---|---|---|---|
| `B-main` | 64.8 | 63.3 | 9.07 | 44.1 | 24.0 | 18.3 to 19.8 | 18.2, 18.1 | reference |
| stack1 (X1, X3, I4A, I4B, M3) | +11.8% | +13.2% | +18.5% | +8.2% | +8.8% | not run | not run | KLD 0, top 100% |
| stack2 | +46.3% | +44.7% | +24.6% | +31.7% | not run | not run | not run | KLD 0, top 100% at 512 and 8192 |
| stack3 | +47.0% | +40.0% | +27.1% | +31.8% | 30.2 (+25.6%) | 22.4, 22.7 | not run | KLD 0.020 and 0.019, top 95.8% and 96.6%, PPL ratio 0.9992 ± 0.0037 at 512 |
| stack4 | *paired* against stack3: +1.9% | *paired* against stack3: +3.0% | +29.4% | **59.4 to 60.9 (+38.2%)** | not run | **38.4, 38.9** | **36.6, 38.2** | KLD 0.020 and 0.019, top 95.8% and 96.6%, PPL ratio 0.9992 ± 0.0037 at 512 and 1.0045 ± 0.0028 at 8192 |
| core | +44.2% | +45.3% | +25.9% | **60.1 to 60.4 (+36.9%)** | not run | not run | not run | KLD 0, top 100% at 512 and 8192, PPL ratio 1.0004 ± 0.0004 at 512 and 1.0001 ± 0.0001 at 8192 |
| core with I1 and Q1 | *paired* against core: +3.4% | *paired* against core: +1.5% | *paired* against core: +2.7% | *paired* against core: +1.5% | not run | not run | not run | KLD 0.019, top 96.6%, PPL ratio 1.0045 ± 0.0028 at 8192 |

The `B-main` row is in tok/s, and so are the depth cells. The 128k read of
`B-main` comes from two runs of 2 reps: 19.1 and 18.3, then 19.8 and 19.2.
Stack4 reads a restored 128k slot about twice as fast as `B-main`, and 71%
faster than stack3. Of the three changes from stack3 to stack4, K1 is the one
that targets the read at depth.

At 240k the fill read 226,745 tokens at 22.4 tok/s on average, in about 2
hours 50 minutes. The `B-main` cell is the rerun, which restores the saved slot
in a new process. The first run read in the process that did the fill, at
16.4 tok/s, so it is not comparable. Stack4 reads the restored 240k slot 2.0 to
2.1 times as fast as `B-main`.

At 240k, rep 0 of `B-main` wrote 4.73 tok/s at acceptance 0.45, and rep 0 of
stack4 wrote 5.13 tok/s at 0.38. Rep 1 of `B-main` wrote 3.53 tok/s at 0.31.
Rep 1 of stack4 wrote one token, because its first sampled token ended the
reply, so it has no generate rate. The depth test has ignored the
end-of-generation token since then.

In a single run in queue 5, stack4 did pp512 at 89.5 against 95.3 for stack3
in queue 4. The paired test in queue 7 settles it: stack4 is 1.9% faster on
pp512 and 3.0% faster on pp2048. Its two rounds gave +6.4% and +0.7% on
pp512, and +5.9% and -0.4% on pp2048.

At 512 tokens stack1 generates 17.5 to 21.4% faster than `B-main`, and stack2
20.4 to 23.5% faster. Stack2 is bit-exact end to end: its greedy replies hash
the same as `B-main` on all three prompts. Stack3 is not, because of I1 and
Q1, and stack4 is not, because of I1, Q1 and U4. Their generate rate is
therefore not a like-for-like comparison. Against `B-main` at 256
tokens (6.7 to 9.8 tok/s), stack3 generates 7.6 to 48.0% faster and stack4
30.3 to 42.1% faster. The acceptance moves with the reply: on `explain`
stack3 accepts 0.448 against 0.559 for `B-main`.

At 128k depth stack4 writes at 5.2 and 5.4 tok/s, and stack3 at 4.5 and 4.8.
`B-main` wrote 3.7 and 3.9 tok/s on the two reps that wrote 196 tokens. Its
other two replies stopped after 2 tokens, so they give no rate.

### Each candidate

A change against `B-main` is a single run. A change marked *paired* is against
the branch named, in alternating rounds. QSA is the sparse attention of
`qwen4exp`: each token attends to a top-k pool of cells. MoE is mixture of
experts.

| id | what it does | phase | measured change | exactness | verdict |
|---|---|---|---|---|---|
| X1 | runs Q8_0 `MUL_MAT_ID` experts through llamafile sgemm | prefill | pp512 +13.7%, 8k prefill +7.2% | bit-exact (947 cases), KLD 0 | core |
| X3 | one shared work list across small experts in `mul_mat_id` | generate | tg128 +1.1%, generate +4.2 to +8.2%. *Paired* on stack4: generate +6.1 to +7.3% | bit-exact (953 cases, 1 to 64 threads) | core |
| I4A | splits wide `get_rows` and `dup` rows over all threads | generate | tg128 +20.1%, generate +3.5 to +7.0% | bit-exact (1388 cases) | core |
| I4B | fuses `GATED_DELTA_NET` with its state snapshot copy (port of the CUDA fusion) | generate | tg128 +6.4%, generate +6.0 to +8.9% | bit-exact (52 cases) | core |
| M3 | runs tiny serial ops on thread 0, with one barrier after a run of them | generate | tg128 +1.0%, generate +4.6 to +7.7% | bit-exact (5662 cases) | core |
| W1 | splits `concat` over destination rows and tiles a transposed source | prefill | pp512 +17.7%, 8k prefill +10.6%, tg128 +3.6% | bit-exact (219 cases) | core |
| W2 | walks `dsv4_hc_post` one stream row at a time, splits norm rows over every dimension | prefill | pp512 +7.3%, 8k prefill +6.6% | bit-exact (464 cases) | core |
| K3 | fuses the MoE weighted reduction (port of the CUDA fusion) | prefill | *paired* on stack2: pp512 +2.6%, pp2048 +3.2%, 8k prefill +0.7% | bit-exact (306 cases) | core |
| U4 | batch-1 decode attention (port of upstream #27478), and 2 MiB aligned host buffers with huge pages | generate | tg128 +1.7%, generate -15.5 to +4.7%, 32k depth read +5.1%. *Paired* on stack4, 16 prompts: generate +0.9% ± 1.8%, acceptance +0.007 ± 0.016 | numerically close: 4574 of 5317 cases differ. KLD 0 at 8192, but perplexity reads in batches and does not run this path. Greedy replies differ. | core |
| K1 | honours the `n_kv_max` sparse hint in tiled flash-attention prefill | prefill at depth | on U4: 32k depth read +27.6% (30.7 against 24.0 tok/s) | bit-exact against U4 (5338 cases, 32 and 16 threads). KLD 0, PPL ratio 1.0001 at 8192 | core |
| I1 | SIMD sigmoid, and a vectorised gated `dsv4_hc_pre` | prefill | *paired* on stack2: pp512 +2.4%, 8k prefill +1.7% | numerically close: 10 of 162 cases differ, max error 1.2e-7. On stack2: KLD 0.020, top 96.0%, PPL ratio 0.9972 ± 0.0037 at 512 | optional |
| Q1 | sorts only the top k of an `argsort_top_k` row (MoE router) | generate | *paired* on stack2: tg128 +1.3%, generate +0.9 to +3.2% | bit-exact (1047 cases). On stack2: KLD 0.002, top 99.5%, PPL ratio 0.9984 ± 0.0015 at 512 | optional |
| M5 | runs the QSA mask `repeat` and `sum_rows` on all threads | prefill at depth | *paired*: 8k prefill +0.4%, pp2048 +1.7% | bit-exact (30 cases) | parked: its cost grows with depth, and no depth run exists |
| X2 | four accumulators in the AVX2 `vec_dot_q8_0` | prefill | *paired*: 8k prefill +0.6%, pp512 -3.5% | numerically close: 93 of 191 cases differ | dropped: no gain past drift |
| Q2 | `nth_element` in `top_k` | prefill | *paired*: 8k prefill +0.2% | order differs in 114 of 627 cases | dropped: no gain past drift |
| U1 | each thread converts whole `src1` rows (upstream #29308) | generate | tg128 +0.9%, generate -0.5 to +3.4% | bit-exact (2862 cases) | dropped: no gain past drift |
| U5 | adaptive MTP draft depth (#27210 plumbing, Strata's controller) | generate | generate -0.2 to +2.3% | greedy replies identical | dropped: a fixed n-max 3 is as fast |
| S1 | a reduced draft vocabulary for the MTP head | generate | acceptance -1.9 to -18.1%, `list` -11.7% | target output unchanged | dropped: lost acceptance costs more than the smaller head saves |
| S3 | an attention window for the MTP layer | generate at depth | not measured | no ggml change | dropped: the ggml-org draft's MTP layer is QSA, so the window does not apply |
| I4C | row-blocked `GATED_DELTA_NET` for prefill | prefill | op microbenchmark: at most 1.33x at 32 threads, none at 16 | bit-exact | dropped: fails the 1.5x gate of its test plan |
| T1 | checks the `src1` layout before the tiled matmul | none | a correctness fix | bit-exact, with a regression test | outside the speed stack |

The single-run changes come from the report against the `B-main` median over
every round. They therefore differ a little from the first version of this
page, which used the `B-main` round of the same day.

These designs were not built. U2, U3, U6 and G1 cannot gain on this box, by
the analysis in `designs.json`. I3 saves less than 1% of a token. S2 is already
in master: `--spec-type` takes a chain of drafters. I2, K4, K5, K6, M6 and X4
wait for a later round.

### What queues 4 to 7 settled

**I1 and Q1 move the output, but cost no perplexity.** Stack3 gave a KLD of
0.020 at 512 where stack2 gave 0. Queue 5 measured each patch alone on stack2.
I1 alone gives KLD 0.020 and Q1 alone 0.002, so I1 is nearly all of it. Each
PPL ratio is below 1, by about one uncertainty or less. Both are kept, in the
optional tier, because they change the output bits.

**K1 is now bit-exact, and pays for it.** The first K1 packed the live cells
of each token group into tiles. That gave KLD 0.0167 and 96.9% same top token
at 8192. The fix lists whole 64-cell tiles, as the dense tiled path sums them.
It gives KLD 0, PPL ratio 1.0001, and the same bits as U4 in every flash
attention case. The 32k read drops from 34.5 to 30.7 tok/s, because 94% of
the tiles are live against 69% of the cells.

**X3 holds in the real model.** In the microbenchmark below, stack3's expert
matmuls took 5 to 17% longer than mainline's at 1 and 4 tokens on 32 threads.
Queue 6 ran stack4 against stack4 without X3, in three alternating rounds of
2 reps at 256 tokens. With X3, generate is 6.4%, 7.3% and 6.1% faster on the
three prompts by the median, and 5.3 to 6.1% by the mean. The rounds ranged
from +1.3% to +10.5%. Both sides write the same greedy replies, by hash, and
accept the same share of drafts.

**The depth test repeats.** `B-main` at 32k read 24.0 tok/s in queue 2 and 23.8
in queue 4. At 128k its two runs read 18.7 and 19.5 tok/s. Generate at depth
is not a result: its rate follows the reply and the acceptance, which vary
from 0.19 to 0.72 between reps.

**Flags on stack3, each against stack3 in the same queue:**

| flag | change | result |
|---|---|---|
| `--draft none` | 7.1 to 7.2 tok/s, acceptance 0, against 7.5 to 12.3 with MTP | MTP is worth 4.7 to 72.3% |
| `--spec-draft-p-min 0.5`, *paired* | -4.9% on `code`, +33.2% on `explain`, +2.7% on `list` | mixed, and it changes the replies. The launch scripts do not set it. |
| `-ub 2048`, one backend, 8k prefill | +6.7% (62.0 against 58.1 tok/s) | see the two-backend test below |

**A larger ubatch does not show a gain with two prefill backends.** In the
deployed layout two prefill backends share the socket. Queue 5 ran the pair
test on stack4 at ubatch 512 and 2048, in two alternating rounds:

| round | ubatch 512, both | ubatch 2048, both | change |
|---|---|---|---|
| 1 | 89.0, 89.5 | 93.3, 94.2 | +4.6% |
| 2 | 90.1, 89.2 | 87.6, 90.7 | -0.8% |

The load average was 44 to 61 during the test, from other containers. The
result is inconclusive, so the prefill backends keep ubatch 512.

### What queues 8 and 9 settled

**The tiered patch set builds, and core alone gives KLD 0.** Queue 8 built the
patch set as a user does, with `tools/get-llama.sh`: core alone (`CORE`), and
core with `CPU_OPTIONAL="I1 Q1"` (`FULL`). The tree of `FULL` equals
`perf/stack4`. Core gives KLD 0 at 512 and 8192, with the same top token at
every position. Its PPL ratio is 1.0004 ± 0.0004 at 512. At 8192 it is
1.0001, the floor of the stored base logits, so a bit-exact build reads no
lower. `FULL` gives KLD 0.019 and PPL ratio 1.0045 ± 0.0028 at 8192.

The speed test ran `CORE` and `FULL` in 2 alternating rounds. Each cell is the
median over both rounds:

| test | `CORE` | `CORE` against `B-main` | `FULL` against `CORE` | `FULL` against `CORE`, by round |
|---|---|---|---|---|
| pp512 | 93.4 | +44.2% | +3.4% | +4.3%, +2.8% |
| pp2048 | 92.0 | +45.3% | +1.5% | +1.8%, -3.1% |
| tg128 | 11.42 | +25.9% | +2.7% | +3.1%, +2.2% |
| 8k prefill | 60.3 | +36.9% | +1.5% | +1.8%, +1.5% |

`CORE` against `B-main` is against the `B-main` median over every round, so
drift applies to it. The generate test is not a speed comparison between
`CORE` and `FULL`. The two builds write different texts, by hash, on all three
prompts, and they accept a different share of drafts. `FULL` accepts 0.535
against 0.423 on `explain`, and writes 17.8% faster there. `CORE` does not
write the text of `B-main` either, because of U4.

The arbiter's tests pass on the core build: 577 unit tests, and the 66 live
tests in `tests/live` with small models. One live test expected the old
fork's error text for a state too big to restore. Commit 3b270e4 changed it to
the wording of master.

**U4's decode change does not move MTP acceptance.** On three prompts U4
generated -15.5 to +4.7% against `B-main`, and `explain` accepted 13.7% less.
Queue 9 ran stack4 against `perf/stack4-noU4dec` on 16 prompts, in 2
alternating rounds with MTP and one round without. Each figure is the mean
over the 16 prompts, with its standard error:

| measure | U4 against no U4 |
|---|---|
| acceptance | 0.626 against 0.619, difference +0.007 ± 0.016 |
| generate with MTP | +0.9% ± 1.8% |
| generate without MTP | +0.1% ± 0.5% |
| greedy text | differs on 14 of 16 prompts with MTP |

U4 changes the text, but it costs no acceptance and gains no generate speed at
short context. U4 stays in core. Its gain is at depth: the 32k depth read is
5.1% faster.

### Lessons for the bench

- **Compare generate speed only between builds that write the same text.**
  The acceptance follows the text, so a build that samples another reply
  generates at another rate. When the texts differ, compare over many
  prompts, as queue 9 does.
- **A depth fill takes hours.** A 123k-token fill takes 78 minutes at about
  26 tok/s, and the 240k fill took about 2 hours 50 minutes. In queue 5 the
  30-minute request timeout cut off the 128k fill, so no slot was saved and
  every depth run after it failed. The fill now waits up to 6 hours.
- **Compare a depth run only with runs that restore the slot in a new
  process.** A run in the process that did the fill reads slower. At 240k it
  read 16.4 tok/s against 18.2 and 18.1 for the rerun. At 128k the gap was
  smaller: 19.1 and 18.3 against 19.8 and 19.2.

### The expert matmul microbenchmark

`/home/atle/llama-arbiter-bench/microbench/` times the expert matmuls of the
model alone: 512 Q8_0 experts, gate and up, then down. It runs four builds in
three rounds, pinned to the 32 physical cores:

- A is mainline `perf/base`.
- B is stack3, which holds X1 and X3.
- C is ik_llama.cpp with Q8_0 weights.
- D is ik_llama.cpp with the weights repacked to Q8_0_R8, as `-rtr` does.

Time over time, at 32 threads (`results.txt`):

| op | tokens | A over B | B over D |
|---|---|---|---|
| gate and up | 1, 4 | 0.94x, 0.95x | 0.98x, 0.99x |
| gate and up | 512 | 1.69x | 1.13x, and 1.19x against ik's fused op |
| down | 1, 4 | 0.86x, 0.89x | 0.98x, 0.97x |
| down | 512 | 1.44x | 1.25x |

At 512 tokens X1 makes the expert matmuls 1.44 to 1.69x faster than
mainline, and the repack is 13 to 25% faster again. At 1 and 4 tokens the
repack gains nothing. The op profile of a stack4 512-token prompt puts 26.8%
of the time in the three expert matmuls. A repack would therefore read a
prompt about 4 to 5% faster, and would not generate faster.

ik's `-rtr` cannot run in a server process here. It repacks the weights into
private memory, a copy of 175 GiB for each process. In queue 4 the `-rtr 1`
run of `llama-bench` ran out of memory and stopped the queue, so queue 4b ran
the rest without it. Without the repack, ik's `llama-bench` did pp512 84.5,
pp2048 87.3 and tg128 11.5 tok/s (`ik-rtr0.md`, not in the TSV). Stack3 did
95.3, 88.7 and 11.5 in the same queue.

### Pending

| cell | why |
|---|---|
| core alone at depth | only stack4 ran at 128k and 240k |
| U4's 2 MiB alignment: startup time and `compact_stall` | its commit asks for both before it is kept |
| M5 at depth | its cost grows with depth |

## Findings worth keeping

**Where a token goes.** A profile of one generate step (119 ms) puts 16.4% in
the recurrent-state `get_rows` and `cpy` of `cache_s_l`. Its rows are few and
wide, so most threads waited. I4A and I4B target this. In a 512-token prefill
graph (11.35 s), `concat` of `conv_state_at` takes 7.8%, because one thread
copies it alone. W1 fixes that. The two `dsv4_hc_post` ops take 4.7%.

**Where stack4 spends its time.** On stack4 a 512-token prompt graph takes
6.98 s, and a generate step on 16 threads 86 ms. The expert matmuls take 26.8%
of the prompt and 27.1% of a generate step. After a 32k depth, flash attention
is the largest op of a prompt, at 19.8%.

**Why master read prompts slower than the fork.** In the same round, master
read the 8k prompt 4.0% slower than the fork, and pp512 was 3.2% slower. Master
was 7.8% faster on tg128. Master fuses the hyper-connection maths into
`DSV4_HC_POST` (#28901). That removes about 770 graph nodes per token, which is
the tg gain. Its CPU kernel splits a flat index with three 64-bit integer
divides per element. The Zen 2 divider is not pipelined, so each call takes
5.5 ms against about 2.5 to 3 ms for the fork's separate ops. W2 rewrites the
kernel without the divides and recovers more than the loss.

**MTP greedy is not no-MTP greedy, on the base too.** With MTP, the target
verifies a batch of n-max + 1 tokens. A batched matmul sums in another order
than a one-token decode, so the logits differ in the last bits. In the base
smoke, one of two prompts gives a different reply after 264 characters. Compare
a candidate only with a base run in the same mode. The same holds for
`--spec-draft-p-min`, which makes the verify width vary.

**A small numeric change makes a discrete flip.** U4 and the first K1 changed
attention by an NMSE (normalised mean squared error) of at most 1e-4. QSA picks
its pool and the router picks 10 experts by top-k, so a tiny change can flip
one pick. After that the hidden state takes another path. U4 has a mean KLD of
0 at 8192, but all three greedy replies change and `explain` acceptance falls
13.7%. Over 16 prompts the mean acceptance does not move (queue 9). The
first K1 showed the same as a KLD of 0.0167 with 96.9% same top token. Treat
a numerically close patch as a quality change, and test it with KLD, PPL and
greedy.

**Flags on stack2, against stack2's own generate and prefill:**

| flag | change | result |
|---|---|---|
| `--spec-draft-n-max 2` | -4.1 to -13.3% | keep n-max 3 |
| `--spec-draft-n-max 4` | -6.2 to -11.5% | keep n-max 3 |
| 24 generate threads | -2.3 to -3.1% | keep 16 |
| 32 generate threads | -11.0 to -24.3% | keep 16 |
| `--spec-type ngram-mod,draft-mtp` | -1.4 to -4.8% | no gain from the n-gram chain |
| `-ub 1024`, `2048`, `4096` on prefill | +5.2%, +6.6%, +7.0% | one backend alone. With two backends at once the gain does not show, so 512 stays. |

## Follow-ups for the GPU box

`docs/GPU-FOLLOWUPS.md` lists every item below, and the GPU ideas of Strata
and upstream, with a priority and a way to test each one.

- **Test every patch in a CUDA build there.** None of these branches was
  built with `-DGGML_CUDA=ON`. The patches also change `ggml.h` and `ggml.c`,
  which every backend shares: Q1's top-k hint and U4's 2 MiB alignment.
- **Try the VRAM expert cache.** Upstream #29887 (open) keeps hot MoE experts of
  a host-memory model in VRAM.
- **Balance `--n-cpu-moe` again.** The CPU patches change how fast the experts
  in RAM run, so the best split between card and RAM can move.
- **Measure ubatch 4096 to 8192 for prefill.** A larger ubatch reads each
  expert's weights once for more tokens.
