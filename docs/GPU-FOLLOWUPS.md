# Speed work to test on the GPU box

This page lists the speed ideas for Qwen3.8-Flash-Next (`qwen4exp`, Q8_0) that
need a card to test. The CPU box (one EPYC 7502P, no card) found them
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

## Results on the test machine

The test machine is the GPU box: two Xeon Gold 6150 sockets of 18 cores (AVX-512
F/BW/VL, no VNNI), an RTX A4000 16 GiB on PCIe gen3 x8, ctx 150000. Every row
is one A/B in one session, the rounds alternating. "CPU run" is a CPU-only
server bound to node 0; "GPU run" is the gpu backend's layout (experts in RAM,
the rest on the card). The tool is `tools/op-profile.cpp`: a warm read of a
1024- or 2000-token prompt, and steps of 4 tokens (an MTP verify).

### Deployed

| change | conditions | baseline | with it | change |
|---|---|---|---|---|
| pin + core CPU patches (PR #3) vs the old fork | CPU-only server, node 0 idle, 120 / 2000-token prompts | 25.1-28.9 / 34.8-36.0 tok/s | 34.6-39.3 / 50.2-50.3 tok/s | prefill +38 / +42% |
| `GGML_OP_OFFLOAD_MIN_BATCH=1000000` on the gpu backend | GPU run, idle, 120 / 2000-token prompts | 8.8-11.0 / 29.5-30.0 tok/s | 61.7-75.8 / 111.5-112.1 tok/s | prefill 4-7x |
| `--cpu-moe-draft` (needed to fit ctx 150000) | gpu backend at ctx 130000, generate, 3 prompts x 2 rounds | 15.0-15.2 / 19.7-20.0 / 17.5-18.0 tok/s | 14.4-14.5 / 18.9-19.1 / 16.8-17.1 | generate -4 to -5% |
| `--backend-sampling` | gpu backend, temperature 1.0, 3 prompts x 2 rounds | 13.2-13.6 / 18.0-18.1 / 16.5-16.7 tok/s | 13.5-14.6 / 18.7-19.4 / 16.9-17.1 | generate +2 to +5% |
| `core/0018`: chunk work when the process is on one node | CPU run, node 0 idle, 2 rounds | verify 322.1, 316.5 ms; prompt 19.56, 19.18 ms/token | verify 304.0, 304.5 ms; prompt 19.21, 19.39 | generate +5%, prompt the same. PPL identical |
| the cpu readers at 17 threads, not 18 (`THREADS=17` on their rows) | live rel5 build, gpu0_0 generating 192 greedy tokens (code, prose) while both readers read a 14.7k-token prompt; 2 rounds a setting, router quiet at each start | 18: 16.2-16.9 / 13.6-14.9 tok/s, decode 175-189 ms a step; readers 43.9-44.0 tok/s | 17: 29.8 / 26.8 tok/s, decode 93 ms; readers 42.5 (16: 31.5 / 27.7, readers 40.7; 12: 32.1 / 28.4, readers 31.3). gpu0_0 alone: 31.1 / 27.5 | chat generate +76-80% while systemone reads, readers -3.4%. At 18 the two processes fill all 36 logical CPUs of a node and the spin barriers stall on any thread the OS deschedules. Draft, sampling and the server loop did not change (8.5, 0.03, under 1 ms a step) |

### Measured, not deployed

| change | conditions | baseline | with it | verdict |
|---|---|---|---|---|
| a fixed set of hot experts on the card, `exp/expertstats` + `tools/expert-cache-sim.py` | gpu0_0, routing counter on; 24 prompts of 450 tokens (code, prose, Norwegian, maths, tool-call JSON), set A trains the set, the disjoint set B scores it. A day of live traffic was all /v1/systemone (1 token out; its 4-token prompt tail repeats the same experts), so it does not count | a verify step reads 1240 experts, 6474 MB, 68.9 ms of CPU | hits / ms saved a step (oracle on set B itself): 0.5 GB 2.5% / 1.4 (1.6); 1 GB 4.2% / 2.4 (2.8); 1.7 GB 6.0% / 3.4 (4.2); 2.7 GB 8.2% / 4.9 (6.1); 4 GB 10.8% / 6.6 (8.3); 6 GB 14.3% / 9.0 (11.4). Train and score sets overlap 44% | parked: routing is flat and depends on the prompt. Above the 1 GiB fit floor about 0.7 GB is free, which is worth about 1.5 ms of a ~100 ms step. Each further 1 GB costs about 30k tokens of context for about +1.5% |
| fewer experts with reference-mass weights (arXiv 2609.04575), `exp/refmass` | CPU run, node 0, op-profile 3 rounds; llama-perplexity -b 8 -ub 8, 20 chunks, KLD against base at the same batch | verify 259.6 ms, PPL 11.617 | k8: 244.2 ms, KLD 0.140, same top 83.1%; k7: 236.3, 0.200, 78.9%; k6: 228.2, 0.260, 77.1%; plain renormalisation at k8: 243.0, 0.179, 80.2% | rejected: k8 is 3x the 0.047 calibration line for +6%. Reference mass beats plain renormalisation, as the paper says |
| tail skip (Strata ROUTE_TAIL_SKIP), `exp/tailskip` | CPU run, node 0, op-profile 4 rounds; llama-perplexity -ub 4, 10 chunks, KLD against base -ub 4 | verify 257.2 ms; noise floor (base -ub 512) KLD 0.040, same top 89.2% | R8 245.0 ms, KLD 0.112, 84.3%; R7 238.9, 0.158, 81.7%; R6 232.2, 0.215, 77.3% | rejected: R8 loses 2.8x the noise floor for +5%. Strata skips only experts outside VRAM; here every expert is in RAM |
| optional I1 + Q1, together | CPU run, node 0 quiet, 3 rounds (main session) | prompt 19.51 / 19.56 / 19.62 ms/token; verify 317.0 / 317.2 / 318.5 ms | prompt 18.10 / 18.35 / 18.52; verify 302.8 / 301.8 / 301.9 | conflicts with the row below: unresolved |
| optional I1 alone, Q1 alone | CPU run, node 0 quiet, 3 rounds B / I1 / Q1 (agent optsets) | prompt 19.79 / 19.84 / 19.56; verify 323.2 / 314.8 / 310.8 | I1: prompt 22.01 / 18.58 / 18.02, verify 316.1 / 307.5 / 312.1. Q1: prompt 19.14 / 18.93 / 20.07, verify 310.8 / 309.1 / 305.1 | no end-to-end gain beyond the baseline's spread (verify 12.4 ms). Q1 was faster at verify in every round, by 6 to 12 ms |
| quality of I1 and Q1 | 20 chunks of 512, KLD against the deployed build, which is deterministic (base against base: KLD 0, 100% same top) | PPL 11.5921 | I1: KLD 0.0449, same top 89.3%, PPL 11.7051 (the SIMD sigmoid alone: KLD 0.0451). Q1: KLD 0.0017, same top 99.3%, PPL 11.5974, identical for 3 chunks | I1: KLD at the level of any change of summation order here (a CPU-only run is 0.047 from a GPU run), so quality does not rule it out; its end-to-end speed gain is unproven. Q1 not bit-exact (router ties, unverified), small |
| MoE weighted sum where the experts run (agent moesum, `exp/moesum` 5ee87eeb4, `src/llama-graph.cpp`) | GPU run, node 0 quiet, 3 rounds, 1024-token prompt | prompt 8.38 / 8.39 / 8.47 ms/token; verify 136.5 / 132.9 / 134.1 ms | prompt 7.48 / 7.55 / 7.51; verify 131.6 / 130.4 / 132.8 | prefill +10.7% (2000 tokens: 8.42 -> 7.57). Verify about 2%, within noise. The boundary copy per layer at 512 tokens fell from 50 MB to 5 MB. 20 chunks: KLD 0.0447, same top 89.8%, PPL ratio 0.998 ± 0.005, against the GPU run; a CPU-only run gives KLD 0.0471, same top 89.0%. Ready to deploy as `patches/moe-sum-where-the-experts-run.patch` |
| Q8_0 expert rows read once for up to 4 tokens, with prefetch (agent kern4, `core/0020`) | CPU run, node 0 quiet, 3 rounds; kernel benchmark at the model's shapes | verify 311.9 / 311.2 / 309.6 ms; 4-token gate / down 597-604 / 612-622 us | verify 303.8 / 305.2 / 307.5; gate / down 543-557 / 547-559 | bit-exact. Kernel +9-10%, verify +1.7 to 2.8%. AVX-512BW was slower (568-588 us). Ready to deploy |
| #29796 rebased (fewer CUDA syncs), and split input copies queued between host and card (agent verifygpu, `exp/verifygpu` a5ff2d62b, 268a09ba9) | GPU run, node 0 quiet, 3 rounds; a callback-free tool, verify steps 2-31 | verify 128.5 / 124.3, 125.7 / 124.5, 126.8 / 125.6 ms | #29796 alone: the same. With the queued copies: 124.9 / 122.4, 123.1 / 122.2, 125.6 / 123.6 | generate about +2% (syncs 404 -> 78 a step), exact (PPL identical). #29796 alone: no gain. A host gate thread: no further steady gain, on hold |
| MTP draft depth: none, n-max 1 to 5 (agent mtpdepth) | test server in the gpu backend's layout, 4 prompts x temperature 1.0 (seed 42) and 0, 256 tokens, 2 passes in reversed order | n-max 3: 19.25 / 19.32 tok/s | no draft 12.76 / 13.05; n1 15.63 / 15.99; n2 18.24 / 18.47; n4 18.44 / 18.62; n5 17.95 / 17.90 | keep n-max 3. MTP is worth +49% here. A step costs 78 ms without a draft, 116 / 137 / 156 / 179 / 201 ms at n1-n5; acceptance at positions 1-4 is 0.81 / 0.63 / 0.49 / 0.34. n4 wins on code and reasoning at temperature 0 and loses on prose and lists: a case for adaptive depth (H4) |
| expert pages on the local node (R3 check) | CPU run on node 0, 2 runs before and after evicting node 0's model files and reading them again with `numactl --membind=0`; before, about 10% of the mapped expert pages were on node 1 | verify 314.5 / 313.9 ms; prompt 19.64 / 19.44 ms/token | verify 313.3 / 308.8; prompt 19.97 / 20.68 | no gain beyond noise; node 1 left as it is (it holds 7 GB of its expert pages and most of its draft on node 0) |
| MTP draft `hnorm` over all four streams, as vLLM, SGLang and TensorRT-LLM do (R6, agent hnorm, `exp/hnorm` a7e9b19c0) | test server in the gpu backend's layout, 10 prompts x temperature 0 and 1.0, 3 rounds | acceptance 0.682 (temp 0), 0.578 (temp 1.0); 19.22 / 17.27 tok/s aggregate | acceptance 0.645, 0.543; 18.54-18.63 / 16.63-16.71 tok/s | rejected: the reference form accepts fewer drafts here (-3.5% generate). Outputs identical. Lead: something else in llama.cpp's draft path may differ from the reference (the MTP block's rope_theta 1e7 is unchecked) |
| keep the scheduler on re-reserve, #28872 ported (R1, agent schedreuse, `patches/sched-reserve-keeps-the-scheduler.patch`) | test server in the gpu backend's layout, 1000-token cached prefix + 10-50 new tokens a request, 3 rounds, medians | time to first token with backend sampling: plain 1331-1374 ms, alternating with grammar 1352-1371 ms; without backend sampling 966-1002 / 962-976 | plain 1013-1036 ms, alternating 1020-1056 | about 300 ms saved per request after a plain one; backend sampling now costs 40-80 ms of time to first token instead of 330-380. Identical outputs. Ready to deploy. #29986 (R14): no effect here |
| the MoE sum patch + core/0020 + core/0021 + core/0022 together (agent integrate, `exp/integrate`) | test server in the gpu backend's layout, 3 rounds; profiler GPU and CPU runs, 3 rounds | server: generate 17.41 / 17.28 / 17.26 tok/s, 148.9-150.2 ms a verify step, 2000-token read 108.6-110.2 tok/s. GPU run: prompt 8.25 ms/token, verify 124.6 ms. CPU run: verify 315.5 ms | server: 18.38 / 18.22 / 18.28 tok/s, 133.9-135.1 ms a step, 121.5-123.1 tok/s. GPU run: 7.36, 112.1. CPU run: 308.5 | generate +5.6% (per step -10%; acceptance 0.540 -> 0.497 because the text differs), prompt read +11.9%. GPU-run KLD 0.0447, all from the MoE sum; CPU run bit-identical. Tool calls and grammar answers correct; one question's grammar_mass moved 0.68 -> 0.39. Ready to deploy |
| Strata GPU kernels (N10, agent stratakern): #413 DeltaNet 3 heads a warp, #188 GDN prefetch, #187 indexer keys read once; and a concat fix | GPU run, verify steps, 3 rounds; nsys kernel trace; test-backend-ops | verify 123.8 / 124.6 / 125.3 ms; card kernel time 24.3 ms a step | verify 127.1 / 123.3 / 123.5 ms; 23.3 ms | #413 slower (4 tokens 25.6 -> 29.9 us), reverted; #188 no change; #187 exact, gains only at long context (kv 32768: 190 -> 115 us); concat exact, 945 -> 97 us a step. End to end within the spread. Kept as core/0023-0025 |
| 2 MiB pages for the experts (R8, agent hugepages) | one 4-token MoE step on the real layer-0 experts, 300 steps, 3 rounds; kernel benchmark with and without THP | deployed file mmap, 4 KiB: 2209 / 2238 / 2224 us (93-95 GB/s) | anonymous 2 MiB: 2309 / 2325 / 2328; anonymous 4 KiB: 2301 / 2270 / 2304 | rejected: huge pages are no faster (the file mmap is about 4% faster). A no-root tmpfs huge=always mount works in a user namespace, if ever needed |
| MTP draft path against vLLM / SGLang / TensorRT-LLM, line by line (agent mtpparity, `exp/mtpparity` 84677fea2) | test server in the gpu backend's layout, 10 prompts x temperature 0 and 1.0, 3 rounds | acceptance 0.6746 / 0.5829; 22.1-22.7 / 20.1-20.2 tok/s | stale first draft-KV entry removed: 0.6773 / 0.5796, 22.1-22.3 / 19.9-20.1 tok/s | the inputs, conversion, layer, RoPE (1e7 in both), FFN and head match the reference; only the hnorm form differs, and the reference form lost again (-4%). The cache fix is correct but gives no speed; not deployed |
| Gumbel-coupled MTP drafts (R9, Strata #1281 ported; agent gumbel, `exp/gumbel` fda2c75e5) | test server in the gpu backend's layout, 8 prompts x 3 seeds at temperature 1.0, 8 at temperature 0, 3 rounds; node 1 busy | acceptance 0.544 (temp 1), 0.597 (temp 0); about 135 ms a step | acceptance 0.575 (95% CI +0.003 to +0.059), 0.598; the same step cost | +3.5% tokens a step at temperature 1.0; tok/s not shown above the round spread (15-20 tok/s, node 1 load). Greedy and PPL identical; a fixed seed gives other text. Rerun on rel3 (agent gumbel2), 4 rounds, order alternated: 20.61 -> 22.10 tok/s at temperature 1.0 (+7.2%, rounds 2-4), the candidate faster in every round; greedy identical. Ready to deploy as core/0034-0035 |
| small GPU kernels of a verify step (agent gpusmall, core/0026-0030) | GPU run, 3 rounds, node 1 idle; again with node 1 busy | verify 111.9 / 111.1 / 110.9 ms; card kernels 23.26 ms a step (3628 kernels) | verify 108.7 / 109.3 / 108.2 ms; 20.92 ms (3074 kernels) | generate about +2.4%, exact (bit-identical 4-token logits). With node 1 busy: faster in every pair by 0.9-1.7 ms. Ready to deploy |
| spin barrier inside a graph, and a fused small-batch MoE op (agent moebarrier, `exp/moebarrier` c23cd8d77, 6635eacfc, 2efebd55a) | CPU and GPU runs, 3 rounds, one instance on node 0 | CPU: verify 312.9 / 309.6 / 310.2 ms, prompt 19.8-20.6; GPU: verify 116.0-116.7 | spin: CPU verify 270.7 / 271.9 / 269.1 (-13%), prompt 19.6-19.8; GPU 114.6-115.0. Spin + fused: CPU 268.5-271.5, GPU 113.5-114.1 | OMP_WAIT_POLICY=PASSIVE made every ggml_barrier sleep in the kernel: 34% of a CPU verify step's thread time was barrier wait. Exact (PPL identical at ub 512 and 4). With the fused op and 128/256-row blocks (2efebd55a): CPU verify 260.5-262.1 ms (-15%), GPU 109.9-110.7 (-6%). Two busy instances on node 0: 365-370 -> 327-334 ms each. Ready to deploy as core/0031-0033 |
| adaptive MTP draft length 1-5 (H4, agent adaptdepth, `exp/adaptdepth` c620c122d) | test server in the gpu backend's layout, 8 prompts x temperature 0 and 1.0, 3 rounds, quiet box | pooled 22.38 / 22.36 / 22.54 tok/s | 22.51 / 22.56 / 22.57 | rejected: +0.1 to +0.9%, within the spread. It wins on json, sql, code and loses as much on lists and reasoning; each change of length costs a graph rebuild. Greedy text depends on the verify width, so no draft-length change keeps greedy output byte-identical |
| CPU expert phase from the GPU stream (R5, agent doorbell, `exp/doorbell` b71b6e369 single-thread gate; 138794077 host function) | GPU run, 3 rounds; test server, 3 rounds (base always first) | verify 113.5 / 112.1 ms (r2, r3); server 17.61 / 16.84 tok/s | gate: 112.1 / 111.9 ms; server 18.75 / 18.78. Host function: 116-118 ms | the launch gap per layer falls from 115 to 7.5 us, exact, but the profiler gain is within the spread; the server gain (+6 to +11%) needs a rerun with the order swapped. The host function was slower (the CPU split runs slower on CUDA's callback thread). Rerun on rel3 (agent doorbell2, 4 quiet rounds of 8, order alternated): generate +1.0% at temperature 0 and 1.0 (20.17 -> 20.37, 17.11 -> 17.29 tok/s), faster in every round, exact. Candidate, after a soak test (the host gate deadlocked once in an earlier form); integrated in rel/5 as core/0043-0044 |
| skip parking /v1/systemone conversations (agent park-worth) | cache events 7 Oct 09:30 to 8 Oct 08:00 (22.6 h, 1851 calls) | 440 systemone parks, 278 recalled (63%); 13.5 GB/h, 19 backend-s/h; a recalled large call about 47 s of backend time, a cold one about 94 s | not changed | rejected: the parks pay for themselves (about 570 backend-s/h saved against 19 spent). The 4671 parks of 7 October were the stale-claim bug (4525 before the fix at 09:09). A guard test pins the behaviour |
| the gpu backend on both sockets, each reading its own copy of the experts (agent dualsocket, `exp/dualsocket` b9dc6482e; LLAMA_NUMA_MIRROR, --numa distribute, 36 threads) | node 1 drained; GPU run 3 rounds in rotating order; test server 4 rounds, order alternated, 8 prompts, temperature 0 | rel3 on node 0: verify 118.6 / 119.5 / 119.3 ms, prompt 7.52-7.57 ms/token; server 20.69-20.73 tok/s | both sockets, local copies: verify 101.2 / 100.3 / 101.4 ms (-15%), prompt 5.83-5.85 (+29% read rate); server 22.91-23.08 tok/s (+10.9%). Both sockets without the second copy: verify 134.7-135.1 (worse) | exact (PPL and every greedy text identical). Needs node 1's cores, which two CPU readers use: the contended case is not measured |
| re-reserve only when the backend sampling graph changes (agent reserve2, core/0036-0038) | test server in the gpu backend's layout, a cached 1000-token prefix + 10-50 new tokens a request; on rel3 rounds 4-7, on gumbel2 2 rounds | time to first token, plain requests: 884-909 ms (rel3), 876 / 894 (gumbel2) | 836-864 ms, 824 / 837 | -45 to -57 ms a plain request, identical outputs. Alternating grammar and plain requests unchanged (a grammar turns backend sampling off). Ready to deploy |
| CUDA graphs survive a prompt read (agent graphwarm, `exp/graphwarm` 4aae8ded1: key = first node + first and last node shapes; sched_reserve resets the previous graph results) | profiler sequence prompt, verify, prompt, verify; test server 600-token prompts, 4 rounds AB BA AB BA | first two verify steps after a same-size prompt 270-272 ms; gen of 16 tokens 891-907 ms | 245-250 ms; 862-877 ms | about 30 ms a request, exact. Not when the KV size changed or requests are over 10 s apart (graph eviction). #29768 did not help. Candidate for the release after rel4 (overlaps the re-reserve patches); integrated in rel/5 as core/0040-0042 |
| prefill split: each layer's experts with 32 or more tokens of a ubatch on the card, the rest on the CPU, in parallel (R4, agent prefillsplit, `exp/prefillsplit` c8d5a0baf; LLAMA_MOE_SPLIT=32, GGML_CUDA_REGISTER_HOST=1 pins the mmapped experts) | GPU run, 3 rounds; test server 4 rounds, order alternated | prompt 7.67-7.69 ms/token (1024), 7.74-7.78 (2000); server 2000-token read 118.8-121.7 tok/s | 5.41-5.43, 5.52-5.54 (-29%); 163.9-166.1 tok/s (+37%) | generation not slower; KLD 0.0452, same top 89.1% (calibration line 0.047). Pinning is required (pageable: 7.24 ms/token) and takes 17 s at the first prompt. A layer's 42-45 experts of 32+ tokens carry 52% of its routed slots. Candidate for the release after rel4, tested with the dual-socket change; integrated in rel/5 as core/0045-0046 |
| N1 expert cache, #29887, 1500 MiB | GPU run, ctx 150000, 3 prompts x 2 rounds | 14.5-14.8 / 18.9-20.2 / 16.9-18.7 tok/s | 1.8-1.9 / 2.1 / 2.0 tok/s | rejected: 0.00% hits on this card |
| upstream MoE cache #30966, `--moe-cache-mib` with `--moe-cache-cpu-share` (misses run on the CPU), rel8 (run/exp/p5-moe2, p5-moe3) | gpu0_0 layout, ctx 200000, DFlash2 n3, 4 coding prompts, temp 1 top-k 20, 2 rounds | 36.91 tok/s; 69.4 ms decode a step | 960:1 28.58 (-23%), 1984:1 29.21 (-21%), 1984:0.95 21.42 (-42%); 1984:1 decode 91.2 ms. Hits 7.6-15%. Of the +21.8 ms, uploads are ~5 ms; the rest is one more split, ~2 blocking syncs and a merge in each of 48 layers | rejected. A locked set of hot experts is no better: the best fixed 1984 MiB set hits 12.4%, the LRU 12.2%, and the split stays, so >= 12% slower |
| `--spec-draft-p-min 0.5` (H3) | gpu backend, temperature 1.0, 2 rounds | see `--backend-sampling` baseline | 12.9-13.4 / 17.3-17.6 / 15.3-16.3 tok/s | rejected: -2 to -5% |
| threads 14 / 16 / 17 / 18 (`-t` = `-tb`) | CPU run and GPU run, node 0 quiet, two passes in reversed order | 18: GPU prompt 8.41, 8.37 ms/token; CPU prompt 20.27, 19.61 | GPU prompt 17: 8.69, 8.72; 16: 9.16, 9.02. CPU prompt 17: 20.25, 20.40; 14: 24.09, 23.51 | keep 18. Verify: no count beats the spread (up to 21 ms CPU, 4 ms GPU). A 4-token verify runs on the `-tb` pool, so `-t` alone changes nothing there |
| 36 threads (hyperthreads) for the experts | test-backend-ops, model shapes, box busy | 4-token matmul 0.83-0.86 ms | 10.9-12.1 ms | rejected |
| 72 threads (hyperthreads, both sockets) on the gpu backend, moved with `THREADS=` through bin/restart-backend.sh | direct /completion on gpu0_0, 2000-token prompt, cache off, 256 greedy tokens, 3 reps, split warmed first | prefill 223.5 tok/s, generate 38.8 | prefill 190.4, generate 15.8 | rejected: generate -59%, prefill -15%; keep 36 (18 a socket). A first A/B passed `THREADS_ENV=`, which common.sh clobbers (`THREADS_ENV=${THREADS:-}`), so it was a false null; `TB` is also dead on gpu0_0 (its script passes no `--threads-batch`) |

### Where the time goes (op-profile, GPU run, ctx 150000, idle)

- 2000-token prompt, 9.2 ms a token: the CPU expert matmuls take 82% (gate
  29%, down 28%, up 25%). The card, the copies and the waits take 17%.
- A 4-token verify step, 145 ms: the CPU expert matmuls take 74%, the card,
  copies and waits 23%.
- At 4 tokens the expert matmul reads its weights at about 84 GB/s, against
  about 128 GB/s in theory for one socket.

### Where a verify step goes on the card (nsys, deployed build, GPU run)

Per 4-token step of about 143 ms: CUDA graph execution 23.4 ms (48 per-layer
graphs, about 75 nodes each); host-to-card copies 3.3 ms (48 expert outputs
of 400 KB); card-to-host 1.1 ms; host time in CUDA calls while the card idles
10.5 ms (graph launches 114 us each, 5.4 ms; 404 stream syncs). The CPU and
llama.cpp take the other 105 ms. The first two steps after a prompt take
about 210 ms each: they build the CUDA graphs for the new batch shape.

### Where the card's 24 ms of a verify step go (nsys, kernel level)

Dense Q8_0 matrix-vector products (MMVQ) take 61%, at 340 to 400 GB/s for
the large weights, near the A4000's 448 GB/s; the small-K hyper-connection
`hc_up` runs at about 145 GB/s (2.35 ms a step). Then `quantize_q8_1` 4.7%
(665 calls), the F32 router matmul 3.7% (16 blocks), GATED_DELTA_NET 3.1%,
GET_ROWS 2.0%, the indexer 0.3%. The kernels Strata tuned are a small share
here at short context.

### The release in service (llama.cpp-rel81 at ctx 262144, 4 December 22:51)

rel/8.1 is rel/8 + core/0049 (upstream #33537, author LLLeix) + core/0050
(upstream #33007, author Aman Gupta) + optional I1 and Q1. All three backends
run it with `DRAFT_TYPE=dflash2` and `CTX=262144`, the model's n_ctx_train. The
reader rows set `LLAMA_KV_ROWS_DISABLE=1`. `PARK_BUDGET_GB` went from 128 to
144: a full conversation copy is about 8.5 GB at 262144.

What each change does (run/exp/p5-readers81, ab-262k, p6-depth; drained
windows, production sampling):

| change | gpu0_0 VRAM | gpu0_0 generate ms/step | reader read 14.7k | reader generate step | quality |
|---|---|---|---|---|---|
| #33537, the DFlash draft graph computes only the rows it uses | +424 MiB free | same | +0.1% | | greedy text identical |
| #33007, QSA through K/V row lists | +230 MiB free | same, within 1% | -5.1% (44.46 to 42.18) | -0.8% | KLD 0.011 |
| I1 + Q1 (CPU only) | none | greedy text identical | +6.3% (44.42 to 47.23) | -4.1% | KLD 0.020 (20x512), 0.012 (32k x 2); line 0.047 |
| `LLAMA_KV_ROWS_DISABLE=1` on rel8.1 readers | | | 47.12, rel8.1 without it 44.58 | | the rel8 graph |

- #33007 turns the row lists on for any 1-slot backend. rel8 used them only
  with a unified KV cache, and the readers run without one. So the switch
  gives the readers exactly the rel8 graph. gpu0_0 keeps the row lists and
  their 230 MiB.
- Fit at 262144 in the gpu0_0 layout: 1967 MiB free after start, 1141 after
  a generate. Without #33007 (#33537 alone) 256000 is the largest with 1 GiB
  free.
- Depth, rel8 230k against rel8.1 262144, ABBA in 2 windows, ms/step at 64k:
  79.8-80.3 against 80.2-80.9; at 124k: 81.4-83.0 against 82.1-83.1. Equal.
  rel8.1 at 249856 tokens: 84.9 / 85.8 ms/step (temp 0 / 1).
- Whole stack (ab-262k, rel8.1 everywhere without the switch): every route
  answered over 6 rounds. Generate tok/s was +2 to +8%, but that follows
  acceptance: #33007 changes the temp-0 text (prose accept 53.7 to 59.2%).
  Per step it is equal.
- After the deploy (tools/path-bench.py route): every call answered. A
  conversation read on cpu1_0 (switch on) moved to gpu0_0 with its 3
  checkpoints and the draft state.

8 December: llama.cpp-rel811 = rel8.1 + core/0051. Since rel8 every image
request failed with HTTP 500 `failed to process speculative batch` (96 times
in the gpu0_0 logs, 45 on the readers). The DFlash draft skips an image's rows,
and its cache then refused the text after it, at the image's position span
later. A conversation that failed once kept failing. core/0051 fills the hole
with zero features. After the deploy: 4 image turns through the router, 200
each, drafts accepted (33-37 of 76-86); route check every call answered;
1173 MiB VRAM free after them. `bin/qwen-mtp-cpu.sh` now sets
`LLAMA_KV_ROWS_DISABLE=1` itself, so no reader row can leave it out.

### A release before (llama.cpp-rel8 with DFlash2, 4 December)

rel/8 is upstream master `ee4671584` (2 December) + the server patches +
core/0001-0048. `patches/README.md` lists the patches upstream replaced. All
three backends ran it, with `DRAFT_TYPE=dflash2` and `CTX=230000`.

rel7 against rel8, both with the MTP draft (tools/ab-all.sh,
run/exp/p4-rel7-rel8, ABBAAB, round 1 of each tool dropped):

| path | rel7 | rel8 | change |
|---|---|---|---|
| gpu0_0 generate alone, code / prose, temp 0 | 34.08-34.33 / 30.18-30.34 tok/s | 35.84-36.56 / 33.38-33.41 | +5.1% / +10.4% |
| the same under reader load | 32.42-33.93 / 29.21-29.79 | 34.73-34.88 / 31.84-32.90 | +4.8% / +10.2% |
| gpu0_0 cold read 3.5k / 12k | median 222 / 217 | 230 / 226 | +4.0% / +4.3% |
| reader cold read 14,704 tokens | 42.60-42.69 | 42.49-42.63 | -0.35% |
| routes | all answered | all answered | |

The reader loss shows only while gpu0_0 generates. Alone, op-profile gives
21.92 ms a token on rel8 against 21.94-21.96 on rel7, with equal op tables.
The likely cause: rel8's gpu0_0 does about 5% more CPU MoE work a second and
takes that much more of the shared memory bandwidth.

Generate at depth, production sampling (temperature 1, top-k 20, top-p 0.95,
min-p 0), MTP n-max 3, tools/depth-bench.py, tok/s at 32k / 64k / 96k / 127k:
rel7 25.5 / 18.4 / 17.8 / 16.0, rel8 29.4 / 29.1 / 28.3 / 27.1 (+15% to
+70%). A step grows by 0.56 ms per 1k tokens of context on rel7 and by 0.054
on rel8. The production log shows the same fall on rel7: 30.2 tok/s at 0-32k,
22.9 at 64-96k.

DFlash2 (`incoai/Qwen3.8-Flash-Next-DFlash2-GGUF` Q8_0, upstream #30927) in
place of MTP. At ctx 130000 it uses 2.6 GiB less VRAM than MTP (11280
against 13990 MiB after a generate), and its draft KV is 50 MiB at any
context. That buys ctx 230000: 13521 MiB used after start,
about 1.9 GiB free after a generate. 262144 left 982 MiB, under the 1 GiB
floor. With core/0048 its drafts follow the target's sampler. Depth A/B, 2
windows in alternating order, n-max 3 for both (a verify step of more than 4
tokens loses QSA's fast path):

| depth | temp | MTP | DFlash2 | change | accepted MTP / DFlash2 |
|---|---|---|---|---|---|
| 64k | 1 | 29.0 | 25.9 | -3.1 (-10.8%) | 49% / 36% |
| 127k | 1 | 30.6 | 27.8 | -2.8 (-9.2%) | 55% / 43% |
| 64k | 0 | 30.1 | 27.0 | -3.1 | 52% / 39% |
| 127k | 0 | 30.3 | 27.5 | -2.7 | 54% / 42% |

The gap is the draft's own acceptance, the same at temperature 0 and 1. The
user chose the context over the 3 tok/s (4 December): long tasks in large
codebases need it more.

The whole stack, rel8 MTP ctx 130000 (A) against rel8 DFlash2 ctx 230000 (B)
(tools/ab-all.sh, run/exp/ab-dflash2, ABBAAB, 4 December 00:06-02:40, round 1
and the first round inside each tool dropped):

| path | A | B | change |
|---|---|---|---|
| gpu0_0 generate alone, code / prose, temp 0, short prompt | 36.03 / 33.39 tok/s | 34.35 / 31.21 | -4.7% / -6.5% |
| the same under reader load | 34.31 / 31.66 | 33.18 / 29.79 | -3.3% / -5.9% |
| gpu0_0 cold read 12k | 227.6 (223.4-228.2) | 228.5 (223.7-231.1) | +0.4% |
| gpu0_0 cold read 3.5k | 227.8 (225.4-230.1) | 218.6 (214.0-235.0) | -4.0% |
| reader cold read 14,704 tokens | 42.50 / 42.49 | 43.98 / 43.80 | +3.5% / +3.1% |
| routes | all answered | all answered | |

The readers read faster: DFlash2's draft costs less over a prompt on the CPU
than MTP's layer. A reader's DFlash2 draft state reaches gpu0_0 in the slot
file (gpu0_0 log: "restored the draft state (40.069 MiB)", written by
cpu1_0). The 3.5k read loss is open: 4 of 6 DFlash2 reads fell below MTP's
lowest, and the 12k read shows none.

Open: since rel8 the server restores a cleared idle slot from its RAM prompt
cache (upstream #30498, #30997; tests/live/README.md). Whether that cache
could replace the router's slot files is not measured.

### A release before (llama.cpp-rel7, 14 October)

rel/7 is rel/6 + core/0053: two Q8_0 expert rows per 512-bit register in the
multi-column dot. On gpu0_0, 4 alternating rounds, greedy 192 tokens: code
30.93-31.15 to 33.60-34.02 tok/s, prose 27.46-27.69 to 29.88-30.11 (+8.7%);
prompt reads unchanged. Each socket of the gpu backend sees about half the
union of a verify step, where the old kernel was compute-bound; the CPU-only
verify step (union 28 on one socket) did not change. Where a step's expert
time goes (exp/bwgap, CPU-only): the fused MoE op reads 94.2 GB/s in a real
step, the same as the kernel bench; the 84 GB/s figure came from
OP_PROFILE_OPS, which runs the ops unfused with a sync per node.

### A release before (llama.cpp-rel6, 14 October 04:50)

rel/6 is pin 8e1642198 + patches/ + core/0001-0052: rel5 with core/0048
(GGML_OP_STATS), 0049 (generate step timings in `timings`), 0050 (no custom op
behind a host gate: the MoE split could hang there), 0051 (the fused CPU MoE
FFN skips a -1 id) and 0052 (comments). All three backends run it; the cpu
readers at 17 threads. Against rel5 + 0048 + 0049 on gpu0_0, 3 alternating
rounds: read 3.5k tokens 233.6-234.1 against 228.1-234.3 tok/s, 12k tokens
227.1-227.8 against 223.3-228.4, generate code 31.06-31.49 against
31.02-31.22, prose 27.59-27.85 against 27.72-27.81. No cost from 0050.

### A release before (llama.cpp-rel4, 8 October 15:15)

Patches through core/0039: rel3 plus the Gumbel-coupled drafts (0034-0035),
re-reserve only when the backend sampling graph changes (0036-0038) and each
socket reading its own copy of the experts (0039). PPL identical to rel3 at
ub 4. The gpu backend runs on both sockets (NODE=0,1, --numa distribute, 36
threads, LLAMA_NUMA_MIRROR) and reads every path under the reader-speed
router; cpu0_0 and cpu1_0 are the CPU readers, cpu1_1 is gone. First chat
after the restart: read and generated on the gpu backend at 29.0 tok/s.
Two router faults kept the gpu backend off /v1/systemone at first (37a1b49:
the guard reserved it for typed turns that never move; 120efeb: its read rate
came from 46 tokens of smoke tests). After both: the peer's 28-case subset
took 5m56s at concurrency 3 (8m06s before the fixes); seconds a call:
gpu0_0 27.3 (12 calls), cpu1_0 41.9, cpu0_0 44.5. No outcome moved.

### The release after (llama.cpp-rel5, in the tree, 8 October 21:48)

Patches through core/0047: rel4 plus the three candidates measured below, their
tests, and a radix-select for the QSA indexer's wide top-k. core/0040-0042 key a
CUDA graph by the first and the last node's shape and keep the previous graph
results when the scheduler re-reserves (agent graphwarm, about 30 ms a request);
core/0043-0044 queue a CPU split behind the GPU split's host gate (agent
doorbell2, +1.0% generate on rel3); core/0045-0046 split a prefill ubatch's
experts between the card and the CPU (agent prefillsplit, +37% read on the gpu
backend); core/0047 radix-selects a wide top_k when CUB DeviceTopK is
unavailable (CCCL before 3.4.3, which is the test machine's 3.3.4) - the QSA indexer's
top_k over pooled keys, wide at long context. test-backend-ops perf -o TOP_K,
us/run against the argsort fallback: median 1.91x over 66 shapes with
ncols >= 8192 (ncols 131072 up to 10x), below the threshold unchanged;
correctness 525/525. Built as `llama.cpp-rel5` (ad2bd118b) and pointed at by
`SERVER_MTP`; `test-moe-split` and `test-backend-sched-host` pass. `start-all.sh`
warms the gpu backend once (a ~130-token prefill, then the slot is erased), so
the one-time expert pin is paid at startup instead of by the first turn;
`WARM_MOE_SPLIT=0` skips it. Not measured together yet: the prefill split is
inert without `LLAMA_MOE_SPLIT=32` and `GGML_CUDA_REGISTER_HOST=1`, and the
doorbell host gate still wants a soak test. The release is not declared until
the joint A/B runs.

### The release before (llama.cpp-rel3, 8 October 07:05)

Patches through core/0033. Against llama.cpp-live, profiler, 2 rounds: GPU
verify step 112.2 to 103.0 ms (-8%), CPU verify step 300.6 to 254.9 ms (-15%),
prompts the same; PPL identical at ub 4 and 512. Generating directly on the
gpu backend, warm: 27.7-30.7 tok/s against 24.9-27.1. A chat turn handed off
to the gpu backend generated at about 9 tok/s (about 360 ms a step) only as
the first work of a freshly restarted gpu backend whose model pages were out
of the page cache (1.39 million major faults); warm, a hand-off from either
node runs at 122-144 ms a step. Since 07:05 llama.cpp-rel3 is in service:
rel2 plus a slot file that carries the MTP draft's KV (a restored slot drafts
as the server that saved it: 75/154 drafts accepted against 70/170 on a long
prompt). After its restart the gpu backend took 0 major faults and handed-off
turns ran at 122-128 ms a step. A gpu backend with
"prefill": true lost chat generation to the cpu readers; it reads
/v1/systemone only.

### Facts about this box

- The ggml-org draft must be the 30 September upload. The 9 September file
  gives the MTP layer a compress ratio of 0, and the server aborts at load
  with `GGML_ASSERT(buffer) failed`.
- #29887 now needs upstream 6753a033f first: it was rebased after this page
  checked it.
- This model is sensitive to the order of f32 sums: a CPU-only run and a GPU
  run of the same build differ by mean KLD 0.047 and 11% of top tokens over
  20 chunks. Judge a change's KLD against that line, not against 0.
- The live model's experts are a file mmap on 4 KiB pages (`FilePmdMapped`
  0 kB). Huge pages were measured and do not help (see the table).
- The CPU backends' compute threads are bound to their node, but ggml clears
  the main thread's affinity after a graph, so it may run on the other
  socket (cpu1_0: 39 threads on 18-35,54-71, the main thread on 0-71).
- Load on node 1 moves node-0 numbers: the same CPU-run setting read prompts
  at 19.6 to 20.3 ms/token with node 1 busy and 18.7 to 18.8 with it idle.
  Compare only inside one session's alternating rounds.
- CUDA graphs are captured per GPU split, that is per layer between two CPU
  expert phases.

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
   `CPU_OPTIONAL= BUILD=0 DIR=$PWD/llama.cpp-main tools/get-llama.sh`.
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
  `~/llama-arbiter-bench` on the CPU box into `BENCH`.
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
