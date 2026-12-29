#!/usr/bin/env bash
# Copy to config.local.sh and edit. That file is not tracked, so no local
# path reaches the repository.
#
# bin/common.sh reads it first, so every launch script, the prefill harness
# and the experiment runners see it. Export any name the router reads: the
# router is a separate process.

# Where the weights are. Default: models/ in the checkout, which suits one
# socket. Two sockets want one copy each on the fastest disk, as separate
# files. A hard link or a reflink shares the page cache, which the second
# copy exists to avoid. Exported, because the prefill harness is a separate
# process.
# export MODELS=/mnt/nvme/models
# export MODELS2=/mnt/nvme/models-node1

# Where llama-server is. Default: the patched llama.cpp that tools/get-llama.sh
# builds under the checkout. patches/README.md says what the patches do and why.
# SERVER_MTP=/opt/llama.cpp/build/bin/llama-server
# A new build can go in its own directory while the old one keeps serving:
# DIR=$PWD/llama.cpp-<release> tools/get-llama.sh builds all of
# patches/ on the pin in patches/llama-ref. Point SERVER_MTP at it, and keep
# the one before it for a rollback. A slot file saved on ee4671584 restores
# on dd3417bdc, and the other way round.

# A different model. MODELS only moves the directory, so a model with another
# name needs these too. DRAFT is the draft model, of the kind DRAFT_TYPE
# names (bin/common.sh has the two kinds). With no draft, leave the
# --model-draft flags out of ARGS.
# MODEL_Q8=$MODELS/my-model-00001-of-00004.gguf
# MODEL2_Q8=$MODELS2/my-model-00001-of-00004.gguf
# DRAFT=$MODELS/my-draft.gguf
# DRAFT2=$MODELS2/my-draft.gguf
# MMPROJ=$MODELS/mmproj-F16.gguf      # vision. VISION=0 starts without it.

# The draft kind, the same on every backend of one model: a slot file carries
# the draft's state, and a backend with another kind drops it. mtp (default),
# dflash2, or none for a model with no draft. dflash2 needs a llama.cpp with
# upstream #30927 (rel8 or newer). It costs less VRAM than mtp, which can go
# to CTX, and generates a little slower.
# export DRAFT_TYPE=dflash2

# tools/ab-all.sh restarts every backend with SERVER_MTP_AB, CTX_AB or
# DRAFT_TYPE_AB in the environment. A setting here that should take part in
# such an A/B reads its *_AB name first:
# export SERVER_MTP=${SERVER_MTP_AB:-/opt/llama.cpp/build/bin/llama-server}
# export CTX=${CTX_AB:-150000}
# export DRAFT_TYPE=${DRAFT_TYPE_AB:-mtp}

# Threads per backend. Default: the physical cores on the node it is bound
# to, which is usually right.
# THREADS=18

# One NUMA node: nothing to bind away from, so no numactl and no --numa.
# export NUMA_MODE=off

# A podman container for the tool calls --agent makes, and the MCP servers it
# reaches, for a launch script that calls tools_args. Unset: no tools sandbox.
# TOOLS_CONTAINER=llama-tools
# MCP_CONFIG=/srv/llama-tools/mcp-servers.json

# Context per slot. Every backend of one model must use the same number: a
# conversation that outgrew one can never move back to it. 150000 needs about 15.3 GiB of
# VRAM at f16 KV, about 36.5 KiB a token. Size it to your own card;
# docs/LAYOUT.md has the measurements. NGL and N_CPU_MOE divide the model
# between card and RAM. A lower N_CPU_MOE keeps more experts on the card and
# needs the VRAM to hold them.
# export CTX=150000
# export N_CPU_MOE=48
# export NGL=99

# Where a run writes logs, pids, saved slots and cache events. Default: the
# checkout's run/. Exported, because the router reads it too. A router that
# looks anywhere but --slot-save-path finds no caches.
# export RUN=/var/lib/llama-arbiter

# More than one backend: one table, the JSON file ROUTER_BACKENDS names.
# The router sends turns by it, and start-all.sh starts each row with a
# "launch": its script, then VAR=value words. A row with no launch runs
# somewhere else. The port is the url's, and the model is ALIAS: a launch
# that sets PORT, ALIAS or SLOT_DIR is refused. `python3 -m router.rows`
# (PYTHONPATH=bin) prints the rows the scripts start. With no table: one
# instance on :8080 that reads and generates, launched with qwen-mtp.sh.
#
#   [{"name": "gpu0_0", "url": "http://127.0.0.1:8080", "pref": 0,
#     "prefill": true, "generate": true, "node": 0, "launch": "qwen-mtp.sh"},
#    {"name": "cpu1_0", "url": "http://127.0.0.1:8081", "pref": 1,
#     "prefill": true, "generate": true, "node": 1,
#     "launch": "qwen-mtp-cpu.sh SLOTS=1 NODE=1"}]
#
# The launch lines below show the words. One socket and no GPU: two readers
# over every core, and a generator that floats over the same cores.
#
#   pre0 :8080  "launch": "cpu-prefill.sh  CPUSET=0-31 THREADS=32"
#   pre1 :8081  "launch": "cpu-prefill.sh  CPUSET=0-31 THREADS=32"
#   gen0 :8082  "launch": "cpu-generate.sh CPUSET=0-31 THREADS=16 SLOTS=2"
#
# Launch variables beyond CPUSET, THREADS and SLOTS:
#   NICE       any row: the backend starts through `nice -n $NICE`. Unset: nice 0.
#              A NICE that is not a whole number stops the start.
#   STRICT     cpu-generate.sh: 1 pins one thread to each cpu of CPUSET.
#              Default 0. STRICT=1 needs CPUSET. A cpu-prefill.sh row is
#              always strict.
#   PIN_BATCH  1 pins the batch pool the same way. Without it only the
#              single-token pool is pinned, and where the batch pool runs
#              depends on what the server ran first. Default 0.
#
# Several generators, each on its own cpus, and a reader on the others. The
# numbers only show the syntax. The right values depend on the machine:
# docs/LAYOUT.md says how to measure them.
#
#   pre0 :8080  "launch": "cpu-prefill.sh  CPUSET=8-15 THREADS=8 NICE=10 PIN_BATCH=1"
#   gen0 :8082  "launch": "cpu-generate.sh CPUSET=0-3  THREADS=4 STRICT=1 PIN_BATCH=1 SLOTS=1"
#   gen1 :8083  "launch": "cpu-generate.sh CPUSET=4-7  THREADS=4 STRICT=1 PIN_BATCH=1 SLOTS=1"
#
# Each row also says what its instance may do: "prefill" and
# "generate". "pref" orders the instances a turn would rather generate on,
# lowest first. A turn read on one instance moves to the best pref in that
# order that generates and can take it, if that one comes before the reader;
# otherwise it is answered where it was read. Generators of one pref are
# peers: a turn takes whichever has a free slot, and the turns that wait for
# one share one queue, first come, first served. A turn read on one peer is
# not moved to another: the move costs a copy and buys nothing.
# Prefill off: an instance that only answers. Generate off: read for the pool
# and hand every turn on. The router refuses a table with nothing to prefill
# on, nothing to generate on, or an instance that does neither.
#
# "prefill" can also list the paths an instance reads for. At least one
# instance must read every path. "generate" can list paths the same way, and
# at least one instance must generate every path. A reader set to
# "generate": ["/v1/systemone"] answers a typed question where it read it,
# because carrying the state to write one token costs a park and a recall.
# Chat still moves to a generator. koishi's cpu readers run this way, and so
# should the readers of any table that splits reading from generating:
#
#   pre0 :8080  "prefill": true,  "generate": ["/v1/systemone"]
#   gen0 :8082  "prefill": false, "generate": true
#
# With two generators, gen1 has the row of gen0 on its own port and the same
# pref, so the two are peers:
#
#   {"name": "gen1", "url": "http://127.0.0.1:8083", "pref": 0,
#    "prefill": false, "generate": true, "node": 0}
# A prompt is read on the free reader with the highest measured prompt rate,
# after the rule that keeps two reads off one socket. A reader that turns
# move to reads only what it should finish before the first turn that needs
# it to generate: none waiting to generate there, and every read in flight
# whose turn moves there ends later. So a gpu that reads every path reads
# short prompts and quiet-time long ones, and stays free for the rest.
#
# koishi runs gpu0_0 with "prefill": ["/v1/systemone"]. Before the rules
# above, "prefill": true made it one reader among four: the router read on it
# last, and a cpu reader kept the turn it read, so chat generated on a cpu at
# 5-7 tok/s instead of the gpu. With them, the table to try is gpu0_0
# "prefill": true, pref 0, and the three cpu readers at one shared pref 1.
# It first went back
# to false: the gpu read 120-token questions at 9.4 tokens/s, because each
# batch copied the experts over PCIe. With GGML_OP_OFFLOAD_MIN_BATCH high
# (bin/qwen-mtp.sh) it reads them at about 68, against 37 on a cpu socket.
#
#   [{"name": "gpu0_0", "url": "http://127.0.0.1:8080", "pref": 0,
#     "prefill": false, "generate": true,  "node": 0},
#    {"name": "cpu1_0", "url": "http://127.0.0.1:8081", "pref": 1,
#     "prefill": true,  "generate": true,  "node": 1}]
#
# koishi runs the gpu backend on both sockets (core/0036): each socket's
# threads read the experts from that socket's own copy of the model files.
#   "launch": "qwen-mtp.sh BATCH=512 UBATCH=512 NODE=0,1 NUMA_MODE=distribute LLAMA_NUMA_MIRROR=1:/mnt/nvme/models/=/dev/shm/numa-mirror/qwen38/"
# The same works for any launch script, with or without a card: a two-socket
# CPU box takes the same NODE, NUMA_MODE and LLAMA_NUMA_MIRROR in its launch.
# LLAMA_NUMA_MIRROR=node:from=to names where node's copy of each file under
# from is. A copy under /dev/shm needs no second copy on disk: prime makes it
# from the first copy at each start, bound to that node (bin/copy-pages.py),
# and the backend's stop drops it, because the kernel cannot evict tmpfs.
# /dev/shm must hold one copy of the model (default size: half the RAM). A
# copy on disk also works; prime then reads it in and moves its pages to the
# node (bin/place-pages.py). Both copies must be on their own node: a page
# stays where it was first read, and Qwen4 ran 22% faster once every page was
# on its node (koishi, 11 Dec 2026).
# and one CPU reader per node (cpu0_0, cpu1_0), each at THREADS=17: at 18 a
# reader and the gpu backend fill every logical CPU of the node, and the gpu
# backend generated at half speed while the reader read. With node 1 to itself it
# generated 10.9% faster and read prompts 29% faster than on node 0 alone.
# export ROUTER_BACKENDS=$ROOT/backends.local.json

# Two models side by side. A row's "model" is the model's name, which a
# client sends and the backend reports (its ALIAS). Its launch sets the rest:
# MODEL (the weights file), DRAFT and DRAFT_TYPE, CTX, and the sampling as
# TEMP, TOP_P, TOP_K and MIN_P. A launch that sets MODEL also sets DRAFT (or
# DRAFT_TYPE=none) and MMPROJ (or VISION=0). A value the launch sets wins
# over the same name in this file. Launch values are not expanded: write
# whole paths. The names here are examples.
#
# export DEFAULT_MODEL=alpha
#   a0 :8080  "model": "alpha", "launch": "qwen-mtp.sh"
#   b0 :8084  "model": "beta",  "launch": "cpu-generate.sh MODEL=/srv/models/beta-Q8_0.gguf DRAFT_TYPE=none VISION=0 CTX=65536 CPUSET=0-15"
#
# Every row names its model, and DEFAULT_MODEL must be one of them. A
# request whose `model` field names a model goes to that model's backends. Any other name goes to DEFAULT_MODEL. The router refuses a table
# where some rows name a model and others do not, and checks each model's
# rows as a table of their own. The object form carries settings for each
# model: effort_map, park_budget_gb, block_budget_gb, park_min_tokens and
# park_floor_mib. A model without one takes the global value.
#
#   {"models": {"beta": {"effort_map": "medium=high", "park_budget_gb": 64}},
#    "backends": [
#     {"name": "a0", "url": "http://127.0.0.1:8080", "pref": 0,
#      "prefill": true, "generate": true, "node": 0, "model": "alpha",
#      "launch": "qwen-mtp.sh"},
#     {"name": "b0", "url": "http://127.0.0.1:8084", "pref": 0,
#      "prefill": true, "generate": true, "node": 0, "model": "beta",
#      "launch": "cpu-generate.sh MODEL=/srv/models/beta-Q8_0.gguf ..."}]}
#
# The default model keeps RUN/slots and BLOCK_DIR. Every other model keeps
# its files in a folder of its name in each. The table gives each launched
# row its SLOT_DIR, so the backend writes where the router reads. Make the
# model that ran before the default at the first start that names models: that start marks the
# files already there as the default model's, and another model's backends
# refuse them, which deletes them. A later start with another DEFAULT_MODEL
# stops and says how to go on.

# Two models on one card (README.md, "Two models on one card"). The models
# take turns: start-all.sh starts the rows of the model in RUN/card-loaded
# (else DEFAULT_MODEL), and the router swaps when a request for the other
# model waits and the card is idle.
# export CARD_TURNS=1
# export SWAP_CMD=$ROOT/bin/swap-model.sh   # run as SWAP_CMD OLD NEW
# export CARD_TURN=900         # s each model keeps the card while others wait
# export CARD_IDLE=60          # s idle before a model hands the card over early
# export SWAP_UP_TIMEOUT=600   # s a swap waits, after SWAP_CMD, for the router
#                              # to see the new backends up. SWAP_CMD itself
#                              # waits up to 2400 s for each backend's start.
#
# Each model's template knows its own effort levels, and refuses the others.
# Qwen4's knows xhigh, high (its default), low and off; without a map the
# router sent it medium as is, and cut xhigh to the default. koishi's table:
#   {"models": {"qwen4-35b-a3b-mtp":
#               {"effort_map": "medium=high,xhigh=xhigh,max=xhigh"}}, ...}
#
# koishi since 11 Dec 2026: CARD_TURNS=1, rows gpu_q38 (8081, Qwen3.8, CTX
# 262144, DFlash2) and gpu_q4 (8080, Qwen4, CTX=307200, DRAFT=none,
# N_CPU_MOE=38). DRAFT=none drafts with the MTP head in Qwen4's GGUF and
# frees 1388 MiB, which buys the 300k context with 2 expert layers on the
# card (run/exp/mtp-self, run/exp/ctx300k). A swap primes both NUMA copies
# of the new model: 75-100 s for the Qwen models, 23-30 s for Bonsai.
# koishi's third model, Bonsai 2.5 27B (prism-ml/Ternary-Bonsai-2.5-27B-GGUF),
# is dense and sits on the card whole. Its KV costs 64 KiB a token at f16.
# It runs the PTQ1_0-mtp file on its own build, llama.cpp-rel92-ptq1: rel9.2
# + upstream PRs #29672/#29676 (PTQ1_0) + our fix for them (the PTQ1_0
# mat-vec ignored our mmvq multi groups: drafts 3.6% accepted, NaNs). The
# patches are cpu/optional/P1.
#   gpu_bonsai 8082 qwen-mtp.sh ALIAS=bonsai-2.5-27b-mtp MODEL=.../PTQ1_0-mtp.gguf
#     SERVER_MTP=.../llama.cpp-rel92-ptq1/build/bin/llama-server DRAFT_TYPE=mtp
#     DRAFT=none N_CPU_MOE=0 NODE=0 CTX=129024 ...
# PTQ1_0 holds the same ternary weights as Q2_0 in 5.5 GiB instead of 7.0
# (KLD 0 against Q2_0), so f16 fits 129k instead of 106k: 70/57/51/44 tok/s
# at 4k/32k/64k/100k, gen-bench 64-70 (Q2_0 f16: 47/42/38/36, 47). The user
# allowed q8_0 KV for Bonsai alone; q8 fits 213k at 67/47/37/32/23 tok/s
# to 164k, but koishi keeps f16 (run/exp/bonsai, 11 Dec 2026).
# Since 16 Dec 2026 gpu_bonsai runs the PTQ1_0-mtp-d2t32k file on
# llama.cpp-rel92-bonsai (P1 0003): the same model with a draft head cut to
# the 32768 most used tokens (tools/slot-token-counts.py run/slots, then
# tools/gguf-add-d2t.py ... 32768). +34 MiB of VRAM; 129k still fits.
# The counts used are kept beside the model as <model>.token-counts.txt
# (not in git: they come from private traffic). With them, gguf-add-d2t.py
# remakes the same file for a new download of the same model.
# 4k/32k depth 69.8/59.6 -> 73.7/62.3 tok/s, gen-bench 70.0/73.0 ->
# 72.8/75.2 (temp 0/1), same temp-0 replies (run/exp/bonsai-opt/e2e/d2t).
# Since 17 Dec 2026 gpu_bonsai's SERVER_MTP is exp-bonsai-batch3q, the tree of
# P1 0001-0016 in the numbers of 94c8dd337, now 0001-0014 (verify-step
# kernels, patches/README.md): gen-bench 77.6/80.5, depth 4k/32k 77.3/64.3
# tok/s, same temp-0 replies as old 0001-0015.
# Since 17 Dec 2026 every row sets DRAFT_N_MAX itself, so a new default can
# not move it: gpu_bonsai 2 (its 3-token verify step is cheap: gen-bench
# 79.5/84.5 against 77.7/81.5 tok/s at 3, depth 4k/32k 84.3/67.6 against
# 77.0/64.1), gpu_q38 and gpu_q4 3 (not tested at 2 yet).
# Since 19 Dec 2026 every row also sets NGRAM_N_MIN=4 NGRAM_N_MAX=16: it
# drafts from the context first (ngram-mod, a 24-token match), the model
# draft otherwise. The user wants it in normal use on every model. Upstream's
# n-min 48 / n-max 64 drafted 57-64 tokens with about 5 accepted on Nano
# (run/exp/nano-speed/card, 18 Dec).
# Since 22 Dec 2026 gpu_q38, gpu_q4 and gpu_bonsai also set
# TEMP=1.0 TOP_P=0.95 TOP_K=20 MIN_P=0.0 (gpu_nano sets its own). These are
# the bin/common.sh defaults, so the launch lines do not change. Every row
# sets its sampling itself: the benches send no sampling fields, and a change
# to the defaults must not change a row.
# Since 17 Dec 2026 gpu_bonsai's SERVER_MTP is exp-bonsai-batch6
# (P1 0001-0021 in the old numbers, now 0001-0019):
# at draft count 3, gen-bench 77.9/81.8 -> 80.4/84.3, depth 77.2/64.3 ->
# 79.9/66.2 tok/s against batch3q, same temp-0 replies (e2e/batch6).
# Since 17 Dec 2026 gpu_q4 also cuts its MTP draft head to the 32768 most
# used tokens. The cut is a separate 71 MB shard, so the Qwen4 GGUF stays
# as downloaded:
#   gpu_q4 ... SERVER_MTP=.../exp-qwen-opt1/build/bin/llama-server
#     LLAMA_ARG_SHARD=/mnt/nvme/qwen-opt/qwen4-d2t32k.gguf ...
# The build is rel9.2 + the qwen4exp d2t port (as qwen35moe does, #29143).
# Two rounds: gen-bench +2..+11% in 9 of 10 cells, depth step 38.8 -> 35.3
# ms at 4k and 41.3 -> 37.6 at 32k, same temp-0 replies
# (run/exp/qwen-opt/e2e/q4-d2t-r1).
# Since 18 Dec 2026 06:16 gpu_q4's SERVER_MTP is the one build,
# llama.cpp-rel10-one (core/0052 carries the d2t port), same shard. Two runs
# in reverse order against exp-qwen-opt1: gen-bench 36.1/35.8 -> 36.1/35.9
# ms/step, depth within the 5% A-A spread, prefill +0.6%, 338 MiB less VRAM
# (run/exp/rel10-gate/e2e/q4). Temp-0 replies differ: KLD against rel9.2
# at ubatch 4 is 0.0212, the same as rel9.2 ubatch 4 against its own
# ubatch 512 (0.0210); PPL ratio 0.9998 (run/exp/rel10-gate/kld/q4).
# Since 17 Dec 2026 gpu_bonsai's SERVER_MTP is exp-bonsai-batch7/bin-c3b
# with LD_LIBRARY_PATH set to the same dir. That is the snapshot measured,
# byte for byte. batch7 = batch6 + four fusions: grouped PTQ1_0 mat-vecs
# across a reshape, RMS_NORM+MUL+Hadamard, one GET_ROWS for the GDN replay
# gathers, and permute+Hadamard. Two runs in reverse order: 25.45 -> 25.2
# ms/step, gen-bench 81.4/86.5 -> 82.1/87.1, depth 4k/32k 85.6/71.1 ->
# 86.5/71.8 tok/s, same temp-0 replies (run/exp/bonsai-opt/e2e/batch7-r*).
# Since 18 Dec 2026 09:49 gpu_q4 runs CTX=344064 (was 307200) and
# gpu_bonsai CTX=133120 (was 129024): the one build frees 338 and 194 MiB.
# Each is the largest multiple of 1024 that keeps 1024 MiB free at full
# fill, one step under a start that came up 10 MiB short (q4 345088, Bonsai
# 134144). Trained context: q4 1048576, Bonsai 262144. gpu_q38 stays at
# its trained 262144 with about 2 GiB free (run/exp/rel10-gate/vram).
# Since 18 Dec 2026 08:11 gpu_q38's row sets SERVER_MTP to the one build,
# llama.cpp-rel10-one, itself (before, it came from config.local.sh). Two
# runs in reverse order against rel9.2: gen-bench 69.2-69.5/69.6 -> 68.2/68.6
# ms/step, depth and prefill equal or better, 102 MiB less VRAM
# (run/exp/rel10-gate/e2e/q38). Temp-0 replies differ: KLD against rel9.2
# at ubatch 4 is 0.0185, under rel9.2's own ubatch 4 vs 512 floor of 0.0215
# (run/exp/rel10-gate/kld/q38).
# Since 18 Dec 2026 05:09 gpu_bonsai's SERVER_MTP is the one build,
# llama.cpp-rel10-one (e14727229 + core + I1 P1 Q1, tree 3f1fcc5a), with no
# LD_LIBRARY_PATH: the binary's RUNPATH finds its own libs, and a path in
# the row leaks into every test server started from that env. Two runs in
# reverse order against batch7: same temp-0 replies, 25.23 -> 25.35
# ms/step (+0.5%), gen-bench 81.8/86.9 -> 81.3/86.5, prefill equal, 194
# MiB less VRAM at start (run/exp/rel10-gate/e2e/bonsai-one).
# Since 22 Dec 2026 17:53 gpu_bonsai's SERVER_MTP is llama.cpp-rel11-one
# (28c8a81a9 + core 0001-0058 + I1 P1 Q1, tree ad2993fa). Two runs in
# reverse order against rel10-one: same temp-0 replies, depth -0.5 to -1.7%
# ms/step, gen-bench -3.1/-1.6%, real-task step ms and prefill equal, same
# VRAM (run/exp/rel11-gate/e2e/bonsai).
# Since 22 Dec 2026 20:16 gpu_bonsai's SERVER_MTP is llama.cpp-rel12-one
# (core 0001-0064, tree d8ecfc61), the build gpu_nano runs. Two runs in
# reverse order against rel11-one: same temp-0 replies, same real-task
# tokens, real-task step ms -0.06 to -0.14%, same VRAM
# (run/exp/rel11-gate/e2e/bonsai-r12, bonsai-r12b).
# Against rel10-one, rel11-one had the same temp-0 replies and VRAM on
# gpu_q38 and gpu_q4, but measured slower in two runs each in reverse
# order (run/exp/rel11-gate/e2e/q38, q4):
#   q38: depth +0.5 to +1.1%, gen-bench +1.1/+0.4%, real tasks +0.2%
#   q4:  depth +0.6 to +1.4%, gen-bench +1.4/+0.9%, real tasks +0.6 to +0.9%
# A q38 profile finds no build cause: per-op times and OP_STATS counts are
# equal; the gate gap was the ckpt restore time per start (e2e/q38-prof).
# Since 22 Dec 2026 gpu_q38 (21:10) and gpu_q4 (21:16) also run
# llama.cpp-rel12-one, so all four rows run the one build. One start each:
# same temp-0 replies as the gate, same VRAM at start (14203 and 15195
# MiB), same real-task tokens. Real-task step ms over all steps: q38 70.64
# (gate starts 69.80-70.50), q4 37.37 (gate 37.26-37.78)
# (run/exp/rel11-gate/e2e/q38-r12, q4-r12).
# koishi's fourth model (18 Dec 2026): Mistral 5 Nano (NemoChonk Nano
# 95B-A7B, arch nemochonk), as mistral5-nano-mtp on gpu_nano :8083.
# BF16 trunk on the card, MXFP4 experts on the CPU, read from the mapped
# files like the Qwen rows (no repack), with the same NUMA mirror. Its MTP
# head loads from the draft file without its two duplicate heads, with the
# main weights appended as shards, and no --model-draft. Since 19 Dec 2026
# the row is Qwen4's knobs plus the build exp-nano-rsr (nano-one plus RS
# rollback for nemochonk and a CPU sampling fill without -inf logits):
#   gpu_nano 8083 qwen-mtp.sh SERVER_MTP=.../llama.cpp-rel12-one/build/bin/llama-server
#     MODEL=/mnt/nvme/nano/mtp-noheads-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf
#     LLAMA_ARG_SHARD=<main 00001-of-00002>,<main 00002-of-00002>
#     DRAFT_TYPE=mtp DRAFT=none DRAFT_N_MAX=2 CTX=350208 N_CPU_MOE=40
#     BATCH=512 UBATCH=512 NODE=0,1 NUMA_MODE=distribute GOMP_SPINCOUNT=30000
#     LLAMA_ARG_LOAD_MODE=none LLAMA_ARG_NO_HOST=1
#     LLAMA_MOE_SPLIT=32 GGML_CUDA_REGISTER_HOST=1 CPU_MOE_DRAFT=0
#     TEMP=1.0 TOP_P=1.0 TOP_K=0 MIN_P=0.005 VISION=0
#     NGRAM_N_MIN=4 NGRAM_N_MAX=16
# N_CPU_MOE=40 of 41 layers: the MTP layer's experts sit on the card.
# CTX was 262144 until 29 Dec 2026. Same speed at 350208: 30.83 against
# 30.87 ms/step, prefill 594 against 597 tok/s, and 37.4 against 37.3 ms/step
# at 250k. A token takes 14.25 KiB. Free VRAM falls from 1593 to 485 MiB,
# measured with 348k tokens in the slot. About 302000 keeps 1 GiB free, and
# 399360 does not fit (calculated). Answers past 262144 are not tested; the
# trained context is 1048576 (run/exp/nano-slots-ctx).
# --parallel 4 is not worth its memory: four requests of 3300 + 500 tokens
# took 43.1 s together against 56.1 s one by one, each at 15-30 tok/s.
# Through the router, real tasks c01/r01/q01, seed 4242, effort high:
#   nano-one, DRAFT_N_MAX=1, no mirror     19.3 / 18.7 / 18.6 tok/s
#   nano-one, Qwen4 knobs, DRAFT_N_MAX=3   17.3 / 18.0 / 18.4
#   nano-one, DRAFT_N_MAX=2, NGRAM         19.7 / 19.6 / 19.6
#   exp-nano-rsr, same row                 29.6 / 31.5 / 33.3
# The rsr build drops the per-step state checkpoint (~14 ms) and the
# 262144-entry CPU sampling fill (~13 ms) from a ~95 ms step. Quality, 8
# hard x2 tasks x 3 runs: mean 0.865 (nano-one) -> 0.934 (rsr), every
# task equal or higher; gen 20 -> 31 tok/s (run/exp/nano/x2/nano-rsr-check*).
# Greedy replies differ between the builds, but each differs from a greedy
# run without drafting about as early: verify batches round differently.
# Since 19 Dec 08:40 the experts are repacked at load and split per node
# (halves patch: --load-mode none --no-host) in place of the mapped file
# and its mirror. Hold h6, same row otherwise: c01/r01/q01 29.4/30.2/31.2
# -> 36.0/33.7/34.3 tok/s, step 73 -> 63 ms, prefill +8%; a load takes
# 65 s against 20 s. Generation speed wins over swap time (user, 19 Dec).
# The repack kernel sums in another order, so replies differ.
# Since 22 Dec 15:05 the build is exp-nano-mxfp4: rsr plus three changes to
# the repacked MXFP4 gemv. They are a prefetch 4 KiB ahead, E8M0 scales by
# vector, and one read of an expert's rows for up to 4 tokens. The outputs
# are the same bits as rsr (the same tokens at seed 4242). Hold h9, the
# same words otherwise, step ms c01 / r01 / q01, prefill tok/s:
#   rsr (live before)        58.05 / 59.56 / 59.18   130 / 206 / 200
#   prefetch + E8M0          56.04 / 57.19 / 56.84   146 / 218 / 211
#   + 4 tokens per read      55.91 / 57.07 / 56.65   164 / 262 / 256
#   the same with AVX-512    56.88 / 57.79 / 57.29   157 / 288 / 277
#   rsr again                58.25 / 59.34 / 58.71   123 / 200 / 200
# The third row went live: gen 38.75/36.00/36.59 -> 40.23/37.57/38.23 tok/s.
# AVX-512 lowers the clock: faster prefill, slower generation, not taken.
# Since 22 Dec 2026 19:39 the build is the one build llama.cpp-rel12-one
# (28c8a81a9 + core 0001-0064 + I1 P1 Q1, tree d8ecfc61): the same gemv
# (core 0059-0062), plus the Ministral 3 turn names (core 0063-0064). The
# server now also takes a checkpoint at the last user turn of a prompt.
# That costs about 0.1 s per prompt for the checkpoint at the user turn,
# and a lost end checkpoint no longer means a full re-read. Two runs in
# reverse order against exp-nano-mxfp4: same temp-0 replies, same VRAM,
# 8k prefill equal, gen-bench 65.42 -> 65.53 ms/step at temp 0 and
# 61.52 -> 61.09 at temp 1 (same tokens), real-task step parts equal within
# the spread between starts. At temp 1 the real tasks give other tokens:
# the prompt is read in two batches (run/exp/rel11-gate/e2e/nano-r12).
# Its template knows low, high (default) and max, and raises on any other
# level, so its table entry maps the rest:
#   "mistral5-nano-mtp": {"effort_map": "medium=high,xhigh=max,max=max"}
# prime reads the LLAMA_ARG_SHARD files too, so a swap reads all 59.9 GB.
#
# A build with core/0065 to 0102 needs these settings in the rows too. Every
# row says them itself, also where the value is the default of qwen-mtp.sh.
# The builds before it ignore GGML_MOE_AHEAD.
#   gpu_q38, gpu_q4      GGML_MOE_AHEAD=8
#   gpu_bonsai, gpu_nano GGML_MOE_AHEAD=0   (measured without it: Bonsai has
#                        no experts, and the read-ahead does not know Nano's)
#   gpu_nano             the draft head of the 32768 most used tokens, as the
#                        last file of LLAMA_ARG_SHARD:
#                        ...,/mnt/nvme/nano/d2t-32k-NemoChonk-Nano.gguf
#                        tools/gguf-d2t-shard.py makes it (tools/README.md).
# Page cache, all four models' files: Qwen3.8 135.4 GB (shard 3 is read
# lazily and not counted), Qwen4 61.0, Nano 59.9, Bonsai 7.2: 263.5 GB of
# 404 GB, beside about 22.5 GB of other use. With Qwen3.8 loaded its
# node-1 copy in /dev/shm adds 134.5 GB, and about 16 GB of the other
# models' files must leave the cache; a later swap reads them from disk
# again. Loaded Qwen4 (+60.0 GB in /dev/shm) leaves 58 GB free, Nano
# (+49.1 GB of repacked experts) 69 GB, Bonsai 118 GB.
# Node 0 is the tighter limit. Each row's prime puts its first copy on node
# 0 (201 GB): 263.5 GB with Nano, 203.6 GB without it (full already). So a
# swap re-reads up to about 60 GB of evicted first copies from the NVMe,
# about 40 s at the 1.6 GB/s of a prime (docs/LAYOUT.md: 125 GiB in 85 s).
#
# koishi sets CARD_TURN=900 (the default): one user switches models by the
# kind of work, and a swap takes up to 100 s, so long turns beat short waits.

# The provider id in a generated client config. It names the machine, not
# the model: one client can reach two of these. Default: the hostname.
# export PROVIDER=myhost

# Where a system block goes. Default: beside the rest of run/slots. Every new
# session reads a block at its start. On a machine with two disks, put it on
# the faster one.
# export BLOCK_DIR=/mnt/nvme/qwen-blocks

# Disk the conversation copies may take, in GB. One copy per live
# conversation in RUN/slots, 0.2 to 5.4 GB each at ctx 150000 and up to
# about 8.5 GB at ctx 262144. When full, the least recently used goes, which
# costs a full re-read. Default 256. koishi: 144, for 16 full conversations.
# Each model spends its own budget, so with two models the disk must hold the
# sum. The router prints each budget and the sum at start.
# export PARK_BUDGET_GB=256

# Disk the saved openings may take, in GB. Size it to the disk BLOCK_DIR is
# on. One block is about 0.6 to 3.7 GB. The least recently used goes first,
# and a deeper cut goes before a system prompt. Default 64.
# export BLOCK_BUDGET_GB=80

# Extra backend paths the router forwards, comma separated. The router serves
# the two chat apis and a short list of endpoints a client asks about itself,
# and refuses the rest. The backends run with --agent, which is shell and file
# access, and the router is the public port. Widen this only for a path a
# client of yours needs.
# export PASS_THROUGH=/v1/rerank,/lora-adapters

# Where the router listens. start-all.sh reads both. bin/restart-backend.sh
# reaches the router at ROUTER_PORT unless ROUTER names the whole address.
# ROUTER_PORT=8090
# ROUTER_HOST=::

# More names the dashboard may be opened by, comma separated. Its chat works
# from an IP address, localhost and the host name; from any other name, such
# as a Tailscale or DNS name, the router passes the page's Origin on and the
# backend refuses the chat ("Cross-origin request not allowed"). Exported,
# because the router reads it. koishi sets its Tailscale name (22 Dec 2026).
# export ROUTER_NAMES=koishi.example.ts.net

# Shared secret for the router's control endpoints. The router reads it to
# gate /router/drain, /router/resume and /router/reset-rates, and
# bin/restart-backend.sh sends it. Unset, those endpoints are open, for a box
# only the operator can reach. Set the same value wherever the router and the
# restart script run.
# export ROUTER_CONTROL_KEY=<a shared secret>

# Read and generate in the same slot, for one instance with one slot. Set 0
# when the backend table has no generate-only instance, or when llama.cpp
# cannot carry a slot's checkpoints across a restore (see
# patches/slot-state-carries-checkpoints.patch).
# export HANDOFF=1

# The effort level the template gets for a level a client asks for, as
# level=level pairs, comma separated. Set it for a template that refuses a
# level the router writes: a level the map does not name is unchanged. Empty
# by default. A value the router cannot read stops it at start. With two
# models, it applies to each model that sets no effort_map of its own.
# export EFFORT_MAP=medium=high

# One json line per cache decision, in a dated file. CACHE_LOG=0 turns it
# off. CACHE_LOG_DIR moves it off run/. tools/cache-report.py reads them.
# export CACHE_LOG=1
# export CACHE_LOG_DIR=$ROOT/run

# Debugging only: write every request body to a file, to compare two turns
# offline. Off unless this names a directory.
# export CAPTURE=$ROOT/run/captures

# The small models tests/live downloads. Default: under ~/.cache.
# export LIVE_MODEL_DIR=/mnt/nvme/live-e2e-models
