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
# Chat still moves to a generator. The readers of any table that splits
# reading from generating should run this way:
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
# A gpu whose experts are in RAM copies them over PCIe for each batch, so it
# reads short prompts slowly. A high GGML_OP_OFFLOAD_MIN_BATCH
# (bin/qwen-mtp.sh) leaves the experts of a short prompt on the CPU. A gpu
# that only generates, beside a cpu that reads and generates:
#
#   [{"name": "gpu0_0", "url": "http://127.0.0.1:8080", "pref": 0,
#     "prefill": false, "generate": true,  "node": 0},
#    {"name": "cpu1_0", "url": "http://127.0.0.1:8081", "pref": 1,
#     "prefill": true,  "generate": true,  "node": 1}]
#
# A gpu backend can use both sockets (core/0036): each socket's threads read
# the experts from that socket's own copy of the model files.
#   "launch": "qwen-mtp.sh BATCH=512 UBATCH=512 NODE=0,1 NUMA_MODE=distribute LLAMA_NUMA_MIRROR=1:/srv/models/=/dev/shm/numa-mirror/alpha/"
# The same works for any launch script, with or without a card: a two-socket
# CPU box takes the same NODE, NUMA_MODE and LLAMA_NUMA_MIRROR in its launch.
# LLAMA_NUMA_MIRROR=node:from=to names where node's copy of each file under
# from is. A copy under /dev/shm needs no second copy on disk: prime makes it
# from the first copy at each start, bound to that node (bin/copy-pages.py),
# and the backend's stop drops it, because the kernel cannot evict tmpfs.
# /dev/shm must hold one copy of the model (default size: half the RAM). A
# copy on disk also works; prime then reads it in and moves its pages to the
# node (bin/place-pages.py). Both copies must be on their own node: a page
# stays where it was first read, and one model ran 22% faster once every page
# was on its node.
# Give a CPU reader beside a gpu backend fewer threads than its node has
# cores. A reader on every core halved the speed of the gpu backend.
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
# model: effort_map, park_budget_gb, park_max_age_days, block_budget_gb,
# park_min_tokens, park_min_new_tokens, park_floor_mib, system_min_chars and
# prefix_min_chars. A model without one takes the global value. The last two
# are the characters an opening needs before it is saved: one that ends with
# the system prompt (2000), and a deeper one (8000). Raise both for a model that reads fast: it
# gains little from a short opening, and each one is a write to the disk.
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
# export CARD_TIME=900         # s each model keeps the card while others wait
# export CARD_IDLE=60          # s idle before a model hands the card over early
# export SWAP_UP_TIMEOUT=600   # s a swap waits, after SWAP_CMD, for the router
#                              # to see the new backends up. SWAP_CMD itself
#                              # waits up to 2400 s for each backend's start.
#
# Each model's template knows its own effort levels, and refuses the others.
# effort_map names the level the template gets for each level a client asks
# for. A template that knows xhigh, high and low takes this one:
#   {"models": {"alpha": {"effort_map": "medium=high,max=xhigh"}}, ...}
#
# The words of a row, for three kinds of model. The paths, the context sizes
# and N_CPU_MOE are examples.
#
# A MoE model with its experts in RAM, read from the mapped files, with one
# copy of them on each of two sockets:
#   qwen-mtp.sh MODEL=/srv/models/alpha-Q8_0.gguf MMPROJ=/srv/models/alpha-mmproj.gguf
#     DRAFT_TYPE=mtp DRAFT=none DRAFT_N_MAX=3 CTX=150016 N_CPU_MOE=38
#     BATCH=512 UBATCH=512 NODE=0,1 NUMA_MODE=distribute GOMP_SPINCOUNT=30000
#     LLAMA_NUMA_MIRROR=1:/srv/models/=/dev/shm/numa-mirror/alpha/
#     LLAMA_MOE_SPLIT=32 GGML_CUDA_REGISTER_HOST=1 GGML_MOE_AHEAD=8
#     CPU_MOE_DRAFT=0 NGRAM_N_MIN=4 NGRAM_N_MAX=16
#     TEMP=1.0 TOP_P=0.95 TOP_K=20 MIN_P=0.0
# A dense model that is on the card whole:
#   qwen-mtp.sh MODEL=/srv/models/beta.gguf MMPROJ=/srv/models/beta-mmproj.gguf
#     DRAFT_TYPE=mtp DRAFT=none DRAFT_N_MAX=2 CTX=131072 N_CPU_MOE=0 NODE=0
#     GGML_MOE_AHEAD=0 CPU_MOE_DRAFT=0 NGRAM_N_MIN=4 NGRAM_N_MAX=16
#     TEMP=1.0 TOP_P=0.95 TOP_K=20 MIN_P=0.0
# A MoE model whose experts are repacked at load and divided over the sockets.
# It generates faster than from the mapped files, and loads slower. It has the
# words of the first row, without LLAMA_NUMA_MIRROR and with:
#     LLAMA_ARG_LOAD_MODE=none LLAMA_ARG_NO_HOST=1 GGML_MOE_AHEAD=0
#
# About these words:
# - A row says its own value, also where it is the default. A change to a
#   default then does not change the row.
# - SERVER_MTP in a row wins over the one in this file. One build for every
#   row is less to test.
# - DRAFT=none with DRAFT_TYPE=mtp drafts with the MTP head in the model's own
#   GGUF. That needs less VRAM than a draft file, and the rest can go to CTX.
# - DRAFT_N_MAX: test 2 and 3. A model whose check of one more token is slow
#   can be faster at 2.
# - NGRAM_N_MIN and NGRAM_N_MAX draft from the context first, and the model's
#   draft does the rest.
# - GGML_MOE_AHEAD needs core/0065 to 0102. It is for a MoE model that reads
#   its experts from the mapped files. Use 0 for the others.
# - LLAMA_ARG_SHARD adds files to the model. It can hold the head of a split
#   GGUF, and a smaller draft head for the 32768 most used tokens, which
#   drafts faster. tools/slot-token-counts.py counts the tokens, and
#   tools/gguf-add-d2t.py or tools/gguf-d2t-shard.py makes the head
#   (tools/README.md). The counts come from your own conversations, so do not
#   publish them.
# - CTX: use the largest context that keeps some VRAM free when a conversation
#   fills it. The use still grows a little after the start.
# - A swap reads the new model's files again when the page cache lost them. For
#   fast swaps, the files of every model must fit in RAM, beside the copy in
#   /dev/shm.

# The provider id in a generated client config. It names the machine, not
# the model: one client can reach two of these. Default: the hostname.
# export PROVIDER=myhost

# Where a system block goes. Default: beside the rest of run/slots. Every new
# session reads a block at its start. On a machine with two disks, put it on
# the faster one.
# export BLOCK_DIR=/mnt/nvme/blocks

# Disk the conversation copies may take, in GB. One copy per live
# conversation in RUN/slots, 0.2 to 5.4 GB each at ctx 150000 and up to
# about 8.5 GB at ctx 262144. When full, the least recently used goes, which
# costs a full re-read. Default 256.
# Each model spends its own budget, so with two models the disk must hold the
# sum. The router prints each budget and the sum at start.
# export PARK_BUDGET_GB=256

# Days a conversation copy stays after the conversation last ran. An older
# copy is deleted, also when the budget has room. A conversation that comes
# back later is read again. 0 turns this off. Default 7.
# export PARK_MAX_AGE_DAYS=7

# New tokens a conversation needs beyond its copy on disk before the copy is
# written again. With fewer, the old copy stays, and the next turn reads the
# rest. A prompt that went back is always written again. 0 always writes it
# again. Default 0.
# export PARK_MIN_NEW_TOKENS=0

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
# because the router reads it.
# export ROUTER_NAMES=myhost.example.ts.net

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
