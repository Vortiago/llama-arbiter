"""The gencap test of perf-ab.py: how fast C streams generate at once at depth.

One run measures one cell: K backends with S slots each, a saved depth state
restored into every slot that generates, and C requests sent at once, one to
each slot. It answers which layout of processes, slots, threads and cores
gives the highest aggregate generate tok/s at depth.

    perf-ab.py gencap --label 2p-8t --build DIR --state FILE \\
        --servers 2 --slots 1 --streams 2 --threads 8 --cpus 0-7,8-15 --strict
"""

import concurrent.futures
import contextlib
import importlib.util
import json
import math
import shlex
import signal
import statistics
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path


def load_perf_ab():
    """Load perf-ab.py by path: a hyphen in its name keeps it out of `import`."""
    spec = importlib.util.spec_from_file_location(
        "perf_ab", Path(__file__).resolve().parent / "perf-ab.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


perf_ab = load_perf_ab()

# The live backends' ports, and the router's. A bench server never takes one.
LIVE_PORTS = frozenset({8080, 8081, 8082, 8190})
FIRST_PORT = 8280

# Short and different, so each stream reads a few tokens past the state and
# then writes its own reply. Each starts a new paragraph, as the wiki text does.
SUFFIXES = (
    "\n\n = Gated delta networks = \n\n A gated delta network is",
    "\n\n = The river Thames = \n\n The Thames rises in",
    "\n\n = Sorting algorithms = \n\n Merge sort works by",
    "\n\n = The Norwegian coast = \n\n Along the coast of Norway",
    "\n\n = Steam locomotives = \n\n The first steam locomotive",
)

# A restore that worked leaves only the suffix to read, and one checkpoint
# step back (--checkpoint-min-step 2048) at most. More means the restore failed.
MAX_REREAD_TOKENS = 4096

# 256 tokens at the slowest 5 tok/s take under a minute. A stream that runs
# this long is re-reading its whole depth, which at 128k takes about an hour.
STREAM_SECONDS = 300

# The KV, the compute buffers and the draft of one process, at the live context.
GIB_PER_PROCESS = 8

# A repetition read with the model partly evicted measures the disk, not the layout.
MAX_MODEL_EVICT_GIB = 8

GIB = 1 << 30


@dataclass(frozen=True)
class BackendSpec:
    port: int
    cpus: str
    threads: int
    is_strict: bool
    slots: int


@dataclass(frozen=True)
class Place:
    """One slot of one backend in the cell."""
    backend: int
    slot: int


@dataclass(frozen=True)
class Cell:
    backends: tuple
    streams: tuple
    idle: tuple


@dataclass(frozen=True)
class Stream:
    """What one stream of one repetition reports."""
    place: Place
    suffix: int
    prompt_n: int
    predicted_n: int
    predicted_ms: float
    gen_tok_s: float
    acceptance: float
    finished_at: float
    timings: dict


def add_parser(sub):
    p = sub.add_parser(
        "gencap", help=__doc__.splitlines()[0],
        description="Each repetition restores the state into every stream's slot, then sends"
                    " the streams at once. agg_tok_s is all streams' generated tokens over the"
                    " span from the first token of any stream to the last token of any. A"
                    " stream's first token is its finish less its predicted_ms.")
    p.add_argument("--label", required=True, help="the name of the cell in the TSV")
    p.add_argument("--build", required=True, type=Path, help="a build directory that holds bin/")
    p.add_argument("--extra", default="", help="flags added after gencap's own, so they win")
    p.add_argument("--tsv", type=Path, default=perf_ab.TSV)
    p.add_argument("--draft", type=Path, default=perf_ab.DRAFT,
                   help="the MTP draft GGUF, or none to run without speculation")
    p.add_argument("--state", required=True, type=Path,
                   help="a saved depth state; its directory becomes --slot-save-path")
    p.add_argument("--prompt", type=Path,
                   help="the prompt that made the state: token ids as a JSON list, or text."
                        " Default: <state>.tokens.json beside the state, else <state>.txt")
    p.add_argument("--servers", type=int, default=1, help="K backends")
    p.add_argument("--slots", type=int, default=1, help="S slots in each backend")
    p.add_argument("--streams", type=int, default=1, help="C requests at once, C <= K*S")
    p.add_argument("--threads", type=int, default=16, help="threads of each backend")
    p.add_argument("--cpus", default="0-31",
                   help="one cpu range for each backend, comma separated, or one range they share")
    p.add_argument("--strict", action="store_true", help="--cpu-strict 1 on each backend")
    p.add_argument("--nice", type=int, help="the nice value of each backend")
    p.add_argument("--port", type=int, default=FIRST_PORT,
                   help="the first port; backend k takes port+k and the reader the next one")
    p.add_argument("--idle-slots", type=int, default=0,
                   help="slots that also get the state and then stay idle")
    p.add_argument("--erase-idle", action="store_true",
                   help="erase the idle slots before the measurement")
    p.add_argument("--suffixes", type=int, default=3, choices=range(1, len(SUFFIXES) + 1))
    p.add_argument("--rounds", type=int, default=2,
                   help="passes over the suffixes, in alternating order")
    p.add_argument("--n-predict", type=int, default=perf_ab.DEPTH_REPLY_TOKENS)
    p.add_argument("--max-reread", type=int, default=MAX_REREAD_TOKENS,
                   help="fail when a stream reads more prompt tokens than this")
    p.add_argument("--stream-seconds", type=int, default=STREAM_SECONDS,
                   help="fail when a stream takes longer than this")
    p.add_argument("--beside-prefill", type=Path,
                   help="a prompt file one more backend reads cold, in a loop, while the streams run")
    p.add_argument("--prefill-threads", type=int, default=16)
    p.add_argument("--prefill-cpus", default="16-31")
    p.add_argument("--prefill-nice", type=int)
    p.add_argument("--pid-dir", type=Path, required=True,
                   help="one <label>-<port>.pid for each backend, there while it runs")
    p.add_argument("--log-dir", type=Path,
                   help="the backend logs. Default: logs/ beside --pid-dir, so one run keeps"
                        " its files in one place")
    p.add_argument("--min-free-gib", type=float, default=GIB_PER_PROCESS,
                   help="refuse to start unless MemAvailable, less the model's pages in the"
                        " page cache (fincore), leaves this much for each process."
                        " MemAvailable counts those pages as free, but evicting them slows"
                        " every backend. Pages of the model not cached yet are not counted.")
    p.add_argument("--max-model-evict-gib", type=float, default=MAX_MODEL_EVICT_GIB,
                   help="stop the cell when the model's pages in the page cache fall by more"
                        " than this after the backends start. Swap and MemFree are not read:"
                        " on this box swap is zram that other containers use.")
    p.set_defaults(func=run)


def run(args):
    cell = plan_cell(args)
    processes = len(cell.backends) + (1 if args.beside_prefill else 0)
    refuse_without_memory(read_meminfo(), model_resident_bytes(), processes, args.min_free_gib)
    prompt = load_prompt(args.state, args.prompt)
    signal.signal(signal.SIGTERM, raise_exit)
    with contextlib.ExitStack() as stack:
        backends = start_all(stack, [generate_backend(args, spec) for spec in cell.backends])
        cached_at_start = model_resident_bytes()
        prepare_idle(backends, cell.idle, args.state.name, args.erase_idle)
        reader = (stack.enter_context(BesideReader(args, len(cell.backends)))
                  if args.beside_prefill else None)
        aggregates, streams = measure(args, backends, cell, prompt, cached_at_start)
        if reader:
            reader.finish()
    print(summary_line(args.label, aggregates, streams), flush=True)


def raise_exit(signum, frame):
    """Turn SIGTERM into SystemExit, so every `with` stops its backends."""
    raise SystemExit(128 + signum)


def plan_cell(args):
    """Lay the backends on ports and cpus, and the streams and idle slots on slots."""
    count = args.servers
    ranges = args.cpus.split(",")
    if len(ranges) not in (1, count):
        raise SystemExit(f"expected 1 or {count} cpu ranges, got {len(ranges)}: {args.cpus}")
    if len(ranges) == 1:
        ranges = ranges * count
    ports = [args.port + k for k in range(count + 1)]
    taken = LIVE_PORTS.intersection(ports)
    if taken:
        raise SystemExit(f"expected ports outside {sorted(LIVE_PORTS)}, got {sorted(taken)}")
    backends = tuple(BackendSpec(ports[k], ranges[k], args.threads, args.strict, args.slots)
                     for k in range(count))
    # Stream i goes to backend i % K, so fewer streams than slots spread over processes.
    places = [Place(i % count, i // count) for i in range(count * args.slots)]
    wanted = args.streams + args.idle_slots
    if wanted > len(places):
        raise SystemExit(f"expected streams plus idle slots <= {len(places)}, got {wanted}")
    return Cell(backends, tuple(places[:args.streams]), tuple(places[args.streams:wanted]))


def read_meminfo():
    return parse_meminfo(Path("/proc/meminfo").read_text())


def parse_meminfo(text):
    """Map each /proc/meminfo field to bytes."""
    fields = {}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        fields[name] = int(rest.split()[0]) * 1024
    return fields


def model_files():
    head = perf_ab.MODEL.name.split("-00001-of-")[0]
    files = list(perf_ab.MODEL.parent.glob(f"{head}*.gguf")) + [perf_ab.DRAFT]
    return [path for path in files if path.exists()]


def model_resident_bytes():
    """The model's pages in the page cache now, which MemAvailable counts as free."""
    files = model_files()
    if not files:
        return 0
    output = subprocess.run(["fincore", "--bytes", "--noheadings", "--output", "RES", *files],
                            check=True, capture_output=True, text=True).stdout
    return parse_fincore(output)


def parse_fincore(output):
    return sum(int(line) for line in output.split())


def refuse_without_memory(meminfo, resident, processes, gib_per_process):
    spare = meminfo["MemAvailable"] - resident
    needed = processes * gib_per_process * GIB
    if spare < needed:
        raise SystemExit(f"expected {needed / GIB:.1f} GiB spare for {processes} processes,"
                         f" found {spare / GIB:.1f} GiB (MemAvailable less the model's resident pages)")


def refuse_eviction(cached_at_start, cached_now, limit_gib):
    evicted = cached_at_start - cached_now
    if evicted > limit_gib * GIB:
        raise RuntimeError(f"expected the model's cached pages to fall by at most {limit_gib:.1f} GiB,"
                           f" found {evicted / GIB:.1f} GiB: the cell evicts the model")


def load_prompt(state, prompt=None):
    """Return the prompt as token ids when they are there, as text otherwise."""
    if prompt is None:
        tokens = state.with_suffix(".tokens.json")
        prompt = tokens if tokens.exists() else state.with_suffix(".txt")
    if prompt.name.endswith(".json"):
        return json.loads(prompt.read_text())
    return prompt.read_text()


def extend(prompt, suffix):
    """The restored prompt and a suffix. A token list takes the text as one more item."""
    return prompt + [suffix] if isinstance(prompt, list) else prompt + suffix


class Backend(perf_ab.Server):
    """One bench llama-server of a cell, with its own cores, slots and pid file."""

    def __init__(self, args, name, port, flags, nice=None):
        self.port = port
        log_dir = args.log_dir or args.pid_dir.parent / "logs"
        self.log_path = log_dir / f"{args.label}-{name}-{port}.log"
        self.pid_file = args.pid_dir / f"{args.label}-{port}.pid"
        prefix = ["nice", "-n", str(nice)] if nice is not None else []
        self.command = [*prefix, str(args.build / "bin/llama-server"),
                        "--model", str(perf_ab.MODEL), *without_flag(perf_ab.COMMON, "--parallel"),
                        *perf_ab.draft_flags(args.draft), *flags, *shlex.split(args.extra),
                        "--host", "127.0.0.1", "--port", str(port)]
        self.process = None


def without_flag(flags, name):
    """Drop one flag and its value."""
    at = flags.index(name)
    return flags[:at] + flags[at + 2:]


def generate_backend(args, spec):
    flags = [*kv_flags(spec.slots), *core_flags(spec.threads, spec.cpus, spec.is_strict),
             "--batch-size", "512", "--ubatch-size", "512",
             "--slot-save-path", f"{args.state.resolve().parent}/"]
    return Backend(args, "generate", spec.port, flags, args.nice)


def kv_flags(slots):
    """The KV flags of kv_args in bin/common.sh: a state restores only into one KV stream."""
    if slots > 1:
        return ["--parallel", str(slots), "--kv-unified", "--kv-unified-per-slot", str(perf_ab.CTX)]
    return ["--parallel", "1", "--ctx-size", str(perf_ab.CTX)]


def core_flags(threads, cpus, is_strict):
    return ["--threads", str(threads), "--threads-batch", str(threads),
            "--cpu-range", cpus, "--cpu-strict", "1" if is_strict else "0"]


def start_all(stack, backends):
    """Start every backend, then wait for each, so their model maps overlap."""
    for backend in backends:
        stack.callback(backend.stop)
        backend.start()
    for backend in backends:
        backend.wait_healthy()
    return backends


def prepare_idle(backends, idle, state, erase):
    for place in idle:
        backends[place.backend].slot_action("restore", state, place.slot)
    for place in idle if erase else ():
        backends[place.backend].slot_action("erase", slot=place.slot)


def repetitions(rounds, suffixes):
    """The suffix order of each repetition: forward, then backward, and so on."""
    for round_ in range(rounds):
        order = range(suffixes) if round_ % 2 == 0 else reversed(range(suffixes))
        yield from order


def measure(args, backends, cell, prompt, cached_at_start):
    aggregates, streams = [], []
    for rep, first in enumerate(repetitions(args.rounds, args.suffixes)):
        for place in cell.streams:
            backends[place.backend].slot_action("restore", args.state.name, place.slot)
        done = run_streams(args, backends, cell.streams, prompt, first)
        refuse_reread(done, args.max_reread)
        refuse_eviction(cached_at_start, model_resident_bytes(), args.max_model_evict_gib)
        aggregate = aggregate_tok_s(done)
        record_rep(args, rep, done, aggregate)
        aggregates.append(aggregate)
        streams.extend(done)
    return aggregates, streams


def run_streams(args, backends, places, prompt, first):
    """Send one request to each place at once. Stream i reads suffix first + i."""
    barrier = threading.Barrier(len(places))

    def one(i, place):
        suffix = (first + i) % args.suffixes
        body = stream_body(extend(prompt, SUFFIXES[suffix]), args.n_predict,
                           perf_ab.SEED + 1000 * i + suffix, place.slot)
        barrier.wait()
        try:
            answer = backends[place.backend].complete(body, timeout=args.stream_seconds)
        except TimeoutError as error:
            raise RuntimeError(f"stream {i} took over {args.stream_seconds} s:"
                               " it is re-reading its depth, so the restore did not work") from error
        return read_stream(place, suffix, answer["timings"], time.monotonic())

    pool = concurrent.futures.ThreadPoolExecutor(len(places))
    try:
        return list(pool.map(one, range(len(places)), places))
    finally:
        # No wait: on an error or SIGTERM the backends stop next, which ends
        # the requests still in flight.
        pool.shutdown(wait=False, cancel_futures=True)


def stream_body(prompt, n_predict, seed, slot):
    body = perf_ab.sampled(prompt, n_predict)
    # A reply that ends at its first token measures nothing, so every stream
    # writes all its tokens, as in the depth test.
    body.update({"seed": seed, "cache_prompt": True, "id_slot": slot, "ignore_eos": True})
    return body


def read_stream(place, suffix, timings, finished_at):
    return Stream(place, suffix, timings["prompt_n"], timings["predicted_n"],
                  timings["predicted_ms"], timings["predicted_per_second"],
                  perf_ab.acceptance(timings), finished_at, timings)


def refuse_reread(streams, limit):
    for i, stream in enumerate(streams):
        if stream.prompt_n > limit:
            raise RuntimeError(f"expected stream {i} to read at most {limit} prompt tokens,"
                               f" found {stream.prompt_n}: the restore did not work")


def aggregate_tok_s(streams):
    """All streams' tokens over the span from the first token of any to the last of any.

    The reply is not streamed, so a stream's first token is its finish less its
    predicted_ms. The read of the suffix comes before it and is left out.
    """
    started = min(s.finished_at - s.predicted_ms / 1000 for s in streams)
    ended = max(s.finished_at for s in streams)
    return sum(s.predicted_n for s in streams) / (ended - started)


def record_rep(args, rep, streams, aggregate):
    tokens = sum(s.predicted_n for s in streams)
    perf_ab.record(args, "gencap", f"c{len(streams)}", rep, "agg_tok_s", aggregate, tokens)
    for i, stream in enumerate(streams):
        case = f"c{len(streams)}-s{i}"
        perf_ab.record(args, "gencap", case, rep, "gen_tok_s", stream.gen_tok_s, stream.predicted_n)
        perf_ab.record(args, "gencap", case, rep, "prompt_n", stream.prompt_n, stream.prompt_n)
        perf_ab.record(args, "gencap", case, rep, "acceptance", stream.acceptance,
                       stream.timings.get("draft_n", 0))
        # The step timings of patch 0049, when the build has it.
        for name, value in stream.timings.items():
            if name.startswith("gen_"):
                perf_ab.record(args, "gencap", case, rep, name, value, stream.predicted_n)


def summary_line(label, aggregates, streams):
    """One line: the aggregate mean and its standard error, each stream's mean, acceptance."""
    mean = statistics.mean(aggregates)
    error = (statistics.stdev(aggregates) / math.sqrt(len(aggregates))
             if len(aggregates) > 1 else 0.0)
    count = len(streams) // len(aggregates)
    per_stream = [statistics.mean(s.gen_tok_s for s in streams[i::count]) for i in range(count)]
    accepted = statistics.mean(s.acceptance for s in streams)
    return (f"{label} streams={count} agg_tok_s={mean:.2f}±{error:.2f} (n={len(aggregates)})"
            f" per_stream_tok_s={','.join(f'{v:.2f}' for v in per_stream)}"
            f" acceptance={accepted:.3f}")


class BesideReader:
    """One more backend that reads a prompt cold, in a loop, while the streams run.

    finish() waits for the read in flight and records it, so a cell shorter
    than one read still records a read. That read ends after the streams, so
    its tok/s is an upper bound on the read beside them.
    """

    def __init__(self, args, index):
        self.args = args
        self.prompt = args.beside_prefill.read_text()
        flags = ["--parallel", "1", "--ctx-size", str(perf_ab.CTX),
                 *core_flags(args.prefill_threads, args.prefill_cpus, True),
                 "--batch-size", "512", "--ubatch-size", "512"]
        self.backend = Backend(args, "reader", args.port + index, flags, args.prefill_nice)
        self.is_done = threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)

    def __enter__(self):
        self.backend.__enter__()
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.is_done.set()
        self.backend.stop()
        self.thread.join(timeout=10)

    def finish(self):
        self.is_done.set()
        self.thread.join(timeout=perf_ab.REQUEST_SECONDS)

    def loop(self):
        rep = 0
        while not self.is_done.is_set():
            try:
                timings = self.backend.complete({"prompt": self.prompt, "n_predict": 1,
                                                 "cache_prompt": False})["timings"]
            except OSError:
                return  # the stop cut the read in flight
            perf_ab.record(self.args, "gencap", "beside-prefill", rep, "prompt_tok_s",
                           timings["prompt_per_second"], timings["prompt_n"])
            rep += 1
