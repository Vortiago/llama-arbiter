"""One gencap cell: its plan, its backends, and the streams of one round.

A cell is K backends with S slots each and R readers beside them. Each
repetition restores the depth state into every stream's slot and sends the C
streams at once. tools/gencap.py runs the rounds and prints the summary.
"""

import concurrent.futures
import importlib.util
import json
import os
import shlex
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import gencap_memory
import gencap_pinning
from gencap_pinning import batch_pin_flags, cpu_set


def load_perf_ab():
    """Load perf-ab.py by path: a hyphen in its name keeps it out of `import`."""
    spec = importlib.util.spec_from_file_location(
        "perf_ab", Path(__file__).resolve().parent / "perf-ab.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


perf_ab = load_perf_ab()

# The default ports of the backends and of the router (bin/run-lib.sh). A bench
# server never takes one, so that a service stopped for a benchmark can start
# again. --avoid-ports names the ports of a service that uses others.
AVOID_PORTS = "8080-8083,8090"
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



@dataclass(frozen=True)
class BackendSpec:
    port: int
    cpus: str
    threads: int
    is_strict: bool
    slots: int


@dataclass(frozen=True)
class ReaderSpec:
    """A reader beside the streams. It is strict (--cpu-strict 1) on its cpus."""
    port: int
    cpus: str
    threads: int
    nice: int | None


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
    readers: tuple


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


def plan_cell(args):
    """Lay the backends and readers on ports and cpus, and the streams and idle slots on slots."""
    count = args.servers
    cpus = backend_cpus(args.cpus, count)
    readers = [parse_reader(text) for text in args.reader or ()]
    ports = [args.port + k for k in range(count + len(readers))]
    avoid = gencap_pinning.number_ranges(args.avoid_ports)
    taken = avoid.intersection(ports)
    if taken:
        raise SystemExit(f"expected ports outside {args.avoid_ports}, got {sorted(taken)}")
    backends = tuple(BackendSpec(ports[k], cpus[k], args.threads, args.strict, args.slots)
                     for k in range(count))
    readers = tuple(ReaderSpec(ports[count + j], cpus, threads, nice)
                    for j, (threads, cpus, nice) in enumerate(readers))
    for spec in [b for b in backends if b.is_strict] + list(readers):
        refuse_too_few_cpus(spec.threads, spec.cpus)
    # Stream i goes to backend i % K, so fewer streams than slots spread over processes.
    places = [Place(i % count, i // count) for i in range(count * args.slots)]
    wanted = args.streams + args.idle_slots
    if wanted > len(places):
        raise SystemExit(f"expected streams plus idle slots <= {len(places)}, got {wanted}")
    return Cell(backends, tuple(places[:args.streams]), tuple(places[args.streams:wanted]), readers)


def backend_cpus(text, count):
    """One cpu set for each backend, comma separated, or one set they share."""
    sets = text.split(",")
    if len(sets) not in (1, count):
        raise SystemExit(f"expected 1 or {count} cpu sets, got {len(sets)}: {text}")
    return sets * count if len(sets) == 1 else sets


def parse_reader(text):
    """THREADS:CPUS[:NICE], for example 16:24-31+56-63:10."""
    parts = text.split(":")
    if len(parts) not in (2, 3) or not parts[0].isdigit():
        raise SystemExit(f"expected a reader as THREADS:CPUS[:NICE], got {text}")
    nice = int(parts[2]) if len(parts) == 3 else None
    return int(parts[0]), parts[1], nice


def refuse_too_few_cpus(threads, cpus):
    """A strict pool puts one thread on each cpu, so more threads than cpus double up."""
    if threads > cpu_count(cpus):
        raise SystemExit(f"expected at most {cpu_count(cpus)} strict threads on {cpus}, got {threads}")


def cpu_count(cpus):
    return len(cpu_set(cpus))


def cpu_flags(cpus):
    """One --cpu-range for each range of a set like 24-31+56-63. llama.cpp ORs them into one mask."""
    return [flag for part in cpus.split("+") for flag in ("--cpu-range", part)]


def core_flags(threads, cpus, is_strict):
    return ["--threads", str(threads), "--threads-batch", str(threads),
            *cpu_flags(cpus), "--cpu-strict", "1" if is_strict else "0"]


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
             *(batch_pin_flags(spec.cpus, spec.is_strict) if args.pin_batch else []),
             "--batch-size", "512", "--ubatch-size", "512",
             "--slot-save-path", f"{args.state.resolve().parent}/"]
    return Backend(args, "generate", spec.port, flags, args.nice)


def reader_backend(args, spec):
    """One slot, strict on the reader's own threads and cpus, batch and ubatch 512."""
    flags = ["--parallel", "1", "--ctx-size", str(perf_ab.CTX),
             *core_flags(spec.threads, spec.cpus, True),
             *(batch_pin_flags(spec.cpus, True) if args.pin_batch else []),
             "--batch-size", "512", "--ubatch-size", "512"]
    return Backend(args, "reader", spec.port, flags, spec.nice)


def read_pinning(named_backends):
    """Each named backend's threads now, for split_pinning to take a difference from."""
    return {name: gencap_pinning.read_threads(backend.process.pid)
            for name, backend, _ in named_backends}


def split_pinning(args, rep, named_backends, before):
    """Record each backend's threads and CPU seconds inside its cpus and free since `before`.

    Return the names and free shares of the backends over MAX_FREE_SHARE.
    """
    ticks_per_second = os.sysconf("SC_CLK_TCK")
    loose = []
    for name, backend, cpus in named_backends:
        after = gencap_pinning.read_threads(backend.process.pid)
        split = gencap_pinning.split_threads(before[name], after, cpu_set(cpus), ticks_per_second)
        case = f"pin-{name}"
        perf_ab.record(args, "gencap", case, rep, "threads_inside", split.threads_inside, 0)
        perf_ab.record(args, "gencap", case, rep, "threads_free", split.threads_free, 0)
        perf_ab.record(args, "gencap", case, rep, "cpu_s_inside", split.cpu_s_inside, 0)
        perf_ab.record(args, "gencap", case, rep, "cpu_s_free", split.cpu_s_free, 0)
        if split.free_share > gencap_pinning.MAX_FREE_SHARE:
            loose.append((name, split.free_share))
    return loose


def kv_flags(slots):
    """The KV flags of kv_args in bin/common.sh: a state restores only into one KV stream."""
    if slots > 1:
        return ["--parallel", str(slots), "--kv-unified", "--kv-unified-per-slot", str(perf_ab.CTX)]
    return ["--parallel", "1", "--ctx-size", str(perf_ab.CTX)]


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


def round_suffixes(round_, suffixes):
    """The first suffix of each repetition of a round: forward on even rounds, backward on odd."""
    return range(suffixes) if round_ % 2 == 0 else reversed(range(suffixes))


def measure_round(args, round_, backends, readers, cell, prompt, cached_at_start):
    """Run one round of repetitions. Return the aggregates, the streams, and each reader's rates."""
    aggregates, streams, spans = [], [], []
    for position, first in enumerate(round_suffixes(round_, args.suffixes)):
        rep = round_ * args.suffixes + position
        for place in cell.streams:
            backends[place.backend].slot_action("restore", args.state.name, place.slot)
        done = run_streams(args, backends, cell.streams, prompt, first)
        refuse_reread(done, args.max_reread)
        cached_now = gencap_memory.model_resident_bytes(perf_ab.MODEL, perf_ab.DRAFT)
        gencap_memory.refuse_eviction(cached_at_start, cached_now, args.max_model_evict_gib)
        aggregate = aggregate_tok_s(done)
        record_rep(args, rep, done, aggregate)
        aggregates.append(aggregate)
        streams.extend(done)
        spans.append((rep, generating_span(done)))
    return aggregates, streams, [reader_rates(args, j, reader, spans) for j, reader in enumerate(readers)]


def reader_rates(args, j, reader, spans):
    """A reader's rate in each span. A reader goes on reading, so only the last span waits."""
    reader.wait_for_sample_after(spans[-1][1][1])
    rates = []
    for rep, (start, end) in spans:
        rate = reader.tok_s(start, end)
        # Nothing, not zero, when no interval of the reader lay half inside the span.
        if rate is not None:
            perf_ab.record(args, "gencap", f"reader{j}", rep, "reader_tok_s", rate.tok_s, 0)
            perf_ab.record(args, "gencap", f"reader{j}", rep, "reader_inside", rate.inside, 0)
        rates.append(rate)
    return rates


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


def generating_span(streams):
    """From the first token of any stream to the last token of any, in monotonic seconds.

    The reply is not streamed, so a stream's first token is its finish less its
    predicted_ms. The read of the suffix comes before it and is left out.
    """
    started = min(s.finished_at - s.predicted_ms / 1000 for s in streams)
    return started, max(s.finished_at for s in streams)


def aggregate_tok_s(streams):
    """All streams' tokens over their generating span."""
    started, ended = generating_span(streams)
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
        # The step timings of core/0043, when the build has it.
        for name, value in stream.timings.items():
            if name.startswith("gen_"):
                perf_ab.record(args, "gencap", case, rep, name, value, stream.predicted_n)
