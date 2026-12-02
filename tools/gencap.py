"""The gencap tests of perf-ab.py: how fast C streams generate at once at depth.

`gencap` measures one cell: K backends with S slots each, a saved depth state
restored into every slot that generates, C requests sent at once, and R
readers beside them. `gencap-list` measures a list of cells interleaved: round
1 of every cell, then round 2 in the reverse order, so that a change in the
load of other containers falls on every cell alike.

    perf-ab.py gencap --label 2p-8t --build DIR --state FILE --pid-dir DIR \\
        --servers 2 --slots 1 --streams 2 --threads 8 --cpus 0-7,8-15 --strict
    perf-ab.py gencap-list --cells tools/gencap-example.cells --build DIR \\
        --state FILE --pid-dir DIR
"""

import argparse
import contextlib
import math
import os
import shlex
import signal
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path

import gencap_cell
import gencap_memory
from gencap_cell import perf_ab
from gencap_readers import Reader

# The layout of a cell: what a line of a cell list may set.
LAYOUT_DEFAULTS = {"servers": 1, "slots": 1, "streams": 1, "threads": 16,
                   "cpus": f"0-{os.cpu_count() - 1}",
                   "strict": False, "nice": None, "reader": None, "pin_batch": False,
                   "idle_slots": 0, "erase_idle": False, "extra": ""}


@dataclass
class CellResult:
    """Every repetition of one cell, over the rounds measured so far."""
    aggregates: list = field(default_factory=list)
    streams: list = field(default_factory=list)
    # One list of Rate for each reader, with nothing where no interval lay half inside.
    reader_rates: list = field(default_factory=list)
    # (name, free share) of each strict backend with more CPU time free than MAX_FREE_SHARE.
    loose: list = field(default_factory=list)

    def extend(self, other):
        self.aggregates += other.aggregates
        self.streams += other.streams
        self.reader_rates = [mine + theirs for mine, theirs in
                             zip(self.reader_rates or [[] for _ in other.reader_rates],
                                 other.reader_rates)]
        self.loose += other.loose


def add_parser(sub):
    single = sub.add_parser("gencap", help=__doc__.splitlines()[0], description=MEASURE)
    add_shared_arguments(single)
    single.add_argument("--label", required=True, help="the name of the cell in the TSV")
    add_layout_arguments(single)
    single.set_defaults(func=run, **LAYOUT_DEFAULTS)

    listed = sub.add_parser("gencap-list", help="measure a list of cells, interleaved by round",
                            description=MEASURE)
    add_shared_arguments(listed)
    listed.add_argument("--cells", required=True, type=Path,
                        help="one cell a line: a label, then layout flags of gencap."
                             " # starts a comment")
    listed.set_defaults(func=run_list)


MEASURE = ("Each repetition restores the state into every stream's slot, then sends the streams"
           " at once. agg_tok_s is all streams' generated tokens over the span from the first"
           " token of any stream to the last token of any. A stream's first token is its finish"
           " less its predicted_ms. reader_tok_s is the tokens a reader read inside that span,"
           " from its slot's n_prompt_tokens_processed in GET /slots, over the seconds between"
           " the samples.")


def add_shared_arguments(p):
    p.add_argument("--build", required=True, type=Path, help="a build directory that holds bin/")
    p.add_argument("--tsv", type=Path, default=perf_ab.TSV)
    p.add_argument("--draft", type=Path, default=perf_ab.DRAFT,
                   help="the MTP draft GGUF, or none to run without speculation")
    p.add_argument("--state", required=True, type=Path,
                   help="a saved depth state; its directory becomes --slot-save-path")
    p.add_argument("--prompt", type=Path,
                   help="the prompt that made the state: token ids as a JSON list, or text."
                        " Default: <state>.tokens.json beside the state, else <state>.txt")
    p.add_argument("--reader-prompt", type=Path,
                   help="the text each reader reads cold, in a loop. Needed with --reader."
                        " Make it long enough that a read does not end inside a round")
    p.add_argument("--port", type=int, default=gencap_cell.FIRST_PORT,
                   help="the first port; backend k takes port+k, and the readers the next ones")
    p.add_argument("--avoid-ports", default=gencap_cell.AVOID_PORTS,
                   help="ports no bench server takes, as ranges joined by commas. Default: the"
                        " repository's default ports of the backends and the router")
    p.add_argument("--suffixes", type=int, default=3,
                   choices=range(1, len(gencap_cell.SUFFIXES) + 1),
                   help="repetitions in a round, each with its own suffix")
    p.add_argument("--rounds", type=int, default=2,
                   help="passes over the suffixes, in alternating order")
    p.add_argument("--n-predict", type=int, default=perf_ab.DEPTH_REPLY_TOKENS)
    p.add_argument("--max-reread", type=int, default=gencap_cell.MAX_REREAD_TOKENS,
                   help="fail when a stream reads more prompt tokens than this")
    p.add_argument("--stream-seconds", type=int, default=gencap_cell.STREAM_SECONDS,
                   help="fail when a stream takes longer than this")
    p.add_argument("--pid-dir", type=Path, required=True,
                   help="one <label>-<port>.pid for each backend, there while it runs")
    p.add_argument("--log-dir", type=Path,
                   help="the backend logs. Default: logs/ beside --pid-dir, so one run keeps"
                        " its files in one place")
    p.add_argument("--min-free-gib", type=float, default=gencap_memory.GIB_PER_PROCESS,
                   help="refuse to start unless MemAvailable, less the model's pages in the"
                        " page cache (fincore), leaves this much for each process."
                        " MemAvailable counts those pages as free, but evicting them slows"
                        " every backend. Pages of the model not cached yet are not counted.")
    p.add_argument("--max-model-evict-gib", type=float, default=gencap_memory.MAX_MODEL_EVICT_GIB,
                   help="stop the cell when the model's pages in the page cache fall by more"
                        " than this after the backends start. Swap and MemFree are not read:"
                        " on this box swap is zram that other containers use.")


def add_layout_arguments(p):
    """The flags a cell list line may give. Their defaults are LAYOUT_DEFAULTS."""
    p.add_argument("--servers", type=int, help="K backends")
    p.add_argument("--slots", type=int, help="S slots in each backend")
    p.add_argument("--streams", type=int, help="C requests at once, C <= K*S")
    p.add_argument("--threads", type=int, help="threads of each backend")
    p.add_argument("--cpus", help="one cpu set for each backend, comma separated, or one set"
                                  " they share. A set joins ranges with +: 24-31+56-63")
    p.add_argument("--strict", action="store_true", help="--cpu-strict 1 on each backend")
    p.add_argument("--pin-batch", action="store_true",
                   help="pin the batch pool too (--cpu-range-batch, --cpu-strict-batch), on"
                        " every backend and reader. Without it only the single-token pool is"
                        " pinned, as on the live stack")
    p.add_argument("--nice", type=int, help="the nice value of each backend")
    p.add_argument("--reader", action="append",
                   help="a reader beside the streams, THREADS:CPUS[:NICE], strict on its cpus."
                        " Give it once for each reader")
    p.add_argument("--idle-slots", type=int, help="slots that also get the state and then stay idle")
    p.add_argument("--erase-idle", action="store_true", help="erase the idle slots before the measurement")
    p.add_argument("--extra", help="flags added after gencap's own, so they win")


def run(args):
    print(summary_line(args.label, measure_cell(args, range(args.rounds))), flush=True)


def run_list(args):
    cells = [cell_args(args, label, layout)
             for label, layout in parse_cell_list(args.cells.read_text())]
    labels = [cell.label for cell in cells]
    if len(set(labels)) != len(labels):
        raise SystemExit(f"expected each label once in {args.cells}, got {labels}")
    results = {label: CellResult() for label in labels}
    for round_ in range(args.rounds):
        for cell in cell_order(cells, round_):
            results[cell.label].extend(measure_cell(cell, [round_]))
    for label in labels:
        print(summary_line(label, results[label]), flush=True)


def parse_cell_list(text):
    """Each line that is not blank or a comment: its label, and its layout flags."""
    cells = []
    for line in text.splitlines():
        words = shlex.split(line, comments=True)
        if words:
            cells.append((words[0], words[1:]))
    return cells


def cell_args(args, label, layout):
    """The shared flags of a list, with one cell's label and layout."""
    parser = argparse.ArgumentParser(prog=f"cell {label}", argument_default=argparse.SUPPRESS)
    add_layout_arguments(parser)
    given = vars(parser.parse_args(layout))
    return argparse.Namespace(**{**vars(args), **LAYOUT_DEFAULTS, **given, "label": label})


def cell_order(cells, round_):
    """Forward on even rounds, backward on odd, so that no cell always runs first."""
    return list(cells) if round_ % 2 == 0 else list(reversed(cells))


def measure_cell(args, rounds):
    """Start a cell's backends and readers, measure the given rounds, and stop them."""
    cell = gencap_cell.plan_cell(args)
    if cell.readers and not args.reader_prompt:
        raise SystemExit("expected --reader-prompt with --reader, got none")
    processes = len(cell.backends) + len(cell.readers)
    gencap_memory.refuse_without_memory(gencap_memory.read_meminfo(), model_resident_bytes(),
                                        processes, args.min_free_gib)
    prompt = gencap_cell.load_prompt(args.state, args.prompt)
    reader_prompt = args.reader_prompt.read_text() if cell.readers else None
    signal.signal(signal.SIGTERM, raise_exit)
    result = CellResult()
    with contextlib.ExitStack() as stack:
        generators = [gencap_cell.generate_backend(args, spec) for spec in cell.backends]
        reader_backends = [gencap_cell.reader_backend(args, spec) for spec in cell.readers]
        gencap_cell.start_all(stack, generators + reader_backends)
        cached_at_start = model_resident_bytes()
        gencap_cell.prepare_idle(generators, cell.idle, args.state.name, args.erase_idle)
        readers = [start_reader(stack, backend, reader_prompt) for backend in reader_backends]
        named = pinned_backends(cell, generators, reader_backends)
        threads_at_start = gencap_cell.read_pinning(named)
        for round_ in rounds:
            result.extend(CellResult(*gencap_cell.measure_round(
                args, round_, generators, readers, cell, prompt, cached_at_start)))
        record_pin_batch(args, rounds[0])
        result.loose = gencap_cell.split_pinning(args, rounds[0] * args.suffixes, named,
                                                 threads_at_start)
    return result


def model_resident_bytes():
    return gencap_memory.model_resident_bytes(perf_ab.MODEL, perf_ab.DRAFT)


def start_reader(stack, backend, prompt):
    """Start a reader, and return once it has read: a span before its first sample has no rate."""
    reader = Reader(backend, prompt)
    stack.callback(reader.stop)
    reader.start()
    reader.wait_for_sample_after(time.monotonic())
    return reader


def record_pin_batch(args, round_):
    perf_ab.record(args, "gencap", "pinning", round_ * args.suffixes, "pin_batch",
                   int(args.pin_batch), 0)


def pinned_backends(cell, generators, reader_backends):
    """Name, backend and cpus of each strict backend: every strict generator, and every reader."""
    named = [(f"gen{k}", backend, spec.cpus)
             for k, (spec, backend) in enumerate(zip(cell.backends, generators)) if spec.is_strict]
    named += [(f"reader{j}", backend, spec.cpus)
              for j, (spec, backend) in enumerate(zip(cell.readers, reader_backends))]
    return named


def raise_exit(signum, frame):
    """Turn SIGTERM into SystemExit, so every `with` stops its backends."""
    raise SystemExit(128 + signum)


def summary_line(label, result):
    """One line: the aggregate mean and its standard error, each stream, acceptance, each reader."""
    count = len(result.streams) // len(result.aggregates)
    per_stream = [statistics.mean(s.gen_tok_s for s in result.streams[i::count]) for i in range(count)]
    accepted = statistics.mean(s.acceptance for s in result.streams)
    line = (f"{label} streams={count} agg_tok_s={mean_and_error(result.aggregates)}"
            f" per_stream_tok_s={','.join(f'{v:.2f}' for v in per_stream)}"
            f" acceptance={accepted:.3f}")
    rates = [[rate.tok_s for rate in found if rate is not None] for found in result.reader_rates]
    if rates:
        line += " reader_tok_s=" + ",".join(mean_and_error(found) if found else "none (n=0)"
                                            for found in rates)
    if result.loose:
        line += " FREE_CPU=" + ",".join(f"{name}:{share:.0%}" for name, share in result.loose)
    return line


def mean_and_error(values):
    error = statistics.stdev(values) / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return f"{statistics.mean(values):.2f}±{error:.2f} (n={len(values)})"
