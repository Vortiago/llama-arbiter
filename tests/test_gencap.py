"""The gencap tests of tools/perf-ab.py.

The pure parts run on their own: the cell plan, the aggregate, the reader
rate, the re-read check, the memory rule, the cell list and the summary line.
A whole cell runs against tests/gencap_stub_server.py, started as the build's
llama-server.
"""
import argparse
import contextlib
import importlib.util
import io
import itertools
import json
import os
import random
import shlex
import signal
import socket
import stat
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOLS = HERE.parent / "tools"
BENCH = tempfile.TemporaryDirectory()
os.environ["BENCH_DIR"] = BENCH.name
sys.path.insert(0, str(TOOLS))
SPEC = importlib.util.spec_from_file_location("gencap", TOOLS / "gencap.py")
gencap = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gencap)
import gencap_cell  # noqa: E402  the module gencap imported, found on the path set above
import gencap_memory  # noqa: E402
import gencap_pinning  # noqa: E402
import gencap_readers  # noqa: E402

GIB = gencap_memory.GIB
Sample = gencap_readers.Sample


def parse(*argv):
    parser = argparse.ArgumentParser()
    gencap.add_parser(parser.add_subparsers())
    return parser.parse_args(list(argv))


def options(*argv):
    return parse("gencap", "--label", "cell", "--build", "b", "--state", "s.bin",
                 "--pid-dir", "pids", *argv)


def stream(finished_at, predicted_n=100, predicted_ms=1000.0, gen_tok_s=100.0, prompt_n=3):
    return gencap_cell.Stream(gencap_cell.Place(0, 0), 0, prompt_n, predicted_n, predicted_ms,
                              gen_tok_s, 0.5, finished_at, {})


class CellPlan(unittest.TestCase):
    def test_one_set_is_shared_by_every_backend(self):
        cell = gencap_cell.plan_cell(options("--servers", "2", "--cpus", "0-31"))
        self.assertEqual([b.cpus for b in cell.backends], ["0-31", "0-31"])

    def test_each_backend_takes_its_own_set(self):
        cell = gencap_cell.plan_cell(options("--servers", "2", "--threads", "8",
                                             "--cpus", "0-7,8-15", "--strict"))
        self.assertEqual([b.cpus for b in cell.backends], ["0-7", "8-15"])
        self.assertTrue(all(b.is_strict for b in cell.backends))

    def test_a_wrong_count_of_sets_is_refused(self):
        with self.assertRaises(SystemExit):
            gencap_cell.plan_cell(options("--servers", "2", "--cpus", "0-7,8-15,16-23"))

    def test_backends_take_ports_from_8280(self):
        cell = gencap_cell.plan_cell(options("--servers", "3"))
        self.assertEqual([b.port for b in cell.backends], [8280, 8281, 8282])

    def test_readers_take_the_ports_after_the_backends(self):
        cell = gencap_cell.plan_cell(options("--servers", "2", "--cpus", "0-11,12-23",
                                             "--reader", "8:24-31:10", "--reader", "4:28-31"))
        self.assertEqual(cell.readers, (gencap_cell.ReaderSpec(8282, "24-31", 8, 10),
                                        gencap_cell.ReaderSpec(8283, "28-31", 4, None)))

    def test_a_reader_of_32_threads_fits_on_40_cpus(self):
        cell = gencap_cell.plan_cell(options("--reader", "32:24-63:10"))
        self.assertEqual(cell.readers[0].cpus, "24-63")

    def test_the_default_ports_of_a_service_are_refused(self):
        with self.assertRaises(SystemExit):
            gencap_cell.plan_cell(options("--servers", "2", "--port", "8089"))

    def test_a_reader_on_a_port_to_avoid_is_refused(self):
        with self.assertRaises(SystemExit):
            gencap_cell.plan_cell(options("--port", "8189", "--reader", "8:24-31",
                                          "--avoid-ports", "8190"))

    def test_ports_to_avoid_take_ranges(self):
        cell = gencap_cell.plan_cell(options("--servers", "2", "--port", "8189",
                                             "--avoid-ports", "8080-8083"))
        self.assertEqual([b.port for b in cell.backends], [8189, 8190])

    def test_the_default_cpus_are_every_cpu_of_the_machine(self):
        cell = gencap_cell.plan_cell(options())
        self.assertEqual(cell.backends[0].cpus, f"0-{os.cpu_count() - 1}")

    def test_a_malformed_reader_is_refused(self):
        with self.assertRaises(SystemExit):
            gencap_cell.plan_cell(options("--reader", "24-31"))

    def test_more_strict_threads_than_cpus_is_refused(self):
        with self.assertRaises(SystemExit):
            gencap_cell.plan_cell(options("--threads", "16", "--cpus", "0-7", "--strict"))

    def test_streams_spread_over_backends_first(self):
        cell = gencap_cell.plan_cell(options("--servers", "2", "--slots", "2", "--streams", "2"))
        self.assertEqual(cell.streams, (gencap_cell.Place(0, 0), gencap_cell.Place(1, 0)))

    def test_idle_slots_follow_the_streams(self):
        cell = gencap_cell.plan_cell(options("--slots", "2", "--idle-slots", "1"))
        self.assertEqual(cell.streams, (gencap_cell.Place(0, 0),))
        self.assertEqual(cell.idle, (gencap_cell.Place(0, 1),))

    def test_more_streams_than_slots_is_refused(self):
        with self.assertRaises(SystemExit):
            gencap_cell.plan_cell(options("--servers", "2", "--streams", "3"))


class CpuFlags(unittest.TestCase):
    def test_one_range_is_one_flag(self):
        self.assertEqual(gencap_cell.cpu_flags("0-31"), ["--cpu-range", "0-31"])

    def test_a_set_of_ranges_is_one_flag_each(self):
        self.assertEqual(gencap_cell.cpu_flags("24-31+56-63"),
                         ["--cpu-range", "24-31", "--cpu-range", "56-63"])

    def test_cpus_in_a_set_are_counted(self):
        self.assertEqual(gencap_cell.cpu_count("24-31+32-63"), 40)


class Pinning(unittest.TestCase):
    def test_a_kernel_cpu_list_is_read(self):
        status = "Name:\tllama-server\nCpus_allowed_list:\t0-3,8\n"
        self.assertEqual(gencap_pinning.parse_allowed(status), {0, 1, 2, 3, 8})

    def test_threads_and_cpu_time_inside_and_free_are_split(self):
        every = set(range(64))
        before = {"1": ({0}, 100), "2": (every, 10)}
        after = {"1": ({0}, 300), "2": (every, 20), "3": ({1}, 50)}
        split = gencap_pinning.split_threads(before, after, {0, 1}, 100)
        self.assertEqual(split, gencap_pinning.Split(2, 1, 2.5, 0.1))
        self.assertAlmostEqual(split.free_share, 0.1 / 2.6)

    def test_a_split_with_no_cpu_time_has_no_free_share(self):
        self.assertEqual(gencap_pinning.Split(1, 1, 0.0, 0.0).free_share, 0.0)

    def test_a_task_stat_gives_its_cpu_ticks(self):
        stat = "42 (llama-server) S " + " ".join(["0"] * 10) + " 7 5 0 0"
        self.assertEqual(gencap_pinning.parse_ticks(stat), 12)

    def test_the_batch_pool_takes_every_range_and_the_strictness(self):
        self.assertEqual(gencap_pinning.batch_pin_flags("24-31+56-63", True),
                         ["--cpu-range-batch", "24-31", "--cpu-range-batch", "56-63",
                          "--cpu-strict-batch", "1"])

    def test_a_generator_pins_its_batch_pool_only_when_asked(self):
        spec = gencap_cell.BackendSpec(8280, "0-11", 12, True, 1)
        partial = gencap_cell.generate_backend(options(), spec).command
        full = gencap_cell.generate_backend(options("--pin-batch"), spec).command
        self.assertNotIn("--cpu-range-batch", partial)
        self.assertEqual(full[full.index("--cpu-range-batch"):][:4],
                         ["--cpu-range-batch", "0-11", "--cpu-strict-batch", "1"])

    def test_a_reader_pins_its_batch_pool_only_when_asked(self):
        spec = gencap_cell.ReaderSpec(8282, "24-31", 8, 10)
        self.assertIn("--cpu-strict-batch", gencap_cell.reader_backend(options("--pin-batch"), spec).command)
        self.assertNotIn("--cpu-strict-batch", gencap_cell.reader_backend(options(), spec).command)


class Aggregate(unittest.TestCase):
    def test_tokens_over_the_span_of_all_streams(self):
        # Generating over 9..10 s and 9.5..11 s: 300 tokens in 2 s.
        streams = [stream(10.0, 100, 1000.0), stream(11.0, 200, 1500.0)]
        self.assertAlmostEqual(gencap_cell.aggregate_tok_s(streams), 150.0)


class ReaderRate(unittest.TestCase):
    def test_an_interval_at_least_half_inside_the_span_counts(self):
        # 0-2 is half inside 1-10, 2-6 all of it, 6-12 two thirds: 900 tokens in 12 s.
        samples = [Sample(0.0, 1, 0), Sample(2.0, 1, 100), Sample(6.0, 1, 300),
                   Sample(12.0, 1, 900)]
        rate = gencap_readers.reader_tok_s(samples, 1.0, 10.0)
        self.assertAlmostEqual(rate.tok_s, 75.0)
        self.assertAlmostEqual(rate.inside, 0.75)

    def test_an_interval_less_than_half_inside_is_left_out(self):
        samples = [Sample(0.0, 1, 0), Sample(8.0, 1, 400), Sample(20.0, 1, 1000)]
        rate = gencap_readers.reader_tok_s(samples, 1.0, 10.0)
        self.assertAlmostEqual(rate.tok_s, 50.0)
        self.assertAlmostEqual(rate.inside, 7 / 8)

    def test_a_new_read_starts_a_new_count(self):
        samples = [Sample(1.0, 1, 100), Sample(3.0, 1, 200), Sample(4.0, 2, 10),
                   Sample(6.0, 2, 110)]
        self.assertAlmostEqual(gencap_readers.reader_tok_s(samples, 0.0, 10.0).tok_s, 50.0)

    def test_no_interval_half_inside_is_nothing(self):
        samples = [Sample(0.0, 1, 0), Sample(20.0, 1, 1000)]
        self.assertIsNone(gencap_readers.reader_tok_s(samples, 1.0, 10.0))

    def test_a_batch_is_the_longest_interval_of_a_read(self):
        samples = [Sample(0.0, 1, 0), Sample(28.0, 1, 512), Sample(30.0, 2, 0),
                   Sample(57.0, 2, 512)]
        self.assertAlmostEqual(gencap_readers.batch_seconds(samples), 28.0)

    def test_a_batch_before_two_samples_is_the_default(self):
        self.assertEqual(gencap_readers.batch_seconds([Sample(0.0, 1, 0)]),
                         gencap_readers.BATCH_SECONDS)

    def test_a_sample_is_read_from_slot_0(self):
        slots = [{"id": 0, "id_task": 7, "n_prompt_tokens_processed": 1536}]
        self.assertEqual(gencap_readers.parse_slot_sample(slots, 3.0), Sample(3.0, 7, 1536))

    def test_a_slot_without_a_task_gives_no_sample(self):
        self.assertIsNone(gencap_readers.parse_slot_sample([{"id": 0}], 3.0))


class Reread(unittest.TestCase):
    def test_a_stream_that_reread_its_depth_fails(self):
        with self.assertRaisesRegex(RuntimeError, "stream 1 .* found 50000"):
            gencap_cell.refuse_reread([stream(1.0), stream(1.0, prompt_n=50000)], 4096)

    def test_a_short_read_passes(self):
        gencap_cell.refuse_reread([stream(1.0, prompt_n=2100)], 4096)


class Memory(unittest.TestCase):
    def test_meminfo_is_read_in_bytes(self):
        fields = gencap_memory.parse_meminfo("MemTotal:  2048 kB\nMemAvailable:  1024 kB\n")
        self.assertEqual(fields["MemAvailable"], 1024 * 1024)

    def test_fincore_bytes_are_summed(self):
        self.assertEqual(gencap_memory.parse_fincore("  10948608\n 682438656\n"), 693387264)

    def test_the_resident_model_is_not_spare(self):
        with self.assertRaisesRegex(SystemExit, "16.0 GiB .* found 10.0 GiB"):
            gencap_memory.refuse_without_memory({"MemAvailable": 190 * GIB}, 180 * GIB, 2, 8)

    def test_enough_spare_passes(self):
        gencap_memory.refuse_without_memory({"MemAvailable": 210 * GIB}, 180 * GIB, 2, 8)


class Eviction(unittest.TestCase):
    def test_a_model_evicted_past_the_limit_stops_the_cell(self):
        with self.assertRaisesRegex(RuntimeError, "at most 8.0 GiB, found 9.0 GiB"):
            gencap_memory.refuse_eviction(100 * GIB, 91 * GIB, 8)

    def test_a_small_eviction_passes(self):
        gencap_memory.refuse_eviction(100 * GIB, 93 * GIB, 8)


class LoadSample(unittest.TestCase):
    """gencap-list runs many cells in one process, so the load is sampled per cell."""

    def test_two_cells_with_the_same_rep_each_sample_the_load(self):
        perf_ab = gencap_cell.perf_ab
        samples = itertools.count()
        real = perf_ab.load_average, perf_ab.others_cpu
        perf_ab.load_average = lambda: str(next(samples))
        perf_ab.others_cpu = lambda: 0.0
        perf_ab.conditions.cache_clear()
        try:
            first = perf_ab.conditions("cell-a", "gencap", "c2", 0)
            second = perf_ab.conditions("cell-b", "gencap", "c2", 0)
        finally:
            perf_ab.load_average, perf_ab.others_cpu = real
            perf_ab.conditions.cache_clear()
        self.assertNotEqual(first, second)


class Summary(unittest.TestCase):
    def test_mean_error_per_stream_and_acceptance(self):
        reps = [stream(1.0, gen_tok_s=10.0), stream(1.0, gen_tok_s=20.0),
                stream(1.0, gen_tok_s=12.0), stream(1.0, gen_tok_s=22.0)]
        result = gencap.CellResult([30.0, 34.0], reps, [])
        self.assertEqual(gencap.summary_line("cell", result),
                         "cell streams=2 agg_tok_s=32.00±2.00 (n=2)"
                         " per_stream_tok_s=11.00,21.00 acceptance=0.500")

    def test_a_strict_backend_with_cpu_time_on_free_threads_is_marked(self):
        result = gencap.CellResult([30.0], [stream(1.0)], [], [("gen0", 0.12), ("reader0", 0.31)])
        self.assertTrue(gencap.summary_line("cell", result).endswith(" FREE_CPU=gen0:12%,reader0:31%"))

    def test_each_reader_has_its_mean_and_error(self):
        Rate = gencap_readers.Rate
        result = gencap.CellResult([30.0], [stream(1.0)],
                                   [[Rate(50.0, 1.0), Rate(54.0, 0.9), None], [Rate(20.0, 1.0)]])
        self.assertTrue(gencap.summary_line("cell", result).endswith(
            " reader_tok_s=52.00±2.00 (n=2),20.00±0.00 (n=1)"))


class Rounds(unittest.TestCase):
    def test_rounds_alternate_the_suffix_order(self):
        self.assertEqual([list(gencap_cell.round_suffixes(r, 3)) for r in (0, 1)],
                         [[0, 1, 2], [2, 1, 0]])

    def test_rounds_alternate_the_cell_order(self):
        self.assertEqual([gencap.cell_order(["a", "b", "c"], r) for r in (0, 1)],
                         [["a", "b", "c"], ["c", "b", "a"]])


class CellList(unittest.TestCase):
    def test_a_line_is_a_label_and_its_layout(self):
        text = "# the control\n\nctl --servers 1 --slots 2  # today\nx --reader 8:24-31:10\n"
        self.assertEqual(gencap.parse_cell_list(text),
                         [("ctl", ["--servers", "1", "--slots", "2"]),
                          ("x", ["--reader", "8:24-31:10"])])

    def test_a_layout_flag_outside_the_list_is_refused(self):
        with self.assertRaises(SystemExit):
            gencap.cell_args(list_options(), "x", ["--rounds", "3"])

    def test_every_cell_of_the_example_list_plans(self):
        args = list_options()
        cells = gencap.parse_cell_list((TOOLS / "gencap-example.cells").read_text())
        self.assertTrue(cells)
        for label, layout in cells:
            with self.subTest(label):
                gencap_cell.plan_cell(gencap.cell_args(args, label, layout))


class ReaderPrompt(unittest.TestCase):
    def test_a_reader_without_a_prompt_is_refused_before_any_start(self):
        with self.assertRaisesRegex(SystemExit, "--reader-prompt"):
            gencap.measure_cell(options("--reader", "4:0-3"), [0])


def list_options(*argv):
    return parse("gencap-list", "--cells", "c.txt", "--build", "b", "--state", "s.bin",
                 "--pid-dir", "pids", *argv)


def is_free(port):
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
        return True


def free_ports(count):
    """The first of `count` free ports in a row. Each backend and reader takes the next one.

    Below the kernel's ephemeral range, so another test's stub with port 0 never lands there.
    """
    for first in random.sample(range(20000, 30000, 8), 200):
        if all(is_free(first + k) for k in range(count)):
            return first
    raise RuntimeError(f"expected {count} free ports in a row, found none")


class StubCase(unittest.TestCase):
    """Cells against stub backends, in a fresh bench directory."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(dir=BENCH.name))
        build = self.root / "build" / "bin"
        build.mkdir(parents=True)
        server = build / "llama-server"
        server.write_text(f"#!/bin/sh\nexec {sys.executable} {HERE / 'gencap_stub_server.py'} \"$@\"\n")
        server.chmod(server.stat().st_mode | stat.S_IEXEC)
        (self.root / "depth.bin").write_bytes(b"state")
        (self.root / "depth.tokens.json").write_text(json.dumps([1, 2, 3]))
        (self.root / "reader.txt").write_text("read me " * 100)
        self.pid_dir = self.root / "pids"
        self.pid_dir.mkdir()
        self.log = self.root / "stub.jsonl"
        self.tsv = self.root / "out.tsv"
        os.environ.update({"STUB_LOG": str(self.log), "STUB_PID_DIR": str(self.pid_dir)})
        self.addCleanup(os.environ.pop, "STUB_FORGET", None)
        self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))
        self.patch(gencap_cell.perf_ab, "conditions", lambda *key: ("0.00", 0.0))
        # fincore would read the pages of a real model, if one is there, and
        # macOS has neither fincore nor /proc/meminfo.
        self.patch(gencap_memory, "model_resident_bytes", lambda *paths: 0)
        self.patch(gencap_memory, "read_meminfo", lambda: {"MemAvailable": 1 << 40})
        self.port = free_ports(8)

    def patch(self, module, name, value):
        self.addCleanup(setattr, module, name, getattr(module, name))
        setattr(module, name, value)

    def shared(self):
        return ["--build", str(self.root / "build"), "--state", str(self.root / "depth.bin"),
                "--pid-dir", str(self.pid_dir), "--tsv", str(self.tsv), "--draft", "none",
                "--port", str(self.port), "--min-free-gib", "0", "--n-predict", "8",
                "--suffixes", "2", "--reader-prompt", str(self.root / "reader.txt")]

    def rows(self):
        return [line.split("\t") for line in self.tsv.read_text().splitlines()[1:]]

    def events(self, name):
        lines = self.log.read_text().splitlines()
        return [e for e in map(json.loads, lines) if e["event"] == name]


class WholeCell(StubCase):
    """One cell against stub backends."""

    def run_cell(self, *argv):
        args = parse("gencap", "--label", "cell", *self.shared(), "--rounds", "1", *argv)
        args.func(args)

    def test_each_stream_writes_a_row_for_each_repetition(self):
        self.run_cell("--servers", "2", "--streams", "2")
        aggregates = [row for row in self.rows() if row[5] == "agg_tok_s"]
        self.assertEqual([row[3] for row in aggregates], ["c2", "c2"])
        self.assertEqual(len([row for row in self.rows() if row[5] == "gen_tok_s"]), 4)
        self.assertEqual(len([row for row in self.rows() if row[5] == "gen_steps"]), 4)

    def test_every_stream_slot_is_restored_before_each_repetition(self):
        self.run_cell("--servers", "2", "--streams", "2")
        self.assertEqual(len(self.events("restore")), 4)

    def test_a_pid_file_exists_while_each_backend_runs(self):
        self.run_cell("--servers", "2", "--streams", "2")
        self.assertEqual(len(self.events("completion")[0]["pids"]), 2)
        self.assertEqual(list(self.pid_dir.iterdir()), [])

    def test_backend_logs_go_beside_the_pid_dir(self):
        self.run_cell()
        self.assertEqual([log.name for log in (self.root / "logs").iterdir()],
                         [f"cell-generate-{self.port}.log"])

    def test_an_idle_slot_is_restored_then_erased(self):
        self.run_cell("--slots", "2", "--idle-slots", "1", "--erase-idle")
        self.assertEqual([e["slot"] for e in self.events("erase")], [1])

    def test_a_failed_restore_stops_the_cell_and_its_backends(self):
        os.environ["STUB_FORGET"] = "1"
        with self.assertRaisesRegex(RuntimeError, "the restore did not work"):
            self.run_cell("--servers", "2", "--streams", "2")
        self.assertEqual(list(self.pid_dir.iterdir()), [])

    def test_a_cell_that_evicts_the_model_stops(self):
        # The start check, then the cell's start, then every repetition.
        cached = itertools.chain([0, 100 * GIB], itertools.repeat(80 * GIB))
        gencap_memory.model_resident_bytes = lambda *paths: next(cached)
        with self.assertRaisesRegex(RuntimeError, "evicts the model"):
            self.run_cell()
        self.assertEqual(list(self.pid_dir.iterdir()), [])


@unittest.skipUnless(Path("/proc/self/task").is_dir(),
                     "a cell with a reader reads the threads of each backend from /proc")
class Readers(StubCase):
    """Readers beside the streams. The stub reads 50 tok/s, and one read takes 40 s."""

    def run_cell(self, *argv):
        args = parse("gencap", "--label", "cell", *self.shared(), "--rounds", "1",
                     "--n-predict", "200", *argv)
        args.func(args)

    def reader_rates(self, case):
        return [float(row[6]) for row in self.rows() if row[3] == case and row[5] == "reader_tok_s"]

    def test_a_reader_rate_is_recorded_for_each_repetition(self):
        self.run_cell("--reader", "4:0-3:10")
        rates = self.reader_rates("reader0")
        self.assertEqual(len(rates), 2)
        for rate in rates:
            self.assertAlmostEqual(rate, 50.0, delta=10.0)

    def test_a_reader_slower_than_the_span_still_gives_a_rate(self):
        # A sample only every 1.2 s, against a generating span of 1 s.
        os.environ["STUB_BATCH_SECONDS"] = "1.2"
        self.addCleanup(os.environ.pop, "STUB_BATCH_SECONDS", None)
        self.run_cell("--reader", "4:0-3:10")
        rates = self.reader_rates("reader0")
        self.assertEqual(len(rates), 2)
        for rate in rates:
            self.assertAlmostEqual(rate, 50.0, delta=10.0)
        inside = [float(row[6]) for row in self.rows() if row[5] == "reader_inside"]
        self.assertEqual(len(inside), 2)
        self.assertTrue(all(0.5 <= share <= 1.0 for share in inside))

    def test_the_cell_does_not_wait_for_the_read_in_flight(self):
        started = time.monotonic()
        self.run_cell("--reader", "4:0-3")
        self.assertLess(time.monotonic() - started, 20.0)

    def test_the_pinning_of_each_strict_backend_is_recorded(self):
        self.run_cell("--strict", "--cpus", "0-15", "--reader", "4:0-3")
        metrics = ("threads_inside", "threads_free", "cpu_s_inside", "cpu_s_free")
        found = {(row[3], row[5]) for row in self.rows() if row[5] in metrics}
        self.assertEqual(found, {(case, metric) for case in ("pin-gen0", "pin-reader0")
                                 for metric in metrics})
        self.assertEqual([row[6] for row in self.rows() if row[5] == "pin_batch"], ["0"])

    def test_two_readers_each_record_their_rate(self):
        self.run_cell("--reader", "4:0-3:10", "--reader", "4:4-7:10")
        self.assertEqual(len(self.events("completion")[0]["pids"]), 3)
        self.assertEqual(len(self.reader_rates("reader1")), 2)
        self.assertEqual(list(self.pid_dir.iterdir()), [])


class InterleavedList(StubCase):
    """Two cells, two rounds: a then b, then b then a."""

    def test_rounds_run_across_cells_in_alternating_order(self):
        cells = self.root / "cells.txt"
        cells.write_text("a --servers 1\nb --servers 2 --streams 2\n")
        args = parse("gencap-list", "--cells", str(cells), *self.shared(), "--rounds", "2")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            args.func(args)
        labels = [row[1] for row in self.rows() if row[5] == "agg_tok_s"]
        self.assertEqual(labels, ["a", "a", "b", "b", "b", "b", "a", "a"])
        summaries = [line for line in output.getvalue().splitlines() if " agg_tok_s=" in line]
        self.assertEqual([shlex.split(line)[0] for line in summaries], ["a", "b"])
        self.assertTrue(all("(n=4)" in line for line in summaries))


if __name__ == "__main__":
    unittest.main()
