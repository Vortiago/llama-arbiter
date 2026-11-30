"""The gencap test of tools/perf-ab.py.

The pure parts run on their own: the cell plan, the aggregate, the re-read
check, the memory rule and the summary line. A whole cell runs against
tests/gencap_stub_server.py, started as the build's llama-server.
"""
import argparse
import importlib.util
import itertools
import json
import os
import random
import signal
import socket
import stat
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
BENCH = tempfile.TemporaryDirectory()
os.environ["BENCH_DIR"] = BENCH.name
sys.path.insert(0, str(HERE.parent / "tools"))
SPEC = importlib.util.spec_from_file_location("gencap", HERE.parent / "tools" / "gencap.py")
gencap = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gencap)
GIB = gencap.GIB


def options(*argv):
    parser = argparse.ArgumentParser()
    gencap.add_parser(parser.add_subparsers())
    return parser.parse_args(["gencap", "--label", "cell", "--build", "b", "--state", "s.bin",
                              "--pid-dir", "pids", *argv])


def stream(finished_at, predicted_n=100, predicted_ms=1000.0, gen_tok_s=100.0, prompt_n=3):
    return gencap.Stream(gencap.Place(0, 0), 0, prompt_n, predicted_n, predicted_ms,
                         gen_tok_s, 0.5, finished_at, {})


class CellPlan(unittest.TestCase):
    def test_one_range_is_shared_by_every_backend(self):
        cell = gencap.plan_cell(options("--servers", "2", "--cpus", "0-31"))
        self.assertEqual([b.cpus for b in cell.backends], ["0-31", "0-31"])

    def test_each_backend_takes_its_own_range(self):
        cell = gencap.plan_cell(options("--servers", "2", "--cpus", "0-7,8-15", "--strict"))
        self.assertEqual([b.cpus for b in cell.backends], ["0-7", "8-15"])
        self.assertTrue(all(b.is_strict for b in cell.backends))

    def test_a_wrong_count_of_ranges_is_refused(self):
        with self.assertRaises(SystemExit):
            gencap.plan_cell(options("--servers", "2", "--cpus", "0-7,8-15,16-23"))

    def test_backends_take_ports_from_8280(self):
        cell = gencap.plan_cell(options("--servers", "3"))
        self.assertEqual([b.port for b in cell.backends], [8280, 8281, 8282])

    def test_a_live_port_is_refused(self):
        with self.assertRaises(SystemExit):
            gencap.plan_cell(options("--servers", "2", "--port", "8189"))

    def test_streams_spread_over_backends_first(self):
        cell = gencap.plan_cell(options("--servers", "2", "--slots", "2", "--streams", "2"))
        self.assertEqual(cell.streams, (gencap.Place(0, 0), gencap.Place(1, 0)))

    def test_idle_slots_follow_the_streams(self):
        cell = gencap.plan_cell(options("--slots", "2", "--idle-slots", "1"))
        self.assertEqual(cell.streams, (gencap.Place(0, 0),))
        self.assertEqual(cell.idle, (gencap.Place(0, 1),))

    def test_more_streams_than_slots_is_refused(self):
        with self.assertRaises(SystemExit):
            gencap.plan_cell(options("--servers", "2", "--streams", "3"))


class Aggregate(unittest.TestCase):
    def test_tokens_over_the_span_of_all_streams(self):
        # Generating over 9..10 s and 9.5..11 s: 300 tokens in 2 s.
        streams = [stream(10.0, 100, 1000.0), stream(11.0, 200, 1500.0)]
        self.assertAlmostEqual(gencap.aggregate_tok_s(streams), 150.0)


class Reread(unittest.TestCase):
    def test_a_stream_that_reread_its_depth_fails(self):
        with self.assertRaisesRegex(RuntimeError, "stream 1 .* found 50000"):
            gencap.refuse_reread([stream(1.0), stream(1.0, prompt_n=50000)], 4096)

    def test_a_short_read_passes(self):
        gencap.refuse_reread([stream(1.0, prompt_n=2100)], 4096)


class Memory(unittest.TestCase):
    def test_meminfo_is_read_in_bytes(self):
        fields = gencap.parse_meminfo("MemTotal:  2048 kB\nMemAvailable:  1024 kB\n")
        self.assertEqual(fields["MemAvailable"], 1024 * 1024)

    def test_fincore_bytes_are_summed(self):
        self.assertEqual(gencap.parse_fincore("  10948608\n 682438656\n"), 693387264)

    def test_the_resident_model_is_not_spare(self):
        with self.assertRaisesRegex(SystemExit, "16.0 GiB .* found 10.0 GiB"):
            gencap.refuse_without_memory({"MemAvailable": 190 * GIB}, 180 * GIB, 2, 8)

    def test_enough_spare_passes(self):
        gencap.refuse_without_memory({"MemAvailable": 210 * GIB}, 180 * GIB, 2, 8)


class Eviction(unittest.TestCase):
    def test_a_model_evicted_past_the_limit_stops_the_cell(self):
        with self.assertRaisesRegex(RuntimeError, "at most 8.0 GiB, found 9.0 GiB"):
            gencap.refuse_eviction(100 * GIB, 91 * GIB, 8)

    def test_a_small_eviction_passes(self):
        gencap.refuse_eviction(100 * GIB, 93 * GIB, 8)


class Summary(unittest.TestCase):
    def test_mean_error_per_stream_and_acceptance(self):
        reps = [stream(1.0, gen_tok_s=10.0), stream(1.0, gen_tok_s=20.0),
                stream(1.0, gen_tok_s=12.0), stream(1.0, gen_tok_s=22.0)]
        line = gencap.summary_line("cell", [30.0, 34.0], reps)
        self.assertEqual(line, "cell streams=2 agg_tok_s=32.00±2.00 (n=2)"
                               " per_stream_tok_s=11.00,21.00 acceptance=0.500")


class Repetitions(unittest.TestCase):
    def test_rounds_alternate_the_suffix_order(self):
        self.assertEqual(list(gencap.repetitions(2, 3)), [0, 1, 2, 2, 1, 0])


def is_free(port):
    with socket.socket() as probe:
        try:
            probe.bind(("127.0.0.1", port))
        except OSError:
            return False
        return True


def free_ports(count):
    """The first of `count` free ports in a row. Each backend and the reader takes the next one.

    Below the kernel's ephemeral range, so another test's stub with port 0 never lands there.
    """
    for first in random.sample(range(20000, 30000, 8), 200):
        if all(is_free(first + k) for k in range(count)):
            return first
    raise RuntimeError(f"expected {count} free ports in a row, found none")


class WholeCell(unittest.TestCase):
    """One cell against two stub backends, two slots each."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(dir=BENCH.name))
        build = self.root / "build" / "bin"
        build.mkdir(parents=True)
        server = build / "llama-server"
        server.write_text(f"#!/bin/sh\nexec {sys.executable} {HERE / 'gencap_stub_server.py'} \"$@\"\n")
        server.chmod(server.stat().st_mode | stat.S_IEXEC)
        (self.root / "depth.bin").write_bytes(b"state")
        (self.root / "depth.tokens.json").write_text(json.dumps([1, 2, 3]))
        self.pid_dir = self.root / "pids"
        self.pid_dir.mkdir()
        self.log = self.root / "stub.jsonl"
        self.tsv = self.root / "out.tsv"
        os.environ.update({"STUB_LOG": str(self.log), "STUB_PID_DIR": str(self.pid_dir)})
        self.addCleanup(os.environ.pop, "STUB_FORGET", None)
        self.addCleanup(signal.signal, signal.SIGTERM, signal.getsignal(signal.SIGTERM))
        self.real_conditions = gencap.perf_ab.conditions
        gencap.perf_ab.conditions = lambda *key: ("0.00", 0.0)
        self.addCleanup(setattr, gencap.perf_ab, "conditions", self.real_conditions)
        # fincore would read the real model's pages on this box.
        self.real_resident = gencap.model_resident_bytes
        gencap.model_resident_bytes = lambda: 0
        self.addCleanup(setattr, gencap, "model_resident_bytes", self.real_resident)

    def run_cell(self, *argv):
        self.port = free_ports(4)
        args = options("--build", str(self.root / "build"), "--state", str(self.root / "depth.bin"),
                       "--pid-dir", str(self.pid_dir), "--tsv", str(self.tsv), "--draft", "none",
                       "--port", str(self.port), "--min-free-gib", "0", "--n-predict", "8",
                       "--rounds", "1", "--suffixes", "2", *argv)
        args.func(args)

    def events(self, name):
        lines = self.log.read_text().splitlines()
        return [e for e in map(json.loads, lines) if e["event"] == name]

    def test_each_stream_writes_a_row_for_each_repetition(self):
        self.run_cell("--servers", "2", "--streams", "2")
        rows = [line.split("\t") for line in self.tsv.read_text().splitlines()[1:]]
        aggregates = [row for row in rows if row[5] == "agg_tok_s"]
        self.assertEqual([row[3] for row in aggregates], ["c2", "c2"])
        self.assertEqual(len([row for row in rows if row[5] == "gen_tok_s"]), 4)
        self.assertEqual(len([row for row in rows if row[5] == "gen_steps"]), 4)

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
        gencap.model_resident_bytes = lambda: next(cached)
        with self.assertRaisesRegex(RuntimeError, "evicts the model"):
            self.run_cell()
        self.assertEqual(list(self.pid_dir.iterdir()), [])

    def test_a_reader_beside_records_its_reads(self):
        prompt = self.root / "prompt.txt"
        prompt.write_text("read me")
        self.run_cell("--beside-prefill", str(prompt), "--n-predict", "40")
        rows = [line.split("\t") for line in self.tsv.read_text().splitlines()[1:]]
        self.assertTrue(any(row[3] == "beside-prefill" for row in rows))

    def test_a_reader_slower_than_the_streams_records_its_read_in_flight(self):
        os.environ["STUB_READ_SECONDS"] = "1"
        self.addCleanup(os.environ.pop, "STUB_READ_SECONDS", None)
        prompt = self.root / "prompt.txt"
        prompt.write_text("read me")
        self.run_cell("--beside-prefill", str(prompt))
        rows = [line.split("\t") for line in self.tsv.read_text().splitlines()[1:]]
        # The streams end well inside the first read, which the old reader dropped.
        self.assertGreaterEqual(len([row for row in rows if row[3] == "beside-prefill"]), 1)


if __name__ == "__main__":
    unittest.main()
