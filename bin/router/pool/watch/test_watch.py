"""A backend comes up or goes down, and the log says why."""
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

import router
from router.testing import backend, make_pool


class TheUpTransitionNamesTheBuild(unittest.TestCase):
    """A backend that comes up writes one `up` event with the code and
    settings it started with, read from its log. A crash gives the down
    transition its reason."""

    HEAD = ("0.00.028 I cmn common_param: build 11465 (971a0d3d1) with GNU 14\n"
            "0.00.146 I cmn common_param: system_info: n_threads = 18 / 72\n"
            "0.04.100 I llama_context: n_batch               = 2048\n")

    def setUp(self):
        self.where = tempfile.mkdtemp(prefix="router-up-")
        self.addCleanup(shutil.rmtree, self.where, ignore_errors=True)
        self.logdir = tempfile.mkdtemp(prefix="router-upev-")
        self.addCleanup(shutil.rmtree, self.logdir, ignore_errors=True)
        self.store = router.Store(self.where)
        self.store.run.mkdir(parents=True, exist_ok=True)
        self.log = router.EventLog(directory=self.logdir, on=True)

    def rows(self):
        self.log.flush()
        return [json.loads(line)
                for path in Path(self.logdir).glob("cache-events-*.jsonl")
                for line in path.read_text().splitlines()]

    def test_the_build_and_settings_ride_on_the_up_event(self):
        self.store.log("cpu").write_text(self.HEAD)
        pool = make_pool([backend("cpu")], store=self.store,
                         events=self.log, watch=False)
        be = pool.backends[0]
        be.update(n_ctx=150000)
        pool.watch._note_up(be)
        up = [r for r in self.rows() if r["event"] == "up"][0]
        self.assertEqual(up["backend"], "cpu")
        self.assertEqual(up["build"], "11465 (971a0d3d1)")
        self.assertEqual(up["ctx"], 150000)
        self.assertEqual(up["config"]["n_batch"], 2048)

    def test_a_backend_that_comes_up_learns_its_nodes_from_its_process(self):
        """This test's own process stands in for the backend's."""
        pool = make_pool([dict(backend("cpu"), url="http://cpu")],
                         store=self.store, events=self.log, watch=False)
        pool.watch.machine.nodes = [{"id": 0, "cpus": set(os.sched_getaffinity(0))},
                                    {"id": 1, "cpus": {100000}}]
        (self.store.run / "cpu.pid").write_text(f"{os.getpid()}\n")
        be = pool.backends[0]
        pool.watch._note_up(be)
        self.assertEqual(be["nodes"], [0])
        up = [r for r in self.rows() if r["event"] == "up"][0]
        self.assertEqual(up["nodes"], [0])
        row = next(r for r in pool.status()["backends"] if r["name"] == "cpu")
        self.assertEqual(row["nodes"], [0])

    def test_a_backend_with_no_pid_file_has_no_nodes(self):
        pool = make_pool([backend("cpu")], store=self.store,
                         events=self.log, watch=False)
        be = pool.backends[0]
        pool.watch._note_up(be)
        self.assertIsNone(be["nodes"])

    def test_a_down_backend_keeps_the_last_error_from_its_log(self):
        pool = make_pool([dict(backend("cpu"), url="http://cpu")],
                         store=self.store, events=self.log, watch=False)
        be = pool.backends[0]
        be["cache"] = {"last_error": "CUDA error: out of memory"}
        pool.watch._note_down(be)
        self.assertEqual(be["down_reason"], "CUDA error: out of memory")
        row = next(r for r in pool.status()["backends"] if r["name"] == "cpu")
        self.assertEqual(row["down_reason"], "CUDA error: out of memory")

    def test_going_down_writes_one_event_with_the_reason_and_the_start(self):
        pool = make_pool([dict(backend("cpu"), url="http://cpu")],
                         store=self.store, events=self.log, watch=False)
        be = pool.backends[0]
        be.update(cache={"last_error": "CUDA error: out of memory"})
        pool.watch._note_down(be)
        down = [r for r in self.rows() if r["event"] == "down"][0]
        self.assertEqual(down["backend"], "cpu")
        self.assertEqual(down["reason"], "CUDA error: out of memory")
        self.assertIsInstance(down["since"], float)
        self.assertEqual(be["down_since"], down["since"])

    def test_a_later_error_during_the_outage_replaces_the_reason(self):
        pool = make_pool([dict(backend("cpu"), url="http://cpu")],
                         store=self.store, events=self.log, watch=False)
        be = pool.backends[0]
        be["cache"] = {"last_error": "CUDA error: out of memory"}
        pool.watch._note_down(be)
        be["cache"] = {"last_error": "failed to allocate a buffer"}
        pool.watch._note_down_reason(be)
        self.assertEqual(be["down_reason"], "failed to allocate a buffer")
        self.assertEqual([r for r in self.rows() if r["event"] == "down"][0]
                         ["reason"], "CUDA error: out of memory")


class TheCheckpointLineIsCountedNotLogged(unittest.TestCase):
    """One checkpoint is printed per restored slot: 71,644 backend events
    over nine days. Its count rides on the cache totals instead."""

    def test_a_poll_counts_it_and_writes_no_backend_event(self):
        where = tempfile.mkdtemp(prefix="router-cache-")
        self.addCleanup(shutil.rmtree, where, ignore_errors=True)
        logdir = tempfile.mkdtemp(prefix="router-cacheev-")
        self.addCleanup(shutil.rmtree, logdir, ignore_errors=True)
        store = router.Store(where)
        store.run.mkdir(parents=True, exist_ok=True)
        store.log("cpu").write_text(
            "restored context checkpoint (pos_min = 9, pos_max = 9, "
            "n_tokens = 10, n_past = 10, size = 1.0 MiB)\n")
        events = router.EventLog(directory=logdir, on=True)
        pool = make_pool([backend("cpu")], store=store, events=events,
                         watch=False)
        pool.watch._read_cache(pool.backends[0])
        events.flush()
        self.assertEqual(pool.backends[0]["cache"]["checkpoints"], 1)
        rows = [json.loads(line)
                for path in Path(logdir).glob("cache-events-*.jsonl")
                for line in path.read_text().splitlines()]
        self.assertEqual([r for r in rows if r.get("kind") == "checkpoint"], [])
