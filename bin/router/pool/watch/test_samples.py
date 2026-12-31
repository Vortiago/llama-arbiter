"""The `sample` event."""
import json
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import router
from router.testing import SANDBOX, backend, make_pool


class TheSampleEventKeepsTheLongSeries(unittest.TestCase):
    """The History drops everything past ten minutes. The sample event is the
    long series: gauges, counter deltas, cache totals, disk and the
    slot-seconds since the last one."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="router-sample-")
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.log = router.EventLog(directory=self.dir, on=True)

    def samples(self):
        self.log.flush()
        rows = [json.loads(line)
                for path in Path(self.dir).glob("cache-events-*.jsonl")
                for line in path.read_text().splitlines()]
        return [r for r in rows if r["event"] == "sample"]

    def test_one_event_every_sample_every_polls(self):
        tuning = replace(SANDBOX.tuning, sample_every=3)
        pool = make_pool([backend("cpu")], events=self.log, tuning=tuning,
                         watch=False)
        be = pool.backends[0]
        be.update(up=True, counters={"tokens_predicted_total": 100.0},
                  slots_detail=[{"phase": "generating", "tg_rate": 10.0}],
                  cache={"rereads": 2, "checkpoints": 5})
        for i in range(3):
            be["counters"]["tokens_predicted_total"] += 5
            pool.watch.samples.take(100.0 + i)
        got = self.samples()
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0]["counters"]["cpu"]["tokens_predicted_total"], 10.0)
        self.assertEqual(got[0]["cache"]["cpu"]["checkpoints"], 5)
        self.assertEqual(got[0]["slot_seconds"]["cpu"]["gen"], 2.0)
        self.assertIn("machine", got[0])
        self.assertIn("disk", got[0])

    def test_a_slow_generating_slot_is_charged_as_generation(self):
        tuning = replace(SANDBOX.tuning, sample_every=3)
        pool = make_pool([backend("cpu", 0)], events=self.log, tuning=tuning,
                         watch=False)
        pool.backends[0].update(up=True, slots_detail=[
            {"phase": "generating", "tg_rate": 0.05}])
        for i in range(3):
            pool.watch.samples.take(100.0 + i)
        self.assertEqual(self.samples()[0]["slot_seconds"]["cpu"],
                         {"read": 0.0, "gen": 2.0})

    def test_a_sample_names_its_model_and_how_many_backends_were_up(self):
        """The models view (store/stats.py) counts the time a model was on
        the card from the samples of its pool with a backend up."""
        tuning = replace(SANDBOX.tuning, sample_every=1)
        pool = make_pool([backend("a0"), backend("a1")], events=self.log,
                         tuning=tuning, watch=False, model="alpha")
        pool.backends[0].update(up=True)
        pool.watch.samples.take(100.0)
        got = self.samples()[-1]
        self.assertEqual((got["model"], got["up"]), ("alpha", 1))

    def test_nothing_before_the_cadence(self):
        tuning = replace(SANDBOX.tuning, sample_every=30)
        pool = make_pool([backend("cpu")], events=self.log, tuning=tuning,
                         watch=False)
        pool.backends[0].update(up=True)
        for i in range(5):
            pool.watch.samples.take(100.0 + i)
        self.assertEqual(self.samples(), [])

    def test_a_counter_that_went_backwards_is_a_restart_taken_as_it_stands(self):
        """A backend restart zeroes its counters. The delta is the new value,
        the same rule since_reset uses, not a negative or a skipped poll."""
        tuning = replace(SANDBOX.tuning, sample_every=3)
        pool = make_pool([backend("cpu")], events=self.log, tuning=tuning,
                         watch=False)
        be = pool.backends[0]
        be.update(up=True, counters={"tokens_predicted_total": 100.0})
        pool.watch.samples.take(100.0)
        be["counters"]["tokens_predicted_total"] = 200.0
        pool.watch.samples.take(101.0)
        be["counters"]["tokens_predicted_total"] = 5.0     # it restarted
        pool.watch.samples.take(102.0)
        got = self.samples()
        self.assertEqual(got[-1]["counters"]["cpu"]["tokens_predicted_total"],
                         105.0)                            # 100 + 5

    def test_a_phase_boundary_is_charged_the_same_way_as_history(self):
        """History charges an interval to the phase the earlier poll saw. The
        sample must agree, or the two series part at every boundary: a slot
        that read for the interval then generated would be charged the wrong
        way in one of them."""
        pool = make_pool([backend("cpu")], events=self.log, watch=False)
        be = pool.backends[0]
        be.update(up=True, slots_detail=[{"phase": "reading", "tg_rate": None}])
        pool.watch.samples.take(100.0)
        pool.watch.history.push(pool.backends, 100.0)
        be["slots_detail"] = [{"phase": "generating", "tg_rate": 10.0}]
        pool.watch.samples.take(105.0)
        pool.watch.history.push(pool.backends, 105.0)
        charge = pool.watch.samples.slot_seconds["cpu"]
        hist = pool.watch.history.rows["cpu"]["cur"]
        self.assertEqual((charge["read"], charge["gen"]), (5.0, 0.0))
        self.assertEqual((hist["read"], hist["gen"]), (5.0, 0.0))
