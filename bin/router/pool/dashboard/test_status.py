"""What the Pool reports to the dashboard."""
import unittest
from dataclasses import replace

import router
from router import kinds
from router.pool.conversations import Conversations
from router.testing import SANDBOX, make_pool, conversation


class DiskSummary(unittest.TestCase):
    def test_copies_are_counted_in_bytes_against_the_budget(self):
        held = Conversations(pool=None)
        held.add("a", conversation("cpu", parked="a.park", copy_bytes=100))
        held.add("b", conversation("cpu"))
        held.add("c", conversation("gpu", parked="c.park", copy_bytes=250))
        openings = {"x": "base-x.park", "y": "deep-y.park"}
        got = router.disk_summary(held, openings, {"x": 10, "y": 20},
                                  tuning=SANDBOX.tuning)
        self.assertEqual(got["copies"], {"count": 2, "bytes": 350, "budget": SANDBOX.tuning.park_budget})
        # One budget, and the two kinds counted under it rather than each
        # against a cap of its own.
        self.assertEqual(got["openings"],
                         {"count": 2, "bytes": 30, "budget": SANDBOX.tuning.block_budget})
        self.assertEqual(got["bases"], {"count": 1})
        self.assertEqual(got["deeps"], {"count": 1})


class TheCountOfConversations(unittest.TestCase):
    def test_it_counts_the_records_the_pool_keeps(self):
        pool = make_pool([{"name": "cpu", "url": "http://cpu"}], watch=False)
        pool.conversations.add("a", conversation("cpu"))
        pool.conversations.add("b", conversation(None, parked="b.park"))
        status = pool.status()
        self.assertEqual(status["conversations"], 2)
        self.assertNotIn("pinned_conversations", status)

    def test_the_models_add_up(self):
        models = router.build_models(
            [{"name": "a0", "url": "http://a0", "node": 0, "model": "a"},
             {"name": "b0", "url": "http://b0", "node": 0, "model": "b"}],
            {}, "a", tuning=SANDBOX.tuning, run=SANDBOX.store.run, watch=False)
        for name, pool in models.pools.items():
            pool.conversations.add(name, conversation(None, parked=name + ".park"))
        self.assertEqual(models.status()["conversations"], 2)


class ASlotNamesItsTurn(unittest.TestCase):
    """The dashboard joins a slot to its turn by the turn's number."""

    def setUp(self):
        self.pool = make_pool([{"name": "cpu", "url": "http://cpu"}], watch=False)
        self.be = self.pool.backends[0]
        self.be.update(up=True, n_ctx=1000,
                       slots_detail=[{"id": 0, "busy": True}])

    def turns(self):
        row = self.pool.status()["backends"][0]
        return [s["turn"] for s in row["slots_detail"]]

    def test_the_slot_names_the_turn_that_holds_it(self):
        with self.pool.cv:
            lease = self.pool.slots.take(self.be, "c1", 10, turn=7)
        self.assertEqual(self.turns(), [7])
        self.assertNotIn("turn", self.be["slots_detail"][0],
                         "the poll's own rows changed")
        lease.release()
        self.assertEqual(self.turns(), [None])

    def test_a_turn_with_no_conversation_is_named_too(self):
        with self.pool.cv:
            self.pool.slots.take(self.be, None, 10, turn=8)
        self.assertEqual(self.turns(), [8])


class RecentFiles(unittest.TestCase):
    def test_a_file_move_is_one_of_the_glossarys_words(self):
        pool = make_pool([{"name": "cpu", "url": "http://cpu"}], watch=False)
        be = pool.backends[0]
        pool.dashboard.note_file(kinds.PARK, "c1", be, 0, 5, 7)
        with self.assertRaises(ValueError):
            pool.dashboard.note_file("parked", "c1", be, 0, 5, 7)
        self.assertEqual([f["did"] for f in pool.status()["recent_files"]], [kinds.PARK])


class RecentRequests(unittest.TestCase):
    def test_the_newest_comes_first_and_the_list_is_bounded(self):
        pool = make_pool([{"name": "cpu", "url": "http://cpu"}], watch=False)
        be = pool.backends[0]
        for i in range(SANDBOX.tuning.recent_requests + 5):
            pool.dashboard.note_request(f"conv{i:04d}xx", be, "/v1/messages", 12.34, 1.0, "cold", 100)
        rows = pool.status()["recent_requests"]
        self.assertEqual(len(rows), SANDBOX.tuning.recent_requests)
        self.assertEqual(rows[0]["conv"], f"conv{SANDBOX.tuning.recent_requests + 4:04d}"[:8])
        self.assertEqual(rows[0]["started"], "cold")
        self.assertEqual(rows[0]["took"], 12.3)

    def test_the_decomposed_fields_ride_on_the_dashboard_row(self):
        """The request event's numbers are the same ones the dashboard lists,
        so a reader can open the log and match a row to it."""
        pool = make_pool([{"name": "cpu", "url": "http://cpu"}], watch=False)
        pool.dashboard.note_request("c1", pool.backends[0], "/v1/chat/completions",
                          5.0, 1.0, "cold", 100, slot=2, node=1,
                          build="b1", ctx=500, pre_ms=3.0, gen_ms=4.0, gen_n=7,
                          tg=1750.0, draft_n=10, accept=60.0, recall_s=0.5,
                          waited_on="prefill", fingerprint="fp")
        row = pool.status()["recent_requests"][0]
        self.assertEqual((row["slot"], row["recall_s"]), (2, 0.5))
        self.assertEqual((row["gen_n"], row["gen_ms"], row["tg"]), (7, 4.0, 1750.0))
        self.assertEqual((row["draft_n"], row["accept"]), (10, 60.0))
        self.assertEqual(row["waited_on"], "prefill")
        self.assertEqual(row["fingerprint"], "fp")


class TheFeedNamesEachBackendsEngine(unittest.TestCase):
    def test_the_engine_comes_from_the_launch(self):
        pool = make_pool([
            {"name": "a", "url": "http://a",
             "launch": "arbiter-nano.sh SERVER_ARBITER=arbiter"},
            {"name": "b", "url": "http://b",
             "launch": "qwen-mtp.sh"},
            {"name": "c", "url": "http://c"}], watch=False)
        rows = {row["name"]: row["engine"] for row in pool.status()["backends"]}
        self.assertEqual(rows, {"a": "arbiter-engine", "b": "llama.cpp",
                                "c": "llama.cpp"})


class EachBackendSaysWhenItsModelSavesACopy(unittest.TestCase):
    def test_the_two_minimums_are_its_models_own(self):
        tuning = replace(SANDBOX.tuning, park_min_tokens=3000,
                         park_min_new_tokens=500)
        pool = make_pool([{"name": "cpu", "url": "http://cpu"}],
                         tuning=tuning, watch=False)
        row = pool.status()["backends"][0]
        self.assertEqual((row["park_min_tokens"], row["park_min_new_tokens"]),
                         (3000, 500))


class TheDiskReportDrawsTheBudgetTheSweepsEnforce(unittest.TestCase):
    """PARK_BUDGET_GB and BLOCK_BUDGET_GB are the operator's to set, and the
    sweeps spend against them. A report drawn from the built-in defaults
    instead shows a bar far over budget while the router evicts nothing."""

    def setUp(self):
        self.tuning = replace(SANDBOX.tuning,
                              park_budget=1000 * 1024 ** 3,
                              block_budget=500 * 1024 ** 3)

    def test_the_copies_budget_is_the_pools_own(self):
        pool = make_pool([{"name": "cpu", "url": "http://cpu"}],
                         tuning=self.tuning, watch=False)
        self.assertEqual(pool.status()["disk"]["copies"]["budget"],
                         1000 * 1024 ** 3)

    def test_the_openings_budget_is_the_pools_own(self):
        pool = make_pool([{"name": "cpu", "url": "http://cpu"}],
                         tuning=self.tuning, watch=False)
        self.assertEqual(pool.status()["disk"]["openings"]["budget"],
                         500 * 1024 ** 3)
