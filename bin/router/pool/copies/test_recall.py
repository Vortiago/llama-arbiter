"""A parked cache comes back into a slot, or is of no more use."""
import unittest

import router
from router.testing import FakeLink, SANDBOX, linked, make_pool, pin, with_link


class Recall(unittest.TestCase):
    """Bring a parked cache back on whichever backend has room."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "gpu", "url": "http://gpu", "pref": 0},
             {"name": "cpu", "url": "http://cpu", "pref": 1}], watch=False)
        self.gpu, self.cpu = self.pool.backends
        self.gpu.update(up=True, slots=1, n_ctx=150000)
        self.cpu.update(up=True, slots=3, n_ctx=150000,
                        slots_detail=[{"id": 0, "busy": True},
                                      {"id": 1, "busy": False},
                                      {"id": 2, "busy": False}])
        self.pool.pins["conv1"] = pin("gpu", slot=0, last=5.0, parked="conv1.park")

    def test_restores_the_parked_cache_on_the_new_backend(self):
        post = linked(self.pool, FakeLink())
        self.assertTrue(self.pool.copies.recall("conv1", self.cpu, 1))
        op, name, slot, filename = post.calls[0]
        self.assertEqual((op, name, slot), ("restore", "cpu", 1))
        self.assertEqual(filename, "conv1.park")

    def test_repins_the_conversation_where_it_landed(self):
        with_link(self.pool, FakeLink()).copies.recall("conv1", self.cpu, 1)
        record = self.pool.pins["conv1"]
        self.assertEqual(record["backend"], "cpu")
        self.assertEqual(record["slot"], 1)

    def test_does_nothing_when_the_backend_has_not_changed(self):
        # The record still claims slot 0, and 0 is what is asked for, so the
        # cache is already here. A different slot is a case of its own, below.
        post = linked(self.pool, FakeLink())
        self.assertFalse(self.pool.copies.recall("conv1", self.gpu, 0))
        self.assertEqual(post.calls, [])

    def test_does_nothing_without_a_parked_copy(self):
        self.pool.pins["conv1"]["parked"] = None
        post = linked(self.pool, FakeLink())
        self.assertFalse(self.pool.copies.recall("conv1", self.cpu, 1))
        self.assertEqual(post.calls, [])

    def test_a_stale_slot_claim_restores_into_the_requested_slot(self):
        """pick_slot hands a conversation a different slot when its own was
        given to a carried turn, but leaves the old slot claim on the record.
        recall read that claim as `already here` and refused, so the
        conversation read cold until the carry's restore landed. The requested
        slot, not the claim, decides."""
        self.pool.ledger.claim_generate(self.gpu, 0)   # a carry holds its slot
        post = linked(self.pool, FakeLink())
        self.assertTrue(self.pool.copies.recall("conv1", self.gpu, 1))
        self.assertEqual(post.ops(), ["restore"])
        self.assertEqual(self.pool.pins["conv1"]["slot"], 1)

    def test_a_failed_restore_leaves_the_pin_alone(self):
        with_link(self.pool,
                  FakeLink(fail_on="restore")).copies.recall("conv1", self.cpu, 1)
        self.assertEqual(self.pool.pins["conv1"]["backend"], "gpu")

    def test_a_copy_the_backend_refuses_is_forgotten(self):
        """Kept, it stays the conversation's own cache, so the turn loads no
        opening either and reads its whole prompt."""
        removed = []
        post = FakeLink()

        def restore(be, slot, name, timeout=None):
            raise router.Rejected("400 on /slots/1?action=restore: "
                                  "invalid slot save file")

        post.restore = restore
        self.pool.link = post
        self.assertFalse(self.pool.copies.recall("conv1", self.cpu, 1,
                                          remove=removed.append))
        self.assertIsNone(self.pool.pins["conv1"]["parked"])
        self.assertEqual(removed, ["conv1.park"])

    def test_a_copy_on_a_backend_that_is_down_is_kept(self):
        post = FakeLink()

        def restore(be, slot, name, timeout=None):
            raise ConnectionRefusedError("connection refused")

        post.restore = restore
        self.pool.link = post
        self.assertFalse(self.pool.copies.recall("conv1", self.cpu, 1))
        self.assertEqual(self.pool.pins["conv1"]["parked"], "conv1.park")


class ACopyIsNoUseWhenTheOpeningChanges(unittest.TestCase):
    """The tools render into the block at the front of every prompt.

    Change one sentence of one tool description and every token after it
    differs, so a copy written before the change is a prefix of nothing.
    llama.cpp finds that out by restoring it, failing to match, and reading
    the whole prompt again - and because a conversation holding a copy never
    looks for an opening, it does not even get the block it still shares.

    OpenCode's bash tool went from "output exceeds 800 lines" to "2000 lines"
    on 13 September. The prompts parted at token 503, the earliest checkpoint
    was at 8,419, and 117,847 tokens were read from cold."""

    def setUp(self):
        self.pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0}],
                                watch=False)
        self.pool.backends[0].update(up=True, slots=1, n_ctx=150000)
        self.removed = []

    @staticmethod
    def cuts(opening):
        return [(-1, opening), (0, "deeper" + opening)]

    def park(self, opening):
        self.pool.pins["a"] = pin("cpu", slot=0, parked="a.park")
        self.pool.pins["a"]["bytes"] = 5_000_000
        self.pool.holds.note("a", self.pool.backends[0], self.cuts(opening))

    def drop(self, opening):
        return self.pool.copies.forget_stale_park("a", self.cuts(opening),
                                           remove=self.removed.append)

    def test_the_copy_goes_when_the_opening_changed(self):
        self.park("tools-v1")
        self.assertTrue(self.drop("tools-v2"))
        self.assertIsNone(self.pool.pins["a"]["parked"])
        self.assertIsNone(self.pool.pins["a"]["slot"],
                          "the slot begins with the same dead opening")
        self.assertEqual(self.removed, ["a.park"])

    def test_the_copy_stays_when_the_opening_is_the_same(self):
        self.park("tools-v1")
        self.assertFalse(self.drop("tools-v1"))
        self.assertEqual(self.pool.pins["a"]["parked"], "a.park")
        self.assertEqual(self.removed, [])

    def test_a_copy_from_before_this_was_recorded_is_left_alone(self):
        """A pin adopted from disk names no opening. Guessing it is dead
        would throw away every copy the router restarted with."""
        self.pool.pins["a"] = pin("cpu", slot=0, parked="a.park")
        self.assertFalse(self.drop("tools-v2"))
        self.assertEqual(self.pool.pins["a"]["parked"], "a.park")

    def test_the_opening_is_loaded_once_the_dead_copy_is_gone(self):
        """warm_prefix returns early for a conversation that has a copy, so
        dropping the copy is what puts it back on the path that loads one."""
        self.park("tools-v1")
        self.pool.openings.shelf.files["tools-v2"] = "base-tools-v2.park"
        post = FakeLink(written=SANDBOX.tuning.park_floor + 1)

        self.drop("tools-v2")
        loaded = with_link(self.pool, post).openings.warm_prefix(
            "a", self.cuts("tools-v2"), [], "sys", [],
            self.pool.backends[0], 0, router.ANTHROPIC)
        self.assertTrue(loaded, "no opening was loaded for the changed tools")
        self.assertIn("restore", post.ops())
