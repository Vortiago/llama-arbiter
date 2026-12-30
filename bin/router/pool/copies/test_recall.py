"""A parked cache comes back into a slot, or is of no more use."""
import unittest

import router
from router.testing import FakeLink, SANDBOX, linked, make_pool, conversation, with_link


class Recall(unittest.TestCase):
    """Bring a parked cache back on whichever backend has room."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "gpu", "url": "http://gpu"},
             {"name": "cpu", "url": "http://cpu"}], watch=False)
        self.gpu, self.cpu = self.pool.backends
        for be in self.pool.backends:
            be.update(up=True, n_ctx=150000)
        self.pool.conversations.add("conv1", conversation("gpu", last=5.0, parked="conv1.park"))

    def test_restores_the_parked_cache_on_the_new_backend(self):
        post = linked(self.pool, FakeLink())
        self.assertTrue(self.pool.copies.recall("conv1", self.cpu))
        self.assertEqual(post.calls, [("restore", "cpu", 0, "conv1.park")])

    def test_the_cache_is_in_the_slot_of_the_backend_it_landed_on(self):
        with_link(self.pool, FakeLink()).copies.recall("conv1", self.cpu)
        self.assertEqual(self.pool.conversations["conv1"].slot, "cpu")

    def test_does_nothing_when_the_slot_still_holds_it(self):
        post = linked(self.pool, FakeLink())
        self.assertFalse(self.pool.copies.recall("conv1", self.gpu))
        self.assertEqual(post.calls, [])

    def test_does_nothing_without_a_parked_copy(self):
        self.pool.conversations.add("conv1", conversation("gpu", last=5.0))
        post = linked(self.pool, FakeLink())
        self.assertFalse(self.pool.copies.recall("conv1", self.cpu))
        self.assertEqual(post.calls, [])

    def test_a_failed_restore_leaves_the_record_alone(self):
        with_link(self.pool,
                  FakeLink(fail_on="restore")).copies.recall("conv1", self.cpu)
        self.assertEqual(self.pool.conversations["conv1"].slot, "gpu")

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
        self.assertFalse(self.pool.copies.recall("conv1", self.cpu,
                                                 remove=removed.append))
        self.assertIsNone(self.pool.conversations["conv1"].copy)
        self.assertEqual(removed, ["conv1.park"])

    def test_a_copy_on_a_backend_that_is_down_is_kept(self):
        post = FakeLink()

        def restore(be, slot, name, timeout=None):
            raise ConnectionRefusedError("connection refused")

        post.restore = restore
        self.pool.link = post
        self.assertFalse(self.pool.copies.recall("conv1", self.cpu))
        self.assertEqual(self.pool.conversations["conv1"].copy.name, "conv1.park")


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
        self.pool = make_pool([{"name": "cpu", "url": "http://cpu"}],
                                watch=False)
        self.pool.backends[0].update(up=True, n_ctx=150000)
        self.removed = []

    @staticmethod
    def cuts(opening):
        return [(-1, opening), (0, "deeper" + opening)]

    def park(self, opening):
        """A copy of the turn that left on `opening`."""
        self.pool.conversations.add("a", conversation(
            "cpu", parked="a.park", copy_bytes=5_000_000, copy_opening=opening))
        self.pool.holds.note("a", self.pool.backends[0], self.cuts(opening))

    def drop(self, opening):
        return self.pool.copies.forget_stale_park("a", self.cuts(opening),
                                           remove=self.removed.append)

    def test_the_copy_goes_when_the_opening_changed(self):
        self.park("tools-v1")
        self.assertTrue(self.drop("tools-v2"))
        self.assertIsNone(self.pool.conversations["a"].copy)
        self.assertIsNone(self.pool.conversations["a"].slot,
                          "the slot begins with the same dead opening")
        self.assertEqual(self.removed, ["a.park"])

    def test_the_copy_stays_when_the_opening_is_the_same(self):
        self.park("tools-v1")
        self.assertFalse(self.drop("tools-v1"))
        self.assertEqual(self.pool.conversations["a"].copy.name, "a.park")
        self.assertEqual(self.removed, [])

    def test_a_copy_from_before_this_was_recorded_is_left_alone(self):
        """A copy adopted from disk names no opening. Guessing it is dead
        would throw away every copy the router restarted with."""
        self.pool.conversations.add("a", conversation("cpu", parked="a.park"))
        self.assertFalse(self.drop("tools-v2"))
        self.assertEqual(self.pool.conversations["a"].copy.name, "a.park")

    def test_the_opening_is_loaded_once_the_dead_copy_is_gone(self):
        """warm_prefix returns early for a conversation that has a copy, so
        dropping the copy is what puts it back on the path that loads one."""
        self.park("tools-v1")
        self.pool.openings.shelf.files["tools-v2"] = "base-tools-v2.park"
        post = FakeLink(written=200_000_000)

        self.drop("tools-v2")
        loaded = with_link(self.pool, post).openings.warm_prefix(
            "a", self.cuts("tools-v2"), [], "sys", [],
            self.pool.backends[0], 0, router.ANTHROPIC)
        self.assertTrue(loaded, "no opening was loaded for the changed tools")
        self.assertIn("restore", post.ops())
