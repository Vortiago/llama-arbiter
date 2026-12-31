"""A copy on disk says how much of its conversation it holds, and a sweep
keeps one that is only a few tokens behind."""
import unittest
from dataclasses import replace

from router.testing import SANDBOX, FakeLink, linked, make_pool, conversation
from router.pool.copies.test_park_first import SlotDirCase

LONG = 20000


class OneBackend(SlotDirCase):

    tuning = SANDBOX.tuning

    def setUp(self):
        super().setUp()
        self.pool = make_pool(
            [{"name": "cpu", "url": "http://cpu"}], watch=False,
            tuning=self.tuning)
        self.cpu = self.pool.backends[0]
        self.cpu.update(up=True, n_ctx=150000)

    def sweep(self):
        post = linked(self.pool, FakeLink(written=120_000_000))
        self.pool.copies.parks.ensure_parked(self.cpu, "new")
        return post


class ACopyKnowsWhatItHolds(OneBackend):

    def test_a_save_notes_the_tokens_it_holds(self):
        self.pool.conversations.add("old", conversation("cpu", last=1.0, tokens=LONG))
        self.sweep()
        self.assertEqual(self.pool.conversations["old"].copy.hold.tokens, LONG)
        self.pool.conversations.took_slot("old", "cpu", LONG + 500)
        self.assertEqual(self.pool.conversations["old"].copy.hold.tokens, LONG)

    def test_the_next_run_counts_what_the_copy_holds(self):
        self.pool.conversations.add("old", conversation(
            "cpu", tokens=LONG + 500, parked="old.park", copy_tokens=LONG))
        kept = self.pool.copies.kept
        kept.save_conversations()
        self.pool.conversations.forget("old")
        kept.adopt(kept.read_last_run())
        self.assertEqual(self.pool.conversations["old"].hold.tokens, LONG)
        self.assertEqual(self.pool.conversations["old"].copy.hold.tokens, LONG)

    def test_a_save_notes_the_cuts_it_holds(self):
        self.pool.conversations.add("old", conversation(
            "cpu", last=1.0, tokens=LONG, cuts={"a", "b"}))
        self.sweep()
        self.assertEqual(self.pool.conversations["old"].copy.hold.cuts, {"a", "b"})


class ASmallTurnKeepsItsCopy(OneBackend):
    """The slot runs a few hundred tokens past a copy on disk. Before
    another conversation takes the slot, that copy is kept, not written
    again in full while the next request waits."""

    tuning = replace(SANDBOX.tuning, park_min_new_tokens=1000)

    def setUp(self):
        super().setUp()
        self.hold()

    def hold(self, **changes):
        """The slot holds one turn more than the copy."""
        how = dict(last=1.0, tokens=LONG + 999, turns=2, cuts={"a", "b"},
                   parked="old.park", copy_turns=1, copy_tokens=LONG,
                   copy_cuts={"a"})
        how.update(changes)
        self.pool.conversations.add("old", conversation("cpu", **how))

    def record(self):
        return self.pool.conversations["old"]

    def assert_kept(self, post):
        self.assertEqual(post.calls, [])
        self.assertEqual(self.record().copy.name, "old.park")
        self.assertEqual(self.record().copy.hold.tokens, LONG)
        self.assertFalse(self.record().parking)

    def test_a_few_new_tokens_keep_the_old_copy(self):
        self.assert_kept(self.sweep())

    def test_enough_new_tokens_write_it_again(self):
        self.hold(tokens=LONG + 1000)
        self.assertEqual(self.sweep().ops(), ["save"])
        self.assertEqual(self.record().copy.hold.tokens, LONG + 1000)

    def test_it_is_off_by_default(self):
        self.assertEqual(SANDBOX.tuning.park_min_new_tokens, 0)
        self.pool.tuning = SANDBOX.tuning
        self.assertEqual(self.sweep().ops(), ["save"])

    def test_a_prompt_shorter_than_its_copy_is_written_again(self):
        """Compacted: the copy holds what the prompt has dropped."""
        self.hold(tokens=LONG - 100)
        self.assertEqual(self.sweep().ops(), ["save"])

    def test_a_prompt_that_parted_from_its_copy_is_written_again(self):
        """Edited: a cut the copy holds is not in the prompt now."""
        self.hold(cuts={"x", "b"})
        self.assertEqual(self.sweep().ops(), ["save"])

    def test_a_copy_that_does_not_say_what_it_holds_is_written_again(self):
        self.hold(copy_cuts=None)
        self.assertEqual(self.sweep().ops(), ["save"])

    def test_a_first_copy_needs_only_the_minimum_size(self):
        self.hold(parked=None)
        self.assertEqual(self.sweep().ops(), ["save"])

    def test_a_drain_keeps_the_old_copy(self):
        post = linked(self.pool, FakeLink(written=120_000_000))
        said = self.pool.drain("cpu")
        self.assertEqual((said["parked"], said["left"]), (0, 0))
        self.assert_kept(post)

    def test_a_read_the_client_gave_up_on_is_written(self):
        post = linked(self.pool, FakeLink(written=120_000_000))
        self.pool.copies.parks.park_partial("old", self.cpu)
        self.assertEqual(post.ops(), ["save"])


if __name__ == "__main__":
    unittest.main()
