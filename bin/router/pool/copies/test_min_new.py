"""A copy on disk says how much of its conversation it holds, and a sweep
keeps one that is only a few tokens behind."""
import unittest
from dataclasses import replace

from router.testing import SANDBOX, FakeLink, linked, make_pool, pin
from router.pool.copies.test_park_first import SlotDirCase

LONG = 20000


class OneBackend(SlotDirCase):

    tuning = SANDBOX.tuning

    def setUp(self):
        super().setUp()
        self.pool = make_pool(
            [{"name": "cpu", "url": "http://cpu", "pref": 0}], watch=False,
            tuning=self.tuning)
        self.cpu = self.pool.backends[0]
        self.cpu.update(up=True, slots=1, n_ctx=150000)

    def sweep(self):
        post = linked(self.pool, FakeLink(written=120_000_000))
        self.pool.copies.parks.ensure_parked(self.cpu, "new")
        return post


class ACopyKnowsWhatItHolds(OneBackend):

    def test_a_save_notes_the_tokens_it_holds(self):
        self.pool.pins["old"] = pin("cpu", slot=0, last=1.0, tokens=LONG)
        self.sweep()
        record = self.pool.pins["old"]
        self.assertEqual(record["parked_tokens"], LONG)
        record["tokens"] = LONG + 500
        self.assertEqual(record["parked_tokens"], LONG)

    def test_a_load_counts_only_what_the_copy_holds(self):
        """The cache is gone from the slot: what came after the copy is read
        again."""
        record = pin("cpu", slot=None, tokens=LONG + 500, parked="old.park")
        record["parked_tokens"] = LONG
        self.assertEqual(
            self.pool.readers.left_to_read(record, self.cpu, LONG + 900), 900)

    def test_a_cache_still_in_its_slot_counts_all_it_holds(self):
        record = pin("cpu", slot=0, tokens=LONG + 500, parked="old.park")
        record["parked_tokens"] = LONG
        self.assertEqual(
            self.pool.readers.left_to_read(record, self.cpu, LONG + 900), 400)

    def test_the_next_run_counts_what_the_copy_holds(self):
        record = pin("cpu", slot=0, tokens=LONG + 500, parked="old.park")
        record["parked_tokens"] = LONG
        self.pool.pins["old"] = record
        kept = self.pool.copies.kept
        kept.save_pins()
        self.pool.pins.clear()
        kept.adopt(kept.read_last_run())
        self.assertEqual(self.pool.pins["old"]["tokens"], LONG)
        self.assertEqual(self.pool.pins["old"]["parked_tokens"], LONG)

    def test_a_save_notes_the_cuts_it_holds(self):
        self.pool.pins["old"] = pin("cpu", slot=0, last=1.0, tokens=LONG)
        self.pool.pins["old"]["holds"] = {"a", "b"}
        self.sweep()
        self.assertEqual(self.pool.pins["old"]["parked_holds"], {"a", "b"})


class ASmallTurnKeepsItsCopy(OneBackend):
    """The slot runs a few hundred tokens past a copy on disk. Before
    another conversation takes the slot, that copy is kept, not written
    again in full while the next request waits."""

    tuning = replace(SANDBOX.tuning, park_min_new_tokens=1000)

    def setUp(self):
        super().setUp()
        record = pin("cpu", slot=0, last=1.0, tokens=LONG + 999, turns=2,
                     parked="old.park", parked_turn=1)
        record.update(parked_tokens=LONG, parked_holds={"a"},
                      holds={"a", "b"})
        self.pool.pins["old"] = self.record = record

    def assert_kept(self, post):
        self.assertEqual(post.calls, [])
        self.assertEqual(self.record["parked"], "old.park")
        self.assertEqual(self.record["parked_tokens"], LONG)
        self.assertFalse(self.record["parking"])

    def test_a_few_new_tokens_keep_the_old_copy(self):
        self.assert_kept(self.sweep())

    def test_enough_new_tokens_write_it_again(self):
        self.record["tokens"] = LONG + 1000
        self.assertEqual(self.sweep().ops(), ["save"])
        self.assertEqual(self.record["parked_tokens"], LONG + 1000)

    def test_it_is_off_by_default(self):
        self.assertEqual(SANDBOX.tuning.park_min_new_tokens, 0)
        self.pool.tuning = SANDBOX.tuning
        self.assertEqual(self.sweep().ops(), ["save"])

    def test_a_prompt_shorter_than_its_copy_is_written_again(self):
        """Compacted: the copy holds what the prompt has dropped."""
        self.record["tokens"] = LONG - 100
        self.assertEqual(self.sweep().ops(), ["save"])

    def test_a_prompt_that_parted_from_its_copy_is_written_again(self):
        """Edited: a cut the copy holds is not in the prompt now."""
        self.record["holds"] = {"x", "b"}
        self.assertEqual(self.sweep().ops(), ["save"])

    def test_a_copy_that_does_not_say_what_it_holds_is_written_again(self):
        del self.record["parked_holds"]
        self.assertEqual(self.sweep().ops(), ["save"])

    def test_a_first_copy_needs_only_the_minimum_size(self):
        self.record.update(parked=None, parked_turn=None,
                           parked_tokens=None, parked_holds=None)
        self.assertEqual(self.sweep().ops(), ["save"])

    def test_a_drain_keeps_the_old_copy(self):
        post = linked(self.pool, FakeLink(written=120_000_000))
        said = self.pool.drain("cpu")
        self.assertEqual((said["parked"], said["left"]), (0, 0))
        self.assert_kept(post)

    def test_a_read_the_client_gave_up_on_is_written(self):
        post = linked(self.pool, FakeLink(written=120_000_000))
        self.pool.copies.parks.park_partial("old", self.cpu, 0)
        self.assertEqual(post.ops(), ["save"])


class ACopyThatCarriesATurn(SlotDirCase):
    """The copy after a reply on a backend that does not read is the next
    turn's way back. It is written whatever it adds."""

    def test_it_is_written_whatever_it_adds(self):
        pool = make_pool(
            [{"name": "gpu", "url": "http://gpu", "pref": 0,
              "prefill": False, "generate": True},
             {"name": "cpu", "url": "http://cpu", "pref": 1}],
            watch=False,
            tuning=replace(SANDBOX.tuning, park_min_new_tokens=1000))
        for be in pool.backends:
            be.update(up=True, slots=1, n_ctx=150000)
        record = pin("gpu", slot=0, tokens=LONG + 1, turns=2,
                     parked="a.park", parked_turn=1)
        record.update(parked_tokens=LONG, parked_holds={"a"}, holds={"a"})
        pool.pins["a"] = record
        post = linked(pool, FakeLink(written=120_000_000))
        self.assertTrue(pool.copies.worker.park_later(pool.backends[0], "a",
                                                      "t"))
        self.assertTrue(pool.copies.worker.drain(10.0))
        pool.copies.worker.stop()
        self.assertEqual(post.ops(), ["save"])
        self.assertEqual(record["parked_tokens"], LONG + 1)


if __name__ == "__main__":
    unittest.main()
