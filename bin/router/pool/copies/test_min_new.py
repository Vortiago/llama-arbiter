"""A copy on disk says how much of its conversation it holds, and a sweep
keeps one that is only a few tokens behind."""
import unittest

from router.testing import FakeLink, linked, make_pool, pin
from router.pool.copies.test_park_first import SlotDirCase

LONG = 20000


class OneBackend(SlotDirCase):

    def setUp(self):
        super().setUp()
        self.pool = make_pool(
            [{"name": "cpu", "url": "http://cpu", "pref": 0}], watch=False)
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


if __name__ == "__main__":
    unittest.main()
