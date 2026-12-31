"""A file name that a sweep has spent is not used again before it is deleted.

The sweep forgets a copy under the lock and deletes the file after the map
is written. A conversation that comes back in between saves again, and its
first file name is free in the record. Written to that name, the new copy went
with the old one's delete."""
import shutil
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

import router
from router.testing import ANY_PARK, FakeLink, SANDBOX, make_pool, conversation, with_link

SIZE = 1 << 20

DAY = 86400
NOW = 1_000_000_000.0


class SpentNames(unittest.TestCase):
    """Copies live seven days. A backend writes real files."""

    def setUp(self):
        clock = mock.patch("time.time", return_value=NOW)
        clock.start()
        self.addCleanup(clock.stop)
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        self.store = router.Store(root)
        self.store.slots.mkdir()
        self.tuning = replace(SANDBOX.tuning, park_max_age=7 * DAY)
        self.pool = self.fresh()
        self.drop = self.store.drop
        self.back = {}          # a name, and the conversation that comes back

    def fresh(self):
        pool = make_pool([{"name": "cpu", "url": "http://cpu"},
                          {"name": "gpu", "url": "http://gpu"}],
                         store=self.store, tuning=self.tuning, watch=False)
        for be in pool.backends:
            be.update(up=True, n_ctx=150000)
        return pool

    def link(self):
        link = FakeLink()

        def save(be, slot, name, timeout=None):
            (self.store.slots / name).write_bytes(b"\0" * SIZE)
            return {"n_saved": 3, "n_written": SIZE}

        link.save = save
        return link

    def hold(self, conv, days, size=1):
        self.pool.conversations.add(conv, conversation(
            None, last=NOW - days * DAY, parked=conv + ".park", copy_bytes=size))
        (self.store.slots / (conv + ".park")).write_bytes(b"\0" * size)

    def save(self, conv):
        """A turn of `conv` runs on a free backend, and its cache is saved."""
        be = next(be for be in self.pool.backends if self.pool.ledger.free(be))
        self.pool.slots.take(be, conv, SANDBOX.tuning.reply_tokens + 8192).release()
        self.pool.slots.note_slot(conv, be)
        self.assertTrue(with_link(self.pool, self.link()).copies.reserve_and_park(
            conv, be, ANY_PARK))

    def deleting(self, name):
        """The store's delete, with a conversation that saves again first."""
        conv = self.back.pop(name, None)
        if conv:
            self.save(conv)
        self.drop(name)

    def on_disk(self, conv):
        return (self.store.slots / self.pool.conversations[conv].copy.name).exists()


class WhileTheDeleteWaits(SpentNames):
    def setUp(self):
        super().setUp()
        patch = mock.patch.object(self.store, "drop", self.deleting)
        patch.start()
        self.addCleanup(patch.stop)

    def test_the_age_sweep(self):
        self.hold("a", 8)
        self.back["a.park"] = "a"
        self.pool.copies.kept.drop_aged()
        self.assertEqual(self.pool.conversations["a"].copy.name, "a~2.park")
        self.assertTrue(self.on_disk("a"), "the new copy was deleted")

    def test_the_budget_sweep_of_another_save(self):
        self.pool.tuning = replace(self.tuning, park_budget=SIZE)
        self.hold("a", 1)
        self.pool.conversations.add("b", conversation("cpu", last=NOW))
        self.back["a.park"] = "a"
        self.save("b")
        self.assertEqual(self.pool.conversations["a"].copy.name, "a~2.park")
        self.assertTrue(self.on_disk("a"), "the new copy was deleted")


class AfterTheDelete(SpentNames):
    def test_the_name_is_free_again(self):
        self.hold("a", 8)
        self.pool.copies.kept.drop_aged()
        self.save("a")
        self.assertEqual(self.pool.conversations["a"].copy.name, "a.park")

    def test_the_name_is_free_again_after_the_start(self):
        self.hold("a", 8)
        self.pool.copies.kept.save_conversations()
        self.pool = self.fresh()
        self.pool.adopt()
        self.assertNotIn("a", self.pool.conversations)
        self.save("a")
        self.assertEqual(self.pool.conversations["a"].copy.name, "a.park")


if __name__ == "__main__":
    unittest.main()
