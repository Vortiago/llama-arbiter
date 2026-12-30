"""Every live conversation survives a restart of the router."""
import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path

import router
from router.testing import FakeLink, SANDBOX, in_flight, linked, make_pool, conversation, with_link


class ShutDownCleanly(unittest.TestCase):
    """Park every live conversation before the backends go away.

    A cache only exists in a slot. Stopping a backend throws it away, and the
    conversation reads its whole prompt again when it comes back."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        (self.root / "slots").mkdir()      # where a park file goes
        self.was = SANDBOX.store
        SANDBOX.store = router.Store(self.root)
        self.addCleanup(shutil.rmtree, self.root)
        self.addCleanup(self.put_back)
        self.pool = make_pool(
            [{"name": "gpu", "url": "http://gpu"},
             {"name": "cpu", "url": "http://cpu"}],
            store=SANDBOX.store, watch=False)
        self.gpu, self.cpu = self.pool.backends
        self.gpu.update(up=True, slots=1, n_ctx=150000)
        self.cpu.update(up=True, slots=3, n_ctx=150000)

    def put_back(self):
        SANDBOX.store = self.was

    def saver(self, written=200_000_000):
        return FakeLink(written=written)

    def test_parks_every_live_conversation(self):
        self.pool.conversations.add("a", conversation("gpu"))
        self.pool.conversations.add("b", conversation("cpu"))
        post = linked(self.pool, self.saver())
        self.assertEqual(self.pool.copies.parks.park_all(), 2)
        self.assertEqual(self.pool.conversations["a"].copy.name, "a.park")
        self.assertEqual(self.pool.conversations["b"].copy.name, "b.park")

    def test_a_save_gets_no_more_than_what_is_left_of_the_budget(self):
        """stop-all.sh kills the router after 90 s, the map of conversations unwritten."""
        self.pool.conversations.add("a", conversation("gpu"))
        given = []

        class Timed(FakeLink):
            def save(self, be, slot, name, timeout=None):
                given.append(timeout)
                return super().save(be, slot, name, timeout)

        linked(self.pool, Timed(written=200_000_000))
        self.assertEqual(self.pool.copies.parks.park_all(timeout=60, budget=5), 1)
        self.assertLessEqual(given[0], 5)

    def test_leaves_a_conversation_whose_slot_is_unknown(self):
        self.pool.conversations.add("a", conversation(None))
        post = linked(self.pool, self.saver())
        self.assertEqual(self.pool.copies.parks.park_all(), 0)
        self.assertEqual(post.calls, [])

    def test_leaves_a_conversation_that_is_still_working(self):
        """Its slot is busy, so the save would wait for a turn we are ending."""
        self.pool.conversations.add("a", conversation("gpu"))
        in_flight(self.pool, "a")
        post = linked(self.pool, self.saver())
        self.assertEqual(self.pool.copies.parks.park_all(), 0)
        self.assertEqual(post.calls, [])

    def test_writes_the_pins_beside_the_copies(self):
        self.pool.conversations.add("a", conversation("cpu", tokens=4321))
        self.pool.holds.slots["cpu"] = {"k1"}
        with_link(self.pool, self.saver()).copies.parks.park_all()
        self.pool.copies.kept.save_conversations()
        kept = SANDBOX.store.read_conversations()
        self.assertEqual(len(kept), 1)
        self.assertEqual(kept[0]["conv"], "a")
        self.assertEqual(kept[0]["file"], "a.park")
        self.assertEqual(kept[0]["tokens"], 4321)

    def test_adopting_more_copies_than_the_budget_holds_trims_them(self):
        """The budget was spent only where a copy is written, so lowering it
        did nothing until the next turn parked - and on a quiet router that
        is never. Seen live: 251 GiB of copies under a 64 GiB budget, one
        conversation in a slot and nothing writing.

        Least recently used goes, as it does after a park."""
        removed = []
        third = SANDBOX.tuning.park_budget // 3
        rows = []
        for name, last in (("stale", 100.0), ("older", 200.0), ("newest", 300.0)):
            (SANDBOX.store.slots / f"{name}.park").write_bytes(b"x")
            rows.append({"conv": name, "file": f"{name}.park", "tokens": 9999,
                         "bytes": third + 1, "turns": 1, "last": last,
                         "parked_at": last})
        SANDBOX.store.write_conversations(rows)

        fresh = make_pool([{"name": "cpu", "url": "http://cpu"}], watch=False)
        fresh.adopt([f"{n}.park" for n in ("stale", "older", "newest")],
                    remove=removed.append)
        self.assertEqual(removed, ["stale.park"],
                         "three copies of a third of the budget each, plus "
                         "one byte, do not fit")
        self.assertNotIn("stale", fresh.conversations)
        self.assertEqual(fresh.conversations["newest"].copy.name, "newest.park")

    def test_the_map_stops_vouching_for_what_the_trim_deleted(self):
        """Left alone, the map still named the copies this start had just
        removed, until whenever a turn next happened to park. A start that
        kept 19 of 131 left 112 rows pointing at nothing."""
        removed = []
        third = SANDBOX.tuning.park_budget // 3
        rows = []
        for name, last in (("stale", 100.0), ("older", 200.0), ("newest", 300.0)):
            (SANDBOX.store.slots / f"{name}.park").write_bytes(b"x")
            rows.append({"conv": name, "file": f"{name}.park", "tokens": 9999,
                         "bytes": third + 1, "turns": 1, "last": last,
                         "parked_at": last})
        SANDBOX.store.write_conversations(rows)

        fresh = make_pool([{"name": "cpu", "url": "http://cpu"}], watch=False)
        fresh.adopt([f"{n}.park" for n in ("stale", "older", "newest")],
                    remove=removed.append)
        kept = {row["conv"] for row in SANDBOX.store.read_conversations()}
        self.assertEqual(kept, {"older", "newest"})

    def test_when_a_conversation_last_ran_survives_the_restart(self):
        """The budget sweep drops whatever has gone longest without a turn,
        so that time has to outlive the process. Restored as `now` instead,
        every copy read as freshly used and the sweep had nothing to sort
        by on the first pass after a restart."""
        then = time.time() - 5 * 86400
        self.pool.conversations.add("a", conversation("cpu", tokens=4321, last=then))
        linked(self.pool, self.saver())
        self.pool.copies.parks.park_all()
        self.pool.copies.kept.save_conversations()
        self.assertAlmostEqual(SANDBOX.store.read_conversations()[0]["last"], then,
                               places=3)

        fresh = make_pool([{"name": "cpu", "url": "http://cpu"}], watch=False)
        fresh.adopt(["a.park"])
        self.assertAlmostEqual(fresh.conversations["a"].last, then, places=3,
                               msg="the copy came back looking newly used")

    def test_writes_nothing_for_a_conversation_with_no_copy(self):
        self.pool.conversations.add("a", conversation("cpu", parked=None))
        self.pool.copies.kept.save_conversations()
        self.assertEqual(SANDBOX.store.read_conversations(), [])

    def test_reads_nothing_when_there_is_no_pin_file(self):
        self.assertEqual(router.Store(self.root / "empty").read_conversations(), [])

    def test_reads_nothing_from_a_damaged_map(self):
        """The branch that matters most. adopt() half believes a damaged map
        file, and then deletes every copy the file does not name."""
        SANDBOX.store.slots.mkdir(parents=True, exist_ok=True)
        (SANDBOX.store.slots / "conversations.json").write_bytes(b"not json")
        self.assertEqual(SANDBOX.store.read_conversations(), [])


class ComeBackAfterRestart(unittest.TestCase):
    """A copy the map of conversations vouches for is worth keeping."""

    def test_a_vouched_copy_is_kept(self):
        _, _, parked, spent = router.adopt_files(
            ["a.park"], vouched={"a.park"}, store=SANDBOX.store,
            tuning=SANDBOX.tuning)
        self.assertEqual(parked, ["a.park"])
        self.assertEqual(spent, [])

    def test_a_copy_nothing_vouches_for_is_dropped(self):
        _, _, parked, spent = router.adopt_files(["a.park"],
                                                 store=SANDBOX.store,
                                                 tuning=SANDBOX.tuning)
        self.assertEqual((parked, spent), ([], ["a.park"]))

    def test_a_vouched_copy_that_is_gone_cannot_be_kept(self):
        _, _, parked, spent = router.adopt_files(
            [], vouched={"a.park"}, store=SANDBOX.store,
            tuning=SANDBOX.tuning)
        self.assertEqual(parked, [])

    def test_the_pool_takes_back_its_pins(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        was = SANDBOX.store
        SANDBOX.store = router.Store(root)
        SANDBOX.store.slots.mkdir(parents=True, exist_ok=True)
        self.addCleanup(lambda: setattr(SANDBOX, "store", was))
        (SANDBOX.store.slots / "conversations.json").write_text(json.dumps(
            [{"conv": "a", "file": "a.park", "tokens": 99, "cuts": [[0, "k1"]]}]))
        pool = make_pool([{"name": "cpu", "url": "http://cpu"}],
                           store=SANDBOX.store, watch=False)
        pool.adopt(["a.park"], remove=lambda name: None)
        self.assertEqual(pool.conversations["a"].copy.name, "a.park")
        self.assertEqual(pool.conversations["a"].hold.tokens, 99)
        self.assertIsNone(pool.conversations["a"].slot)

    def test_an_opening_keeps_what_it_earned(self):
        """A restart used to forget which openings were pulling their weight.

        The mtime is when the block was built and never changes, so without
        this the order after a restart is build order: one loaded every day
        for a week sorts ahead of one nobody has asked for, and the budget
        drops it first. The loads count the dashboard shows went to zero with
        it, while the openings it counted stayed on disk."""
        pool = self.restarted(
            openings=[{"key": "old", "file": "base-old.park", "loads": 0},
                      {"key": "busy", "file": "base-busy.park", "loads": 41}],
            names=["base-busy.park", "base-old.park"])   # built the other way
        self.assertEqual(list(pool.openings.shelf.files), ["old", "busy"])
        self.assertEqual(pool.openings.shelf.loads["busy"], 41)

    def test_an_opening_it_was_never_told_about_keeps_its_place(self):
        """Last, by the mtime it came in with: nothing says it is unused, so
        dropping it before an opening known to be idle would be a guess."""
        pool = self.restarted(
            openings=[{"key": "known", "file": "base-known.park", "loads": 3}],
            names=["base-known.park", "base-new.park"])
        self.assertEqual(list(pool.openings.shelf.files), ["known", "new"])

    def test_a_shelf_file_it_cannot_parse_is_simply_ignored(self):
        pool = self.restarted(openings="not a list",
                              names=["base-a.park", "base-b.park"])
        self.assertEqual(list(pool.openings.shelf.files), ["a", "b"])
        self.assertEqual(pool.openings.shelf.loads, {})

    def restarted(self, openings, names):
        """A pool adopting `names` with `openings` left by the last run."""
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        was = SANDBOX.store
        SANDBOX.store = router.Store(root)
        SANDBOX.store.slots.mkdir(parents=True, exist_ok=True)
        self.addCleanup(lambda: setattr(SANDBOX, "store", was))
        (SANDBOX.store.slots / "openings.json").write_text(json.dumps(openings))
        pool = make_pool([{"name": "cpu", "url": "http://cpu"}],
                           store=SANDBOX.store, watch=False)
        pool.adopt(list(names), remove=lambda name: None)
        return pool

    def test_it_writes_down_what_the_openings_earned(self):
        pool = self.restarted(openings=[], names=["base-a.park"])
        pool.openings.shelf.loads["a"] = 7
        pool.openings.shelf.save()
        self.assertEqual(
            SANDBOX.store.read_openings(),
            [{"key": "a", "file": "base-a.park", "loads": 7}])

    def test_a_recovered_conversation_has_no_slot(self):
        """Its slot is gone, so it must be recalled before it is served."""
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        was = SANDBOX.store
        SANDBOX.store = router.Store(root)
        SANDBOX.store.slots.mkdir(parents=True, exist_ok=True)
        self.addCleanup(lambda: setattr(SANDBOX, "store", was))
        (SANDBOX.store.slots / "conversations.json").write_text(json.dumps(
            [{"conv": "a", "file": "a.park", "tokens": 99, "cuts": []}]))
        pool = make_pool([{"name": "cpu", "url": "http://cpu"}],
                           store=SANDBOX.store, watch=False)
        pool.adopt(["a.park"], remove=lambda name: None)
        self.assertIsNone(pool.conversations["a"].slot)
        self.assertEqual(pool.conversations["a"].copy.name, "a.park")
