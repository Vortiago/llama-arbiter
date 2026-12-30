"""What a copy costs on disk, and which ones are kept."""
import shutil
import tempfile
import threading
import unittest
from pathlib import Path

import router
from router.testing import ANY_PARK, FakeLink, SANDBOX, make_pool, pin, with_link
from router.pool.copies import PARTIAL


class AParkedCopyKeepsItsSize(unittest.TestCase):
    """The size of a copy on disk is what the budget is spent against.

    A pin is rebuilt on every turn. The name of the copy survives that, so
    its size has to survive with it, or a 2 GB copy is counted as free."""

    def test_the_size_survives_the_next_turn(self):
        pool = make_pool([{"name": "cpu", "url": "http://x", "pref": 0}],
                           watch=False)
        pool.pins["c"] = {"backend": "cpu", "slot": 0, "parked": "c.park",
                          "bytes": 2_587_862_136, "turns": 1,
                          "last": 0, "tokens": 10}
        pool.slots.take(pool.backends[0], "c", tokens=20)
        self.assertEqual(pool.pins["c"]["parked"], "c.park")
        self.assertEqual(pool.pins["c"]["bytes"], 2_587_862_136)


class TheStripShowsTheRoutersSweep(unittest.TestCase):
    """`doomed` on the dashboard is the router's own mark. The page used to
    guess it by running the shares past 1, which never doomed index 0 and knew
    nothing of a copy a save was still reading."""

    def setUp(self):
        self.pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0}],
                              watch=False)
        self.cpu = self.pool.backends[0]
        self.cpu.update(up=True, slots=1, n_ctx=150000)

    def marks(self):
        return {row["conv"]: row["doomed"]
                for row in self.pool.status()["disk"]["files"]
                if row["kind"] == "copy"}

    def test_the_copies_past_the_budget_are_marked_in_sweep_order(self):
        budget = SANDBOX.tuning.park_budget
        self.pool.pins["old"] = pin("cpu", slot=0, parked="old.park", last=1.0)
        self.pool.pins["old"]["bytes"] = budget
        self.pool.pins["new"] = pin("cpu", slot=0, parked="new.park", last=2.0)
        self.pool.pins["new"]["bytes"] = 1
        self.assertEqual(self.marks(), {"new": False, "old": True})

    def test_a_copy_being_written_is_not_marked(self):
        budget = SANDBOX.tuning.park_budget
        self.pool.pins["writing"] = pin("cpu", slot=0, parked="writing.park",
                                        last=1.0)
        self.assertTrue(self.pool.copies.reserve("writing", self.cpu, ANY_PARK))
        self.pool.pins["writing"]["bytes"] = budget * 2
        self.assertFalse(self.marks()["writing"],
                         "the copy a save is reading was marked to go")

    def test_a_copy_being_written_is_not_swept(self):
        """The mark is a promise about the sweep. `trim` exempted only
        `keep`, so a concurrent park swept a `parking` record the dashboard had
        painted safe and dropped its file mid-write."""
        budget = SANDBOX.tuning.park_budget
        self.pool.pins["writing"] = pin("cpu", slot=0, parked="writing.park",
                                        last=1.0)
        self.assertTrue(self.pool.copies.reserve("writing", self.cpu, ANY_PARK))
        self.pool.pins["writing"]["bytes"] = budget * 2
        self.assertEqual(self.pool.copies.kept.trim(), [],
                         "a copy being written was swept")
        self.assertEqual(self.pool.pins["writing"]["parked"], "writing.park")

    def test_the_mark_is_what_a_sweep_over_the_same_budget_drops(self):
        """`doomed` predicts the next sweep, so the two must read one rule.
        Computed twice, the sweep dropped a `parking` record the mark had
        painted safe, and the writer's file went with it."""
        budget = SANDBOX.tuning.park_budget
        for conv, size, last, parking in (("a", budget, 1.0, False),
                                          ("b", 1, 2.0, False),
                                          ("c", budget, 3.0, True)):
            self.pool.pins[conv] = pin("cpu", slot=0, parked=conv + ".park",
                                       last=last)
            self.pool.pins[conv]["bytes"] = size
            if parking:
                self.pool.copies.reserve(conv, self.cpu, ANY_PARK)
        marked = {conv for conv, doomed in self.marks().items() if doomed}
        by_file = {p["parked"]: conv for conv, p in self.pool.pins.items()}
        dropped = {by_file[name] for name in self.pool.copies.kept.trim()}
        self.assertEqual(marked, dropped)
        self.assertNotIn("c", marked, "a copy being written was marked to go")


class ARefusedParkKeepsTheCopyItHad(unittest.TestCase):
    """Three outcomes, not two.

    A save that comes back short means the slot holds somebody else. A save
    the backend refuses says nothing about the slot. Neither touches the copy
    from an earlier turn, which is still on disk and is still a prefix of
    this conversation. Forgetting it there left the file orphaned - off the
    PARK_BUDGET sweep and off MAX_PINS eviction, eating the cap uncounted
    until a restart - while the conversation re-read its whole prompt. One
    refused save during a backend restart was enough."""

    def setUp(self):
        self.pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0}],
                                watch=False)
        self.cpu = self.pool.backends[0]
        self.cpu.update(up=True, slots=1, n_ctx=150000)
        self.pool.pins["a"] = pin("cpu", slot=0, parked="a.park")
        self.pool.pins["a"]["bytes"] = 5_000_000
        self.pool.pins["a"]["parked_at"] = 1234.0
        self.removed = []

    def park(self, post):
        return with_link(self.pool, post).copies.reserve_and_park(
            "a", self.cpu, ANY_PARK, remove=self.removed.append)

    def test_a_refused_save_leaves_the_copy_named(self):
        self.assertFalse(self.park(FakeLink(fail_on="save")))
        record = self.pool.pins["a"]
        self.assertEqual(record["parked"], "a.park",
                         "the copy is still on disk and is still a prefix of "
                         "this conversation, but the pin forgot it")
        self.assertEqual(record["bytes"], 5_000_000,
                         "a copy the budget can no longer see is disk the "
                         "router thinks it still has")
        self.assertNotIn("a.park", self.removed, "the file was deleted")

    def test_a_refused_save_leaves_the_slot_alone(self):
        """The backend said nothing about the slot, so the cache is still in
        it and the next turn can still extend it."""
        self.park(FakeLink(fail_on="save"))
        self.assertEqual(self.pool.pins["a"]["slot"], 0)

    def test_a_short_save_forgets_the_slot_and_keeps_the_copy(self):
        """The slot holds somebody else. The copy is in a file of its own."""
        self.assertFalse(self.park(FakeLink(written=1)))
        self.assertEqual(self.pool.pins["a"]["parked"], "a.park")
        self.assertEqual(self.pool.pins["a"]["bytes"], 5_000_000)
        self.assertIsNone(self.pool.pins["a"]["slot"])
        self.assertNotIn("a.park", self.removed)


class SavesToDisk(unittest.TestCase):
    """One conversation, saved by a backend that writes real files."""

    def setUp(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        self.store = router.Store(root)
        self.store.slots.mkdir()
        self.pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0}],
                              store=self.store, watch=False)
        self.cpu = self.pool.backends[0]
        self.cpu.update(up=True, slots=1, n_ctx=150000)
        self.pool.pins["a"] = pin("cpu", slot=0)
        self.over = []          # the files a save found already there

    def link(self, during=None, size=None, fail=False):
        """A backend that writes the file it is asked for."""
        link = FakeLink()
        size = size or self.pool.tuning.park_floor

        def save(be, slot, name, timeout=None):
            path = self.store.slots / name
            if path.exists():
                self.over.append(name)
            with open(path, "wb") as handle:
                handle.truncate(size)
            if during:
                during()
            if fail:
                raise OSError("no space left on device")
            return {"n_written": size}

        link.save = save
        return link

    def park(self, **how):
        remove = how.pop("remove", None)
        return with_link(self.pool, self.link(**how)).copies.reserve_and_park(
            "a", self.cpu, ANY_PARK, remove=remove)

    def copies(self):
        return sorted(path.name for path in self.store.slots.glob("*.park"))


class ASaveGoesToANewFile(SavesToDisk):
    """ext4 writes a file down before close returns when the file was
    truncated and written again. A save over the last copy waited for that:
    2 GiB took 6.3 s, and 1.2 s into a new file. A failed save also left no
    copy at all."""

    def test_the_feed_names_it_a_park(self):
        self.assertTrue(self.park())
        self.assertEqual(self.pool.dashboard.files[0]["did"], "park")

    def test_no_save_writes_over_a_copy(self):
        for _ in range(4):
            self.assertTrue(self.park())
            self.assertEqual(self.copies(), [self.pool.pins["a"]["parked"]],
                             "one copy a conversation, the one its pin names")
        self.assertEqual(self.over, [])

    def test_the_last_copy_is_there_while_the_next_is_written(self):
        self.park()
        kept = self.pool.pins["a"]["parked"]
        seen = []
        self.park(during=lambda: seen.append((self.store.size(kept),
                                              self.pool.pins["a"]["parked"])))
        self.assertEqual(seen, [(self.pool.tuning.park_floor, kept)])

    def test_the_map_names_the_new_copy_before_the_old_one_goes(self):
        """A crash between the two starts with a map of files that exist."""
        self.park()
        vouched = []
        self.park(remove=lambda name: vouched.append(
            (name, [row["file"] for row in self.store.read_pins()])))
        self.assertEqual(vouched,
                         [("a.park", [self.pool.pins["a"]["parked"]])])

    def test_a_save_that_fails_leaves_only_the_last_copy(self):
        self.park()
        self.assertFalse(self.park(fail=True))
        self.assertEqual(self.copies(), ["a.park"])
        self.assertEqual(self.pool.pins["a"]["parked"], "a.park")

    def test_a_save_for_a_conversation_dropped_meanwhile_leaves_no_file(self):
        """No pin names the file, so no sweep would ever count it."""
        self.park()
        self.park(during=lambda: self.pool.slots.forget("a"))
        self.assertEqual(self.copies(), [])

    def test_no_other_conversation_can_have_the_second_name(self):
        self.park()
        self.park()
        second = self.pool.pins["a"]["parked"].removesuffix(".park")
        self.assertNotEqual(router.file_safe(second), second)


class ACopyIsMeasuredOnTheDisk(unittest.TestCase):
    """PARK_BUDGET is spent against a copy's size, so the size has to be real.

    `n_written` counts the state and not whatever the build writes after it.
    patches/slot-state-carries-checkpoints.patch appends the checkpoints, and
    a server that does not report the trailer answers 49 MB for a 107 MB file
    - so the cap is enforced against half the disk in use. The file is the
    one place the answer cannot be wrong.
    tests/live/test_llama_beliefs.py asserts the two agree on a real one."""

    def setUp(self):
        root = Path(tempfile.mkdtemp())
        (root / "slots").mkdir()
        self.was = SANDBOX.store
        SANDBOX.store = router.Store(root)
        self.addCleanup(shutil.rmtree, root)
        self.addCleanup(lambda: setattr(SANDBOX, "store", self.was))
        self.pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0}],
                                store=SANDBOX.store, watch=False)
        self.cpu = self.pool.backends[0]
        self.cpu.update(up=True, slots=1, n_ctx=150000)
        self.pool.pins["a"] = pin("cpu", slot=0)

    def test_the_size_on_disk_wins_over_what_the_backend_reported(self):
        real = SANDBOX.tuning.park_floor + 10_000_000
        (SANDBOX.store.slots / "a.park").write_bytes(b"\0" * real)
        # The backend undercounts by more than half, as an unpatched one does.
        with_link(self.pool, FakeLink(written=real // 3)).copies.reserve_and_park(
            "a", self.cpu, PARTIAL, 0)
        self.assertEqual(self.pool.pins["a"]["bytes"], real,
                         "the budget was spent against the backend's figure")

    def test_the_backend_figure_stands_in_when_there_is_no_file(self):
        """A stub writes no file, and so does a backend whose save landed
        somewhere this router cannot stat."""
        with_link(self.pool, FakeLink(written=200_000_000)).copies.reserve_and_park(
            "a", self.cpu, PARTIAL, 0)
        self.assertEqual(self.pool.pins["a"]["bytes"], 200_000_000)


class TheMapOnDiskNamesFilesThatExist(SavesToDisk):
    """The next start deletes a copy that the map does not name."""

    def on_the_next_start(self):
        """The copy a fresh router finds for the conversation, or None."""
        fresh = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0}],
                          store=router.Store(self.store.run), watch=False)
        fresh.adopt()
        return fresh.pins["a"]["parked"] if "a" in fresh.pins else None

    def test_the_last_copy_stays_when_the_map_cannot_be_written(self):
        self.park()
        self.store.write_pins = lambda rows: False      # a full disk
        self.assertTrue(self.park())
        self.assertEqual(self.copies(), ["a.park", "a~2.park"])
        self.assertEqual(self.on_the_next_start(), "a.park")

    def test_the_newest_map_is_the_one_that_stays(self):
        """Two saves end together: the first takes its rows, and the second
        writes before it."""
        self.park()
        real, first, go = self.store.write_pins, threading.Event(), threading.Event()

        def write_pins(rows):
            if not first.is_set():
                first.set()
                go.wait(0.5)
            return real(rows)

        self.store.write_pins = write_pins
        slow = threading.Thread(target=self.pool.copies.kept.save_pins)
        slow.start()
        self.assertTrue(first.wait(5.0))
        self.park()
        go.set()
        slow.join(5.0)
        self.assertEqual(self.on_the_next_start(), self.pool.pins["a"]["parked"])
