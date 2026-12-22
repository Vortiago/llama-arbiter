"""What a copy costs on disk, and which ones are kept."""
import shutil
import tempfile
import unittest
from pathlib import Path

import router
from router.testing import FakeLink, SANDBOX, make_pool, pin, with_link


class AParkedCopyKeepsItsSize(unittest.TestCase):
    """The size of a copy on disk is what the budget is spent against.

    A pin is rebuilt on every turn. The name of the copy survives that, so
    its size has to survive with it, or a 2 GB copy is counted as free."""

    def test_the_size_survives_the_next_turn(self):
        pool = make_pool([{"name": "cpu", "url": "http://x", "pref": 0}],
                           watch=False)
        pool.pins["c"] = {"backend": "cpu", "slot": 0, "parked": "c.park",
                          "bytes": 2_587_862_136, "turns": 1,
                          "inflight": False, "last": 0, "tokens": 10}
        pool._take(pool.backends[0], "c", tokens=20)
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
                                        last=1.0, parking=True)
        self.pool.pins["writing"]["bytes"] = budget * 2
        self.assertFalse(self.marks()["writing"],
                         "the copy a save is reading was marked to go")

    def test_a_copy_being_written_is_not_swept(self):
        """The mark is a promise about the sweep. `_trim_copies` exempted only
        `keep`, so a concurrent park swept a `parking` record the dashboard had
        painted safe and dropped its file mid-write."""
        budget = SANDBOX.tuning.park_budget
        self.pool.pins["writing"] = pin("cpu", slot=0, parked="writing.park",
                                        last=1.0, parking=True)
        self.pool.pins["writing"]["bytes"] = budget * 2
        self.assertEqual(self.pool.copies._trim_copies(), [],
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
                                       last=last, parking=parking)
            self.pool.pins[conv]["bytes"] = size
        marked = {conv for conv, doomed in self.marks().items() if doomed}
        by_file = {p["parked"]: conv for conv, p in self.pool.pins.items()}
        dropped = {by_file[name] for name in self.pool.copies._trim_copies()}
        self.assertEqual(marked, dropped)
        self.assertNotIn("c", marked, "a copy being written was marked to go")


class ARefusedParkKeepsTheCopyItHad(unittest.TestCase):
    """Three outcomes, not two.

    A save that comes back short means the slot holds somebody else, so the
    copy is gone. A save the backend refuses says nothing about the slot and
    nothing about the file, which is still on disk and is still a prefix of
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
        return with_link(self.pool, post).copies.save_park(
            "a", self.cpu, 0, remove=self.removed.append)

    def test_a_refused_save_leaves_the_copy_named(self):
        self.assertFalse(self.park(FakeLink(fail_on="save")))
        record = self.pool.pins["a"]
        self.assertEqual(record["parked"], "a.park",
                         "the copy is still on disk and is still a prefix of "
                         "this conversation, but the pin forgot it")
        self.assertEqual(record["bytes"], 5_000_000,
                         "a copy the budget can no longer see is disk the "
                         "router thinks it still has")
        self.assertEqual(self.removed, [], "the file was not deleted either")

    def test_a_refused_save_leaves_the_slot_alone(self):
        """The backend said nothing about the slot, so the cache is still in
        it and the next turn can still extend it."""
        self.park(FakeLink(fail_on="save"))
        self.assertEqual(self.pool.pins["a"]["slot"], 0)

    def test_a_short_save_does_forget_the_copy(self):
        """That one really is gone: the slot holds somebody else."""
        self.assertFalse(self.park(FakeLink(written=1)))
        self.assertIsNone(self.pool.pins["a"]["parked"])
        self.assertIsNone(self.pool.pins["a"]["slot"])
        self.assertEqual(self.removed, ["a.park"])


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
        with_link(self.pool,
                  FakeLink(written=real // 3)).copies.save_park("a", self.cpu, 0)
        self.assertEqual(self.pool.pins["a"]["bytes"], real,
                         "the budget was spent against the backend's figure")

    def test_the_backend_figure_stands_in_when_there_is_no_file(self):
        """A stub writes no file, and so does a backend whose save landed
        somewhere this router cannot stat."""
        with_link(self.pool,
                  FakeLink(written=200_000_000)).copies.save_park("a", self.cpu, 0)
        self.assertEqual(self.pool.pins["a"]["bytes"], 200_000_000)
