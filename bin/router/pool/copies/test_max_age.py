"""A copy goes when its conversation has not run for park_max_age."""
import unittest
from dataclasses import replace
from unittest import mock

import router
from router.testing import FakeLink, SANDBOX, linked, make_pool, pin
from router.pool.copies.reservation import SWEEP

DAY = 86400
NOW = 1_000_000_000.0


class AWeekOfAge(unittest.TestCase):
    """The clock stands at NOW, and copies live for seven days."""

    def setUp(self):
        clock = mock.patch("time.time", return_value=NOW)
        self.clock = clock.start()
        self.addCleanup(clock.stop)
        self.tuning = replace(SANDBOX.tuning, park_max_age=7 * DAY)
        self.pool = self.fresh()
        self.cpu = self.pool.backends[0]
        self.cpu.update(up=True, slots=2, n_ctx=150000)
        self.kept = self.pool.copies.kept

    def fresh(self):
        return make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0}],
                         tuning=self.tuning, watch=False)

    def hold(self, conv, days, slot=None):
        """A small copy of a conversation that last ran `days` ago."""
        self.pool.pins[conv] = pin("cpu", slot=slot, last=NOW - days * DAY,
                                   parked=conv + ".park")
        self.pool.pins[conv]["bytes"] = 1

    def marks(self):
        return {row["conv"] for row in self.pool.status()["disk"]["files"]
                if row["kind"] == "copy" and row["doomed"]}


class TheRule(AWeekOfAge):
    def test_a_copy_past_the_age_goes_and_a_younger_one_stays(self):
        self.hold("old", 7.1)
        self.hold("new", 6.9)
        self.assertEqual(self.marks(), {"old"})
        self.assertEqual(self.kept.trim(), ["old.park"])
        self.assertIsNone(self.pool.pins["old"]["parked"])
        self.assertEqual(self.pool.pins["new"]["parked"], "new.park")

    def test_zero_turns_it_off(self):
        self.pool.tuning = replace(self.tuning, park_max_age=0)
        self.hold("old", 4000)
        self.assertEqual((self.marks(), self.kept.trim()), (set(), []))

    def test_the_age_does_not_count_from_the_write(self):
        """A copy can be written again long after its conversation ran."""
        self.hold("old", 8)
        self.pool.pins["old"]["parked_at"] = NOW
        self.hold("new", 1)
        self.pool.pins["new"]["parked_at"] = NOW - 30 * DAY
        self.assertEqual(self.kept.trim(), ["old.park"])

    def test_the_copy_just_written_stays(self):
        self.hold("old", 8)
        self.assertEqual(self.kept.trim(keep="old"), [])

    def test_a_copy_being_written_stays(self):
        self.hold("old", 8)
        self.pool.pins["old"]["parking"] = True
        self.assertEqual((self.marks(), self.kept.trim()), (set(), []))

    def test_the_copy_of_an_open_turn_stays(self):
        self.hold("old", 8)
        self.pool.waiting.claim_turn("old", 1)
        self.assertEqual((self.marks(), self.kept.trim()), (set(), []))
        self.pool.waiting.finish_turn("old", 1)
        self.assertEqual(self.kept.trim(), ["old.park"])

    def test_a_time_that_says_nothing_deletes_nothing(self):
        for last in (None, 0, NOW + 30 * DAY):
            with self.subTest(last=last):
                self.hold("odd", 0)
                self.pool.pins["odd"].update(last=last, parked_at=1.0)
                self.assertEqual((self.marks(), self.kept.trim()), (set(), []))
        del self.pool.pins["odd"]["last"]
        self.assertEqual((self.marks(), self.kept.trim()), (set(), []))


class WithABudget(AWeekOfAge):
    """A copy that goes for its age frees its bytes for the copies after it."""

    def setUp(self):
        super().setUp()
        self.pool.tuning = replace(self.tuning, park_budget=100)

    def held(self, conv, days, size):
        self.hold(conv, days)
        self.pool.pins[conv]["bytes"] = size

    def test_an_old_copy_takes_no_room_from_the_next(self):
        self.held("recent", 1, 10)
        self.held("old", 8, 80)
        self.held("odd", 0, 20)
        self.pool.pins["odd"].update(last=None, parked_at=NOW - 9 * DAY)
        self.assertEqual(self.marks(), {"old"})
        self.assertEqual(self.kept.trim(), ["old.park"])

    def test_an_old_copy_that_stays_still_takes_room(self):
        self.held("recent", 1, 10)
        self.held("old", 8, 80)
        self.pool.pins["old"]["parking"] = True
        self.held("odd", 0, 20)
        self.pool.pins["odd"].update(last=None, parked_at=NOW - 9 * DAY)
        self.assertEqual(self.kept.trim(), ["odd.park"])


class AtTheStart(AWeekOfAge):
    def adopt(self, *rows):
        SANDBOX.store.slots.mkdir(parents=True, exist_ok=True)
        SANDBOX.store.write_pins([dict(row, file=row["conv"] + ".park", bytes=1)
                                  for row in rows])
        removed, pool = [], self.fresh()
        pool.adopt([row["conv"] + ".park" for row in rows], remove=removed.append)
        return pool, removed

    def test_an_old_copy_of_the_last_run_goes(self):
        _, removed = self.adopt({"conv": "old", "last": NOW - 8 * DAY},
                                {"conv": "new", "last": NOW - 6 * DAY})
        self.assertEqual(removed, ["old.park"])
        self.assertEqual([row["conv"] for row in SANDBOX.store.read_pins()],
                         ["new"])

    def test_a_row_without_a_last_turn_is_not_aged_by_its_file(self):
        with mock.patch.object(SANDBOX.store, "mtime", return_value=1.0):
            pool, removed = self.adopt({"conv": "odd"})
            self.assertEqual(removed, [])
            # Nor by what this run writes down for the next one.
            pool.copies.kept.save_pins()
            pool, removed = self.adopt(*SANDBOX.store.read_pins())
        self.assertEqual(removed, [])

    def test_the_budget_still_orders_that_row_by_its_file(self):
        self.tuning = replace(self.tuning, park_budget=1)
        with mock.patch.object(SANDBOX.store, "mtime", return_value=NOW - DAY):
            _, removed = self.adopt({"conv": "odd"},
                                    {"conv": "older", "last": NOW - 2 * DAY})
        self.assertEqual(removed, ["older.park"])


class AnOldCacheInASlot(AWeekOfAge):
    """Its copy is gone and its slot is not. Copied again before each request
    on the backend, it would go again at each sweep."""

    def test_it_is_not_copied_again(self):
        self.hold("old", 8, slot=0)
        self.kept.trim()
        link = linked(self.pool, FakeLink(written=SANDBOX.tuning.park_floor))
        self.pool.copies.parks.ensure_parked(self.cpu, "other")
        self.assertEqual(self.pool.copies.parks.park_all(), 0)
        self.assertEqual(link.calls, [])

    def test_a_younger_one_is(self):
        self.pool.pins["new"] = pin("cpu", slot=0, last=NOW - DAY)
        self.assertTrue(self.pool.copies.reserve("new", self.cpu, SWEEP))


class WhileNoTurnRuns(AWeekOfAge):
    """A model with no requests saves no copy, so no save sweeps. The poll
    of its backends goes on."""

    def setUp(self):
        super().setUp()
        self.removed = []
        drop = mock.patch.object(SANDBOX.store, "drop", self.drop)
        drop.start()
        self.addCleanup(drop.stop)
        linked(self.pool, FakeLink())

    def drop(self, name):
        self.assertFalse(self.pool.cv._is_owned(), "deleted under the lock")
        vouched = [row["file"] for row in SANDBOX.store.read_pins()]
        self.assertNotIn(name, vouched, "deleted before the map forgot it")
        self.removed.append(name)

    def poll_once(self):
        """One round of the watch loop."""
        class Slept(Exception):
            pass
        with (mock.patch("time.sleep", side_effect=Slept),
              mock.patch.object(self.pool.watch.machine, "sample"),
              self.assertRaises(Slept)):
            self.pool.watch._watch()

    def test_a_copy_goes_when_its_time_comes(self):
        self.hold("a", 6.9)
        self.kept.save_pins()
        self.poll_once()
        self.assertEqual(self.removed, [])
        self.clock.return_value = NOW + DAY
        self.poll_once()
        self.assertEqual(self.removed, ["a.park"])

    def test_it_looks_once_in_mount_poll(self):
        self.poll_once()
        self.hold("old", 8)
        self.poll_once()
        self.assertEqual(self.removed, [])
        self.clock.return_value = NOW + self.tuning.mount_poll
        self.poll_once()
        self.assertEqual(self.removed, ["old.park"])

    def test_it_leaves_the_budget_to_the_saves(self):
        """The copy just written stays though it is larger than the budget.
        Deleted here, it would be written again after each turn."""
        self.hold("big", 0)
        self.pool.pins["big"]["bytes"] = self.tuning.park_budget + 1
        self.poll_once()
        self.assertEqual(self.removed, [])

    def test_it_writes_no_map_when_nothing_goes(self):
        """It runs before adopt has read the map of the last run."""
        with mock.patch.object(SANDBOX.store, "write_pins") as write:
            self.poll_once()
        write.assert_not_called()


if __name__ == "__main__":
    unittest.main()
