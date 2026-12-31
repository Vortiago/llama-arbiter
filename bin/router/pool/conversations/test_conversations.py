"""The record the Pool keeps of each conversation."""
import unittest
from dataclasses import replace

from router.pool.conversations import ParkedCopy
from router.testing import (ANY_PARK, SANDBOX, FakeLink, conversation,
                            in_flight, make_pool, with_link)


class Bookkeeping(unittest.TestCase):
    """Pool keeps one record per conversation, and the policy reads it."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "gpu", "url": "http://gpu"},
             {"name": "cpu", "url": "http://cpu"}], watch=False)
        self.cpu = self.pool.backends[1]

    def test_taking_a_slot_records_the_conversation_as_in_flight(self):
        self.pool.slots.take(self.cpu, "conv1", tokens=500, turn=4)
        record = self.pool.conversations["conv1"]
        self.assertEqual((record.hold.tokens, record.hold.turn), (500, 4))
        self.assertTrue(self.pool.ledger.in_flight("conv1"))
        self.assertIsNone(record.slot, "no read has begun there yet")

    def test_releasing_marks_the_conversation_idle(self):
        self.pool.slots.take(self.cpu, "conv1", tokens=500).release()
        self.assertFalse(self.pool.ledger.in_flight("conv1"))

    def test_noting_a_slot_records_where_the_conversation_landed(self):
        self.pool.slots.take(self.cpu, "conv1", tokens=500)
        self.pool.slots.note_slot("conv1", self.cpu)
        self.assertEqual(self.pool.conversations["conv1"].slot, "cpu")

    def test_noting_a_slot_for_an_unknown_conversation_is_harmless(self):
        self.pool.slots.note_slot("never-seen", self.cpu)     # must not raise


class TheRecordSurvivesTheNextTurn(unittest.TestCase):
    """take runs at the start of every turn, and must not forget the record.

    It used to build a fresh dict, so only the fields it named itself lived
    through a turn. Two of the rest had readers. The opening is written by
    Holds.note at the end of a turn and read by forget_stale_park at the
    start of the next one, so it was always gone and that whole path was
    dead in production while its own unit tests passed - they set the
    record by hand. When the copy was written is what the park_budget sweep
    sorts by, so a copy whose conversation ran again sorted as age 0 and was
    dropped first, which is the failure the sweep's own comment says it
    fixed."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "cpu", "url": "http://cpu"},
             {"name": "gpu", "url": "http://gpu"}], watch=False)
        self.cpu, self.gpu = self.pool.backends
        for be in self.pool.backends:
            be.update(up=True, n_ctx=150000)

    @staticmethod
    def cuts(opening):
        return [(-1, opening), (0, "deeper" + opening)]

    def turn(self, opening):
        """One whole turn, through the calls the request path makes."""
        lease = self.pool.slots.take(self.cpu, "a", tokens=1000)
        self.pool.slots.note_slot("a", self.cpu)
        self.pool.holds.note("a", self.cpu, self.cuts(opening))
        lease.release()

    def park(self, at=None):
        """A copy of what the slot holds now."""
        record = self.pool.conversations["a"]
        record.copy_written(ParkedCopy("a.park", 1, at, record.hold))

    def test_a_changed_opening_is_noticed_on_the_turn_after_it(self):
        self.turn("tools-v1")
        self.park()
        self.pool.slots.take(self.cpu, "a", tokens=1000)     # the next turn starts
        removed = []
        self.assertTrue(
            self.pool.copies.forget_stale_park("a", self.cuts("tools-v2"),
                                               remove=removed.append),
            "the opening this conversation started from did not survive "
            "take, so a changed one could never be noticed")
        self.assertEqual(removed, ["a.park"])

    def test_an_unchanged_opening_still_keeps_the_copy(self):
        self.turn("tools-v1")
        self.park()
        self.pool.slots.take(self.cpu, "a", tokens=1000)
        removed = []
        self.assertFalse(self.pool.copies.forget_stale_park(
            "a", self.cuts("tools-v1"), remove=removed.append))
        self.assertEqual(self.pool.conversations["a"].copy.name, "a.park")

    def test_when_the_copy_was_written_survives_the_next_turn(self):
        self.turn("tools-v1")
        self.park(at=1234.0)
        self.pool.slots.take(self.cpu, "a", tokens=1000)
        self.assertEqual(self.pool.conversations["a"].copy.at, 1234.0,
                         "a copy whose conversation ran again sorted as "
                         "age 0 and the budget dropped it first")

    def test_moving_backends_drops_the_slot(self):
        self.pool.slots.take(self.cpu, "a", tokens=10).release()
        self.pool.slots.note_slot("a", self.cpu)
        self.pool.slots.take(self.gpu, "a", tokens=10)
        self.assertIsNone(self.pool.conversations["a"].slot)

    def test_staying_on_one_backend_keeps_the_slot(self):
        self.pool.slots.take(self.cpu, "a", tokens=10).release()
        self.pool.slots.note_slot("a", self.cpu)
        self.pool.slots.take(self.cpu, "a", tokens=10)
        self.assertEqual(self.pool.conversations["a"].slot, "cpu")


class ARecordLivesWhileItHoldsSomething(unittest.TestCase):
    """A record lives while a slot or a copy holds its cache. With neither,
    the router has nothing of the conversation to keep, and it drops the
    record. A record a turn or a save still uses stays until that ends."""

    def setUp(self):
        self.tuning = replace(SANDBOX.tuning, park_max_age=86400)
        self.pool = make_pool([{"name": "cpu", "url": "http://cpu"}],
                              tuning=self.tuning, watch=False)
        self.cpu = self.pool.backends[0]
        self.cpu.update(up=True, n_ctx=150000)

    def turn(self, conv, lands=True):
        """One turn, through the calls the request path makes."""
        turn = self.pool.waiting.begin(conv, 10)
        turn.claim()
        lease = self.pool.slots.take(self.cpu, conv, tokens=10)
        if lands:
            self.pool.slots.take_slot(self.cpu, conv)
            self.pool.slots.note_slot(conv, self.cpu)
        lease.release()
        turn.release()

    def test_a_turn_whose_cache_is_in_the_slot_leaves_a_record(self):
        self.turn("a")
        self.assertEqual(self.pool.conversations["a"].slot, "cpu")

    def test_a_turn_that_left_nothing_leaves_no_record(self):
        self.turn("a", lands=False)
        self.assertNotIn("a", self.pool.conversations)

    def test_a_lost_slot_drops_a_record_with_no_copy(self):
        self.pool.conversations.add("a", conversation("cpu"))
        with self.pool.cv:
            self.pool.slots.forget_slots("cpu")
        self.assertNotIn("a", self.pool.conversations)

    def test_a_lost_slot_keeps_a_record_with_a_copy(self):
        self.pool.conversations.add("a", conversation("cpu", parked="a.park"))
        with self.pool.cv:
            self.pool.slots.forget_slots("cpu")
        self.assertIsNone(self.pool.conversations["a"].slot)

    def test_another_conversation_in_the_slot_drops_a_record_with_no_copy(self):
        self.pool.conversations.add("a", conversation("cpu"))
        self.turn("b")
        self.assertNotIn("a", self.pool.conversations)

    def test_a_dropped_copy_drops_a_record_with_no_slot(self):
        self.pool.conversations.add("a", conversation(None, parked="a.park", last=1.0))
        with self.pool.cv:
            self.assertEqual(self.pool.copies.kept.trim(), ["a.park"])
        self.assertNotIn("a", self.pool.conversations)

    def test_a_save_that_finds_the_slot_empty_drops_the_record_at_its_end(self):
        self.pool.conversations.add("a", conversation("cpu"))
        link = FakeLink(written=200_000_000, saved=0)
        self.assertFalse(with_link(self.pool, link).copies.reserve_and_park(
            "a", self.cpu, ANY_PARK))
        self.assertNotIn("a", self.pool.conversations)

    def test_a_record_mid_turn_stays(self):
        self.pool.conversations.add("a", conversation(None))
        in_flight(self.pool, "a")
        self.turn("b")
        self.assertIn("a", self.pool.conversations)

    def test_a_waiting_turn_keeps_its_record_until_it_ends(self):
        self.pool.conversations.add("a", conversation("cpu"))
        turn = self.pool.waiting.begin("a", 10)
        turn.claim()
        with self.pool.cv:
            self.pool.slots.forget_slots("cpu")
        self.assertIn("a", self.pool.conversations)
        turn.release()
        self.assertNotIn("a", self.pool.conversations)

    def test_no_count_of_records_drops_one_that_holds_a_copy(self):
        for n in range(600):
            self.pool.conversations.add(f"c{n}", conversation(
                None, parked=f"c{n}.park", last=9e9))
        self.turn("new")
        self.assertEqual(len(self.pool.conversations), 601)


if __name__ == "__main__":
    unittest.main()
