"""The record the Pool keeps of each conversation."""
import threading
import unittest
from dataclasses import replace

from router.testing import SANDBOX, in_flight, make_pool, pin
from router.pool.copies import LATER


class Bookkeeping(unittest.TestCase):
    """Pool keeps one record per conversation, and the policy reads it."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "gpu", "url": "http://gpu", "pref": 0},
             {"name": "cpu", "url": "http://cpu", "pref": 1}], watch=False)
        self.cpu = self.pool.backends[1]

    def test_taking_a_slot_records_the_conversation_as_in_flight(self):
        self.pool.slots.take(self.cpu, "conv1", tokens=500)
        record = self.pool.pins["conv1"]
        self.assertEqual(record["backend"], "cpu")
        self.assertEqual(record["tokens"], 500)
        self.assertTrue(self.pool.ledger.in_flight("conv1"))
        self.assertIsNone(record["slot"])

    def test_releasing_marks_the_conversation_idle(self):
        self.pool.slots.take(self.cpu, "conv1", tokens=500)
        self.pool.slots.release(self.cpu, "conv1")
        self.assertFalse(self.pool.ledger.in_flight("conv1"))

    def test_noting_a_slot_records_where_the_conversation_landed(self):
        self.pool.slots.take(self.cpu, "conv1", tokens=500)
        self.pool.slots.note_slot("conv1", 2)
        self.assertEqual(self.pool.pins["conv1"]["slot"], 2)

    def test_noting_a_slot_for_an_unknown_conversation_is_harmless(self):
        self.pool.slots.note_slot("never-seen", 1)     # must not raise


class PinIsAbsolute(unittest.TestCase):
    """A conversation waits for the backend holding its cache.

    Reading a long prompt again costs far more than any wait, and the router
    has no way to move a cache that is no longer in a slot. So the pin holds
    until the backend can never serve the request, or the deadline passes."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "gpu", "url": "http://gpu", "pref": 0},
             {"name": "cpu", "url": "http://cpu", "pref": 1}], watch=False)
        self.gpu, self.cpu = self.pool.backends
        self.gpu.update(up=True, slots=1, n_ctx=150000)
        self.pool.ledger.claim_read(self.gpu, 0)                  # occupied
        self.cpu.update(up=True, slots=3, n_ctx=150000)           # wide open
        self.pool.pins["conv1"] = pin("gpu", slot=0, tokens=5000)

    def take(self):
        got = {}
        thread = threading.Thread(
            target=lambda: got.update(be=self.pool.readers.acquire("conv1", 5000)[0]))
        thread.daemon = True
        thread.start()
        return got, thread

    def free_the_pin(self):
        with self.pool.cv:
            self.pool.ledger.release(self.gpu)
            self.pool.cv.notify_all()

    def test_waits_for_its_own_backend_while_another_is_free(self):
        got, thread = self.take()
        thread.join(2.5)
        self.assertEqual(got, {}, "spilled to the other backend instead of waiting")
        self.free_the_pin()
        thread.join(3)
        self.assertEqual(got["be"]["name"], "gpu")

    def test_gives_up_on_the_pin_and_takes_a_free_backend(self):
        """A pin is worth a short wait, not an idle machine. After that the
        request goes wherever there is room."""
        original = SANDBOX.tuning
        # The pool took its tuning when it was built, so hand it the new one
        # as well. That is the dependency being explicit rather than global.
        SANDBOX.tuning = self.pool.tuning = replace(original, pin_patience=1.0)
        try:
            got, thread = self.take()
            thread.join(5)
            self.assertEqual(got["be"]["name"], "cpu")
        finally:
            SANDBOX.tuning = self.pool.tuning = original

    def test_spills_when_the_pinned_backend_is_down(self):
        self.gpu["up"] = False
        got, thread = self.take()
        thread.join(3)
        self.assertEqual(got["be"]["name"], "cpu")

    def test_spills_when_the_request_cannot_fit_the_pinned_backend(self):
        self.gpu["n_ctx"] = 1000                 # smaller than the request
        got, thread = self.take()
        thread.join(3)
        self.assertEqual(got["be"]["name"], "cpu")


class ThePinRecordSurvivesTheNextTurn(unittest.TestCase):
    """take runs at the start of every turn, and must not forget the record.

    It used to build a fresh dict, so only the fields it named itself lived
    through a turn. Two of the rest had readers. `opening` is written by
    Holds.note at the end of a turn and read by forget_stale_park at the
    start of the next one, so it was always gone and that whole path was
    dead in production while its own unit tests passed - they set the pin by
    hand. `parked_at` is what the PARK_BUDGET sweep sorts by, so a copy whose
    conversation ran again sorted as age 0 and was dropped first, which is
    the failure the sweep's own comment says it fixed.

    AParkedCopyKeepsItsSize is this same bug, caught once already."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "cpu", "url": "http://cpu", "pref": 0},
             {"name": "gpu", "url": "http://gpu", "pref": 1}], watch=False)
        self.cpu, self.gpu = self.pool.backends
        for be in self.pool.backends:
            be.update(up=True, slots=1, n_ctx=150000)

    @staticmethod
    def cuts(opening):
        return [(-1, opening), (0, "deeper" + opening)]

    def turn(self, opening):
        """One whole turn, through the calls the request path makes."""
        self.pool.slots.take(self.cpu, "a", tokens=1000)
        self.pool.slots.note_slot("a", 0)
        self.pool.holds.note("a", self.cpu, self.cuts(opening))
        self.pool.slots.release(self.cpu, "a")

    def test_a_changed_opening_is_noticed_on_the_turn_after_it(self):
        self.turn("tools-v1")
        self.pool.pins["a"]["parked"] = "a.park"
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
        self.pool.pins["a"]["parked"] = "a.park"
        self.pool.slots.take(self.cpu, "a", tokens=1000)
        removed = []
        self.assertFalse(self.pool.copies.forget_stale_park("a", self.cuts("tools-v1"),
                                                     remove=removed.append))
        self.assertEqual(self.pool.pins["a"]["parked"], "a.park")

    def test_when_the_copy_was_written_survives_the_next_turn(self):
        self.turn("tools-v1")
        self.pool.pins["a"].update(parked="a.park", parked_at=1234.0)
        self.pool.slots.take(self.cpu, "a", tokens=1000)
        self.assertEqual(self.pool.pins["a"].get("parked_at"), 1234.0,
                         "a copy whose conversation ran again sorted as "
                         "age 0 and the budget dropped it first")

    def test_a_first_turn_still_writes_a_whole_record(self):
        """Several readers index these fields directly."""
        self.pool.slots.take(self.cpu, "fresh", tokens=10)
        record = self.pool.pins["fresh"]
        for field in ("backend", "slot", "tokens", "last",
                      "turns", "parked", "bytes"):
            self.assertIn(field, record, field)

    def test_moving_backends_still_drops_the_slot(self):
        """A slot id only means something on its own backend."""
        self.pool.slots.take(self.cpu, "a", tokens=10)
        self.pool.slots.note_slot("a", 0)
        self.pool.slots.take(self.gpu, "a", tokens=10)
        self.assertIsNone(self.pool.pins["a"]["slot"])

    def test_staying_on_one_backend_keeps_the_slot(self):
        self.pool.slots.take(self.cpu, "a", tokens=10)
        self.pool.slots.note_slot("a", 0)
        self.pool.slots.take(self.cpu, "a", tokens=10)
        self.assertEqual(self.pool.pins["a"]["slot"], 0)


class TheOldestPinThatCanGoIsEvicted(unittest.TestCase):
    """MAX_PINS drops the least recently used record. One whose copy is being
    written, or whose turn is still reading, must not be the one: its copy
    loses its name and its slot loses its claim mid-use."""

    def setUp(self):
        self.was = SANDBOX.tuning
        SANDBOX.tuning = replace(self.was, max_pins=2)
        self.addCleanup(lambda: setattr(SANDBOX, "tuning", self.was))
        self.pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0}],
                              watch=False)
        self.cpu = self.pool.backends[0]
        self.cpu.update(up=True, slots=1, n_ctx=150000)

    def test_a_parking_record_is_not_evicted(self):
        self.pool.pins["old"] = pin("cpu", slot=0)
        self.assertTrue(self.pool.copies.reserve("old", self.cpu, LATER))
        self.pool.pins["newer"] = pin("cpu", slot=0)
        self.pool.slots.take(self.cpu, "fresh", tokens=10)
        self.assertIn("old", self.pool.pins, "a record being copied was evicted")
        self.assertNotIn("newer", self.pool.pins)

    def test_an_inflight_record_is_not_evicted(self):
        self.pool.pins["reading"] = pin("cpu", slot=0)
        in_flight(self.pool, "reading")
        self.pool.pins["newer"] = pin("cpu", slot=0)
        self.pool.slots.take(self.cpu, "fresh", tokens=10)
        self.assertIn("reading", self.pool.pins, "a turn mid-read lost its pin")
        self.assertNotIn("newer", self.pool.pins)

    def test_a_waiting_turns_record_is_not_evicted(self):
        """A turn waiting for a generator parks its read and holds no slot,
        but it keeps its claim until it finishes. Its parked copy is the whole
        reply it is waiting to carry, so the record must outlive the wait:
        evicting it would delete the copy and the carry would fail after it."""
        self.pool.pins["waiting"] = pin("cpu", slot=None, parked="waiting.park")
        self.pool.waiting.claim_turn("waiting", "t1")
        self.pool.pins["idle"] = pin("cpu", slot=0)
        self.pool.slots.take(self.cpu, "fresh", tokens=10)
        self.assertIn("waiting", self.pool.pins,
                      "a waiting turn's parked copy was evicted")
        self.assertNotIn("idle", self.pool.pins)

    def test_eviction_gives_up_when_nothing_may_go(self):
        self.pool.pins["reading"] = pin("cpu", slot=0)
        in_flight(self.pool, "reading")
        self.pool.pins["writing"] = pin("cpu", slot=0)
        self.assertTrue(self.pool.copies.reserve("writing", self.cpu, LATER))
        self.pool.slots.take(self.cpu, "fresh", tokens=10)
        self.assertEqual(set(self.pool.pins), {"reading", "writing", "fresh"},
                         "max_pins must yield to a record in use")
