"""A slot that a save still reads belongs to the save."""
import threading
import unittest

from router.testing import FakeLink, make_pool


class MidCopy:
    """One backend, and a copy of a finished turn still reading its slot.

    SLOTS says how many the backend has. The link blocks every call, so the
    copy `saving` starts is still running when the case asserts."""

    SLOTS = 1

    def setUp(self):
        self.link = FakeLink(block=True, written=1 << 30)
        self.pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0}],
                              link=self.link, watch=False)
        self.be = self.pool.backends[0]
        self.be.update(up=True, n_ctx=150000, slots=self.SLOTS,
                       slots_detail=[{"id": i, "busy": False}
                                     for i in range(self.SLOTS)])

    def saving(self, conv):
        """Run one turn of `conv`, then leave its copy mid-save."""
        self.pool.slots.take(self.be, conv, tokens=10)
        self.pool.slots.pick_slot(self.be, conv)
        self.pool.slots.release(self.be, conv)       # the client has its reply
        self.saver = threading.Thread(target=self.pool.copies.parks.park_partial,
                                      args=(conv, self.be, 0), daemon=True)
        self.saver.start()
        self.addCleanup(self.saver.join, 10)
        self.addCleanup(self.link.release)
        self.assertTrue(self.link.started.wait(10), "the copy never began")


class ASlotBeingSavedIsNotHandedOut(MidCopy, unittest.TestCase):
    """A save reads the slot it copies. A restore into that slot while the save
    runs writes one conversation's cache to disk under another's name, and the
    first conversation then re-reads its whole prompt.

    pick_slot used to work out which slots were taken and then fall through
    to ids[0] regardless, so on a one-slot backend it always answered 0."""

    def test_the_only_slot_is_refused_while_its_cache_is_saved(self):
        self.saving("first")
        self.assertIsNone(self.pool.slots.pick_slot(self.be, "second"))

    def test_acquire_counts_the_slot_the_save_is_reading(self):
        """pick_slot answering None is the last line, not the plan. acquire
        already waits for a slot, already watches the client, and already
        ranks the other backends, so it is the one that has to know."""
        self.saving("first")
        self.assertIsNone(self.pool.readers.acquire("second", 10, alive=lambda: False))

    def test_the_save_is_claimed_by_save_park_and_not_its_callers(self):
        """Five callers reach save_park. A claim each one has to remember is
        a claim one of them forgets."""
        self.saving("first")
        # As a set: `saving` counts the saves reading each slot, and this is
        # about which slots are claimed, not how many claims each one has.
        self.assertEqual(set(self.be["saving"]), {0})

    def test_the_claim_and_the_slot_come_back_once_the_save_lands(self):
        """save_park discards the claim in a finally, before the thread
        ends, so the join is enough: no polling."""
        self.saving("first")
        self.link.release()
        self.saver.join(10)

        self.assertEqual(set(self.be["saving"]), set())
        self.assertEqual(self.pool.slots.pick_slot(self.be, "second"), 0)


class OneFlagPerClaim(MidCopy, unittest.TestCase):
    """`inflight` says this turn owns the pin and its slot. `parking` says a
    copy of the record is being written. They were one flag, and the two
    readings disagree: a turn is over when its client has the reply, a park
    runs on past that."""

    SLOTS = 2

    def test_a_turn_that_is_over_does_not_still_own_its_slot(self):
        """The park outlives the turn. Told by one flag, a record being
        copied out reads as a turn still holding the slot, and every caller
        that asks `is a turn using this` gets the wrong answer."""
        self.saving("done")

        self.assertFalse(self.pool.pins["done"]["inflight"],
                         "a finished turn still reads as holding its slot")
        self.assertTrue(self.pool.pins["done"]["parking"],
                        "nothing says a copy is being written")
        # The slot being copied out is still refused, by the claim that
        # means what it says. The other one is free and is the answer.
        self.assertEqual(self.pool.slots.pick_slot(self.be, "other"), 1)

    def test_a_copy_that_outlives_its_turn_gives_its_claim_back(self):
        """A copy can take post_timeout, and the conversation's next turn can
        start inside that window. Cleared only for the turn it belonged to,
        the claim stayed on the record and every later copy of that
        conversation was refused for the life of the process."""
        self.saving("c")
        self.pool.slots.take(self.be, "c", tokens=10)      # its next turn starts
        self.link.release()
        self.saver.join(10)

        self.assertFalse(self.pool.pins["c"]["parking"],
                         "the copy that finished kept its claim")

    def test_a_turn_saving_over_its_own_slot_does_not_fill_the_backend(self):
        """Every turn calls ensure_parked, which copies the cache it is about
        to read over out of the slot it was just handed. Counted once as the
        turn's and once as the save's, that one slot filled two places for
        the length of the copy, and a backend with an idle slot refused work
        for eleven seconds at the median."""
        self.pool.slots.take(self.be, "reader", tokens=10)
        self.assertEqual(self.pool.slots.pick_slot(self.be, "reader"), 0)
        with self.pool.cv:
            self.be["saving"][0] += 1              # ensure_parked, on slot 0

        self.assertTrue(self.pool.slots.usable(self.be, 10),
                        "slot 1 is idle, and the backend says it is full")

    def test_a_save_on_a_slot_no_turn_holds_still_counts(self):
        """The case the count exists for."""
        self.be["slots"] = 1
        with self.pool.cv:
            self.be["saving"][0] += 1

        self.assertFalse(self.pool.slots.usable(self.be, 10))
