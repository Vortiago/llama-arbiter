"""A slot that a save still reads belongs to the save."""
import threading
import unittest

from router.testing import FakeLink, make_pool


class MidCopy:
    """One backend, and a copy of a finished turn still reading its slot.

    The link blocks every call, so the copy `saving` starts is still running
    when the case asserts."""

    def setUp(self):
        self.link = FakeLink(block=True, written=1 << 30)
        self.pool = make_pool([{"name": "cpu", "url": "http://cpu"}],
                              link=self.link, watch=False)
        self.be = self.pool.backends[0]
        self.be.update(up=True, n_ctx=150000)

    def saving(self, conv):
        """Run one turn of `conv`, then leave its copy mid-save."""
        lease = self.pool.slots.take(self.be, conv, tokens=10)
        lease.release()                              # the client has its reply
        self.saver = threading.Thread(target=self.pool.copies.parks.park_partial,
                                      args=(conv, self.be, 0), daemon=True)
        self.saver.start()
        self.addCleanup(self.saver.join, 10)
        self.addCleanup(self.link.release)
        self.assertTrue(self.link.started.wait(10), "the copy never began")


class ASlotBeingSavedIsNotHandedOut(MidCopy, unittest.TestCase):
    """A save reads the slot it copies. A restore into that slot while the save
    runs writes one conversation's cache to disk under another's name, and the
    first conversation then re-reads its whole prompt."""

    def test_the_slot_is_refused_while_its_cache_is_saved(self):
        self.saving("first")
        self.assertIsNone(self.pool.slots.take(self.be, "second", tokens=10))

    def test_acquire_counts_the_slot_the_save_is_reading(self):
        """acquire waits for a slot, watches the client, and ranks the other
        backends, so it is the one that has to know."""
        self.saving("first")
        self.assertIsNone(self.pool.readers.acquire("second", 10, alive=lambda: False))

    def test_the_save_is_claimed_by_the_save_and_not_its_callers(self):
        """Five callers reach Copies.park. A claim each one has to remember is
        a claim one of them forgets."""
        self.saving("first")
        self.assertTrue(self.pool.ledger.copying(self.be))

    def test_the_claim_and_the_slot_come_back_once_the_save_lands(self):
        """Copies.park discards the claim in a finally, before the thread
        ends, so the join is enough: no polling."""
        self.saving("first")
        self.link.release()
        self.saver.join(10)

        self.assertFalse(self.pool.ledger.copying(self.be))
        self.assertTrue(self.pool.ledger.free(self.be))


class OneFlagPerClaim(MidCopy, unittest.TestCase):
    """A read claim says this turn owns the record and its slot. `parking` says a
    copy of the record is being written. They were one flag, and the two
    readings disagree: a turn is over when its client has the reply, a park
    runs on past that."""

    def test_a_turn_that_is_over_does_not_still_own_its_slot(self):
        """The park outlives the turn. Told by one flag, a record being
        copied out reads as a turn still holding the slot, and every caller
        that asks `is a turn using this` gets the wrong answer."""
        self.saving("done")

        self.assertFalse(self.pool.ledger.in_flight("done"),
                         "a finished turn still reads as holding its slot")
        self.assertTrue(self.pool.copies.parking("done"),
                        "nothing says a copy is being written")
        # The slot being copied out is still refused, by the claim that
        # means what it says.
        self.assertFalse(self.pool.ledger.free(self.be))

    def test_a_copy_that_outlives_its_turn_gives_its_claim_back(self):
        """A copy can take post_timeout, and the conversation's next turn can
        start inside that window. Cleared only for the turn it belonged to,
        the claim stayed on the record and every later copy of that
        conversation was refused for the life of the process."""
        self.saving("c")
        self.pool.conversations.took_slot("c", "gpu", tokens=10)  # its next turn
        self.link.release()
        self.saver.join(10)

        self.assertFalse(self.pool.copies.parking("c"),
                         "the copy that finished kept its claim")

    def test_a_save_on_a_slot_no_turn_holds_still_counts(self):
        """The case the count exists for."""
        with self.pool.cv:
            self.pool.ledger.claim_save(self.be)

        self.assertFalse(self.pool.ledger.usable(self.be, 10))
