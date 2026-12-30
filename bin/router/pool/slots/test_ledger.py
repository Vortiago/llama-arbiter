"""One ledger holds every claim on a backend's slot, and every free-slot
answer reads it."""
import unittest

from router.testing import make_pool, pin


class Accounts(unittest.TestCase):
    """Each claim holds the slot against every way of asking whether it is
    free.

    The answers used to be worked out in several places, each reading the
    accounts a little differently. One that forgets an account hands out a
    slot that is still in use."""

    def setUp(self):
        self.pool = make_pool([{"name": "gen", "url": "http://gen"}],
                              watch=False)
        self.be = self.pool.backends[0]
        self.be.update(up=True, n_ctx=150000)
        self.ledger = self.pool.ledger

    def read(self):
        self.lease = self.pool.slots.take(self.be, "turn", tokens=10)

    def save(self):
        self.ledger.claim_save(self.be)

    def test_each_account_holds_the_slot_against_every_question(self):
        for claim in (self.read, self.save):
            with self.subTest(claim=claim.__name__):
                self.setUp()
                claim()
                self.assertFalse(self.ledger.free(self.be))
                self.assertFalse(self.ledger.usable(self.be, 10))
                self.assertIsNone(self.pool.slots.take(self.be, "other", tokens=10))

    def test_a_read_counts_until_it_is_released(self):
        self.read()
        self.assertEqual(self.ledger.busy(self.be), 1)
        self.lease.release()
        self.assertEqual(self.ledger.busy(self.be), 0)
        self.assertTrue(self.ledger.free(self.be))

    def test_a_slot_two_saves_read_is_held_until_both_end(self):
        self.save()
        self.save()
        self.ledger.release_save(self.be)
        self.assertFalse(self.ledger.free(self.be))
        self.ledger.release_save(self.be)
        self.assertFalse(self.ledger.copying(self.be))
        self.assertTrue(self.ledger.free(self.be))

    def test_the_read_claim_is_the_ledgers_not_the_records(self):
        self.read()
        self.assertTrue(self.ledger.in_flight("turn"))
        self.assertNotIn("using", self.pool.pins["turn"])
        self.assertNotIn("inflight", self.pool.pins["turn"])
        self.ledger.release(self.be, "turn")
        self.assertFalse(self.ledger.in_flight("turn"))

    def test_a_counted_claim_names_no_turn(self):
        self.ledger.claim_read(self.be)
        self.assertEqual(self.ledger.busy(self.be), 1)
        self.assertFalse(self.ledger.in_flight(None))
        self.assertFalse(self.ledger.free(self.be))

    def test_a_restart_keeps_the_slot_of_a_turn_in_flight(self):
        self.read()
        self.pool.pins["turn"]["slot"] = 0
        self.pool.pins["done"] = pin("gen", slot=0)
        self.pool.slots.forget_slots("gen")
        self.assertEqual(self.pool.pins["turn"]["slot"], 0)
        self.assertIsNone(self.pool.pins["done"]["slot"])

    def test_a_forgotten_conversation_holds_no_slot(self):
        self.read()
        self.pool.slots.forget("turn")
        self.assertFalse(self.ledger.in_flight("turn"))

    def test_the_dashboard_reports_the_count(self):
        self.read()
        row = self.pool.status()["backends"][0]
        self.assertEqual(row["busy"], 1)


if __name__ == "__main__":
    unittest.main()
