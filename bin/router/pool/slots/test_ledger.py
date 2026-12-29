"""One ledger holds every claim on a slot, and every free-slot answer reads it."""
import unittest

from router.testing import make_pool


class Accounts(unittest.TestCase):
    """Each claim holds its slot against every way of asking what is free.

    The three answers used to be worked out in three places, each reading the
    accounts a little differently. One that forgets an account hands out a
    slot that is still in use."""

    def setUp(self):
        self.pool = make_pool([{"name": "gen", "url": "http://gen", "pref": 0}],
                              watch=False)
        self.be = self.pool.backends[0]
        self.be.update(up=True, n_ctx=150000, slots=2,
                       slots_detail=[{"id": 0, "busy": False},
                                     {"id": 1, "busy": False}])
        self.ledger = self.pool.ledger

    def read(self):
        self.lease = self.pool.slots.take(self.be, "turn", tokens=10)
        self.pool.pins["turn"]["slot"] = 0

    def save(self):
        self.ledger.claim_save(self.be, 0)

    def hand(self):
        self.ledger.claim_generate(self.be, 0)

    def answers(self):
        return (self.ledger.pick_slot(self.be, "other"),
                self.ledger.free_to_generate(self.be))

    def test_each_account_holds_its_slot_against_every_question(self):
        for claim in (self.read, self.save, self.hand):
            with self.subTest(claim=claim.__name__):
                self.setUp()
                claim()
                self.assertEqual(self.answers(), (1, [1]))

    def test_a_backend_with_every_slot_claimed_is_full(self):
        for claim in (self.read, self.save, self.hand):
            with self.subTest(claim=claim.__name__):
                self.setUp()
                self.be["slots"] = 1
                self.be["slots_detail"] = [{"id": 0, "busy": False}]
                claim()
                self.assertIsNone(self.ledger.pick_slot(self.be, "other"))
                self.assertEqual(self.ledger.free_to_generate(self.be), [])
                self.assertFalse(self.ledger.usable(self.be, 10))

    def test_a_read_counts_until_it_is_released(self):
        self.read()
        self.assertEqual(self.ledger.busy(self.be), 1)
        self.lease.release()
        self.assertEqual(self.ledger.busy(self.be), 0)
        self.assertEqual(self.answers(), (0, [0, 1]))

    def test_a_restore_that_did_not_land_gives_back_its_count_and_slot(self):
        self.hand()
        self.ledger.end_generate(self.be, 0)
        self.assertEqual(self.ledger.busy(self.be), 0)
        self.assertEqual(self.answers(), (0, [0, 1]))

    def test_a_landed_restore_is_held_by_the_read_claim(self):
        """The handed claim ends when the restore lands, and the turn's read
        claim takes over without a gap."""
        self.pool.pins["carried"] = {"backend": "cpu", "slot": 3,
                                     "parked": None}
        self.hand()
        self.ledger.land(self.be, 0, "carried")
        self.assertEqual(self.answers(), (1, [1]))
        self.assertEqual(self.ledger.busy(self.be), 1)
        self.assertTrue(self.ledger.in_flight("carried"))
        self.assertEqual(self.pool.pins["carried"]["slot"], 0)

    def test_a_slot_two_saves_read_is_held_until_both_end(self):
        self.save()
        self.save()
        self.ledger.release_save(self.be, 0)
        self.assertEqual(self.answers(), (1, [1]))
        self.ledger.release_save(self.be, 0)
        self.assertFalse(self.ledger.copying(self.be))
        self.assertEqual(self.answers(), (0, [0, 1]))

    def test_the_read_claim_is_the_ledgers_not_the_pins(self):
        self.read()
        self.assertTrue(self.ledger.in_flight("turn"))
        self.assertEqual(self.ledger.turns_in_flight(), [(self.be, "turn", 0)])
        self.assertNotIn("using", self.pool.pins["turn"])
        self.assertNotIn("inflight", self.pool.pins["turn"])
        self.ledger.release(self.be, "turn")
        self.assertFalse(self.ledger.in_flight("turn"))
        self.assertEqual(self.ledger.turns_in_flight(), [])

    def test_a_counted_claim_names_no_turn(self):
        self.ledger.claim_read(self.be, 0)
        self.assertEqual(self.ledger.busy(self.be), 1)
        self.assertEqual(self.ledger.turns_in_flight(), [])
        self.assertEqual(self.answers(), (0, [0]))

    def test_a_restart_keeps_the_slot_of_a_turn_in_flight(self):
        self.read()
        self.pool.pins["done"] = {"backend": "gen", "slot": 1, "parked": None,
                                  "parking": False}
        self.pool.slots.forget_slots("gen")
        self.assertEqual(self.pool.pins["turn"]["slot"], 0)
        self.assertIsNone(self.pool.pins["done"]["slot"])
        self.assertEqual(self.ledger.pick_slot(self.be, "other"), 1)

    def test_a_forgotten_conversation_holds_no_slot(self):
        self.read()
        self.pool.slots.forget("turn")
        self.assertFalse(self.ledger.in_flight("turn"))
        self.assertEqual(self.ledger.pick_slot(self.be, "other"), 0)

    def test_the_dashboard_reports_the_count(self):
        self.read()
        row = self.pool.status()["backends"][0]
        self.assertEqual(row["busy"], 1)


if __name__ == "__main__":
    unittest.main()
