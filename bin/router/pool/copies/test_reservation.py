"""A park is reserved by the rules of its caller's policy, and the save ends
the reservation whatever happens."""
import unittest

from router.pool.copies import CARRY, LATER, PARTIAL, SWEEP
from router.pool.copies.reservation import OwnerPark, SweepPark
from router.testing import FakeLink, in_flight, make_pool, pin, with_link


class Rules(unittest.TestCase):

    def setUp(self):
        self.pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0},
                               {"name": "gpu", "url": "http://gpu", "pref": 1}],
                              watch=False)
        self.cpu, self.gpu = self.pool.backends
        for be in self.pool.backends:
            be.update(up=True, slots=1, n_ctx=150000)
        self.pool.pins["a"] = pin("cpu", slot=0)

    def reserve(self, policy, slot=None, be=None):
        return self.pool.copies.reserve("a", be or self.cpu, policy, slot)

    def test_a_reservation_holds_the_record(self):
        got = self.reserve(SWEEP)
        self.assertEqual((got.conv, got.be, got.slot), ("a", self.cpu, 0))
        self.assertTrue(self.pool.copies.parking("a"))

    def test_one_copy_at_a_time(self):
        self.assertTrue(self.reserve(LATER))
        for policy in (SWEEP, PARTIAL, LATER):
            self.assertIsNone(self.reserve(policy), policy.name)

    def test_a_carry_neither_holds_nor_waits_for_the_hold(self):
        self.assertTrue(self.reserve(CARRY, 0))
        self.assertFalse(self.pool.copies.parking("a"))
        self.reserve(LATER)
        self.assertTrue(self.reserve(CARRY, 0))

    def test_a_copy_of_this_turn_is_not_written_again(self):
        self.pool.pins["a"].update(parked="a.park", parked_turn=1)
        for policy in (SWEEP, PARTIAL):
            self.assertIsNone(self.reserve(policy, 0), policy.name)
        self.assertTrue(self.reserve(LATER))

    def test_two_kinds_of_park(self):
        self.assertEqual([type(p) for p in (SWEEP, LATER, PARTIAL, CARRY)],
                         [SweepPark, SweepPark, OwnerPark, OwnerPark])

    def test_a_short_cache_is_not_stored(self):
        self.pool.pins["a"]["tokens"] = 10
        for policy in (SWEEP, LATER):
            self.assertIsNone(self.reserve(policy), policy.name)
        self.assertTrue(self.reserve(CARRY, 0))
        self.assertTrue(self.reserve(PARTIAL, 0))

    def test_a_record_in_use_is_parked_only_by_its_turn(self):
        in_flight(self.pool, "a", 0)
        for policy in (SWEEP, LATER):
            self.assertIsNone(self.reserve(policy), policy.name)
        self.assertTrue(self.reserve(CARRY, 0))
        self.assertTrue(self.reserve(PARTIAL, 0))

    def test_a_record_on_another_backend_is_not_swept_here(self):
        for policy in (SWEEP, LATER):
            self.assertIsNone(self.reserve(policy, be=self.gpu), policy.name)

    def test_no_slot_no_reservation(self):
        self.pool.pins["a"]["slot"] = None
        for policy in (SWEEP, LATER):
            self.assertIsNone(self.reserve(policy), policy.name)
        self.assertEqual(self.reserve(PARTIAL, 0).slot, 0, "the slot it names")

    def test_no_record_no_reservation(self):
        self.assertIsNone(self.pool.copies.reserve("b", self.cpu, PARTIAL, 0))
        self.assertIsNone(self.pool.copies.reserve(None, self.cpu, PARTIAL, 0))

    def test_the_generation_is_taken_at_the_reservation(self):
        with self.pool.cv:
            self.pool.ledger.restarted(self.cpu)
        self.assertEqual(self.reserve(LATER).generation, 1)


class TheSaveEndsTheReservation(unittest.TestCase):
    """Left set, `parking` refuses every later copy of the conversation for
    the life of the process."""

    def setUp(self):
        self.pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0}],
                              watch=False)
        self.cpu = self.pool.backends[0]
        self.cpu.update(up=True, slots=1, n_ctx=150000)
        self.pool.pins["a"] = pin("cpu", slot=0)

    def save(self, link, policy=LATER):
        reservation = self.pool.copies.reserve("a", self.cpu, policy)
        self.assertTrue(reservation)
        got = with_link(self.pool, link).copies.park(reservation)
        self.assertFalse(self.pool.copies.parking("a"))
        self.assertFalse(self.pool.ledger.copying(self.cpu))
        return got

    def test_a_save_that_lands(self):
        self.assertTrue(self.save(FakeLink(written=200_000_000)))

    def test_a_save_the_backend_refuses(self):
        self.assertFalse(self.save(FakeLink(fail_on="save")))

    def test_a_save_that_comes_back_short(self):
        self.assertFalse(self.save(FakeLink(written=1)))

    def test_a_queued_save_whose_slot_changed_hands(self):
        reservation = self.pool.copies.reserve("a", self.cpu, LATER)
        self.pool.pins["a"]["slot"] = None
        link = FakeLink(written=200_000_000)
        self.assertFalse(with_link(self.pool, link).copies.park(reservation))
        self.assertEqual(link.ops(), [])
        self.assertFalse(self.pool.copies.parking("a"))

    def test_a_queued_save_across_a_restart(self):
        reservation = self.pool.copies.reserve("a", self.cpu, LATER)
        with self.pool.cv:
            self.pool.ledger.restarted(self.cpu)
        link = FakeLink(written=200_000_000)
        self.assertFalse(with_link(self.pool, link).copies.park(reservation))
        self.assertEqual(link.ops(), [])
        self.assertFalse(self.pool.copies.parking("a"))

    def test_a_save_now_does_not_check_again(self):
        """Only a queued save waits long enough for its slot to move."""
        reservation = self.pool.copies.reserve("a", self.cpu, SWEEP)
        in_flight(self.pool, "a")
        self.assertTrue(with_link(self.pool, FakeLink(written=200_000_000))
                        .copies.park(reservation))


if __name__ == "__main__":
    unittest.main()
