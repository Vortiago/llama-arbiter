"""A park is reserved by the rules of its caller's policy, and the save ends
the reservation whatever happens."""
import unittest

from router.pool.copies import PARTIAL, SWEEP
from router.pool.copies.reservation import OwnerPark, SweepPark
from router.testing import FakeLink, in_flight, make_pool, conversation, with_link


class Rules(unittest.TestCase):

    def setUp(self):
        self.pool = make_pool([{"name": "cpu", "url": "http://cpu"},
                               {"name": "gpu", "url": "http://gpu"}],
                              watch=False)
        self.cpu, self.gpu = self.pool.backends
        for be in self.pool.backends:
            be.update(up=True, n_ctx=150000)
        self.pool.conversations.add("a", conversation("cpu"))

    def reserve(self, policy, be=None):
        return self.pool.copies.reserve("a", be or self.cpu, policy)

    def test_a_reservation_holds_the_record(self):
        got = self.reserve(SWEEP)
        self.assertEqual((got.conv, got.be), ("a", self.cpu))
        self.assertTrue(self.pool.copies.parking("a"))

    def test_one_copy_at_a_time(self):
        self.assertTrue(self.reserve(SWEEP))
        for policy in (SWEEP, PARTIAL):
            self.assertIsNone(self.reserve(policy), policy.name)

    def test_a_copy_of_this_turn_is_not_written_again(self):
        self.pool.conversations.add("a", conversation("cpu", parked="a.park"))
        for policy in (SWEEP, PARTIAL):
            self.assertIsNone(self.reserve(policy), policy.name)

    def test_two_kinds_of_park(self):
        self.assertEqual([type(p) for p in (SWEEP, PARTIAL)],
                         [SweepPark, OwnerPark])

    def test_a_short_cache_is_not_stored(self):
        self.pool.conversations.add("a", conversation("cpu", tokens=10))
        self.assertIsNone(self.reserve(SWEEP))
        self.assertTrue(self.reserve(PARTIAL))

    def test_a_record_in_use_is_parked_only_by_its_turn(self):
        in_flight(self.pool, "a")
        self.assertIsNone(self.reserve(SWEEP))
        self.assertTrue(self.reserve(PARTIAL))

    def test_a_record_on_another_backend_is_not_swept_here(self):
        self.assertIsNone(self.reserve(SWEEP, be=self.gpu))

    def test_with_no_slot_only_its_turn_parks_it(self):
        """A turn's own park asks for the slot its turn just read."""
        self.pool.conversations.add("a", conversation(None))
        self.assertIsNone(self.reserve(SWEEP))
        self.assertTrue(self.reserve(PARTIAL))

    def test_no_record_no_reservation(self):
        self.assertIsNone(self.pool.copies.reserve("b", self.cpu, PARTIAL))
        self.assertIsNone(self.pool.copies.reserve(None, self.cpu, PARTIAL))


class TheSaveEndsTheReservation(unittest.TestCase):
    """Left set, `parking` refuses every later copy of the conversation for
    the life of the process."""

    def setUp(self):
        self.pool = make_pool([{"name": "cpu", "url": "http://cpu"}],
                              watch=False)
        self.cpu = self.pool.backends[0]
        self.cpu.update(up=True, n_ctx=150000)
        self.pool.conversations.add("a", conversation("cpu"))

    def save(self, link, policy=PARTIAL):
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

    def test_a_save_that_saved_nothing(self):
        self.assertFalse(self.save(FakeLink(written=200_000_000, saved=0)))

    def test_a_small_save_is_a_save(self):
        """A small model's state file is small. Its size says nothing."""
        self.assertTrue(self.save(FakeLink(written=1)))



class TheCopyHoldsWhatWasReserved(unittest.TestCase):
    """The save writes what the slot held when the park was reserved. The
    record goes on: the next turn can start while the save runs, and a copy
    that took that turn's facts would claim a turn it does not hold."""

    def setUp(self):
        self.pool = make_pool([{"name": "cpu", "url": "http://cpu"}],
                              watch=False)
        self.cpu = self.pool.backends[0]
        self.cpu.update(up=True, n_ctx=150000)
        self.pool.conversations.add("a", conversation(
            "cpu", tokens=50_000, turns=3, turn=7, cuts={"k1"}))
        self.was = self.pool.conversations["a"].hold

    def next_turn(self):
        self.pool.conversations.took_slot("a", "cpu", tokens=60_000, turn=8)

    def test_a_turn_that_starts_before_the_save_is_not_in_the_copy(self):
        reservation = self.pool.copies.reserve("a", self.cpu, PARTIAL)
        self.next_turn()
        with_link(self.pool, FakeLink(written=1)).copies.park(reservation)
        self.assertEqual(self.pool.conversations["a"].copy.hold, self.was)

    def test_a_turn_that_starts_during_the_save_is_not_in_the_copy(self):
        link = FakeLink(written=1)
        save = link.save

        def slow(*args, **kwargs):
            with self.pool.cv:
                self.next_turn()
            return save(*args, **kwargs)

        link.save = slow
        reservation = self.pool.copies.reserve("a", self.cpu, PARTIAL)
        with_link(self.pool, link).copies.park(reservation)
        self.assertEqual(self.pool.conversations["a"].copy.hold, self.was)
        self.assertEqual(self.pool.dashboard.files[0]["turn"], 7)


if __name__ == "__main__":
    unittest.main()
