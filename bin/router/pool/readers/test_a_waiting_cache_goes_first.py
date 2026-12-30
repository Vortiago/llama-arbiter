"""A waiting turn whose cache is in a slot takes that slot first."""
import threading
import time
import unittest

from router.testing import make_pool, conversation


class AWaitingCacheKeepsItsSlot(unittest.TestCase):
    """Another turn read into that slot would cost the waiting turn a park
    and a recall. So a free slot that holds a waiting turn's cache is passed
    over while another backend is free."""

    def setUp(self):
        self.pool = make_pool([{"name": "a", "url": "http://a"},
                               {"name": "b", "url": "http://b"}],
                              watch=False)
        self.a, self.b = self.pool.backends
        for be in self.pool.backends:
            be.update(up=True, slots=1, n_ctx=150000)

    def reader(self, conv, tokens):
        return self.pool.readers.acquire(conv, tokens).backend["name"]

    def test_with_nobody_waiting_the_first_backend_reads(self):
        self.assertEqual(self.reader("new", 10), "a")

    def test_a_turn_whose_cache_is_in_the_slot_goes_first(self):
        self.pool.conversations.add("warm", conversation("a"))
        self.pool.waiting.begin("warm", 1000)
        self.assertEqual(self.reader("new", 10), "b")

    def test_a_parked_copy_still_holds_its_warm_slot(self):
        """A park is a copy: the slot keeps the cache until a turn takes it.
        Guarding on `parked` would read a warm reuse as a disk recall."""
        self.pool.conversations.add("warm", conversation("a", parked="warm.park"))
        self.pool.waiting.begin("warm", 1000)
        self.assertEqual(self.reader("new", 10), "b")

    def test_a_waiter_too_big_for_the_backend_holds_nothing(self):
        """It is read elsewhere, so it must not keep this slot idle."""
        self.pool.conversations.add("warm", conversation("a"))
        self.a["n_ctx"] = 500
        self.pool.waiting.begin("warm", 100000)
        self.assertEqual(self.reader("new", 10), "a")

    def test_a_waiter_already_in_flight_holds_nothing(self):
        self.pool.conversations.add("warm", conversation("a"))
        self.pool.waiting.begin("warm", 1000)
        self.pool.ledger.claim_read(self.b, "warm")
        self.pool.ledger.release(self.b)
        self.assertEqual(self.reader("new", 10), "a")

    def test_its_own_cache_in_the_slot_is_read_there(self):
        self.pool.conversations.add("mine", conversation("a"))
        self.pool.conversations.add("warm", conversation("a"))
        self.pool.waiting.begin("warm", 1000)
        self.assertEqual(self.reader("mine", 10), "a")

    def test_a_record_without_its_cache_there_is_held_off_too(self):
        """A stale copy or a lost slot makes the turn read from nothing."""
        self.pool.conversations.add("mine", conversation(None))
        self.pool.conversations.add("warm", conversation("a"))
        self.pool.waiting.begin("warm", 1000)
        self.assertEqual(self.reader("mine", 10), "b")

    def test_with_no_other_slot_free_it_waits_for_one(self):
        self.pool.conversations.add("warm", conversation("a"))
        self.pool.waiting.begin("warm", 1000)
        self.pool.ledger.claim_read(self.b, "x")
        got = {}

        def ask():
            got["be"] = self.reader("new", 10)

        threading.Thread(target=ask, daemon=True).start()
        time.sleep(0.3)
        self.assertNotIn("be", got, "it took the slot the waiter's cache is in")
        with self.pool.cv:
            self.pool.ledger.release(self.b, "x")
            self.pool.cv.notify_all()
        for _ in range(30):
            if "be" in got:
                break
            time.sleep(0.1)
        self.assertEqual(got.get("be"), "b")


if __name__ == "__main__":
    unittest.main()
