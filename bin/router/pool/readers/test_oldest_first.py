"""Who gets a slot when several requests wait for it: the oldest."""
import threading
import time
import unittest

from router.testing import make_pool, pin


def where(lease):
    """(backend, slot) of the lease a read took, or None."""
    return (lease.backend, lease.slot) if lease else None


class TheOldestRequestGoesFirst(unittest.TestCase):
    """Each waiter looks again once a second, and the first to look after a
    slot freed took it. In 33 hours of logs 56% of the turns passed an older
    request, and one request waited 111 minutes."""

    def setUp(self):
        self.pool = make_pool([{"name": "a", "url": "http://a", "pref": 0},
                               {"name": "b", "url": "http://b", "pref": 0}],
                              watch=False)
        self.a, self.b = self.pool.backends
        self.a.update(up=True, slots=1, n_ctx=1000)
        self.pool.ledger.claim_read(self.a, 0)
        self.b.update(up=False)
        self.leave = threading.Event()
        self.addCleanup(self.leave.set)

    def wait_for_slot(self, conv, tokens=500):
        """A request that waits in a thread. Returns (ticket, thread, got)."""
        ticket, got = self.pool.waiting.begin(conv, tokens), []
        asked = threading.Event()

        def alive():
            asked.set()
            return not self.leave.is_set()

        def run():
            try:
                got.append(where(self.pool.readers.acquire(
                    conv, tokens, alive, ticket=ticket)))
            finally:
                self.pool.waiting.end(ticket)

        hand = threading.Thread(target=run, daemon=True)
        hand.start()
        self.assertTrue(asked.wait(5))
        return ticket, hand, got

    def free(self, be):
        """Free a slot and wake nobody: whoever looks next sees it."""
        with self.pool.cv:
            self.pool.ledger.release(be)

    def one_look(self, conv, tokens=500):
        """A younger request that looks once. Returns what it got."""
        ticket = self.pool.waiting.begin(conv, tokens)
        try:
            return where(self.pool.readers.acquire(conv, tokens, lambda: False,
                                                   ticket=ticket))
        finally:
            self.pool.waiting.end(ticket)

    def test_a_younger_request_does_not_pass_an_older_one(self):
        _, hand, got = self.wait_for_slot("older")
        self.free(self.a)
        self.assertIsNone(self.one_look("younger"))
        hand.join(5)
        self.assertEqual(got, [(self.a, 0)])

    def test_with_nobody_older_it_takes_the_slot(self):
        self.free(self.a)
        self.assertEqual(self.one_look("only"), (self.a, 0))

    def test_an_older_request_too_big_for_the_slot_holds_nobody_back(self):
        self.b.update(up=True, slots=1, n_ctx=9000)
        self.pool.ledger.claim_read(self.b, 0)
        self.wait_for_slot("big", tokens=5000)
        self.free(self.a)
        self.assertEqual(self.one_look("small"), (self.a, 0))

    def test_an_older_request_that_last_ran_elsewhere_still_goes_first(self):
        """It waits for any free slot, not for the backend it last ran on."""
        self.b.update(up=True, slots=1, n_ctx=1000)
        self.pool.ledger.claim_read(self.b, 0)
        self.pool.pins["older"] = pin("b")
        _, hand, got = self.wait_for_slot("older")
        self.free(self.a)
        self.assertIsNone(self.one_look("younger"))
        hand.join(5)
        self.assertEqual(got, [(self.a, 0)])

    def test_a_request_behind_its_own_earlier_turn_holds_nobody_back(self):
        """It has a ticket, but it waits for its conversation, not a slot."""
        self.pool.waiting.begin("same", 500)
        self.free(self.a)
        self.assertEqual(self.one_look("younger"), (self.a, 0))

    def test_the_turn_whose_cache_is_in_the_slot_still_goes_first(self):
        """It costs the older request less than a save and a load. Both
        rules at once must not leave the slot idle."""
        self.wait_for_slot("older")
        self.pool.pins["here"] = pin("a", slot=0)
        self.free(self.a)
        self.assertEqual(self.one_look("here"), (self.a, 0))

    def test_a_request_that_stops_waiting_wakes_the_next(self):
        """The next one may have looked while this one was still ahead."""
        ticket = self.pool.waiting.begin("older", 500)
        woken = []
        self.pool.cv.notify_all = lambda: woken.append(True)
        self.pool.waiting.end(ticket)
        self.assertEqual(woken, [True])


if __name__ == "__main__":
    unittest.main()
