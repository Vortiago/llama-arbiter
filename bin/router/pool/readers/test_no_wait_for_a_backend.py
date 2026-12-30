"""A turn waits for a free slot, never for one backend.

Every backend of a pool recalls from the same folder of copies. So a turn
whose cache is no longer in a slot can be read on any backend, and a wait
for the one it last ran on buys nothing."""
import threading
import unittest

from router.testing import make_pool, conversation


class ATurnTakesAFreeBackend(unittest.TestCase):

    def setUp(self):
        self.pool = make_pool(
            [{"name": "a", "url": "http://a"},
             {"name": "b", "url": "http://b"}], watch=False)
        self.a, self.b = self.pool.backends
        for be in self.pool.backends:
            be.update(up=True, slots=1, n_ctx=150000)
        self.leave = threading.Event()
        self.addCleanup(self.leave.set)

    def acquire(self, conv="c1", tokens=5000):
        """acquire in a thread. Returns (got, thread)."""
        got = {}

        def run():
            lease = self.pool.readers.acquire(
                conv, tokens, lambda: not self.leave.is_set())
            if lease:
                got.update(backend=lease.backend["name"])

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return got, thread

    def free(self, be):
        with self.pool.cv:
            self.pool.ledger.release(be)
            self.pool.cv.notify_all()

    def test_a_parked_copy_is_recalled_on_a_free_backend_at_once(self):
        self.pool.ledger.claim_read(self.a)
        self.pool.conversations.add("c1", conversation(None, parked="c1.park"))
        got, thread = self.acquire()
        thread.join(2.0)
        self.assertEqual(got.get("backend"), "b",
                         "it waited for the backend it last ran on")

    def test_a_slot_another_turn_took_is_not_waited_for(self):
        self.pool.ledger.claim_read(self.a)
        self.pool.conversations.add("c1", conversation("a", parked="c1.park"))
        got, thread = self.acquire()
        thread.join(2.0)
        self.assertEqual(got.get("backend"), "b")

    def test_its_own_slot_free_is_taken_before_an_earlier_backend(self):
        self.pool.conversations.add("c1", conversation("b"))
        got, thread = self.acquire()
        thread.join(2.0)
        self.assertEqual(got, {"backend": "b"})

    def test_with_no_slot_of_its_own_the_first_in_the_table(self):
        got, thread = self.acquire()
        thread.join(2.0)
        self.assertEqual(got, {"backend": "a"})

    def test_with_every_slot_busy_it_takes_the_first_that_frees(self):
        self.pool.ledger.claim_read(self.a)
        self.pool.ledger.claim_read(self.b)
        self.pool.conversations.add("c1", conversation(None, parked="c1.park"))
        got, thread = self.acquire()
        thread.join(0.5)
        self.assertEqual(got, {}, "it took a slot that was busy")
        self.free(self.b)
        thread.join(3.0)
        self.assertEqual(got.get("backend"), "b")


if __name__ == "__main__":
    unittest.main()
