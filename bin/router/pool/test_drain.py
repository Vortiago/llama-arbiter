"""A backend taken out of service, and put back."""
import shutil
import tempfile
import threading
import unittest
from pathlib import Path

import router
from router.testing import FakeLink, SANDBOX, linked, make_pool, conversation


class DrainABackend(unittest.TestCase):
    """Take a backend out of service without dropping anything.

    Requests wait in acquire rather than failing, so a backend can be stopped
    and started under them. What must not be lost is the caches in its slots."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.was = SANDBOX.store
        SANDBOX.store = router.Store(self.root)
        self.addCleanup(shutil.rmtree, self.root)
        self.addCleanup(lambda: setattr(SANDBOX, "store", self.was))
        self.pool = make_pool(
            [{"name": "gpu", "url": "http://gpu"},
             {"name": "cpu", "url": "http://cpu"}],
            store=SANDBOX.store, watch=False)
        self.gpu, self.cpu = self.pool.backends
        self.gpu.update(up=True, slots=1, n_ctx=150000)
        self.cpu.update(up=True, slots=3, n_ctx=150000)

    def saver(self, written=200_000_000):
        return FakeLink(written=written)

    def test_a_draining_backend_takes_no_new_work(self):
        self.pool.drain("gpu")
        self.assertFalse(self.pool.ledger.usable(self.gpu, 1000))
        self.assertTrue(self.pool.ledger.usable(self.cpu, 1000))

    def test_work_goes_to_the_other_backend_while_it_drains(self):
        self.pool.drain("gpu")
        self.assertEqual(self.pool.readers.acquire("a", 1000).backend["name"], "cpu")

    def test_a_turn_waits_for_a_backend_that_restarts(self):
        """A drain is a restart, so the backend is down for a while and comes
        back. Refused then, the turn is a 503 for nothing."""
        for be in self.pool.backends:
            be.update(up=False, draining=True)
        asked = []
        self.assertIsNone(self.pool.readers.acquire(
            "a", 100, alive=lambda: asked.append("alive")))
        self.assertEqual(asked, ["alive"], "it was refused, not left waiting")

    def test_draining_parks_what_it_holds(self):
        self.pool.conversations.add("a", conversation("gpu"))
        post = linked(self.pool, self.saver())
        self.pool.drain("gpu")
        self.assertEqual(self.pool.conversations["a"].copy.name, "a.park")
        self.assertEqual(post.ops()[0], "save")

    def test_a_cache_too_small_to_keep_is_not_left_behind(self):
        """park_all skips it on purpose: reading it again is cheaper than a
        copy. Counted as left, it made every drain answer 409, and
        restart-backend.sh would not restart the backend at all."""
        self.pool.conversations.add("small", conversation("gpu", tokens=20))
        linked(self.pool, self.saver())
        report = self.pool.drain("gpu")
        self.assertEqual(report["left"], 0)

    def test_draining_leaves_the_other_backend_alone(self):
        self.pool.conversations.add("b", conversation("cpu"))
        post = linked(self.pool, self.saver())
        self.pool.drain("gpu")
        self.assertIsNone(self.pool.conversations["b"].copy)

    def test_resuming_puts_it_back_in_service(self):
        self.pool.drain("gpu")
        self.assertTrue(self.pool.resume("gpu"))
        self.assertTrue(self.pool.ledger.usable(self.gpu, 1000))

    def test_an_unknown_backend_cannot_be_drained(self):
        self.assertIsNone(self.pool.drain("nope"))
        self.assertFalse(self.pool.resume("nope"))

    def test_it_waits_for_work_in_flight_to_finish(self):
        """A request already running must be allowed to end."""
        lease = self.pool.slots.take(self.gpu, "a", tokens=10)  # gpu busy = 1
        done = threading.Event()

        def drain():
            self.pool.drain("gpu", deadline=5.0)
            done.set()

        threading.Thread(target=drain, daemon=True).start()
        self.assertFalse(done.wait(0.3))                   # still waiting
        lease.release()
        self.assertTrue(done.wait(3.0))

    def test_it_gives_up_waiting_rather_than_hanging(self):
        self.pool.slots.take(self.gpu, "a", tokens=10)
        report = self.pool.drain("gpu", deadline=0.2)
        self.assertFalse(report["quiet"])

    def test_the_dashboard_can_see_it(self):
        self.pool.drain("cpu")
        row = [b for b in self.pool.status()["backends"] if b["name"] == "cpu"][0]
        self.assertTrue(row["draining"])
