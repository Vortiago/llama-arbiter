"""A generator slot a carry claims goes back on every way out before its
restore lands."""
import unittest
from dataclasses import replace

import router
from router.pool.slots import ReaderLease
from router.testing import FakeLink, SANDBOX, linked, make_pool, pin


class RefusedByOne(FakeLink):
    """gen0 refuses every restore. gen1 takes them."""

    refused = False

    def restore(self, be, slot, name, timeout=None):
        if be["name"] == "gen0":
            self.refused = True
            raise OSError("gen0 said no")
        return super().restore(be, slot, name, timeout)


class EveryWayOutGivesTheGeneratorSlotBack(unittest.TestCase):
    """gen0 is free and refuses the restore. The turn then waits for gen1,
    which runs another reply."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "gen0", "url": "http://gen0", "pref": 0,
              "prefill": False, "generate": True},
             {"name": "gen1", "url": "http://gen1", "pref": 0,
              "prefill": False, "generate": True},
             {"name": "cpu", "url": "http://cpu", "pref": 1,
              "prefill": True, "generate": False}],
            tuning=replace(SANDBOX.tuning, handoff=True, generate_patience=0.3),
            watch=False)
        self.gen0, self.gen1, self.cpu = self.pool.backends
        for be in self.pool.backends:
            be.update(up=True, slots=1, n_ctx=150000)
        self.link = linked(self.pool, RefusedByOne(written=200_000_000))
        self.pool.ledger.claim_read(self.gen1, 0)       # another reply runs
        self.pool.pins["a"] = pin("cpu", slot=0)
        self.pool.ledger.claim_read(self.cpu, 0, "a")
        self.lease = ReaderLease(self.pool, self.cpu, "a", 0)

    def end(self, alive=None):
        try:
            got = self.pool.generate_queue.hand_off("a", self.lease, 1000,
                                                    alive=alive)
        except Exception as err:
            got = err
        finally:
            self.lease.release()
        for be, other in ((self.gen0, 0), (self.gen1, 1)):
            self.assertEqual(self.pool.ledger.busy(be), other, be["name"])
            self.assertEqual(self.pool.ledger.pick_slot(be, "b"), 0,
                             f"a slot on {be['name']} is still handed")
        self.assertEqual(self.pool.ledger.busy(self.cpu), 0)
        return got

    def test_the_client_leaves_after_a_refused_restore(self):
        self.assertIsNone(self.end(alive=lambda: not self.link.refused))

    def test_no_peer_frees_after_a_refused_restore(self):
        self.assertIsInstance(self.end(), router.Overloaded)

    def test_a_fault_in_the_wait_after_a_refused_restore(self):
        def fault(*args, **kwargs):
            raise RuntimeError("a fault in the wait")
        self.pool.generate_queue.wait_to_generate = fault
        self.assertIsInstance(self.end(), RuntimeError)


if __name__ == "__main__":
    unittest.main()
