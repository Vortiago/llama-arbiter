"""A turn's claim on its reader's slot goes back once, whatever way the
handoff ends."""
import unittest
from dataclasses import replace

import router
from router.pool.slots import ReaderLease
from router.testing import FakeLink, SANDBOX, linked, make_pool, pin


class TheLease(unittest.TestCase):
    """The lease alone, without a handoff."""

    def setUp(self):
        self.pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0}],
                              watch=False)
        self.cpu = self.pool.backends[0]
        self.cpu.update(up=True, n_ctx=150000)
        self.lease = self.pool.slots.take(self.cpu, "a", tokens=10)
        self.pool.slots.note_slot("a", 0)

    def busy(self):
        return self.pool.ledger.busy(self.cpu)

    def test_the_take_that_claims_the_slot_makes_the_lease(self):
        self.assertIsInstance(self.lease, ReaderLease)
        self.assertIs(self.lease.backend, self.cpu)
        self.assertEqual(self.lease.slot, 0)
        self.assertEqual(self.busy(), 1)
        self.assertFalse(hasattr(self.pool.slots, "release"),
                         "a slot goes back through its lease only")

    def test_acquire_answers_the_lease(self):
        self.lease.release()
        lease = self.pool.readers.acquire("b", 10)
        self.assertIsInstance(lease, ReaderLease)
        self.assertIs(lease.backend, self.cpu)
        self.assertTrue(self.pool.ledger.in_flight("b"))

    def test_release_gives_the_slot_back(self):
        self.lease.release()
        self.assertEqual(self.busy(), 0)
        self.assertFalse(self.pool.ledger.in_flight("a"))

    def test_a_second_release_does_nothing(self):
        self.lease.release()
        self.lease.release()
        self.assertEqual(self.busy(), 0)

    def test_a_release_after_a_give_back_does_nothing(self):
        with self.pool.cv:
            self.lease.give_back()
        self.assertEqual(self.busy(), 0)
        self.assertIsNone(self.pool.pins["a"]["slot"])
        self.lease.release()
        self.assertEqual(self.busy(), 0)

    def test_a_lent_slot_is_counted_once(self):
        with self.pool.cv:
            self.lease.lend()
            self.lease.lend()
        self.assertEqual(self.busy(), 0)
        self.assertTrue(self.pool.ledger.in_flight("a"), "the turn kept its slot")
        self.lease.release()
        self.assertEqual(self.busy(), 0)

    def test_a_give_back_of_a_lent_slot_is_counted_once(self):
        with self.pool.cv:
            self.lease.lend()
            self.lease.give_back(keep_slot=True)
        self.assertEqual(self.busy(), 0)
        self.assertEqual(self.pool.pins["a"]["slot"], 0, "its cache is still there")
        self.assertFalse(self.pool.ledger.in_flight("a"))
        self.assertEqual(self.pool.ledger.pick_slot(self.cpu, "b"), 0)


class EveryHandoffPathReleasesTheReaderOnce(unittest.TestCase):
    """hand_off, then the turn's ending, as Turn.run runs them. Whatever way
    out the handoff took, the reader counts nothing after, and the generator
    counts only the other reply it started with."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "gpu", "url": "http://gpu", "pref": 0,
              "prefill": False, "generate": True},
             {"name": "cpu", "url": "http://cpu", "pref": 1,
              "prefill": True, "generate": False}],
            tuning=replace(SANDBOX.tuning, handoff=True, generate_patience=0.3),
            watch=False)
        self.gpu, self.cpu = self.pool.backends
        for be in self.pool.backends:
            be.update(up=True, slots=1, n_ctx=150000)
        self.link = linked(self.pool, FakeLink(written=200_000_000))
        self.pool.pins["a"] = pin("cpu", slot=0)
        self.pool.ledger.claim_read(self.cpu, 0, "a")
        self.lease = ReaderLease(self.pool, self.cpu, "a")
        self.other = 0                     # replies the gpu runs for others

    def generator_busy(self):
        self.pool.ledger.claim_read(self.gpu, 0)
        self.other = 1

    def end(self, alive=None):
        """Run the handoff and the turn's ending. Returns what hand_off
        answered or raised."""
        try:
            got = self.pool.generate_queue.hand_off("a", self.lease, 1000,
                                                    alive=alive)
        except Exception as err:
            got = err
        finally:
            self.lease.release()
        self.assertEqual(self.pool.ledger.busy(self.cpu), 0, "the reader")
        self.assertEqual(self.pool.ledger.busy(self.gpu), self.other,
                         "the generator")
        self.assertEqual(self.pool.ledger.pick_slot(self.gpu, "b"), 0,
                         "the generator slot is still handed")
        self.assertFalse(self.pool.ledger.in_flight("a"))
        return got

    def test_nothing_is_carried(self):
        self.pool.tuning = replace(self.pool.tuning, handoff=False)
        self.assertIs(self.end(), self.cpu)

    def test_the_turn_is_carried(self):
        self.assertIs(self.end(), self.gpu)

    def test_the_client_leaves_after_the_park(self):
        self.generator_busy()
        self.assertIsNone(self.end(alive=lambda: False))

    def test_the_client_leaves_while_a_reader_that_may_answer_waits(self):
        self.cpu["generate"] = True
        self.generator_busy()
        self.assertIsNone(self.end(alive=lambda: False))

    def test_the_client_leaves_before_the_park(self):
        self.gpu["up"] = False
        self.assertIsInstance(self.end(alive=lambda: False), router.Gone)

    def test_the_restore_is_refused_by_the_only_generator(self):
        self.link.fail_on = "restore"
        self.assertIsInstance(self.end(), router.Rejected)

    def test_no_generator_frees_in_time(self):
        self.generator_busy()
        self.assertIsInstance(self.end(), router.Overloaded)

    def test_a_reader_that_may_answer_answers_after_the_wait(self):
        self.cpu["generate"] = True
        self.generator_busy()
        self.assertIs(self.end(), self.cpu)

    def test_a_fault_in_the_wait_of_a_reader_given_back(self):
        self.generator_busy()
        self.pool.generate_queue.wait_to_generate = self.fault
        self.assertIsInstance(self.end(), RuntimeError)

    def test_a_fault_in_the_wait_of_a_reader_that_kept_its_slot(self):
        self.cpu["generate"] = True
        self.generator_busy()
        self.pool.generate_queue.wait_to_generate = self.fault
        self.assertIsInstance(self.end(), RuntimeError)

    def test_a_fault_after_the_generator_slot_is_claimed(self):
        self.pool.dashboard.flow.note = self.fault
        self.assertIsInstance(self.end(), RuntimeError)

    def test_a_fault_after_the_restore_landed_but_before_the_move(self):
        self.pool.generate_queue.note_refusals = self.fault
        self.assertIsInstance(self.end(), RuntimeError)

    @staticmethod
    def fault(*args, **kwargs):
        raise RuntimeError("a fault in the wait")


if __name__ == "__main__":
    unittest.main()
