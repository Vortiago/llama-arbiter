"""A turn that waits for a generator."""
import threading
import time
import unittest
from dataclasses import replace

import router
from router.pool.slots import ReaderLease
from router.testing import FakeLink, SANDBOX, linked, make_pool, pin


class AReaderThatMayNotGenerateIsFreedForTheWait(unittest.TestCase):
    """A reader set not to generate a path holds nothing while its turn
    waits for a busy generator. The read is parked, its slot goes back, and
    the next prompt is read there. Held through the wait, the slot sat idle:
    1154 of 1310 long waits on prefill ended within 3 s of a carry out of
    the reader that held it."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "gpu", "url": "http://gpu", "pref": 0,
              "prefill": False, "generate": True},
             {"name": "cpu", "url": "http://cpu", "pref": 1,
              "prefill": True, "generate": False}],
            tuning=replace(SANDBOX.tuning, handoff=True), watch=False)
        self.gpu, self.cpu = self.pool.backends
        for be in self.pool.backends:
            be.update(up=True, slots=1, n_ctx=150000)
        self.pool.pins["a"] = pin("cpu", slot=0)
        self.pool.waiting.turns["a"] = 1           # the turn is open
        self.pool.ledger.claim_read(self.cpu, 0, "a")
        self.lease = ReaderLease(self.pool, self.cpu, "a")
        self.pool.ledger.claim_read(self.gpu, 0)    # another turn generates
        self.removed = []
        self.link = linked(self.pool, FakeLink(written=200_000_000))
        self.gone = threading.Event()
        self.got = []
        self.hand = threading.Thread(target=self.carry, daemon=True)

    def carry(self):
        try:
            self.got.append(self.pool.generate_queue.hand_off(
                "a", self.lease, 1000, remove=self.removed.append,
                alive=lambda: not self.gone.is_set()))
        except Exception as err:
            self.got.append(err)

    def wait_for_the_line(self):
        self.hand.start()
        for _ in range(500):
            if self.pool.ledger.busy(self.cpu) == 0 and self.pool.generate_queue.waits["gpu"]:
                return
            time.sleep(0.01)
        self.fail("the turn never gave its reader back to wait")

    def free_the_gpu(self):
        with self.pool.cv:
            self.pool.ledger.release(self.gpu)
            self.pool.cv.notify_all()
        self.hand.join(10)

    def tearDown(self):
        self.gone.set()
        with self.pool.cv:
            self.pool.cv.notify_all()
        if self.hand.is_alive():
            self.hand.join(10)

    def test_another_conversation_reads_in_the_slot_during_the_wait(self):
        self.wait_for_the_line()
        self.assertEqual(self.pool.ledger.pick_slot(self.cpu, "b"), 0)

    def test_the_waiting_pin_claims_no_slot_on_the_reader(self):
        self.wait_for_the_line()
        record = self.pool.pins["a"]
        self.assertFalse(self.pool.ledger.in_flight("a"))
        self.assertIsNone(record["slot"])
        self.assertEqual(record["parked"], "a.park",
                         "the pin does not say where the copy is")

    def test_the_parked_copy_travels_to_the_generator(self):
        self.wait_for_the_line()
        self.free_the_gpu()
        self.assertEqual(self.got, [self.gpu])
        self.assertEqual(self.link.files(), ["a.park", "a.park"],
                         "one copy, saved once and restored once")
        self.assertEqual(self.pool.pins["a"]["backend"], "gpu")
        self.assertEqual((self.pool.ledger.busy(self.cpu), self.pool.ledger.busy(self.gpu)), (0, 1))

    def test_a_free_generator_is_taken_without_a_release(self):
        """A carry that need not wait has nothing to give back early, and
        its copy stays in the page cache for the restore that follows."""
        self.pool.ledger.release(self.gpu)
        self.hand.start()
        self.hand.join(10)
        self.assertEqual(self.got, [self.gpu])
        self.assertEqual(self.link.ops(), ["save", "restore"])

    def test_the_copy_of_a_waiting_turn_outlives_the_budget_sweep(self):
        """The copy is the only place the read is while the turn waits.
        Dropped for disk room, the carry has nothing to restore."""
        self.wait_for_the_line()
        self.pool.tuning = replace(self.pool.tuning, park_budget=1)
        self.pool.pins["b"] = pin("cpu", slot=0)
        self.pool.copies.parks.park_partial("b", self.cpu, 0, remove=self.removed.append)
        self.assertNotIn("a.park", self.removed)
        self.assertEqual(self.pool.pins["a"]["parked"], "a.park")

    def test_a_refused_restore_fails_the_turn_rather_than_answer_here(self):
        """The slot may hold another prompt by now, and the reader may not
        answer this path anyway. The reader was given back already, so the
        turn fails holding nothing, and says so to its caller."""
        self.link.fail_on = "restore"
        self.wait_for_the_line()
        self.free_the_gpu()
        self.assertIsInstance(self.got[0], router.Rejected)
        self.assertTrue(self.lease.given_back)
        self.assertEqual(self.pool.ledger.busy(self.cpu), 0)
        self.assertEqual(self.pool.ledger.busy(self.gpu), 0)

    def test_a_give_up_does_not_take_back_a_reader_another_turn_holds(self):
        """Taken back for the caller's ending to release, the reader counted
        two turns in its one slot until that ending ran, and refused every
        other read meanwhile."""
        self.pool.tuning = replace(self.pool.tuning, generate_patience=0.5)
        self.wait_for_the_line()
        with self.pool.cv:
            self.pool.slots.take(self.cpu, "b", tokens=10)  # the next read
        self.hand.join(10)
        self.assertIsInstance(self.got[0], router.Overloaded)
        self.assertTrue(self.lease.given_back)
        self.assertEqual(self.pool.ledger.busy(self.cpu), 1, "the reader counts b alone")

    def test_a_client_that_leaves_ends_the_wait_holding_nothing(self):
        self.wait_for_the_line()
        self.gone.set()
        with self.pool.cv:
            self.pool.cv.notify_all()
        self.hand.join(10)
        self.assertEqual(self.got, [None])
        self.assertEqual(self.pool.ledger.busy(self.cpu), 0)
        self.assertFalse(self.pool.ledger.in_flight("a"))
        self.assertEqual(self.pool.generate_queue.waits["gpu"], 0)


class TheFirstTurnToWaitGeneratesFirst(unittest.TestCase):
    """Turns that wait for a generator slot take it in the order they began
    to wait. Polled, every waiter raced for a freed slot, and a turn that
    had waited minutes could lose it to one that had just arrived."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "gpu", "url": "http://gpu", "pref": 0,
              "prefill": False, "generate": True},
             {"name": "cpu", "url": "http://cpu", "pref": 1,
              "prefill": True, "generate": False}], watch=False)
        self.gpu, self.cpu = self.pool.backends
        for be in self.pool.backends:
            be.update(up=True, slots=1, n_ctx=150000)
        self.pool.ledger.claim_read(self.gpu, 0)    # another reply runs
        self.got = {}
        self.gone = set()
        self.threads = []

    def tearDown(self):
        self.gone.update(("first", "second"))
        with self.pool.cv:
            self.pool.cv.notify_all()
        for thread in self.threads:
            thread.join(10)

    def wait_in_the_queue(self, name, patience=5.0):
        with self.pool.cv:
            place = self.pool.generate_queue._join(1000, self.cpu)

        def wait():
            try:
                got = self.pool.generate_queue.wait_to_generate(
                    place, ReaderLease(self.pool, self.cpu, name),
                    lambda: name not in self.gone,
                    time.time() + patience)
                self.got[name] = got and got[1]
            finally:
                with self.pool.cv:
                    self.pool.generate_queue._leave(place)
        thread = threading.Thread(target=wait, daemon=True)
        self.threads.append(thread)
        thread.start()                     # its place is already taken
        return thread

    def test_a_slot_freed_goes_to_the_turn_that_waited_first(self):
        first = self.wait_in_the_queue("first")
        with self.pool.cv:
            self.pool.ledger.release(self.gpu)  # freed, and nobody told yet
        second = self.wait_in_the_queue("second", patience=0.5)
        second.join(5)
        first.join(5)
        self.assertEqual(self.got, {"first": 0, "second": None})

    def test_a_turn_whose_client_left_gives_up_its_place(self):
        first = self.wait_in_the_queue("first")
        second = self.wait_in_the_queue("second")
        self.gone.add("first")
        with self.pool.cv:
            self.pool.ledger.release(self.gpu)
            self.pool.cv.notify_all()
        first.join(5)
        second.join(5)
        self.assertEqual(self.got, {"first": None, "second": 0})

    def test_a_carry_that_need_not_wait_does_not_pass_the_queue(self):
        """A carry claims a free generator slot at once only while nobody
        waits for one. Otherwise it would pass every turn in the queue."""
        first = self.wait_in_the_queue("first")
        with self.pool.cv:
            self.pool.ledger.release(self.gpu)  # freed, and nobody told yet
            place = self.pool.generate_queue._join(1000, self.cpu)
            claimed = self.pool.generate_queue.claim_generator(
                place, ReaderLease(self.pool, self.cpu, None))
            self.pool.generate_queue._leave(place)
        first.join(5)
        self.assertIsNone(claimed)
        self.assertEqual(self.got, {"first": 0})
