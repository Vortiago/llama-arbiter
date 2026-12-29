"""The move of one conversation to its generator."""
import threading
import time
import unittest
from dataclasses import replace

import router
from router.pool.handoff import ReaderLease
from router.testing import (FakeLink, SANDBOX, Said, linked, make_pool, pin,
                            with_link)


class HandOff(unittest.TestCase):
    """Carry a conversation to the backend that should generate it.

    The prompt is read by the time this runs, so the slot holds everything but
    the answer. A save and a restore cost seconds; the gpu decodes five times
    faster."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "gpu", "url": "http://gpu", "pref": 0, "prefill": False, "generate": True},
             {"name": "cpu", "url": "http://cpu", "pref": 1, "prefill": True, "generate": True}],
            watch=False)
        self.gpu, self.cpu = self.pool.backends
        self.gpu.update(up=True, slots=1, n_ctx=150000,
                        slots_detail=[{"id": 0, "busy": False, "phase": "idle"}])
        self.cpu.update(up=True, slots=2, n_ctx=150000,
                        slots_detail=[{"id": 0, "busy": True, "phase": "reading"},
                                      {"id": 1, "busy": False, "phase": "idle"}])
        self.pool.pins["a"] = pin("cpu", slot=0)
        self.pool.ledger.claim_read(self.cpu, 0, self.pool.pins["a"])
        self.removed = []
        # This class is about the move, so it turns it on whatever the shipped
        # default is. TheHandoffCanBeTurnedOff covers the default.
        self.was_on = SANDBOX.tuning
        SANDBOX.tuning = replace(self.was_on, handoff=True)
        self.pool.tuning = SANDBOX.tuning
        self.addCleanup(lambda: setattr(SANDBOX, "tuning", self.was_on))

    def mover(self, written=200_000_000, fail_on=None):
        return FakeLink(written=written, fail_on=fail_on)

    def go(self, post, alive=None):
        lease = ReaderLease(self.pool, self.cpu, "a")
        return with_link(self.pool, post).generate_queue.hand_off(
            "a", lease, 1000, remove=self.removed.append, alive=alive)

    def test_saves_here_and_restores_there(self):
        post = linked(self.pool, self.mover())
        self.assertIs(self.go(post), self.gpu)
        (op1, be1, slot1, file1), (op2, be2, slot2, file2) = post.calls
        self.assertEqual((op1, be1, slot1), ("save", "cpu", 0))
        self.assertEqual((op2, be2), ("restore", "gpu"))
        self.assertEqual(file1, file2, "it restored something else")

    def test_the_pin_follows_the_conversation(self):
        self.go(self.mover())
        self.assertEqual(self.pool.pins["a"]["backend"], "gpu")
        self.assertEqual(self.pool.pins["a"]["slot"], 0)

    def test_a_short_prompt_is_carried_like_any_other(self):
        """park_min_tokens refuses to *store* a copy of a short prompt. This
        copy is transport: without it the turn cannot reach the instance that
        generates, and the prompt would be read there from nothing."""
        self.pool.pins["a"]["tokens"] = 1
        self.assertFalse(
            router.worth_keeping(self.pool.pins["a"], SANDBOX.tuning))
        post = self.mover()
        self.assertIs(self.go(post), self.gpu)
        self.assertEqual(post.ops()[0], "save")

    def test_the_slot_moves_from_one_backend_to_the_other(self):
        self.go(self.mover())
        self.assertEqual((self.pool.ledger.busy(self.cpu), self.pool.ledger.busy(self.gpu)), (0, 1))

    def test_the_copy_it_travels_on_is_its_own_park(self):
        """The reader is handed back before the wait, so the conversation has
        to be somewhere while it waits. On disk under its own name is a state
        the router already knows, so there is no separate carrier to spend."""
        post = linked(self.pool, self.mover())
        self.go(post)
        self.assertEqual(post.files(), ["a.park", "a.park"])
        self.assertEqual(self.removed, [], "its own copy was deleted")
        self.assertEqual(self.pool.pins["a"]["parked"], "a.park")

    def test_waits_for_the_gpu_rather_than_generating_on_the_cpu(self):
        """A cpu decodes five times slower and holds a slot that could be
        reading, so the queue for the gpu is the cheaper place to be."""
        self.pool.ledger.claim_read(self.gpu, 0)

        def free_it():
            time.sleep(0.2)
            with self.pool.cv:
                self.pool.ledger.release(self.gpu)
                self.pool.cv.notify_all()

        hand = threading.Thread(target=free_it, daemon=True)
        hand.start()
        self.assertIs(self.go(self.mover()), self.gpu)
        hand.join()

    def test_the_move_says_how_long_it_waited_for_the_generator(self):
        """A turn read elsewhere waits for the generator to be free. That
        wait is what a read on the generator costs the others."""
        said = self.pool.events = Said()
        self.pool.ledger.claim_read(self.gpu, 0)

        def free_it():
            time.sleep(0.3)
            with self.pool.cv:
                self.pool.ledger.release(self.gpu)
                self.pool.cv.notify_all()

        hand = threading.Thread(target=free_it, daemon=True)
        hand.start()
        self.go(self.mover())
        hand.join()
        (moved,) = said.of("migrate")
        self.assertGreaterEqual(moved["waited"], 0.3)
        self.assertLess(moved["waited"], 5)

    def test_gives_up_the_wait_when_the_client_leaves(self):
        """Nobody is owed an answer, and the reader is already back.

        Nothing is held and nothing is lost: the conversation is on disk, so
        the turn the client sends again starts from what this one read."""
        self.pool.ledger.claim_read(self.gpu, 0)
        self.assertIsNone(self.go(self.mover(), alive=lambda: False))
        self.assertEqual(self.pool.pins["a"]["parked"], "a.park")
        self.assertEqual((self.pool.ledger.busy(self.cpu), self.pool.ledger.busy(self.gpu)), (0, 1))

    def test_a_generator_that_goes_down_as_the_carry_starts_leaves_it_here(self):
        """The reader may answer this path, so a generator that goes away
        between the two looks leaves the turn where it was read. Taken for a
        reader that may not, the read was parked, the reader given back, and
        the turn ended Overloaded after its whole patience."""
        self.pool.tuning = replace(self.pool.tuning, generate_patience=0.5)
        join = self.pool.generate_queue._join

        def generator_goes_down(*args, **kwargs):
            place = join(*args, **kwargs)
            self.gpu["up"] = False
            return place

        self.pool.generate_queue._join = generator_goes_down
        self.assertIs(self.go(self.mover()), self.cpu)
        self.assertEqual(self.pool.ledger.busy(self.cpu), 1, "the caller holds its reader")

    def test_a_client_that_leaves_the_wait_leaves_no_claim_on_the_reader(self):
        """hand_off answers None, so the caller releases nothing. A claim
        left on the pin kept the reader's slot from every other turn until
        this conversation sent again, and kept the pin from eviction."""
        self.pool.ledger.claim_read(self.gpu, 0)
        self.assertIsNone(self.go(self.mover(), alive=lambda: False))
        record = self.pool.pins["a"]
        self.assertFalse(record["inflight"])
        self.assertIsNone(record.get("using"))

    def test_the_reader_is_handed_back_before_the_wait_not_after(self):
        """The whole point. Three readers sat idle holding finished caches
        while the gpu spent seven minutes on one reply. A lower `busy` alone
        is not a slot given back: the pin's claim kept it from every other
        turn, so the next prompt must be able to take the very slot."""
        self.cpu.update(generate=False, slots=1,
                        slots_detail=[{"id": 0, "busy": False,
                                       "phase": "idle"}])
        self.pool.ledger.claim_read(self.gpu, 0)
        freed = threading.Event()
        seen = {}

        def watch():
            for _ in range(200):
                if self.pool.ledger.busy(self.cpu) == 0:
                    with self.pool.cv:
                        seen["slot"] = self.pool.ledger.pick_slot(self.cpu, "b")
                        seen["inflight"] = self.pool.pins["a"]["inflight"]
                    freed.set()
                    break
                time.sleep(0.01)
            with self.pool.cv:
                self.pool.ledger.release(self.gpu)
                self.pool.cv.notify_all()

        hand = threading.Thread(target=watch, daemon=True)
        hand.start()
        self.assertIs(self.go(self.mover()), self.gpu)
        hand.join()
        self.assertTrue(freed.is_set(),
                        "the reader was held through the wait for the gpu")
        self.assertEqual(seen["slot"], 0,
                         "another conversation could not read in the slot")
        self.assertFalse(seen["inflight"],
                         "the waiting pin still claimed the reader")

    def test_stays_when_the_gpu_cannot_serve_the_turn_at_all(self):
        """Down, draining or too small. Answering slowly beats not answering."""
        self.gpu["up"] = False
        post = linked(self.pool, self.mover())
        self.assertIs(self.go(post), self.cpu)
        self.assertEqual(post.calls, [])

    def test_stays_when_the_slot_is_unknown(self):
        self.pool.pins["a"]["slot"] = None
        post = linked(self.pool, self.mover())
        self.assertIs(self.go(post), self.cpu)
        self.assertEqual(post.calls, [])

    def test_stays_when_a_save_finds_nothing(self):
        self.assertIs(self.go(self.mover(written=900)), self.cpu)
        self.assertEqual(self.pool.pins["a"]["backend"], "cpu")
        self.assertEqual((self.pool.ledger.busy(self.cpu), self.pool.ledger.busy(self.gpu)), (1, 0))

    def test_stays_when_the_restore_fails(self):
        self.assertIs(self.go(self.mover(fail_on="restore")), self.cpu)
        self.assertEqual(self.pool.pins["a"]["backend"], "cpu")
        self.assertEqual((self.pool.ledger.busy(self.cpu), self.pool.ledger.busy(self.gpu)), (1, 0))

    def test_a_refused_restore_hands_the_generator_slot_back(self):
        """The slot was handed before the restore. Left held, the next carry
        into the generator finds no free slot and queues behind a turn that
        never took it."""
        self.assertIs(self.go(self.mover(fail_on="restore")), self.cpu)
        self.assertEqual(self.pool.ledger.free_to_generate(self.gpu), [0])
        self.assertEqual((self.pool.ledger.busy(self.cpu), self.pool.ledger.busy(self.gpu)), (1, 0))

    def test_ensure_parked_throwing_hands_the_slot_and_the_count_back(self):
        """The save before the restore can throw too. Discharged nowhere, the
        generator keeps a slot no turn holds: busy climbs and the next carry
        is refused where it should queue."""
        def explode(*args, **kwargs):
            raise RuntimeError("the disk is gone")

        self.pool.copies.parks.ensure_parked = explode
        self.assertIs(self.go(self.mover()), self.cpu)
        self.assertEqual(self.pool.ledger.busy(self.gpu), 0)
        self.assertEqual(self.pool.ledger.free_to_generate(self.gpu), [0])
        self.assertEqual(self.pool.ledger.busy(self.cpu), 1)

    def test_a_failed_save_leaves_nothing_behind(self):
        """And leaves the reader holding it. A save the backend refused says
        nothing about the slot: the cache is still sitting in it."""
        self.assertIs(self.go(self.mover(fail_on="save")), self.cpu)
        self.assertEqual(self.removed, ["a.park"], "the half-written file")
        self.assertIsNone(self.pool.pins["a"]["parked"])
        self.assertEqual(self.pool.pins["a"]["slot"], 0,
                         "it forgot a cache that never moved")
        self.assertEqual((self.pool.ledger.busy(self.cpu), self.pool.ledger.busy(self.gpu)), (1, 0))

    def test_it_shows_up_in_the_dashboard_feed(self):
        self.go(self.mover())
        self.assertEqual(self.pool.dashboard.files[0]["did"], "moved")

    def test_a_generator_that_also_reads_takes_the_turn(self):
        """Read on a cpu, generated on the gpu, though the gpu reads too."""
        self.gpu["prefill"] = True
        self.assertIs(self.go(self.mover()), self.gpu)
        self.assertEqual(self.pool.pins["a"]["backend"], "gpu")

    def test_a_turn_read_on_the_generator_stays_there(self):
        self.gpu["prefill"] = True
        self.pool.ledger.release(self.cpu, self.pool.pins["a"])
        self.pool.pins["a"] = pin("gpu", slot=0)
        self.pool.ledger.claim_read(self.gpu, 0, self.pool.pins["a"])
        post = linked(self.pool, self.mover())
        lease = ReaderLease(self.pool, self.gpu, "a")
        self.assertIs(self.pool.generate_queue.hand_off("a", lease, 1000), self.gpu)
        self.assertEqual(post.calls, [])

    def test_the_cache_the_generator_holds_is_parked_before_the_restore(self):
        """The restore writes over the generator's slot. Whatever another
        conversation left there is copied out first, as it is before a read
        lands on a backend. A generator that also reads keeps no copy after
        its turns, so without this the next turn of that conversation read
        its whole prompt again."""
        self.pool.pins["b"] = pin("gpu", slot=0)
        post = linked(self.pool, self.mover())
        self.assertIs(self.go(post), self.gpu)
        on_gpu = [(op, name) for op, be, *rest in post.calls if be == "gpu"
                  for name in rest[1:2]]
        self.assertEqual(on_gpu, [("save", "b.park"), ("restore", "a.park")])
        self.assertEqual(self.pool.pins["b"]["parked"], "b.park")
        self.assertIsNone(self.pool.pins["b"]["slot"])
