"""Generators of the same rank are peers."""
import threading
import time
import unittest
from dataclasses import replace

import router
from router.pool.slots import ReaderLease
from router.testing import FakeLink, SANDBOX, linked, make_pool, pin


class RestoreHangs(FakeLink):
    """A link whose saves land but whose first restore waits inside the
    backend: the carry that called it has not recorded its slot yet."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.entered = threading.Event()
        self.go.clear()             # only the first restore waits below

    def save(self, be, slot, name, timeout=None):
        self.calls.append(("save", be["name"], slot, name))
        return {"id_slot": slot, "n_written": self.written}

    def restore(self, be, slot, name, timeout=None):
        first = not any(call[0] == "restore" for call in self.calls)
        self.calls.append(("restore", be["name"], slot, name))
        if first:
            self.entered.set()
            self.go.wait(10.0)
        return {"id_slot": slot, "n_written": self.written}


class TwoCarriedTurnsNeverShareASlot(unittest.TestCase):
    """The generate side chooses a slot too, and it read only the poll, which
    is two seconds old. Two turns carried inside one window were told the same
    slot, and the second restore landed on the first turn's cache: that
    conversation then read its whole prompt again."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "cpu", "url": "http://cpu", "pref": 0, "generate": False},
             {"name": "gpu", "url": "http://gpu", "pref": 1, "prefill": False}],
            link=FakeLink(written=1 << 30), watch=False)
        self.cpu, self.gpu = self.pool.backends
        self.cpu.update(up=True, n_ctx=150000, slots=2)
        # The poll says both are idle, because it is two seconds old.
        self.gpu.update(up=True, n_ctx=150000, slots=2,
                        slots_detail=[{"id": 0, "busy": False},
                                      {"id": 1, "busy": False}])

    def carried(self, conv):
        lease = self.pool.slots.take(self.cpu, conv, tokens=10)
        self.pool.slots.note_slot(conv, 0)
        self.assertIs(self.pool.generate_queue.hand_off(conv, lease, 10), self.gpu)
        return self.pool.pins[conv]["slot"]

    def test_each_is_given_a_slot_of_its_own(self):
        self.assertNotEqual(self.carried("first"), self.carried("second"))

    def test_a_second_carry_does_not_take_the_slot_the_last_was_handed(self):
        """The first carry is inside its restore, so it holds no read claim yet.
        Without a per-backend `handed`, the second is told the same slot and
        its restore overwrites the first's cache."""
        post = RestoreHangs(written=1 << 30)
        self.pool.link = post
        first = threading.Thread(target=self.carried, args=("first",),
                                 daemon=True)
        first.start()
        self.assertTrue(post.entered.wait(5.0), "the first restore never began")
        second = self.carried("second")
        post.go.set()
        first.join(10.0)
        self.assertEqual(second, 1)
        self.assertEqual(self.pool.pins["first"]["slot"], 0)
        self.assertNotEqual(self.pool.pins["first"]["slot"], second)


class SeveralGenerators(unittest.TestCase):
    """Generators of the same pref are peers, each with one slot. A turn
    read on a reader takes whichever peer is free, and turns that wait for
    one share one queue, first come, first served. On a cpu-only machine two
    one-slot processes write more at once than one process with two slots."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "gen0", "url": "http://gen0", "pref": 0,
              "prefill": False, "generate": True},
             {"name": "gen1", "url": "http://gen1", "pref": 0,
              "prefill": False, "generate": True},
             {"name": "cpu", "url": "http://cpu", "pref": 1,
              "prefill": True, "generate": False}],
            tuning=replace(SANDBOX.tuning, handoff=True), watch=False)
        self.gen0, self.gen1, self.cpu = self.pool.backends
        for be in self.pool.backends:
            be.update(up=True, slots=1, n_ctx=150000)
        self.cpu["slots"] = 2
        self.link = linked(self.pool, FakeLink(written=200_000_000))
        self.gone = set()
        self.got = {}
        self.leases = {}
        self.threads = []

    def tearDown(self):
        self.gone.update(self.got.keys() | {"a", "b"})
        with self.pool.cv:
            self.pool.cv.notify_all()
        for thread in self.threads:
            thread.join(10)

    def reading(self, conv, slot):
        """A turn that has read its prompt in this cpu slot."""
        self.pool.pins[conv] = pin("cpu", slot=slot)
        self.pool.waiting.turns[conv] = conv
        self.pool.ledger.claim_read(self.cpu, slot, conv)
        self.leases[conv] = ReaderLease(self.pool, self.cpu, conv, slot)

    def queued(self):
        """The places in the generate queue: those that wait, and those that
        hold a slot and restore into it."""
        with self.pool.cv:
            return len(self.pool.generate_queue.places)

    def carry(self, conv, slot=0, alive=None):
        """hand_off on a thread. Returns once the turn has its place in the
        generate queue, or has its answer. A turn that claims a slot at once
        never counts as waiting, so the count of waiting turns can miss it."""
        self.reading(conv, slot)
        alive = alive or (lambda: conv not in self.gone)

        def run():
            try:
                self.got[conv] = self.pool.generate_queue.hand_off(
                    conv, self.leases[conv], 1000, alive=alive)
            except Exception as err:
                self.got[conv] = err
        thread = threading.Thread(target=run, daemon=True)
        self.threads.append(thread)
        before = self.queued()
        thread.start()
        for _ in range(300):
            if conv in self.got or self.queued() > before:
                return thread
            time.sleep(0.01)
        self.fail(f"{conv} never began to wait")

    def first_claim(self):
        """The generator a carried turn from the cpu claims a slot on."""
        with self.pool.cv:
            place = self.pool.generate_queue._join(1000, self.cpu)
            got = self.pool.generate_queue.claim_generator(
                place, ReaderLease(self.pool, self.cpu, None))
            self.pool.generate_queue._leave(place)
        return got and got[0]

    def hold(self, *generators):
        """Another reply runs on each of these."""
        for be in generators:
            self.pool.ledger.claim_read(be, 0)

    def free(self, be, tell=True):
        with self.pool.cv:
            self.pool.ledger.release(be)    # the other reply ends
            if tell:
                self.pool.cv.notify_all()

    def test_a_busy_generator_sends_the_turn_to_its_free_peer(self):
        self.hold(self.gen0)
        self.assertIs(self.first_claim(), self.gen1)

    def test_the_turn_is_carried_to_the_free_peer(self):
        self.hold(self.gen0)
        self.carry("a").join(10)
        self.assertIs(self.got["a"], self.gen1)
        self.assertEqual(self.pool.pins["a"]["backend"], "gen1")

    def test_a_waiting_turn_takes_the_first_generator_that_frees(self):
        self.hold(self.gen0, self.gen1)
        waiting = self.carry("a")
        self.free(self.gen1)
        waiting.join(10)
        self.assertIs(self.got["a"], self.gen1)

    def test_turns_waiting_on_both_are_counted_once(self):
        self.hold(self.gen0, self.gen1)
        self.carry("a")
        self.carry("b", slot=1)
        self.assertEqual(self.pool.status()["waiting_to_generate"], 2)

    def test_a_peer_with_nothing_to_save_comes_first(self):
        """The read is parked and restored whichever peer takes it, so a
        move between peers costs nothing more. A peer whose slot holds
        another conversation's cache with no copy costs a save first."""
        self.pool.pins["other"] = pin("gen0", slot=0)
        self.assertIs(self.first_claim(), self.gen1)

    def test_between_equal_peers_the_table_order(self):
        self.assertIs(self.first_claim(), self.gen0)

    def restores_while_the_first_hangs(self):
        """Carry a, whose restore hangs in the backend, then b. The
        generators b may restore on, while a's restore still hangs."""
        link = linked(self.pool, RestoreHangs(written=200_000_000))
        self.addCleanup(link.go.set)
        self.carry("a")
        self.assertTrue(link.entered.wait(5), "a never began its restore")
        self.carry("b", slot=1)
        for _ in range(200):
            later = [call[1:3] for call in link.calls
                     if call[0] == "restore"][1:]
            if later:
                return later
            time.sleep(0.01)
        return []

    def test_a_turn_restoring_on_one_peer_does_not_hold_back_the_other(self):
        self.assertEqual(self.restores_while_the_first_hangs(), [("gen1", 0)])

    def test_a_turn_restoring_does_not_hold_back_a_second_slot(self):
        """One generator with two slots, the layout before gen1 exists."""
        self.gen0["slots"] = 2
        self.gen1["up"] = False
        self.assertEqual(self.restores_while_the_first_hangs(), [("gen0", 1)])

    def refusing(self, *names):
        """A link whose restores fail on the backends named. A crashed
        generator stays up until two polls miss it."""
        link = linked(self.pool, FakeLink(written=200_000_000))
        restore = link.restore

        def refuse_there(be, slot, file, timeout=None):
            if be["name"] in names:
                link.calls.append(("restore", be["name"], slot, file))
                raise OSError("backend said no")
            return restore(be, slot, file, timeout)

        link.restore = refuse_there
        return link

    def test_a_restore_refused_on_one_peer_is_carried_to_the_other(self):
        self.refusing("gen0")
        self.carry("a").join(10)
        self.assertIs(self.got["a"], self.gen1)
        self.assertEqual(self.pool.pins["a"]["backend"], "gen1")
        self.assertEqual(self.pool.ledger.busy(self.gen0), 0)
        self.assertEqual(self.pool.ledger.free_to_generate(self.gen0), [0])

    def test_a_peer_that_refused_a_restore_is_tried_last(self):
        """Tried first, it would cost every carried turn a failed restore
        until a poll found it down."""
        link = self.refusing("gen0")
        self.carry("a").join(10)
        self.leases["a"].release()               # a's reply is written
        self.carry("b", slot=1).join(10)
        self.assertIs(self.got["b"], self.gen1)
        self.assertEqual([call[1] for call in link.calls
                          if call[0] == "restore"], ["gen0", "gen1", "gen1"])

    def wait_for_refusals(self, link, times):
        """Until `times` restores were refused and as many turns wait
        again."""
        for _ in range(500):
            restores = [call for call in link.calls if call[0] == "restore"]
            if (len(restores) >= times and self.pool.status()[
                    "waiting_to_generate"] == times):
                return
            time.sleep(0.01)
        self.fail("the restores were never refused")

    def test_a_refused_turn_waits_from_its_place_in_the_queue(self):
        link = self.refusing("gen0")
        self.hold(self.gen1)               # another reply runs
        first = self.carry("a")
        self.wait_for_refusals(link, 1)
        self.carry("b", slot=1)
        self.wait_for_refusals(link, 2)
        self.free(self.gen1)
        first.join(5)
        self.assertIs(self.got.get("a"), self.gen1)
        self.assertNotIn("b", self.got, "the later turn passed the first")

    def test_a_refused_turn_waits_again_holding_no_reader_slot(self):
        """gen0 was free right after the save, so the reader kept its slot
        for the restore. gen0 refused it and gen1 is busy: the wait again
        can run to generate_patience, and the reader may not answer."""
        link = self.refusing("gen0")
        self.hold(self.gen1)               # another reply runs
        self.carry("a")
        self.wait_for_refusals(link, 1)
        self.assertFalse(self.pool.ledger.in_flight("a"))
        self.assertEqual(self.pool.ledger.pick_slot(self.cpu, "x"), 0,
                         "another turn cannot read in the reader's slot")

    def test_a_refused_turn_no_longer_counts_against_the_refuser(self):
        """It will not take gen0 again, so it must not keep reads off it."""
        link = self.refusing("gen0")
        self.hold(self.gen1)               # another reply runs
        self.carry("a")
        self.wait_for_refusals(link, 1)
        self.assertEqual((self.pool.generate_queue.waits["gen0"],
                          self.pool.generate_queue.waits["gen1"]), (0, 1))

    def test_a_copy_every_peer_refuses_marks_none_of_them(self):
        """The fault is in the copy, not in the generators."""
        self.refusing("gen0", "gen1")
        self.carry("a").join(10)
        self.assertIsInstance(self.got["a"], router.Rejected)
        self.assertFalse(self.pool.generate_queue._refused_lately(self.gen0))
        self.assertFalse(self.pool.generate_queue._refused_lately(self.gen1))

    def test_a_refusal_the_peer_then_takes_marks_the_refuser(self):
        self.refusing("gen0")
        self.carry("a").join(10)
        self.assertIs(self.got["a"], self.gen1)
        self.assertTrue(self.pool.generate_queue._refused_lately(self.gen0))
        self.assertFalse(self.pool.generate_queue._refused_lately(self.gen1))

    def test_the_mark_lapses_once_the_polls_could_see_a_crash(self):
        self.refusing("gen0")
        self.carry("a").join(10)
        self.leases["a"].release()               # a's reply is written
        self.gen0["refused_at"] -= self.pool.generate_queue._refusal_lapse() + 1
        self.assertFalse(self.pool.generate_queue._refused_lately(self.gen0))
        self.assertIs(self.first_claim(), self.gen0)

    def test_a_reader_that_may_answer_stops_waiting_on_refusers_only(self):
        """gen0 refused the turn and gen1 went down during the wait. gen0
        is up but will not be tried again, so the reader answers."""
        self.cpu["generate"] = True
        link = self.refusing("gen0")
        self.hold(self.gen1)               # another reply runs
        waiting = self.carry("a")
        self.wait_for_refusals(link, 1)
        with self.pool.cv:
            self.gen1["up"] = False
            self.pool.cv.notify_all()
        waiting.join(5)
        self.assertIs(self.got.get("a"), self.cpu)

    def test_a_lone_generator_that_refuses_still_fails_the_turn(self):
        self.gen1["up"] = False
        self.refusing("gen0")
        self.carry("a").join(10)
        self.assertIsInstance(self.got["a"], router.Rejected)

    def test_the_queue_keeps_its_order_when_a_generator_drains(self):
        """A drain or a restart of one peer must not send the turns waiting
        for it to the back of the queue."""
        self.hold(self.gen0, self.gen1)

        def slow_to_notice():
            if self.gen0.get("draining"):
                time.sleep(0.5)            # b arrives meanwhile
            return "a" not in self.gone

        first = self.carry("a", alive=slow_to_notice)
        with self.pool.cv:
            self.gen0["draining"] = True   # and nobody told yet
            self.pool.cv.notify_all()
        self.carry("b", slot=1)
        self.free(self.gen1)
        first.join(5)
        self.assertIs(self.got.get("a"), self.gen1)
        self.assertNotIn("b", self.got, "the later turn passed the first")
