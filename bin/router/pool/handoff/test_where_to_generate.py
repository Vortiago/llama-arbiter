"""Which backend a turn generates on."""
import unittest
from dataclasses import replace

import router
from router.pool.slots import ReaderLease
from router.testing import FakeLink, SANDBOX, in_flight, linked, make_pool, pin, with_link


def generates_on(pool, tokens, source, path=None):
    """The names of the generators a turn read on `source` may take a slot
    on now, or [] when it is answered where it was read."""
    with pool.cv:
        return [be["name"] for be in pool.generate_queue.generators(tokens, source, path)]


class WhereToGenerate(unittest.TestCase):
    """A turn moves to the best place to generate that will take it.

    `pref` is the operator's order of where to generate. A turn read on one
    backend moves to the first generator in that order, if it comes before
    the reader: the gpu decodes about five times faster than a socket of cpu,
    and a generation started on a cpu holds a slot that could be reading.
    Busy is a queue to join, not a reason to settle for a cpu.

    Whether the generator also reads does not matter. A gpu that reads every
    path is still where a turn read on a cpu should generate.

    The answers that are not the gpu are no answer at all: the gpu down,
    draining or too small for this prompt, or the turn already on it. Then
    the turn generates where its prompt was read."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "gpu", "url": "http://gpu", "pref": 0, "prefill": False, "generate": True},
             {"name": "cpu", "url": "http://cpu", "pref": 1, "prefill": True, "generate": True},
             {"name": "cpu0", "url": "http://cpu0", "pref": 2, "prefill": True, "generate": True},
             {"name": "cpu2", "url": "http://cpu2", "pref": 3, "prefill": True, "generate": True}],
            watch=False)
        self.gpu, self.cpu, self.cpu0, self.cpu2 = self.pool.backends
        for be in self.pool.backends:
            be.update(up=True, slots=1, n_ctx=150000)

    def fill(self, be):
        for slot in range(be["slots"]):
            self.pool.ledger.claim_read(be, slot)

    def test_the_gpu(self):
        self.assertEqual(generates_on(self.pool, 1000, self.cpu), ["gpu"])

    def test_the_gpu_even_when_every_cpu_is_idle_and_it_is_not(self):
        """Busy is a queue to join, not a reason to go elsewhere."""
        self.fill(self.gpu)
        self.assertEqual(generates_on(self.pool, 1000, self.cpu), ["gpu"])

    def test_never_a_cpu(self):
        for be in self.pool.backends:
            self.fill(be)
        self.assertEqual(generates_on(self.pool, 1000, self.cpu2), ["gpu"])

    def test_nothing_when_the_gpu_is_down(self):
        self.gpu["up"] = False
        self.assertEqual(generates_on(self.pool, 1000, self.cpu), [])

    def test_nothing_when_the_gpu_is_draining(self):
        self.gpu["draining"] = True
        self.assertEqual(generates_on(self.pool, 1000, self.cpu), [])

    def test_nothing_when_the_prompt_outgrew_the_gpu(self):
        self.gpu["n_ctx"] = 4096
        self.assertEqual(generates_on(self.pool, 100000, self.cpu), [])

    def test_a_generator_that_also_reads_is_still_the_place_to_generate(self):
        """The rule that kept chat on a cpu at 5-7 tokens/s: an instance
        that read as well was never a place to carry a turn to."""
        self.gpu["prefill"] = True
        self.assertEqual(generates_on(self.pool, 1000, self.cpu), ["gpu"])

    def test_a_generator_that_reads_some_paths_is_the_place_for_all(self):
        self.gpu["prefill"] = ["/v1/systemone"]
        self.assertEqual(generates_on(self.pool, 1000, self.cpu), ["gpu"])

    def test_nothing_when_the_turn_was_read_on_the_gpu(self):
        """It is already in the best place: no carry to make."""
        self.gpu["prefill"] = True
        self.assertEqual(generates_on(self.pool, 1000, self.gpu), [])

    def test_the_next_in_order_when_the_gpu_cannot_take_it(self):
        """pref is the order. With the gpu down, the next one in it."""
        self.gpu["up"] = False
        self.assertEqual(generates_on(self.pool, 1000, self.cpu2), ["cpu"])

    def test_nothing_from_a_peer_of_the_same_pref(self):
        """Equal pref says neither is a better place to generate, so a carry
        between them buys nothing. Give peers the same pref."""
        self.gpu["up"] = False
        for be in (self.cpu, self.cpu0, self.cpu2):
            be["pref"] = 1
        self.assertEqual(generates_on(self.pool, 1000, self.cpu2), [])

    def test_nothing_after_the_reader_in_the_order(self):
        """A generator the operator ranked below the reader is no better
        place to generate, even one that does nothing else."""
        self.gpu["pref"] = 5
        self.assertEqual(generates_on(self.pool, 1000, self.cpu), [])

    def test_any_generator_for_a_reader_that_may_not_generate(self):
        self.cpu["generate"] = False
        self.gpu["pref"] = 5
        self.assertEqual(generates_on(self.pool, 1000, self.cpu), ["cpu0"])

    def test_nothing_when_the_candidate_does_not_generate(self):
        """prefill off and generate off is refused at startup, but a backend
        that only prefills is not a place to carry a turn to."""
        self.gpu["generate"] = False
        self.assertEqual(generates_on(self.pool, 1000, self.cpu), [])


class AnInstanceThatDoesNotGenerate(unittest.TestCase):
    """`prefill: true, generate: false` reads for the pool and hands every
    turn on. It could not be said at all while one flag meant both."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "gen", "url": "http://gen", "pref": 0,
              "prefill": False, "generate": True},
             {"name": "pre", "url": "http://pre", "pref": 1,
              "prefill": True, "generate": False}], watch=False)
        self.gen, self.pre = self.pool.backends
        for be in self.pool.backends:
            be.update(up=True, slots=1, n_ctx=150000)

    def test_it_is_still_where_a_new_prompt_is_read(self):
        self.assertEqual(self.pool.readers.acquire("a", 1000).backend["name"], "pre")

    def test_it_waits_rather_than_generate_where_it_is_set_not_to(self):
        """The old fallback was "answering slowly beats not answering", which
        took the prefiller back. Where an operator said no, the turn waits:
        the read is parked on disk and the slot given back, so waiting costs
        nothing but time and the prefiller reads the next prompt meanwhile."""
        self.pool.pins["a"] = pin("pre", slot=0)
        self.pool.ledger.claim_read(self.pre, 0, "a")
        self.gen.update(up=False)          # no generator to carry it to
        gave_up = []
        # `alive` is what ends the wait, so answer False on the second ask.
        def alive(asked=[]):
            asked.append(1)
            gave_up.append(len(asked))
            return len(asked) < 2
        # The read is parked before the second ask, so the ending is the None
        # that says the source is already released - not the Gone of a turn
        # that still holds its reader.
        lease = ReaderLease(self.pool, self.pre, "a")
        self.assertIsNone(
            with_link(self.pool, FakeLink(written=200_000_000)).generate_queue.hand_off(
                "a", lease, 1000, alive=alive),
            "it generated on an instance set not to")
        self.assertTrue(gave_up, "it never waited at all")
        self.assertEqual(self.pool.ledger.busy(self.pre), 0,
                         "the reader was left holding")
        self.assertEqual(self.pool.pins["a"]["parked"], "a.park",
                         "the read was not kept while it waited")

    def test_it_refuses_rather_than_generate_where_it_is_set_not_to(self):
        """Nothing was carried, so there is no copy for a generator to take
        and no prompt left to save. The prompt is still not worth answering on
        an instance the operator said only reads: the turn fails, the caller's
        ending releases the slot, and the log says why."""
        self.pool.pins["a"] = pin("pre", slot=None)     # nothing to carry
        with self.assertRaises(router.Rejected):
            lease = ReaderLease(self.pool, self.pre, "a")
            with_link(self.pool, FakeLink()).generate_queue.hand_off("a", lease, 1000)


class TheHandoffCanBeTurnedOff(unittest.TestCase):
    """Carrying a conversation is only worth it if the target can use it.

    A restored slot is not usable on every backend, so the move can cost a
    multi gigabyte transfer and still be followed by a full re-read. Until
    that is understood the move can be switched off, and a conversation
    generates where its prompt was read."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "gpu0_0", "url": "http://gpu", "pref": 0, "prefill": False, "generate": True},
             {"name": "cpu1_0", "url": "http://cpu", "pref": 1, "prefill": True, "generate": True}],
            watch=False)
        self.gpu, self.cpu = self.pool.backends
        for be in self.pool.backends:
            be.update(up=True, slots=1, n_ctx=150000,
                      slots_detail=[{"id": 0, "busy": False, "phase": "idle"}])
        self.pool.pins["a"] = pin("cpu1_0", slot=0)
        in_flight(self.pool, "a")
        self.was = SANDBOX.tuning

    def tearDown(self):
        SANDBOX.tuning = self.was

    def test_it_stays_put_when_the_move_is_off(self):
        self.pool.tuning = replace(SANDBOX.tuning, handoff=False)
        post = linked(self.pool, FakeLink())
        lease = ReaderLease(self.pool, self.cpu, "a")
        self.assertIs(self.pool.generate_queue.hand_off("a", lease, 1000), self.cpu)
        self.assertEqual(post.calls, [], "it moved anyway")

    def test_it_moves_when_the_move_is_on(self):
        self.pool.tuning = replace(SANDBOX.tuning, handoff=True)

        post = linked(self.pool, FakeLink(written=200_000_000))
        lease = ReaderLease(self.pool, self.cpu, "a")
        self.assertIs(self.pool.generate_queue.hand_off("a", lease, 1000), self.gpu)

    def test_the_slot_it_moves_into_holds_nobody_else_after(self):
        """The restore overwrites the generator's slot. A claim left on it
        was copied again before later turns, with this cache inside."""
        self.pool.tuning = replace(SANDBOX.tuning, handoff=True)
        self.pool.pins["old"] = pin("gpu0_0", slot=0, parked="old.park")
        linked(self.pool, FakeLink(written=200_000_000))
        lease = ReaderLease(self.pool, self.cpu, "a")
        self.assertIs(self.pool.generate_queue.hand_off("a", lease, 1000), self.gpu)
        self.assertIsNone(self.pool.pins["old"]["slot"])
