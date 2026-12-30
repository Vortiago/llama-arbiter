"""Who waits, for what, and one turn of a conversation at a time."""
import threading
import time
import unittest

import router
from router.pool.slots import ReaderLease
from router.testing import SANDBOX, make_pool, pin


class WhoIsWaiting(unittest.TestCase):
    """The dashboard lists each waiter with what it waits for."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "gpu", "url": "http://gpu", "pref": 0, "prefill": False, "generate": True},
             {"name": "cpu", "url": "http://cpu", "pref": 1}], watch=False)
        for be in self.pool.backends:
            be["up"] = True
            be["n_ctx"] = 1000

    def test_a_ticket_counts_until_it_ends(self):
        ticket = self.pool.waiting.begin("abcdefghij", 500)
        self.assertEqual(self.pool.status()["waiting"], 1)
        self.assertEqual(len(self.pool.waiting.waiters), 1)
        self.pool.waiting.end(ticket)
        self.assertEqual(self.pool.status()["waiting"], 0)
        self.assertEqual(self.pool.status()["waiting_detail"], [])

    def test_a_ticket_is_the_turns_number_for_the_whole_router(self):
        """The dashboard joins the parts of a turn by this number. Two
        models are two pools, so a count of each pool's own would repeat."""
        other = make_pool([{"name": "b", "url": "http://b", "pref": 0}], watch=False)
        first = self.pool.waiting.begin("abc", 500)
        second = other.waiting.begin("abc", 500)
        third = self.pool.waiting.begin("abc", 500)
        self.assertLess(first, second)
        self.assertLess(second, third)

    def test_a_waiter_names_its_turn(self):
        ticket = self.pool.waiting.begin("abcdefghij", 500)
        self.assertEqual(self.pool.status()["waiting_detail"][0]["turn"], ticket)

    def test_a_new_conversation_wants_a_reader(self):
        self.pool.waiting.begin("abcdefghij", 500)
        row = self.pool.status()["waiting_detail"][0]
        self.assertEqual((row["conv"], row["tokens"], row["waiting_on"]), ("abcdefgh", 500, "prefill"))
        self.assertGreaterEqual(row["waited"], 0)

    def test_a_pinned_conversation_wants_its_backend(self):
        self.pool.pins["abc"] = pin("cpu")
        self.pool.waiting.begin("abc", 500)
        row = self.pool.status()["waiting_detail"][0]
        self.assertEqual((row["waiting_on"], row["backend"]), ("pinned", "cpu"))

    def test_turns_queued_for_the_gpu_are_counted(self):
        """They hold no backend while they wait, so nothing else counts them.

        A reader is handed back before the wait, which is the point, and the
        cost is that a turn waiting to generate is invisible: it is in no
        slot, in no queue, and pinned to nothing."""
        self.assertEqual(self.pool.status()["waiting_to_generate"], 0)
        gpu = self.pool.backends[0]
        self.pool.ledger.claim_read(gpu, 0)
        gpu.update(slots=1,
                   slots_detail=[{"id": 0, "busy": True, "phase": "generating"}])
        seen = []
        started = threading.Event()

        def queue_for_it():
            with self.pool.cv:
                place = self.pool.generate_queue._join(
                    500, self.pool.backends[1])
            started.set()
            try:
                self.pool.generate_queue.wait_to_generate(
                    place, ReaderLease(self.pool, self.pool.backends[1], None),
                    lambda: not len(seen))
            finally:
                with self.pool.cv:
                    self.pool.generate_queue._leave(place)

        hand = threading.Thread(target=queue_for_it, daemon=True)
        hand.start()
        started.wait(5)
        for _ in range(200):
            if self.pool.status()["waiting_to_generate"] == 1:
                break
            time.sleep(0.01)
        self.assertEqual(self.pool.status()["waiting_to_generate"], 1)

        seen.append("the client left")     # ends the wait
        hand.join(5)
        self.assertEqual(self.pool.status()["waiting_to_generate"], 0,
                         "the count outlived the wait")

    def test_a_pin_on_a_backend_that_does_not_read_is_not_waited_for(self):
        """Every turn ends on the gpu, so every conversation is pinned there.

        acquire gives up a pin like that at once and takes the first reader
        free, so naming the gpu here reads as the gpu holding the box up while
        it sits idle. What this waits for is a reader."""
        self.pool.pins["abc"] = pin("gpu")
        self.pool.waiting.begin("abc", 500)
        row = self.pool.status()["waiting_detail"][0]
        self.assertEqual((row["waiting_on"], row["backend"]), ("prefill", None))

    def test_too_big_for_any_reader(self):
        self.pool.waiting.begin("abc", 5000)
        self.assertEqual(self.pool.status()["waiting_detail"][0]["waiting_on"], "big")

    def test_status_says_what_each_backend_may_do(self):
        """The raw setting, not "generates anything": a list names the paths
        a backend may serve, and a cpu that answers only /v1/systemone must
        not read as one that answers every path."""
        pool = make_pool(
            [{"name": "gpu", "url": "http://gpu", "pref": 0,
              "prefill": False, "generate": True},
             {"name": "cpu", "url": "http://cpu", "pref": 1,
              "generate": [router.SYSTEMONE]}], watch=False)
        can = {b["name"]: (b["prefill"], b["generate"])
               for b in pool.status()["backends"]}
        self.assertEqual(can, {"gpu": (False, True),
                               "cpu": (True, [router.SYSTEMONE])})


class OneTurnAtATime(unittest.TestCase):
    """A conversation is one pin, one slot and one copy, so one turn at a time.

    Two turns of it at once each moved the same three. The second took a
    reader, cleared the slot the first was reading in, and wrote its own
    state over the first one's copy under the same name. The first then
    carried that copy to the gpu and read its whole prompt again."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "cpu", "url": "http://cpu", "pref": 0}], watch=False)
        for be in self.pool.backends:
            be["up"] = True
            be["n_ctx"] = 1000

    def claim(self, conv, alive=None):
        """Claim in a thread, and say when it got in. Returns (thread, got)."""
        got = threading.Event()
        ticket = self.pool.waiting.begin(conv, 500)

        def run():
            if self.pool.waiting.claim_turn(conv, ticket, alive):
                got.set()

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread, got, ticket

    def test_the_second_turn_waits_for_the_first(self):
        first = self.pool.waiting.begin("abc", 500)
        self.assertTrue(self.pool.waiting.claim_turn("abc", first))
        _, got, _ = self.claim("abc")
        self.assertFalse(got.wait(2))
        self.pool.waiting.finish_turn("abc", first)
        self.assertTrue(got.wait(5))

    def test_another_conversation_is_not_held_up(self):
        first = self.pool.waiting.begin("abc", 500)
        self.pool.waiting.claim_turn("abc", first)
        _, got, _ = self.claim("xyz")
        self.assertTrue(got.wait(5))

    def test_a_request_with_no_conversation_is_never_held(self):
        self.assertTrue(self.pool.waiting.claim_turn(None, 1))
        self.assertTrue(self.pool.waiting.claim_turn(None, 2))
        self.assertEqual(self.pool.waiting.turns, {})

    def test_a_client_that_leaves_stops_waiting_and_holds_nothing(self):
        first = self.pool.waiting.begin("abc", 500)
        self.pool.waiting.claim_turn("abc", first)
        here = [True]
        thread, got, second = self.claim("abc", lambda: here[0])
        here[0] = False
        thread.join(5)
        self.assertFalse(got.is_set())
        self.assertEqual(self.pool.waiting.turns.get("abc"), first)
        # It never held the conversation, so its ending must not free it.
        self.pool.waiting.finish_turn("abc", second)
        self.assertEqual(self.pool.waiting.turns.get("abc"), first)

    def test_finishing_lets_the_next_turn_hold_it(self):
        first = self.pool.waiting.begin("abc", 500)
        self.pool.waiting.claim_turn("abc", first)
        self.pool.waiting.finish_turn("abc", first)
        self.assertEqual(self.pool.waiting.turns, {})
        second = self.pool.waiting.begin("abc", 500)
        self.assertTrue(self.pool.waiting.claim_turn("abc", second))
        self.assertEqual(self.pool.waiting.turns, {"abc": second})

    def test_the_waiter_says_it_waits_for_a_turn(self):
        first = self.pool.waiting.begin("abc", 500)
        self.pool.waiting.claim_turn("abc", first)
        self.claim("abc")
        for _ in range(50):
            rows = self.pool.status()["waiting_detail"]
            if len(rows) == 2:
                break
            time.sleep(0.05)
        waiting_on = [row["waiting_on"] for row in rows]
        self.assertEqual(waiting_on, ["prefill", "turn"])

    def test_the_turn_ahead_keeps_its_place_on_the_flow_board(self):
        """Both turns are one conversation, and the board has one row for it."""
        first = self.pool.waiting.begin("abc", 500)
        self.pool.waiting.claim_turn("abc", first)
        self.pool.dashboard.note_stage("abc", "generate", "cpu", 0)
        self.claim("abc")
        time.sleep(0.3)
        live = self.pool.dashboard.flow.report()["live"]
        self.assertEqual([row["stage"] for row in live], ["generate"])


class ReadingIsAllowedToTakeAsLongAsTheRequest(unittest.TestCase):
    """The read pass is part of a request, not a step with its own budget.

    A read on this machine runs for 30 to 40 minutes. Giving it less than the
    request is allowed means it times out as a matter of course, and the
    handoff quietly degrades to generating where the prompt was read, on
    exactly the long conversations it exists for."""

    def test_a_read_may_run_as_long_as_the_whole_request(self):
        self.assertGreaterEqual(SANDBOX.tuning.read_timeout, SANDBOX.tuning.forward_timeout)

    def test_a_queued_request_is_never_given_up_on(self):
        """A busy box makes a client wait, it does not refuse it. The wait ends
        when a slot frees or when the client leaves, and nothing else."""
        self.assertFalse(hasattr(router, "GIVE_UP"))
