"""Who waits, for what, and one turn of a conversation at a time."""
import threading
import time
import unittest

import router
from router.testing import SANDBOX, make_pool, conversation


class WhoIsWaiting(unittest.TestCase):
    """The dashboard lists each waiter with what it waits for."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "gpu", "url": "http://gpu"},
             {"name": "cpu", "url": "http://cpu"}], watch=False)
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
        other = make_pool([{"name": "b", "url": "http://b"}], watch=False)
        first = self.pool.waiting.begin("abc", 500)
        second = other.waiting.begin("abc", 500)
        third = self.pool.waiting.begin("abc", 500)
        self.assertLess(first.number, second.number)
        self.assertLess(second.number, third.number)

    def test_a_waiter_names_its_turn(self):
        ticket = self.pool.waiting.begin("abcdefghij", 500)
        self.assertEqual(self.pool.status()["waiting_detail"][0]["turn"],
                         ticket.number)

    def test_a_new_conversation_wants_a_reader(self):
        self.pool.waiting.begin("abcdefghij", 500)
        row = self.pool.status()["waiting_detail"][0]
        self.assertEqual((row["conv"], row["tokens"], row["waiting_on"]), ("abcdefgh", 500, "prefill"))
        self.assertGreaterEqual(row["waited"], 0)

    def test_a_conversation_with_a_record_wants_any_reader(self):
        """It waits for a free slot, not for the backend it last ran on."""
        self.pool.conversations.add("abc", conversation("cpu"))
        self.pool.waiting.begin("abc", 500)
        row = self.pool.status()["waiting_detail"][0]
        self.assertEqual(row["waiting_on"], "prefill")
        self.assertNotIn("backend", row)

    def test_too_big_for_any_reader(self):
        self.pool.waiting.begin("abc", 5000)
        self.assertEqual(self.pool.status()["waiting_detail"][0]["waiting_on"], "big")

    def reason(self, tokens=500):
        self.pool.waiting.begin("abc", tokens)
        return self.pool.status()["waiting_detail"][0]["waiting_on"]

    def test_with_every_backend_down_it_waits_for_one_to_come_up(self):
        for be in self.pool.backends:
            be["up"] = False
        self.assertEqual(self.reason(), "down")

    def test_with_every_backend_down_a_big_turn_is_down_too(self):
        for be in self.pool.backends:
            be["up"] = False
        self.assertEqual(self.reason(5000), "down")

    def test_with_every_backend_draining_it_waits_for_one_to_come_back(self):
        for be in self.pool.backends:
            be["draining"] = True
        self.assertEqual(self.reason(), "down")

    def test_a_turn_that_only_a_draining_backend_holds_waits_for_it(self):
        """It is not too big: it waits for that backend to come back."""
        gpu, cpu = self.pool.backends
        gpu.update(n_ctx=8000, draining=True)
        self.assertEqual(self.reason(5000), "down")

    def test_a_turn_too_big_for_every_backend_is_big(self):
        gpu, _ = self.pool.backends
        gpu.update(draining=True)
        self.assertEqual(self.reason(5000), "big")


class OneTurnAtATime(unittest.TestCase):
    """A conversation is one record, one slot and one copy, so one turn at a time.

    Two turns of it at once each moved the same three. The second took a
    reader, cleared the slot the first was reading in, and wrote its own
    state over the first one's copy under the same name."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "cpu", "url": "http://cpu"}], watch=False)
        for be in self.pool.backends:
            be["up"] = True
            be["n_ctx"] = 1000

    def claim(self, conv, alive=None):
        """Claim in a thread, and say when it got in. Returns (thread, got)."""
        got = threading.Event()
        turn = self.pool.waiting.begin(conv, 500)

        def run():
            if turn.claim(alive):
                got.set()

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread, got, turn

    def test_the_second_turn_waits_for_the_first(self):
        first = self.pool.waiting.begin("abc", 500)
        self.assertTrue(first.claim())
        _, got, _ = self.claim("abc")
        self.assertFalse(got.wait(2))
        first.release()
        self.assertTrue(got.wait(5))

    def test_another_conversation_is_not_held_up(self):
        first = self.pool.waiting.begin("abc", 500)
        first.claim()
        _, got, _ = self.claim("xyz")
        self.assertTrue(got.wait(5))

    def test_a_request_with_no_conversation_is_never_held(self):
        self.assertTrue(self.pool.waiting.begin(None, 500).claim())
        self.assertTrue(self.pool.waiting.begin(None, 500).claim())
        self.assertEqual(self.pool.waiting.turns, {})

    def test_a_client_that_leaves_stops_waiting_and_holds_nothing(self):
        first = self.pool.waiting.begin("abc", 500)
        first.claim()
        here = [True]
        thread, got, second = self.claim("abc", lambda: here[0])
        here[0] = False
        thread.join(5)
        self.assertFalse(got.is_set())
        self.assertEqual(self.pool.waiting.turns.get("abc"), first)
        # It never held the conversation, so its ending must not free it.
        second.release()
        self.assertEqual(self.pool.waiting.turns.get("abc"), first)

    def test_finishing_lets_the_next_turn_hold_it(self):
        first = self.pool.waiting.begin("abc", 500)
        first.claim()
        first.release()
        self.assertEqual(self.pool.waiting.turns, {})
        second = self.pool.waiting.begin("abc", 500)
        self.assertTrue(second.claim())
        self.assertEqual(self.pool.waiting.turns, {"abc": second})

    def test_the_waiter_says_it_waits_for_a_turn(self):
        first = self.pool.waiting.begin("abc", 500)
        first.claim()
        self.claim("abc")
        for _ in range(50):
            rows = self.pool.status()["waiting_detail"]
            if len(rows) == 2:
                break
            time.sleep(0.05)
        waiting_on = [row["waiting_on"] for row in rows]
        self.assertEqual(waiting_on, ["prefill", "turn"])

    def test_the_turn_ahead_keeps_its_place_on_the_flow_board(self):
        """A turn that waits for the turn ahead is queued behind it, and says
        why."""
        first = self.pool.waiting.begin("abc", 500)
        first.claim()
        self.pool.dashboard.note_stage(first, "generate", "cpu", 0)
        self.claim("abc")
        time.sleep(0.3)
        live = self.pool.dashboard.flow.report()["live"]
        self.assertEqual([(row["stage"], row["why"]) for row in live],
                         [("generate", None), ("queued", "turn")])


class ReadingIsAllowedToTakeAsLongAsTheRequest(unittest.TestCase):
    """The read pass is part of a request, not a step with its own budget.

    A read on this machine runs for 30 to 40 minutes. Giving it less than the
    request is allowed means it times out as a matter of course, on exactly
    the long conversations the router exists for."""

    def test_a_read_may_run_as_long_as_the_whole_request(self):
        self.assertGreaterEqual(SANDBOX.tuning.read_timeout, SANDBOX.tuning.forward_timeout)

    def test_a_queued_request_is_never_given_up_on(self):
        """A busy box makes a client wait, it does not refuse it. The wait ends
        when a slot frees or when the client leaves, and nothing else."""
        self.assertFalse(hasattr(router, "GIVE_UP"))
