"""Models that take turns on one card (router/card.py): which request waits,
when the swap runs, and what a failed swap answers.

Threads drive the Card with a swap that records its calls. The router cases
are in test_card_router.py.
"""
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bin"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from unittest import mock

import router.card
from router.card import Card, ClientGone, SwapFailed
from test_end_to_end import wait_for

MODELS = ["alpha", "beta"]


class Recorder:
    """An event log that keeps what it is given."""

    def __init__(self):
        self.rows = []

    def write(self, event, **fields):
        self.rows.append(dict({k: v for k, v in fields.items() if v is not None},
                              event=event))

    def flush(self):
        pass


class Scheduler(unittest.TestCase):
    card_time = 30.0

    def setUp(self):
        self.swaps = []
        self.events = Recorder()
        self.card = Card(MODELS, loaded="alpha", swap=self.swap,
                         card_time=self.card_time, events=self.events)

    def swap(self, old, new):
        self.swaps.append((old, new))
        time.sleep(0.05)

    def work(self, want, hold=None):
        """One request for `want` on a thread: enter, wait for `hold`, leave.
        out["result"] is (error, the model it ran on)."""
        out = {}

        def run():
            try:
                model = self.card.enter(want)
            except SwapFailed as err:
                out["result"] = (str(err), None)
                return
            out["result"] = (None, model)
            if hold:
                hold.wait(10)
            self.card.leave()

        t = threading.Thread(target=run, daemon=True)
        t.start()
        return t, out

    def busy(self):
        """A request that holds the loaded model until the event is set."""
        hold = threading.Event()
        t, _ = self.work("alpha", hold)
        self.assertTrue(wait_for(lambda: self.card.running == 1))
        return hold, t

    def test_no_model_named_runs_on_the_loaded_one(self):
        t, out = self.work(None)
        t.join(5)
        self.assertEqual(out["result"], (None, "alpha"))
        self.assertEqual(self.swaps, [])

    def test_an_unknown_model_is_refused_at_once(self):
        with self.assertRaises(ValueError):
            self.card.enter("gamma")

    def test_a_swap_waits_for_running_work_on_the_loaded_model(self):
        hold, slow = self.busy()
        other, out = self.work("beta")
        self.assertTrue(wait_for(lambda: self.card.status()["waiting"]["beta"] == 1))
        time.sleep(0.1)
        self.assertEqual(self.swaps, [], "no swap while the loaded model works")
        hold.set()
        slow.join(5)
        other.join(5)
        self.assertEqual(out["result"], (None, "beta"))
        self.assertEqual(self.swaps, [("alpha", "beta")])

    def test_one_swap_serves_every_waiting_request_of_a_model(self):
        hold, slow = self.busy()
        others = [self.work("beta") for _ in range(3)]
        self.assertTrue(wait_for(lambda: self.card.status()["waiting"]["beta"] == 3))
        hold.set()
        for t, out in others:
            t.join(5)
            self.assertEqual(out["result"], (None, "beta"))
        self.assertEqual(self.swaps, [("alpha", "beta")])

    def test_status_names_the_loaded_model_and_the_queues(self):
        hold, slow = self.busy()
        self.work("beta")
        self.assertTrue(wait_for(lambda: self.card.status()["waiting"]["beta"] == 1))
        s = self.card.status()
        self.assertEqual((s["models"], s["loaded"], s["swap_to"]), (MODELS, "alpha", None))
        self.assertEqual(s["waiting"], {"alpha": 0, "beta": 1})
        self.assertGreaterEqual(s["oldest_wait"]["beta"], 0)
        hold.set()

    def test_status_says_what_comes_next_and_when(self):
        """The dashboard's queue: which model swaps in next, and how long
        until the loaded one closes to new work for it."""
        s = self.card.status()
        self.assertEqual((s["next"], s["closes_in"], s["running"], s["card_time"]),
                         (None, None, 0, self.card_time))
        hold, slow = self.busy()
        self.work("beta")
        self.assertTrue(wait_for(lambda: self.card.status()["waiting"]["beta"] == 1))
        s = self.card.status()
        self.assertEqual((s["next"], s["running"]), ("beta", 1))
        self.assertGreater(s["closes_in"], 0)
        self.assertLessEqual(s["closes_in"], self.card_time)
        hold.set()

    def test_status_says_when_a_swap_began(self):
        """The dashboard shows a swap's progress against the usual time."""
        self.assertIsNone(self.card.status()["swap_since"])
        seen = []
        self.card.swap = lambda old, new: seen.append(self.card.status()["swap_since"])
        t, _ = self.work("beta")
        t.join(5)
        self.assertAlmostEqual(seen[0], time.time(), delta=5)
        self.assertIsNone(self.card.status()["swap_since"])

    def test_a_swap_is_an_event_with_its_waiters(self):
        t, _ = self.work("beta")
        t.join(5)
        swap = [r for r in self.events.rows if r["event"] == "swap"][-1]
        self.assertEqual((swap["from"], swap["to"], swap["ok"], swap["waiters"]),
                         ("alpha", "beta", True, 1))
        self.assertGreaterEqual(swap["seconds"], 0.05)

    def test_the_park_is_apart_from_the_swap_seconds(self):
        """The park is normal operation, not a cost of the swap. The swap
        says how long it parked, and the event counts it apart."""
        parked = {}

        def swap(old, new):
            began = time.monotonic()
            time.sleep(0.2)
            parked["seconds"] = time.monotonic() - began
            time.sleep(0.05)
            return parked["seconds"]

        self.card.swap = swap
        t, _ = self.work("beta")
        t.join(5)
        row = [r for r in self.events.rows if r["event"] == "swap"][-1]
        self.assertEqual(row["park_seconds"], round(parked["seconds"], 2))
        self.assertGreaterEqual(row["seconds"], 0.05)
        # A request waited for both, so the swap clock counts both.
        self.assertAlmostEqual(row["seconds"] + row["park_seconds"],
                               self.card.swap_seconds(), delta=0.02)

    def test_the_swap_clock_counts_seconds_spent_swapping(self):
        """A request's swap wait is the clock's growth while it waited."""
        self.assertEqual(self.card.swap_seconds(), 0.0)
        began = threading.Event()
        go = threading.Event()

        def swap(old, new):
            began.set()
            go.wait(5)
            time.sleep(0.05)

        self.card.swap = swap
        t, _ = self.work("beta")
        self.assertTrue(began.wait(5))
        time.sleep(0.05)
        self.assertGreaterEqual(self.card.swap_seconds(), 0.05)
        go.set()
        t.join(5)
        spent = self.card.swap_seconds()
        self.assertGreaterEqual(spent, 0.1)
        time.sleep(0.05)
        self.assertEqual(self.card.swap_seconds(), spent, "no swap runs now")

    def test_a_failed_swap_answers_its_waiters_and_brings_the_old_model_back(self):
        calls = []

        def swap(old, new):
            calls.append((old, new))
            if new == "beta":
                raise RuntimeError("beta did not start")

        self.card.swap = swap
        t, out = self.work("beta")
        t.join(5)
        error, _ = out["result"]
        self.assertIn("beta did not start", error)
        self.assertEqual(calls, [("alpha", "beta"), ("beta", "alpha")])
        self.assertEqual(self.card.loaded, "alpha")
        swap_row = [r for r in self.events.rows if r["event"] == "swap"][-1]
        self.assertFalse(swap_row["ok"])
        self.assertIn("beta did not start", swap_row["error"])

    def test_a_failed_swap_back_is_tried_once_more(self):
        """The swap back failed once, at a dead backend's free port, and
        the router served no model."""
        calls = []

        def swap(old, new):
            calls.append((old, new))
            if new == "beta" or calls.count(("beta", "alpha")) == 1:
                raise RuntimeError(f"{new} did not start")

        self.card.swap = swap
        t, out = self.work("beta")
        t.join(5)
        self.assertEqual(calls, [("alpha", "beta"), ("beta", "alpha"), ("beta", "alpha")])
        self.assertIn("beta did not start", out["result"][0])
        self.assertEqual(self.card.loaded, "alpha")

    def test_a_swap_back_that_keeps_failing_is_given_up(self):
        calls = []

        def swap(old, new):
            calls.append((old, new))
            raise RuntimeError(f"{new} did not start")

        self.card.swap = swap
        t, out = self.work("beta")
        t.join(5)
        self.assertEqual(calls, [("alpha", "beta"), ("beta", "alpha"), ("beta", "alpha")])
        self.assertIn("alpha did not start", out["result"][0])

    def test_a_slow_failed_swap_back_is_not_tried_again(self):
        """A swap back that took its time, as a start that hangs to its
        limit does, fails the same way again: a second try doubles the wait
        of every waiter."""
        calls = []

        def swap(old, new):
            calls.append((old, new))
            if new == "alpha":
                time.sleep(0.2)
            raise RuntimeError(f"{new} did not start")

        self.card.swap = swap
        with mock.patch.object(router.card, "SWAP_BACK_RETRY_WITHIN", 0.1):
            t, out = self.work("beta")
            t.join(5)
        self.assertEqual(calls, [("alpha", "beta"), ("beta", "alpha")])

    def test_a_retry_keeps_its_place_in_the_queue(self):
        """A client that gives up and sends the same conversation again
        keeps the arrival time of its first try (17 Dec 2026: /v1/systemone
        retried every 900 s and each retry went to the back)."""
        self.card = Card(["alpha", "beta", "gamma"], loaded="alpha", swap=self.swap,
                         card_time=self.card_time, events=self.events)
        hold, slow = self.busy()
        gone = threading.Event()
        first = threading.Thread(target=lambda: self.assertRaises(
            ClientGone, self.card.enter, "beta", alive=lambda: not gone.is_set(),
            key="c1"), daemon=True)
        first.start()
        self.assertTrue(wait_for(lambda: self.card.status()["waiting"]["beta"] == 1))
        time.sleep(0.1)
        self.work("gamma")
        self.assertTrue(wait_for(lambda: self.card.status()["waiting"]["gamma"] == 1))
        gone.set()
        first.join(5)
        threading.Thread(target=lambda: self.card.enter("beta", key="c1"),
                         daemon=True).start()
        self.assertTrue(wait_for(lambda: self.card.status()["waiting"]["beta"] == 1))
        self.assertEqual(self.card.status()["next"], "beta")
        hold.set()

    def test_a_retry_that_comes_after_a_failed_swap_starts_a_new_swap(self):
        """The failure answers the requests that waited for that swap. A
        retry that arrives after it is a new request, though it keeps its
        first try's place in the queue."""
        fails = [True]
        gone = threading.Event()

        def swap(old, new):
            self.swaps.append((old, new))
            if new == "beta" and fails:
                fails.pop()
                gone.wait(5)
                raise RuntimeError("boom")

        self.card.swap = swap
        first = threading.Thread(target=lambda: self.assertRaises(
            ClientGone, self.card.enter, "beta", alive=lambda: not gone.is_set(),
            key="c1"), daemon=True)
        first.start()
        self.assertTrue(wait_for(lambda: self.card.status()["swap_to"] == "beta"))
        gone.set()
        first.join(5)
        self.assertTrue(wait_for(lambda: self.card.status()["swap_to"] is None))
        self.assertEqual(self.card.enter("beta", key="c1"), "beta")
        self.card.leave()
        self.assertEqual(self.swaps[-1], ("alpha", "beta"))


class CardTime(Scheduler):
    """The loaded model's card time: once another model waits, the loaded one
    takes new work until `card_time` seconds after it came onto the card."""
    card_time = 0.5

    def test_a_model_that_failed_to_load_waits_a_card_time_before_another_try(self):
        """Without a wait, each new request for a broken model ran another
        failed swap and swap back, and the loaded model's requests waited
        through each. Its requests wait in the queue instead, and the
        loaded model serves."""
        def swap(old, new):
            self.swaps.append((old, new))
            if new == "beta":
                raise RuntimeError("beta did not start")

        self.card.swap = swap
        first, first_out = self.work("beta")
        first.join(5)
        self.assertIn("beta did not start", first_out["result"][0])
        again, again_out = self.work("beta")
        time.sleep(0.2)
        mine, mine_out = self.work("alpha")
        mine.join(1)
        self.assertEqual(mine_out.get("result"), (None, "alpha"))
        self.assertEqual(self.swaps, [("alpha", "beta"), ("beta", "alpha")],
                         "no second try within a card time")
        again.join(5)
        self.assertEqual(self.swaps.count(("alpha", "beta")), 2, "tried again after it")

    def test_the_loaded_model_takes_work_until_its_card_time_ends(self):
        hold, slow = self.busy()
        other, other_out = self.work("beta")
        self.assertTrue(wait_for(lambda: self.card.status()["waiting"]["beta"] == 1))
        early, early_out = self.work("alpha")
        early.join(2)
        self.assertEqual(early_out["result"], (None, "alpha"))
        time.sleep(self.card_time + 0.2)
        late, late_out = self.work("alpha")
        time.sleep(0.2)
        self.assertNotIn("result", late_out, "alpha's card time is over while beta waits")
        hold.set()
        for t in (slow, other, late):
            t.join(5)
        self.assertEqual(other_out["result"], (None, "beta"))
        self.assertEqual(late_out["result"], (None, "alpha"))
        self.assertEqual(self.swaps, [("alpha", "beta"), ("beta", "alpha")])

    def test_the_card_time_ends_without_another_request(self):
        """The waiter wakes when the card time ends: no other event is needed."""
        hold, slow = self.busy()
        other, out = self.work("beta")
        time.sleep(self.card_time + 0.2)
        late, late_out = self.work(None)
        time.sleep(0.2)
        self.assertNotIn("result", late_out)
        hold.set()
        for t in (slow, other, late):
            t.join(5)
        self.assertEqual(out["result"], (None, "beta"))
        self.assertEqual(late_out["result"], (None, "beta"))

    def test_a_model_swapped_in_gets_its_whole_card_time(self):
        """A third model that waited past a card time does not close the model
        just swapped in for the requests it came for (11 Dec 2026: Qwen3.8
        swapped in and out in 31 s, its request still waiting)."""
        self.card = Card(["alpha", "beta", "gamma"], loaded="alpha", swap=self.swap,
                         card_time=self.card_time, events=self.events)
        hold, slow = self.busy()
        first, first_out = self.work("beta")
        self.assertTrue(wait_for(lambda: self.card.status()["waiting"]["beta"] == 1))
        later, later_out = self.work("gamma")
        time.sleep(self.card_time + 0.2)
        hold.set()
        first.join(5)
        self.assertEqual(first_out["result"], (None, "beta"))
        later.join(5)
        self.assertEqual(later_out["result"], (None, "gamma"))
        self.assertEqual(self.swaps, [("alpha", "beta"), ("beta", "gamma")])

    def test_a_request_whose_client_left_leaves_the_queue(self):
        """It waits with no deadline, as for a slot, until its client goes.
        Then it is no reason to swap."""
        hold, slow = self.busy()
        gone = threading.Event()
        out = {}

        def run():
            try:
                self.card.enter("beta", alive=lambda: not gone.is_set())
            except ClientGone:
                out["gone"] = True

        t = threading.Thread(target=run, daemon=True)
        t.start()
        self.assertTrue(wait_for(lambda: self.card.status()["waiting"]["beta"] == 1))
        gone.set()
        t.join(5)
        self.assertTrue(out.get("gone"))
        self.assertEqual(self.card.status()["waiting"]["beta"], 0)
        hold.set()
        slow.join(5)
        time.sleep(0.2)
        self.assertEqual(self.swaps, [], "nobody is left to swap for")


class NoGrace(unittest.TestCase):
    """A model with nothing running or queued hands the card over at once
    (user, 31 Dec 2026): several sessions each getting progress beats one
    session finishing while the others wait, even with a swap between two
    turns of one task. The card time is the one rule."""

    def test_a_model_with_nothing_running_hands_the_card_over_at_once(self):
        swaps = []
        card = Card(MODELS, loaded="alpha", swap=lambda old, new: swaps.append((old, new)))
        began = time.monotonic()
        self.assertEqual(card.enter("beta"), "beta")
        self.assertLess(time.monotonic() - began, 1.0)
        self.assertEqual(swaps, [("alpha", "beta")])
        card.leave()


class ASlotWaitIsNoTurnOnTheCard(Scheduler):
    """admit lets a request in to look for a slot. It counts as running only
    once it has one (seat). Until then it is queued for its model. Once the
    card closes to that model, it goes back to the card's queue with its
    first arrival."""
    card_time = 0.3

    def closed(self):
        """Wait until the loaded model's card time is over. closes_in is
        rounded to a tenth of a second."""
        if not wait_for(lambda: self.card.status()["closes_in"] == 0):
            return False
        time.sleep(0.1)
        return True

    def test_a_request_with_no_slot_does_not_keep_the_card(self):
        first = self.card.admit("alpha")
        self.assertTrue(first.seat())
        second = self.card.admit("alpha")      # waits for the slot first has
        other, out = self.work("beta")
        self.assertTrue(self.closed())
        self.assertFalse(second.seat(), "the card is closed to alpha")
        self.assertEqual(self.swaps, [])
        first.leave()
        other.join(5)
        self.assertEqual(out["result"], (None, "beta"))
        self.assertEqual(self.swaps, [("alpha", "beta")])
        self.assertTrue(second.wait(), "back in the queue, it swaps alpha in")
        self.assertTrue(second.seat())
        self.assertEqual(self.swaps, [("alpha", "beta"), ("beta", "alpha")])
        second.leave()
        self.assertEqual(self.card.running, 0)

    def test_a_request_with_no_slot_is_queued_during_the_card_time(self):
        """Nothing runs, but alpha still has a request to serve: the card
        waits for the end of the card time, not for the next request."""
        self.card.card_time = 1.0
        queued = self.card.admit("alpha")
        other, out = self.work("beta")
        self.assertTrue(wait_for(lambda: self.card.status()["waiting"]["beta"] == 1))
        time.sleep(0.3)
        self.assertEqual(self.swaps, [], "alpha has a request queued")
        other.join(5)
        self.assertEqual(out["result"], (None, "beta"))
        queued.leave()

    def test_a_request_back_in_the_queue_keeps_its_arrival(self):
        self.card = Card(["alpha", "beta", "gamma"], loaded="alpha", swap=self.swap,
                         card_time=self.card_time, events=self.events)
        first = self.card.admit("alpha")
        self.assertTrue(first.seat())
        second = self.card.admit("alpha")
        self.work("beta")
        self.assertTrue(wait_for(lambda: self.card.status()["waiting"]["beta"] == 1))
        self.work("gamma")
        self.assertTrue(wait_for(lambda: self.card.status()["waiting"]["gamma"] == 1))
        self.assertTrue(self.closed())

        def back():
            self.assertTrue(second.wait())
            self.assertTrue(second.seat())
            second.leave()

        again = threading.Thread(target=back, daemon=True)
        again.start()
        first.leave()
        again.join(5)
        self.assertTrue(wait_for(lambda: len(self.swaps) == 3))
        self.assertEqual(self.swaps, [("alpha", "beta"), ("beta", "alpha"),
                                      ("alpha", "gamma")],
                         "alpha came before gamma")

    def test_a_request_that_names_no_model_runs_only_once_it_has_a_slot(self):
        """It goes to the loaded model and waits for a slot like any other
        request. Once the card is closed to that model it goes back to the
        card's queue, and is no reason to keep the card. Counted as running
        from the start, it waited for a slot behind turns that waited for
        the card, the card waited for it, and nothing moved."""
        place = self.card.admit(None)
        self.assertEqual((place.model, self.card.running), ("alpha", 0))
        other, out = self.work("beta")
        self.assertTrue(self.closed())
        self.assertFalse(place.open(), "the card is closed to alpha")
        got = {}

        def back():
            got["back"] = place.wait()
            got["seat"] = place.seat()
            place.leave()

        again = threading.Thread(target=back, daemon=True)
        again.start()
        other.join(5)
        again.join(5)
        self.assertEqual(out["result"], (None, "beta"))
        self.assertEqual(got, {"back": True, "seat": True})
        self.assertEqual(self.swaps, [("alpha", "beta"), ("beta", "alpha")])
        self.assertEqual(self.card.running, 0)

    def test_a_request_let_in_is_not_counted_as_waiting_for_the_card(self):
        """The dashboard lists it with the turns that wait for a slot."""
        place = self.card.admit("alpha")
        self.assertEqual(self.card.status()["waiting"], {"alpha": 0, "beta": 0})
        place.leave()

    def test_a_request_back_in_the_queue_leaves_when_its_client_does(self):
        first = self.card.admit("alpha")
        self.assertTrue(first.seat())
        second = self.card.admit("alpha", key="c1")
        other, _ = self.work("beta")
        self.assertTrue(self.closed())
        first.leave()
        other.join(5)
        self.assertFalse(second.wait(alive=lambda: False))
        second.leave()
        self.assertIn("c1", self.card.left, "a retry keeps its place")
        s = self.card.status()
        self.assertEqual((s["running"], s["next"]), (0, None))


class UsualSwap(Scheduler):
    """The usual swap time of each model: read at start, then again after
    each swap, from what `usual` returns. Never on each status()."""

    def test_without_a_reader_there_are_no_usual_swaps(self):
        self.assertEqual(self.card.status()["usual_swap"], {})
        self.assertIsNone(self.card.learn_usual_swap())

    def test_the_usual_swaps_are_read_again_after_each_swap(self):
        reads = []

        def usual():
            reads.append(1)
            return {"beta": float(len(reads))}
        self.card = Card(MODELS, loaded="alpha", swap=self.swap, usual=usual,
                         events=self.events)
        self.card.learn_usual_swap().join(5)
        self.assertEqual(self.card.status()["usual_swap"], {"beta": 1.0})
        self.card.status()
        self.assertEqual(len(reads), 1, "status() reads nothing")
        t, out = self.work("beta")
        t.join(5)
        self.assertTrue(wait_for(lambda: self.card.status()["usual_swap"] == {"beta": 2.0}))

    def test_a_reader_that_fails_keeps_the_last_usual_swaps(self):
        def usual():
            raise OSError("no log")
        self.card = Card(MODELS, loaded="alpha", swap=self.swap, usual=usual,
                         events=self.events)
        self.card.learn_usual_swap().join(5)
        self.assertEqual(self.card.status()["usual_swap"], {})


class Hold(Scheduler):
    """POST /router/hold/<model>: a benchmark takes the card for one model,
    and keeps it until it lets go. Running turns finish first."""

    card_time = 0.5

    def hold(self, model):
        out = {}

        def run():
            out["result"] = self.card.hold(model)

        t = threading.Thread(target=run, daemon=True)
        t.start()
        return t, out

    def test_a_hold_closes_the_loaded_model_at_once(self):
        hold, slow = self.busy()
        held, held_out = self.hold("beta")
        self.assertTrue(wait_for(lambda: self.card.status()["waiting"]["beta"] == 1))
        late, late_out = self.work("alpha")
        time.sleep(0.2)
        self.assertNotIn("result", late_out, "no new alpha turn once a hold waits")
        hold.set()
        held.join(5)
        self.assertEqual(held_out["result"], "beta")
        self.assertEqual(self.swaps, [("alpha", "beta")])
        self.assertTrue(self.card.release())
        late.join(5)
        self.assertEqual(late_out["result"], (None, "alpha"))

    def test_the_held_model_keeps_the_card_past_its_card_time(self):
        held, out = self.hold("beta")
        held.join(5)
        other, other_out = self.work("alpha")
        time.sleep(self.card_time + 0.2)
        mine, mine_out = self.work("beta")
        mine.join(2)
        self.assertEqual(mine_out["result"], (None, "beta"),
                         "the held model takes its own requests")
        self.assertNotIn("result", other_out, "the others wait for the release")
        self.assertEqual(self.card.status()["held"], "beta")
        self.assertTrue(self.card.release())
        other.join(5)
        self.assertEqual(other_out["result"], (None, "alpha"))
        self.assertIsNone(self.card.status()["held"])

    def test_a_request_waits_without_spinning_past_the_held_models_time(self):
        """31 Dec 2026: during card tests the router used more than a core.
        The card was held for the loaded model, whose card time was over, so
        each request for another model waited for a negative time, which
        returns at once, and asked its client if it was still there in a
        loop."""
        self.card.card_time_began = time.monotonic() - 10 * self.card_time
        self.assertEqual(self.card.hold("alpha"), "alpha")
        asked = []

        def alive():
            asked.append(1)
            return True

        def run():
            self.card.enter("beta", alive=alive)
            self.card.leave()

        waiter = threading.Thread(target=run, daemon=True)
        waiter.start()
        time.sleep(0.5)
        spun = len(asked)
        self.assertTrue(self.card.release())
        waiter.join(5)
        self.assertLessEqual(spun, 3, "a wait asks its client about once a second")

    def test_a_hold_ends_by_itself_after_its_time(self):
        """A benchmark that dies must not keep the other models waiting."""
        self.card.hold("beta", seconds=0.3)
        self.assertEqual(self.card.status()["held"], "beta")
        self.assertTrue(wait_for(lambda: self.card.status()["held"] is None))
        self.assertEqual(self.card.running, 0)
        self.assertFalse(self.card.release())

    def test_status_says_when_a_hold_ends(self):
        self.assertIsNone(self.card.status()["hold_until"])
        self.card.hold("beta", seconds=30)
        first = self.card.status()["hold_until"]
        self.assertAlmostEqual(first, time.time() + 30, delta=5)
        self.assertEqual(self.card.status()["hold_until"], first)
        self.card.release()
        self.assertIsNone(self.card.status()["hold_until"])

    def test_status_says_when_a_hold_took_the_card(self):
        self.assertIsNone(self.card.status()["hold_since"])
        before = time.time()
        self.card.hold("beta", seconds=30)
        since = self.card.status()["hold_since"]
        self.assertGreaterEqual(since, before)
        self.assertLessEqual(since, time.time())
        self.card.release()
        self.assertIsNone(self.card.status()["hold_since"])

    def test_a_hold_lasts_the_cards_hold_seconds_by_default(self):
        self.assertEqual(self.card.status()["hold_seconds"], 1800.0)
        self.card = Card(MODELS, loaded="alpha", swap=self.swap, hold_seconds=40,
                         events=self.events)
        self.assertEqual(self.card.status()["hold_seconds"], 40.0)
        self.card.hold("beta")
        s = self.card.status()
        self.assertAlmostEqual(s["hold_until"] - s["hold_since"], 40, delta=0.1)
        self.card.release()

    def test_an_old_timer_does_not_end_a_newer_hold(self):
        self.card.hold("beta", seconds=0.3)
        self.card.release()
        self.card.hold("beta", seconds=30)
        time.sleep(0.5)
        self.assertEqual(self.card.status()["held"], "beta")
        self.card.release()

    def test_a_release_before_the_hold_is_in_counts_no_running_turn(self):
        """A release while the hold still waits for its swap must not take
        a running turn off the count: the card would then swap under it."""
        hold, slow = self.busy()
        held, held_out = self.hold("beta")
        self.assertTrue(wait_for(lambda: self.card.status()["waiting"]["beta"] == 1))
        self.assertTrue(self.card.release())
        self.assertEqual(self.card.running, 1, "the alpha turn still runs")
        hold.set()
        held.join(5)
        slow.join(5)
        self.assertNotIn("result", held_out, "a released hold does not take the card")
        self.assertEqual(self.card.running, 0)
        self.assertIsNone(self.card.status()["held"])

    def test_a_release_without_a_hold_does_nothing(self):
        self.assertFalse(self.card.release())
        self.assertEqual(self.card.running, 0)

    def test_a_second_hold_is_refused(self):
        held, _ = self.hold("alpha")
        held.join(5)
        with self.assertRaises(ValueError):
            self.card.hold("beta")
        self.card.release()


if __name__ == "__main__":
    unittest.main()
