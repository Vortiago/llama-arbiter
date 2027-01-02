"""The router with a Card in front of two models' pools: a request for the
model off the card swaps, /v1/models says which model is loaded, and the
status carries the card.

Both stub backends stay up: the swap here only records its call. What a real
swap does to the backends is bin/swap-model.sh's (test_launch_scripts.py).
"""
import http.client
import io
import json
import re
import sys
import threading
import time
import unittest
from dataclasses import replace
import urllib.error
import urllib.request
from unittest import mock
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bin"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import router
import test_end_to_end
from router.card import Card, ClientGone
from router.identity import short_key
from test_end_to_end import EndToEnd, wait_for
from test_card import Recorder
from test_turn import FakeClient


def chat(model, **more):
    """A chat body that asks `model` for two tokens. None names no model."""
    body = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 2, **more}
    if model:
        body["model"] = model
    return body


class TwoModels(EndToEnd):
    """Two models, each on its own stub backend, and a Card with alpha
    loaded. The tests are in the subclasses."""

    def setUp(self):
        super().setUp()
        tuning = test_end_to_end.SANDBOX.tuning
        table = [dict(self.stub("a0", model="alpha",
                                store=router.store_for("alpha", "alpha", self.root)),
                      model="alpha"),
                 dict(self.stub("b0", model="beta",
                                store=router.store_for("beta", "alpha", self.root)),
                      model="beta")]
        self.models = router.build_models(table, {}, "alpha", tuning=tuning,
                                          run=self.root, events=Recorder())
        self.pools.extend(self.models.pools.values())
        self.assertTrue(wait_for(lambda: all(be["up"] for be in self.models.backends())))
        self.swaps = []
        self.failing = None
        self.swap_takes = 0.0

        def swap(old, new):
            self.swaps.append((old, new))
            time.sleep(self.swap_takes)
            if new == self.failing:
                raise RuntimeError(f"{new} did not start")

        self.models.card = Card(list(self.models.pools), "alpha", swap)
        server = router.Server(("127.0.0.1", 0), router.Handler,
                               models=self.models)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.servers.append((server, thread))
        self.url = f"http://127.0.0.1:{server.server_address[1]}"

    def get(self, path):
        with urllib.request.urlopen(self.url + path, timeout=10) as reply:
            return json.load(reply)

    def _post(self, path, body):
        """POST a JSON body and read the reply. (status, headers)."""
        request = urllib.request.Request(
            self.url + path, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=30) as reply:
                reply.read()
                return reply.status, reply.headers
        except urllib.error.HTTPError as err:
            return err.code, err.headers

    def ask(self, model):
        return self._post("/v1/chat/completions", chat(model))[0]


class CardInFrontOfTwoModels(TwoModels):

    def test_v1_models_says_which_model_is_loaded(self):
        for path in ("/v1/models", "/models"):
            got = {m["id"]: m["status"]["value"] for m in self.get(path)["data"]}
            self.assertEqual(got, {"alpha": "loaded", "beta": "unloaded"})

    def test_the_loaded_model_and_any_other_name_answer_without_a_swap(self):
        for model in ("alpha", None, "a-client-name"):
            self.assertEqual(self.ask(model), 200)
        self.assertEqual(self.swaps, [])
        self.assertEqual((len(self.a0.answers), len(self.b0.answers)), (3, 0))

    def test_the_other_model_swaps_and_answers_there(self):
        self.assertEqual(self.ask("beta"), 200)
        self.assertEqual(self.swaps, [("alpha", "beta")])
        self.assertEqual((len(self.a0.answers), len(self.b0.answers)), (0, 1))
        # Now beta holds the card: a name it does not know stays there.
        self.assertEqual(self.ask("a-client-name"), 200)
        self.assertEqual(len(self.b0.answers), 2)

    def requests(self):
        return [r for r in self.models.default_pool.events.rows
                if r["event"] == "request"]

    def test_the_request_event_counts_the_swap_it_waited_for(self):
        self.swap_takes = 0.3
        self.assertEqual(self.ask("beta"), 200)
        self.assertTrue(wait_for(self.requests))
        row = self.requests()[-1]
        self.assertGreaterEqual(row["swap_ms"], 300)
        self.assertLess(row["queue_ms"], 300)
        self.assertEqual(row["wait_ms"], row["queue_ms"] + row["swap_ms"])

    def headers(self, path, body):
        """The router's wait headers on the reply to one POST, as ints."""
        said = self._post(path, body)[1]
        return {name: int(said[f"X-Router-{name}-Ms"]) if said[f"X-Router-{name}-Ms"]
                else None for name in ("Queue", "Swap", "Wait")}

    def test_the_reply_headers_carry_the_swap_it_waited_for(self):
        self.swap_takes = 0.3
        got = self.headers("/v1/chat/completions", chat("beta"))
        self.assertGreaterEqual(got["Swap"], 300)
        self.assertEqual(got["Wait"], got["Queue"] + got["Swap"])

    def test_every_reply_carries_the_wait_headers(self):
        for path in ("/v1/chat/completions", "/v1/messages", "/apply-template"):
            got = self.headers(path, chat("alpha"))
            self.assertEqual(got["Swap"], 0, path)
            self.assertEqual(got["Wait"], got["Queue"], path)

    def test_a_later_status_request_on_the_connection_has_no_wait_headers(self):
        port = int(self.url.rsplit(":", 1)[1])
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        self.addCleanup(conn.close)
        conn.request("POST", "/v1/chat/completions", json.dumps(chat("alpha")),
                     {"content-type": "application/json"})
        reply = conn.getresponse()
        reply.read()
        self.assertIsNotNone(reply.getheader("X-Router-Wait-Ms"))
        conn.request("GET", "/router/json")
        reply = conn.getresponse()
        reply.read()
        self.assertIsNone(reply.getheader("X-Router-Wait-Ms"))

    def test_a_failed_swap_says_how_long_it_waited(self):
        self.failing = "beta"
        self.swap_takes = 0.2
        got = self.headers("/v1/chat/completions", {"model": "beta", "messages": []})
        self.assertGreaterEqual(got["Swap"], 400)  # the swap, and the swap back

    def test_a_request_for_the_loaded_model_waits_for_no_swap(self):
        self.assertEqual(self.ask("alpha"), 200)
        self.assertTrue(wait_for(self.requests))
        self.assertEqual(self.requests()[-1]["swap_ms"], 0)

    def test_a_failed_swap_answers_503(self):
        self.failing = "beta"
        self.assertEqual(self.ask("beta"), 503)
        self.assertEqual(self.swaps, [("alpha", "beta"), ("beta", "alpha")])

    def test_the_status_carries_the_card(self):
        self.ask("beta")
        card = self.get("/router/json")["card"]
        self.assertEqual((card["loaded"], card["swap_to"]), ("beta", None))
        self.assertEqual(card["models"], ["alpha", "beta"])


    def post(self, path):
        request = urllib.request.Request(self.url + path, data=b"", method="POST")
        try:
            with urllib.request.urlopen(request, timeout=30) as reply:
                return reply.status, json.load(reply)
        except urllib.error.HTTPError as err:
            return err.code, json.load(err)

    def test_a_hold_swaps_and_keeps_the_card_until_the_release(self):
        code, answer = self.post("/router/hold/beta?seconds=60")
        self.assertEqual((code, answer["held"]), (200, "beta"))
        self.assertEqual(self.swaps, [("alpha", "beta")])
        self.assertEqual(self.get("/router/json")["card"]["held"], "beta")
        code, answer = self.post("/router/release")
        self.assertEqual((code, answer["released"]), (200, True))
        self.assertIsNone(self.get("/router/json")["card"]["held"])

    def test_a_turn_waits_on_the_card_with_its_client_and_conversation(self):
        """The card's wait ends when the client leaves, as the slot wait
        does, and the card knows a retry by its conversation."""
        seen = {}

        def admit(want=None, alive=None, wait=True, key=None):
            if not wait:
                return None
            seen.update(alive=alive, key=key)
            raise ClientGone()

        self.models.card.admit = admit
        ask = router.Ask("/v1/chat/completions", json.dumps({"model": "beta"}).encode(), conv="c1")
        client = FakeClient(alive=False)
        self.models.turn(ask, client)
        self.assertEqual(client.failed[0][0], 503)
        self.assertEqual(seen, {"alive": client.alive, "key": "c1"})

    def test_a_hold_without_seconds_lasts_the_cards_hold_seconds(self):
        self.models.card.hold_seconds = 45.0
        code, answer = self.post("/router/hold/beta")
        self.assertEqual((code, answer["seconds"]), (200, 45.0))
        self.post("/router/release")

    def test_a_hold_time_that_is_no_positive_finite_number_is_400(self):
        for seconds in ("0", "-5", "inf", "nan"):
            self.assertEqual(self.post(f"/router/hold/beta?seconds={seconds}")[0], 400,
                             seconds)
        self.assertIsNone(self.models.card.held)

    def test_a_hold_on_an_unknown_model_is_404(self):
        self.assertEqual(self.post("/router/hold/gamma")[0], 404)

    def test_a_second_hold_is_409(self):
        self.post("/router/hold/beta")
        self.assertEqual(self.post("/router/hold/alpha")[0], 409)
        self.post("/router/release")

    def test_a_hold_is_post_only(self):
        with self.assertRaises(urllib.error.HTTPError) as err:
            self.get("/router/hold/beta")
        self.assertEqual(err.exception.code, 405)


class CardWiring(TwoModels):
    """__main__.card_for: two models build the Card, and its swap parks the
    old model's caches, runs SWAP_CMD OLD NEW and records the loaded model."""

    def setUp(self):
        super().setUp()
        self.models.card = None
        self.calls = self.root / "calls"
        self.cmd = self.root / "swap.sh"
        self.cmd.write_text(f'#!/bin/sh\necho "$1 $2" >> {self.calls}\n')
        self.cmd.chmod(0o755)
        self.env = {"SWAP_CMD": str(self.cmd), "RUN": str(self.root)}

    def card(self, stats=None, models=None, **env):
        import router.__main__ as main
        return main.card_for(models or self.models, dict(self.env, **env),
                             Recorder(), stats)

    def test_the_usual_swaps_come_from_the_stats(self):
        class Stats:
            def usual_swap(self):
                return {"beta": 21.5}
        card = self.card(Stats())
        self.assertTrue(wait_for(lambda: card.status()["usual_swap"] == {"beta": 21.5}))

    def test_without_stats_there_are_no_usual_swaps(self):
        self.assertEqual(self.card().status()["usual_swap"], {})

    def test_one_model_has_no_card(self):
        one = router.Models.of(self.models.pools["alpha"])
        self.assertIsNone(self.card(models=one))

    def test_the_default_model_is_loaded_first(self):
        self.assertEqual(self.card().loaded, "alpha")

    def test_card_time_sets_the_card_time_and_defaults_to_15_minutes(self):
        self.assertEqual(self.card().card_time, 900.0)
        self.assertEqual(self.card(CARD_TIME="1200").card_time, 1200.0)

    def test_the_old_name_card_turn_is_not_read(self):
        self.assertEqual(self.card(CARD_TURN="1200").card_time, 900.0)

    def test_the_model_loaded_before_a_restart_is_loaded_again(self):
        (self.root / "card-loaded").write_text("beta\n")
        self.assertEqual(self.card().loaded, "beta")

    def test_a_swap_parks_runs_the_command_and_records_the_model(self):
        self.models.card = card = self.card()
        self.ask("alpha")
        wait_for(lambda: not self.models.pools["alpha"].waiting.turns)
        parked = card.swap("alpha", "beta")
        self.assertEqual(self.calls.read_text(), "alpha beta\n")
        self.assertIsInstance(parked, float, "the seconds the park took, for the event")
        self.assertEqual((self.root / "card-loaded").read_text(), "beta\n")
        alpha = self.models.pools["alpha"]
        self.assertTrue(alpha.conversations, "the turn left no record")
        self.assertTrue(all(record.copy for record in alpha.conversations.values()),
                        "every live cache of alpha was parked")

    def test_a_swap_forgets_what_the_old_models_slots_held(self):
        # Its backends stopped: a slot that seems to hold a cache would skip
        # the recall at the next turn and read the whole prompt.
        self.models.card = card = self.card()
        self.ask("alpha")
        wait_for(lambda: not self.models.pools["alpha"].waiting.turns)
        alpha = self.models.pools["alpha"]
        self.assertTrue(any(record.slot for record in alpha.conversations.values()))
        card.swap("alpha", "beta")
        self.assertTrue(all(record.slot is None for record in alpha.conversations.values()))

    def test_the_old_models_backends_leave_service_when_its_swap_begins(self):
        """A released backend keeps its port and answers 503 to every
        request. Two misses before down kept it in service for one more
        poll, and a request that passes through to it, as /tokenize does,
        got that 503 from the backend."""
        alpha = self.models.pools["alpha"]
        alpha.tuning = replace(alpha.tuning, poll=3.0)
        time.sleep(0.3)                       # the watch is in its long sleep now
        self.a0.down = True                   # as a released backend answers
        self.card().swap("alpha", "beta")
        self.assertFalse(alpha.backends[0]["up"])
        request = urllib.request.Request(
            self.url + "/tokenize", data=json.dumps({"model": "alpha", "content": "hi"}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with self.assertRaises(urllib.error.HTTPError) as said:
            urllib.request.urlopen(request, timeout=10)
        self.assertEqual(said.exception.code, 503)
        self.assertIn("no backend is up for model alpha", said.exception.read().decode())

    def test_a_poll_before_the_release_keeps_the_old_backend_out(self):
        """The old backend still answers until the swap command releases it.
        A poll in that time must not put it back in service; the swap that
        brings its model back does."""
        alpha = self.models.pools["alpha"]
        card = self.card()
        card.swap("alpha", "beta")
        alpha.watch.poll(alpha.backends[0])   # the backend answers 200 here
        self.assertFalse(alpha.backends[0]["up"])
        card.swap("beta", "alpha")
        self.assertTrue(alpha.backends[0]["up"])

    def test_a_swap_fails_when_the_new_model_does_not_come_up(self):
        self.b0.down = True
        beta = self.models.pools["beta"]
        self.assertTrue(wait_for(lambda: not beta.backends[0]["up"], patience=15))
        with self.assertRaisesRegex(RuntimeError, "did not come up"):
            self.card(SWAP_UP_TIMEOUT="0.5").swap("alpha", "beta")
        self.assertEqual((self.root / "card-loaded").read_text(), "alpha\n")

    def test_a_failing_command_fails_the_swap(self):
        self.cmd.write_text("#!/bin/sh\nexit 3\n")
        with self.assertRaises(RuntimeError):
            self.card().swap("alpha", "beta")


class ARequestWithNoSlotGoesBackToTheQueue(TwoModels):
    """Alpha has one slot. When its card time is over and beta waits, only
    the request on the slot finishes before the swap. The ones that wait for
    the slot go back to the card's queue, and run when alpha comes back, in
    the order they came."""

    def setUp(self):
        super().setUp()
        self.done = []                            # names, as the replies end
        self.codes = {}                           # name -> the reply's status
        self.answered_at_swap = []
        card = self.models.card
        recorded = card.swap

        def swap(old, new):
            self.answered_at_swap.append(len(self.a0.answers))
            recorded(old, new)

        card.swap = swap
        card.card_time = 0.5

    def send(self, name, model):
        """Ask on a thread, as conversation `name`."""
        def run():
            request = urllib.request.Request(
                self.url + "/v1/chat/completions", data=json.dumps(chat(model)).encode(),
                headers={"Content-Type": "application/json",
                         "X-Claude-Code-Session-Id": name}, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=60) as reply:
                    reply.read()
                    self.codes[name] = reply.status
            except urllib.error.HTTPError as err:
                self.codes[name] = err.code
            self.done.append(name)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread

    def slot_waits(self):
        """Why each alpha turn with no slot waits, oldest first."""
        alpha = self.models.pools["alpha"]
        with alpha.cv:
            return [row["waiting_on"] for row in alpha.waiting.report(time.time())]

    def test_only_the_request_on_the_slot_finishes_before_the_swap(self):
        alpha, card = self.models.pools["alpha"], self.models.card
        self.swap_takes = 0.2
        self.a0.hold()
        threads = [self.send("a1", "alpha")]
        self.assertTrue(wait_for(lambda: alpha.ledger.busy(alpha.backends[0]) == 1))
        for name in ("a2", "a3"):
            threads.append(self.send(name, "alpha"))
            self.assertTrue(wait_for(lambda: len(self.slot_waits()) == len(threads) - 1))
        threads.append(self.send("b1", "beta"))
        self.assertTrue(wait_for(lambda: self.slot_waits() == ["card", "card"]),
                        "the turns with no slot went back to the card's queue")
        self.assertEqual(card.running, 1, "only a1 runs")
        threads.append(self.send("a4", "alpha"))
        self.assertTrue(wait_for(lambda: card.status()["waiting"]["alpha"] == 1))
        self.a0.release()
        for thread in threads:
            thread.join(60)
        self.assertEqual(self.swaps, [("alpha", "beta"), ("beta", "alpha")])
        self.assertEqual(self.answered_at_swap[0], 1, "only a1 ran before the swap")
        self.assertEqual([name for name in self.done if name != "b1"],
                         ["a1", "a2", "a3", "a4"])
        # The reply goes out before the turn leaves the card.
        self.assertTrue(wait_for(lambda: card.running == 0))
        # a2 and a3 waited through both swaps in their slot wait.
        requests = {row["conv"]: row for row in alpha.events.rows
                    if row["event"] == "request"}
        for name in ("a2", "a3"):
            row = requests[short_key(name)]
            self.assertGreaterEqual(row["swap_ms"], 400, name)
            self.assertEqual(row["wait_ms"], row["queue_ms"] + row["swap_ms"], name)


    def test_a_request_for_current_behind_a_turn_back_in_the_queue_moves(self):
        """Seen live twice: a request for `current` waited for the slot behind
        an older turn that went back to the card's queue. Counted as running
        from the start, it kept the card, the card kept the older turn out,
        and nothing moved."""
        card = self.models.card
        self.swap_takes = 0.2
        self.a0.hold()
        threads = [self.send("a1", "alpha")]
        self.assertTrue(wait_for(lambda: self.models.pools["alpha"].ledger.busy(
            self.models.pools["alpha"].backends[0]) == 1))
        threads.append(self.send("a2", "alpha"))
        self.assertTrue(wait_for(lambda: len(self.slot_waits()) == 1))
        threads.append(self.send("c1", "current"))
        self.assertTrue(wait_for(lambda: len(self.slot_waits()) == 2))
        threads.append(self.send("b1", "beta"))
        self.assertTrue(wait_for(lambda: self.slot_waits() == ["card", "card"]),
                        "both turns with no slot went back to the card's queue")
        self.assertEqual(card.running, 1, "only a1 runs")
        self.a0.release()
        for thread in threads:
            thread.join(60)
        self.assertEqual(sorted(self.done), ["a1", "a2", "b1", "c1"])
        self.assertEqual(self.swaps, [("alpha", "beta"), ("beta", "alpha")])
        self.assertEqual([name for name in self.done if name != "b1"], ["a1", "a2", "c1"])

    def test_a_model_that_leaves_the_card_before_the_slot_wait_is_waited_for(self):
        """The card can close and swap while a turn it let in still reads
        its body. The swap takes the model's backends out of service. The
        turn then waits for its model, as in the slot wait: no backend is up
        only because the model is off the card."""
        card, alpha = self.models.card, self.models.pools["alpha"]
        recorded = card.swap

        def swap(old, new):
            recorded(old, new)
            self.models.pools[old].off_card()
            self.models.pools[new].on_card()
            self.assertTrue(self.models.pools[new].wait_up(10))

        card.swap = swap
        card.card_time_began = time.monotonic() - 10 * card.card_time
        reading, read_on = threading.Event(), threading.Event()
        real = router.pool.turn.run.request_cost

        def request_cost(*args, **kwargs):
            if not reading.is_set():              # a1's turn only
                reading.set()
                read_on.wait(10)
            return real(*args, **kwargs)

        with mock.patch("router.pool.turn.run.request_cost", request_cost):
            first = self.send("a1", "alpha")
            self.assertTrue(reading.wait(10))
            other = self.send("b1", "beta")
            other.join(30)
            self.assertEqual(self.codes.get("b1"), 200)
            self.assertFalse(alpha.backends[0]["up"], "alpha left the card")
            read_on.set()
            first.join(30)
        self.assertEqual(self.codes.get("a1"), 200)
        self.assertEqual(self.swaps, [("alpha", "beta"), ("beta", "alpha")])

    def test_a_turn_let_in_at_once_keeps_its_place_when_its_client_leaves(self):
        """A retry within a card time keeps the first try's place in the
        queue. That holds for a turn the card let in at once, too."""
        card, alpha = self.models.card, self.models.pools["alpha"]
        self.a0.hold()
        first = self.send("a1", "alpha")
        self.assertTrue(wait_for(lambda: alpha.ledger.busy(alpha.backends[0]) == 1))
        port = int(self.url.rsplit(":", 1)[1])
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("POST", "/v1/chat/completions", json.dumps(chat("alpha")),
                     {"content-type": "application/json",
                      "X-Claude-Code-Session-Id": "a2"})
        self.assertTrue(wait_for(lambda: self.slot_waits() == ["prefill"]))
        other = self.send("b1", "beta")
        self.assertTrue(wait_for(lambda: self.slot_waits() == ["card"]))
        conn.close()
        self.assertTrue(wait_for(lambda: "a2" in card.left),
                        "the turn lost its place in the queue")
        self.a0.release()
        first.join(30)
        other.join(30)


class ARequestThatNamesNoModelRunsOnTheLoadedModel(TwoModels):
    """A name no pool serves goes to the model loaded when it came. From then
    on it is a request of that model: with no slot when the card closes, it
    goes back to the card's queue and runs when that model comes back."""

    def test_it_waits_in_the_queue_of_the_model_it_was_let_in_on(self):
        card, alpha = self.models.card, self.models.pools["alpha"]
        card.card_time = 0.3
        card.card_time_began = time.monotonic() - 10
        self.a0.hold()
        codes = {}

        def ask(name, model):
            codes[name] = self.ask(model)

        first = threading.Thread(target=ask, args=("a1", "alpha"), daemon=True)
        first.start()
        self.assertTrue(wait_for(lambda: alpha.ledger.busy(alpha.backends[0]) == 1))
        unnamed = threading.Thread(target=ask, args=("x", "a-client-name"), daemon=True)
        unnamed.start()
        self.assertTrue(wait_for(lambda: len(alpha.waiting.waiters) == 1))
        other = threading.Thread(target=ask, args=("b1", "beta"), daemon=True)
        other.start()
        self.assertTrue(wait_for(lambda: card.status()["waiting"]["beta"] == 1))
        time.sleep(1.5)                           # a slot wait sees a closed card
        self.a0.release()
        for thread in (first, unnamed, other):
            thread.join(30)
        self.assertEqual(codes, {"a1": 200, "x": 200, "b1": 200})
        self.assertEqual(self.swaps, [("alpha", "beta"), ("beta", "alpha")],
                         "the unnamed request came back on alpha")


class AStreamThatDidNotWaitSaysNothingOfIt(unittest.TestCase):
    """A stream's headers go out before its wait ends, so an SSE comment
    says what it waited for. One that did not wait has nothing to say."""

    def test_no_wait_comment_without_a_wait(self):
        handler = router.Handler.__new__(router.Handler)
        handler.wfile = io.BytesIO()
        handler.streaming = True
        handler.wait = router.Wait()
        handler.ask = router.Ask("/v1/chat/completions", b"{}")
        handler._forward = lambda *args, **kwargs: None
        handler.relay(None, {"name": "b0"}, {})
        self.assertEqual(handler.wfile.getvalue(), b"")


class AStreamWaitingForItsModelIsKeptAlive(TwoModels):
    """A request for the model off the card waits for it: up to a whole
    card time (CARD_TIME, 900 s) plus the swap. A client drops a quiet
    stream, so the stream opens and pings before that wait, not after it."""

    def setUp(self):
        super().setUp()
        server = self.servers[-1][0]
        server.port = replace(server.port, ping_every=0.2)
        self.models.card.hold("alpha", 60)       # beta waits until the release
        self.addCleanup(self.models.card.release)

    def stream(self, model, path="/v1/chat/completions"):
        body = json.dumps(chat(model, stream=True))
        port = int(self.url.rsplit(":", 1)[1])
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        self.addCleanup(conn.close)
        conn.request("POST", path, body,
                     {"content-type": "application/json"})
        return conn.getresponse()

    def test_the_stream_pings_while_it_waits_for_the_card(self):
        reply = self.stream("beta")
        self.assertEqual(reply.status, 200)
        self.assertTrue(reply.read(1), "no bytes while the request waited")
        self.assertEqual(self.swaps, [], "it got bytes only after the swap")
        self.models.card.release()
        rest = reply.read()
        self.assertIn(b"[DONE]", rest)
        self.assertEqual(self.swaps, [("alpha", "beta")])

    def test_the_stream_says_how_long_it_waited_before_the_reply(self):
        """Its headers went out before the wait ended, so an SSE comment
        says it, ahead of the backend's first event."""
        self.swap_takes = 0.3
        for path, first in (("/v1/chat/completions", b"data: {"),
                            ("/v1/messages", b"event: content_block")):
            reply = self.stream("beta", path)
            reply.read(1)
            self.models.card.release()
            rest = reply.read()
            said = re.search(rb": router queue_ms=(\d+) swap_ms=(\d+) wait_ms=(\d+)\n\n", rest)
            self.assertIsNotNone(said, path)
            queue, swap, wait = map(int, said.groups())
            self.assertEqual(wait, queue + swap)
            self.assertLess(said.start(), rest.index(first), path)
            self.models.card.hold("alpha", 60)
        self.assertGreaterEqual(swap, 300)

    def test_a_swap_that_fails_after_the_stream_opened_says_so_in_it(self):
        self.failing = "beta"
        reply = self.stream("beta")
        self.assertEqual(reply.status, 200)
        reply.read(1)
        self.models.card.release()
        self.assertIn(b"beta did not start", reply.read())


if __name__ == "__main__":
    unittest.main()
