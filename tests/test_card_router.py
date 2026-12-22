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
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bin"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import router
import test_end_to_end
from router.card import Card
from test_end_to_end import EndToEnd, wait_for
from test_card import Recorder


class TwoModels(EndToEnd):
    """Two models, each on its own stub backend, and a Card with alpha
    loaded. The tests are in the subclasses."""

    def setUp(self):
        super().setUp()
        tuning = test_end_to_end.SANDBOX.tuning
        table = [dict(self.stub("a0", 0, model="alpha",
                                store=router.store_for("alpha", "alpha", self.root)),
                      model="alpha"),
                 dict(self.stub("b0", 0, model="beta",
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

        self.models.card = Card(list(self.models.pools), "alpha", swap, idle=0)
        server = router.Server(("127.0.0.1", 0), router.Handler)
        server.pool = self.models.default_pool
        server.models = self.models
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.servers.append((server, thread))
        self.url = f"http://127.0.0.1:{server.server_address[1]}"

    def get(self, path):
        with urllib.request.urlopen(self.url + path, timeout=10) as reply:
            return json.load(reply)

    def ask(self, model):
        body = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 2}
        if model:
            body["model"] = model
        request = urllib.request.Request(
            self.url + "/v1/chat/completions", data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=30) as reply:
                return reply.status
        except urllib.error.HTTPError as err:
            return err.code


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
        request = urllib.request.Request(
            self.url + path, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=30) as reply:
                reply.read()
                said = reply.headers
        except urllib.error.HTTPError as err:
            said = err.headers
        return {name: int(said[f"X-Router-{name}-Ms"]) if said[f"X-Router-{name}-Ms"]
                else None for name in ("Queue", "Swap", "Wait")}

    def test_the_reply_headers_carry_the_swap_it_waited_for(self):
        self.swap_takes = 0.3
        chat = {"model": "beta", "max_tokens": 2,
                "messages": [{"role": "user", "content": "hello"}]}
        got = self.headers("/v1/chat/completions", chat)
        self.assertGreaterEqual(got["Swap"], 300)
        self.assertEqual(got["Wait"], got["Queue"] + got["Swap"])

    def test_every_reply_carries_the_wait_headers(self):
        chat = {"model": "alpha", "max_tokens": 2,
                "messages": [{"role": "user", "content": "hello"}]}
        for path in ("/v1/chat/completions", "/v1/messages", "/apply-template"):
            got = self.headers(path, chat)
            self.assertEqual(got["Swap"], 0, path)
            self.assertEqual(got["Wait"], got["Queue"], path)

    def test_a_later_status_request_on_the_connection_has_no_wait_headers(self):
        port = int(self.url.rsplit(":", 1)[1])
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        self.addCleanup(conn.close)
        conn.request("POST", "/v1/chat/completions", json.dumps(
            {"model": "alpha", "max_tokens": 2,
             "messages": [{"role": "user", "content": "hello"}]}),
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

    def test_a_turn_waits_on_the_card_with_its_clients_alive(self):
        """The card's wait ends when the client leaves, as the slot wait does."""
        from router.card import ClientGone
        seen = {}

        def enter(want=None, alive=None, wait=True, key=None):
            if not wait:
                return None
            seen["alive"] = alive
            raise ClientGone()

        self.models.card.enter = enter

        class Client:
            wait = router.Wait()

            def alive(self):
                return False

            def fail(self, code, message):
                return (code, message)

            def settle(self):
                pass

        ask = router.Ask("/v1/chat/completions", json.dumps({"model": "beta"}).encode())
        client = Client()
        self.assertEqual(self.models.turn(ask, client)[0], 503)
        self.assertEqual(seen["alive"], client.alive)

    def test_a_turn_waits_on_the_card_under_its_conversation(self):
        """The card knows a retry by its conversation."""
        from router.card import ClientGone
        seen = {}

        def enter(want=None, alive=None, wait=True, key=None):
            if not wait:
                return None
            seen["key"] = key
            raise ClientGone()

        self.models.card.enter = enter

        class Client:
            wait = router.Wait()

            def alive(self):
                return False

            def fail(self, code, message):
                return (code, message)

            def settle(self):
                pass

        ask = router.Ask("/v1/chat/completions", json.dumps({"model": "beta"}).encode(), conv="c1")
        self.models.turn(ask, Client())
        self.assertEqual(seen["key"], "c1")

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


class WithoutACard(TwoModels):
    """CARD_TURNS off: both models serve at once, as before."""

    def setUp(self):
        super().setUp()
        self.models.card = None

    def test_v1_models_has_no_load_state(self):
        for m in self.get("/v1/models")["data"]:
            self.assertNotIn("status", m)

    def test_each_model_answers_without_a_swap(self):
        self.assertEqual(self.ask("beta"), 200)
        self.assertEqual(self.swaps, [])

    def test_the_status_has_no_card(self):
        self.assertNotIn("card", self.get("/router/json"))


class CardWiring(TwoModels):
    """__main__.card_for: CARD_TURNS builds the Card, and its swap parks the
    old model's caches, runs SWAP_CMD OLD NEW and records the loaded model."""

    def setUp(self):
        super().setUp()
        self.models.card = None
        self.calls = self.root / "calls"
        self.cmd = self.root / "swap.sh"
        self.cmd.write_text(f'#!/bin/sh\necho "$1 $2" >> {self.calls}\n')
        self.cmd.chmod(0o755)
        self.env = {"CARD_TURNS": "1", "SWAP_CMD": str(self.cmd), "RUN": str(self.root)}

    def card(self, **env):
        import router.__main__ as main
        return main.card_for(self.models, dict(self.env, **env), Recorder())

    def test_without_card_turns_there_is_no_card(self):
        self.assertIsNone(self.card(CARD_TURNS="0"))

    def test_the_default_model_is_loaded_first(self):
        self.assertEqual(self.card().loaded, "alpha")

    def test_card_turn_sets_the_turn_and_defaults_to_15_minutes(self):
        self.assertEqual(self.card().turn, 900.0)
        self.assertEqual(self.card(CARD_TURN="1200").turn, 1200.0)

    def test_card_idle_sets_the_grace_and_defaults_to_a_minute(self):
        self.assertEqual(self.card().idle, 60.0)
        self.assertEqual(self.card(CARD_IDLE="30").idle, 30.0)

    def test_the_model_loaded_before_a_restart_is_loaded_again(self):
        (self.root / "card-loaded").write_text("beta\n")
        self.assertEqual(self.card().loaded, "beta")

    def test_a_swap_parks_runs_the_command_and_records_the_model(self):
        self.models.card = card = self.card()
        self.ask("alpha")
        wait_for(lambda: not self.models.pools["alpha"].turns)
        card.swap("alpha", "beta")
        self.assertEqual(self.calls.read_text(), "alpha beta\n")
        self.assertEqual((self.root / "card-loaded").read_text(), "beta\n")
        alpha = self.models.pools["alpha"]
        self.assertTrue(alpha.pins, "the turn left a pin")
        self.assertTrue(all(pin.get("parked") for pin in alpha.pins.values()),
                        "every live cache of alpha was parked")

    def test_a_swap_forgets_what_the_old_models_slots_held(self):
        # Its backends stopped: a slot that seems to hold a cache would skip
        # the recall at the next turn and read the whole prompt.
        self.models.card = card = self.card()
        self.ask("alpha")
        wait_for(lambda: not self.models.pools["alpha"].turns)
        alpha = self.models.pools["alpha"]
        self.assertTrue(any(pin["slot"] is not None for pin in alpha.pins.values()))
        card.swap("alpha", "beta")
        self.assertTrue(all(pin["slot"] is None for pin in alpha.pins.values()))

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


class AStreamThatDidNotWaitSaysNothingOfIt(unittest.TestCase):
    """A stream's headers go out before its wait ends, so an SSE comment
    says what it waited for. One that did not wait has nothing to say."""

    def test_no_wait_comment_without_a_wait(self):
        handler = router.Handler.__new__(router.Handler)
        handler.wfile = io.BytesIO()
        handler.streaming, handler.sending = True, threading.Lock()
        handler.wait = router.Wait()
        handler._forward = lambda *args, **kwargs: None
        handler.relay({"name": "b0"}, b"{}", "c1")
        self.assertEqual(handler.wfile.getvalue(), b"")


if __name__ == "__main__":
    unittest.main()


class AStreamWaitingForItsModelIsKeptAlive(TwoModels):
    """A request for the model off the card waits for its turn: up to a
    whole turn (CARD_TURN, 900 s) plus the swap. A client drops a quiet
    stream, so the stream opens and pings before that wait, not after it."""

    def setUp(self):
        super().setUp()
        pool = self.models.default_pool
        pool.tuning = replace(pool.tuning, ping_every=0.2)
        self.models.card.hold("alpha", 60)       # beta waits until the release
        self.addCleanup(self.models.card.release)

    def stream(self, model, path="/v1/chat/completions"):
        body = json.dumps({"model": model, "stream": True, "max_tokens": 2,
                           "messages": [{"role": "user", "content": "hello"}]})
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
