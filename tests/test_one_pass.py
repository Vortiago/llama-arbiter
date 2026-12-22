"""One call reads and answers when the turn has nowhere else to generate.

The router reads a prompt in a pass of its own so that it can choose the
generator afterwards. A model with one backend has nothing to choose, and the
second call renders and tokenizes the whole prompt again.
"""
import json
import socket
import threading
import unittest
import urllib.request
from dataclasses import replace

from test_end_to_end import SANDBOX, EndToEnd as _EndToEnd, wait_for

import router  # noqa: F401 - test_end_to_end puts it on the path

CHAT, MESSAGES = "/v1/chat/completions", "/v1/messages"


class OneBackend(_EndToEnd):
    """A pool of one backend that reads and generates."""

    def setUp(self):
        super().setUp()
        SANDBOX.tuning = replace(SANDBOX.tuning, ping_every=0.05)
        self.the_pool = self.pool([self.stub("gpu", 0)])
        self.url = self.serve(self.the_pool)

    def ask(self, conv, text="hello", path=CHAT, **extra):
        body = dict(json.loads(self.body(conv, text)), max_tokens=64, **extra)
        if path == MESSAGES:
            body["messages"] = body["messages"][1:]
        request = urllib.request.Request(
            self.url + path, data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=30) as reply:
            return reply.read()

    def finished(self, count=1):
        self.assertTrue(wait_for(lambda: len(self.the_pool.recent_requests) >= count),
                        "the turn never finished")
        return self.the_pool.recent_requests[0]


class ATurnOnOneBackendIsOneCall(OneBackend):
    def test_every_route_streamed_or_not(self):
        for path in (CHAT, MESSAGES):
            for stream in (False, True):
                with self.subTest(path=path, stream=stream):
                    before = len(self.gpu.chats)
                    said = self.ask(f"c{path[4:8]}{stream}", path=path, stream=stream)
                    self.assertIn(b"ok", said)
                    self.assertEqual([c["probe"] for c in self.gpu.chats[before:]],
                                     [False])

    def test_the_call_names_the_slot_the_cache_was_put_in(self):
        self.ask("c1")
        self.assertEqual([c["named"] for c in self.gpu.chats], [True])

    def test_the_client_is_not_shown_the_routers_own_fields(self):
        """The router asks for `verbose` in a read pass. A reply must not
        carry what only that asks for."""
        self.assertNotIn("__verbose", json.loads(self.ask("c1")))

    def test_the_next_turn_starts_from_the_slot(self):
        self.ask("c1", "hello")
        self.ask("c1", "hello, and go on")
        self.assertEqual(self.finished(2)["started"], "warm slot")
        self.assertGreater(self.gpu.chats[-1]["cached"], 0)

    def test_the_record_says_what_the_one_call_read(self):
        for path, stream in ((CHAT, False), (CHAT, True), (MESSAGES, False),
                             (MESSAGES, True)):
            with self.subTest(path=path, stream=stream):
                count = len(self.the_pool.recent_requests) + 1
                self.ask(f"r{path[4:8]}{stream}", f"{count} " + "x" * 4000,
                         path, stream=stream)
                row, call = self.finished(count), self.gpu.chats[-1]
                self.assertEqual((row["read"], row["reused"]),
                                 (call["read"], call["cached"]))
                self.assertGreater(row["read"], 0)


    def test_an_anthropic_client_is_told_what_the_backend_counted(self):
        """The backend counted the read itself, in the call that did it."""
        usage = json.loads(self.ask("c1", "x" * 4000, MESSAGES))["usage"]
        call = self.gpu.chats[-1]
        self.assertEqual((usage["input_tokens"], usage["cache_read_input_tokens"]),
                         (call["read"], call["cached"]))
        self.assertNotIn("cache_creation_input_tokens", usage)


class TheReplyBeginsWithItsFirstEvent(OneBackend):
    """A stream has its headers, and the backend's own keep-alives, before the
    prompt is read. Neither says that the read is over."""

    def setUp(self):
        super().setUp()
        self.reads, self.writes = threading.Event(), threading.Event()
        self.addCleanup(self.writes.set)
        self.addCleanup(self.reads.set)
        self.gpu.says = self.says

    def says(self):
        yield b":\n\n"
        self.reads.wait(20)
        yield b'data: {"choices": [{"index": 0, "delta": {"content": "ok"}}]}\n\n'
        self.writes.wait(20)

    def stage(self):
        with self.the_pool.cv:
            live = self.the_pool.flow.report()["live"]
        return live[0]["stage"] if live else None

    def begin(self):
        body = dict(json.loads(self.body("c1")), stream=True)
        raw = json.dumps(body).encode()
        client = socket.create_connection(
            ("127.0.0.1", int(self.url.rsplit(":", 1)[1])))
        self.addCleanup(client.close)
        client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: r\r\n"
                       b"Content-Length: %d\r\n\r\n" % len(raw) + raw)
        self.assertTrue(wait_for(lambda: self.gpu.chats))
        return client

    def test_the_stage_and_the_slot_wait_for_it(self):
        self.begin()
        self.assertFalse(wait_for(lambda: self.stage() != "prefill", patience=0.5))
        self.assertIsNone(self.the_pool.pins["c1"]["slot"])
        self.reads.set()
        self.assertTrue(wait_for(lambda: self.stage() == "generate"))
        self.assertEqual(self.the_pool.pins["c1"]["slot"], 0)

    def test_a_client_that_leaves_after_it_has_nothing_to_save(self):
        """The whole prompt is in the slot, and the next turn finds it there."""
        client = self.begin()
        self.reads.set()
        self.assertTrue(wait_for(lambda: self.stage() == "generate"))
        client.close()
        self.finished()
        self.assertEqual(self.gpu.saves, [])
        self.assertEqual(self.the_pool.pins["c1"]["slot"], 0)
        self.assertEqual(self.backend(self.the_pool, "gpu")["busy"], 0)


class AClientThatLeavesDuringTheOneCall(OneBackend):
    """The read inside the call can take tens of minutes. The backend must
    stop when nobody waits, and what it read must be kept for the retry."""

    def leave_mid_read(self, stream):
        self.gpu.hold()
        body = dict(json.loads(self.body("quitter", "x" * 4000)), stream=stream)
        raw = json.dumps(body).encode()
        client = socket.create_connection(
            ("127.0.0.1", int(self.url.rsplit(":", 1)[1])))
        self.addCleanup(client.close)
        client.sendall(b"POST /v1/chat/completions HTTP/1.1\r\nHost: r\r\n"
                       b"Content-Type: application/json\r\n"
                       b"Content-Length: %d\r\n\r\n" % len(raw) + raw)
        self.assertTrue(wait_for(lambda: any(s.busy for s in self.gpu.slots)),
                        "the backend never started")
        if stream:
            self.assertIn(b": ping", self.read_until(client, b": ping"))
        client.close()
        self.assertTrue(wait_for(lambda: self.gpu.cancelled == 1),
                        "the backend went on reading for nobody")
        self.finished()
        self.assertEqual(self.backend(self.the_pool, "gpu")["busy"], 0)
        self.assertEqual(self.gpu.saves, ["quitter.park"])

    @staticmethod
    def read_until(client, wanted):
        client.settimeout(5)
        said = b""
        while wanted not in said:
            piece = client.recv(4096)
            if not piece:
                break
            said += piece
        return said

    def test_a_streamed_turn(self):
        self.leave_mid_read(stream=True)

    def test_a_turn_that_is_not_streamed(self):
        self.leave_mid_read(stream=False)


class ATurnWithSomewhereElseToGoIsReadFirst(_EndToEnd):
    """The better generator may be down now and up when the read ends, so a
    turn that could move there still reads in a pass of its own."""

    def test_a_generator_that_is_down_still_counts(self):
        pool = self.pool([self.stub("gpu", 0), self.stub("cpu", 1)])
        url = self.serve(pool)
        self.gpu.down = True
        self.assertTrue(wait_for(lambda: not self.backend(pool, "gpu")["up"]))
        self.turn(url, "c1")
        self.assertEqual([c["probe"] for c in self.cpu.chats], [True, False])


if __name__ == "__main__":
    unittest.main()
