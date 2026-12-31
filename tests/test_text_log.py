"""The text log, through the real Handler and a stub backend: what a turn
writes, and that the log never changes or fails an answer."""

import contextlib
import io
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bin"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from router.textlog import TextLog, turns
from router.textlog.files import DayFiles
from test_end_to_end import EndToEnd, make_pool, wait_for

AGENT = "opencode/1.2.3"
SECRET = "sk-do-not-keep-this-key"
SYSTEM = "You are helpful."


def chat(conv, messages, **extra):
    return json.dumps({"model": "fake-model", "prompt_cache_key": conv,
                       "messages": messages, **extra}).encode()


def anthropic(messages, **extra):
    return json.dumps({"model": "fake-model", "system": SYSTEM,
                       "max_tokens": 64, "messages": messages,
                       **extra}).encode()


class TextLogCase(EndToEnd):

    def setUp(self):
        super().setUp()
        self.dir = Path(tempfile.mkdtemp(prefix="textlog-e2e-", dir=self.root))
        self.said = io.StringIO()

    def logged(self, texts=None):
        """A pool with its text log, behind the real Handler."""
        self.texts = texts or TextLog(self.dir)
        made = make_pool([self.stub("be")], texts=self.texts)
        self.pools.append(made)
        self.assertTrue(wait_for(lambda: all(b["up"] for b in made.backends)))
        made.backends[0]["config"] = {"build": "b4242"}
        return self.serve(made)

    def post(self, url, body, path="/v1/chat/completions", agent=AGENT):
        headers = {"Content-Type": "application/json",
                   "Authorization": f"Bearer {SECRET}", "x-api-key": SECRET,
                   "X-Claude-Code-Session-Id": "s-1234567890"}
        if agent:
            headers["User-Agent"] = agent
        request = urllib.request.Request(url + path, data=body,
                                         headers=headers, method="POST")
        with urllib.request.urlopen(request, timeout=30) as reply:
            return reply.status, reply.read()

    def written(self):
        self.assertTrue(self.texts.flush(10))
        return list(turns(self.dir))

    def text(self):
        return "".join(p.read_text() for p in self.dir.iterdir())


class WhatATurnWrites(TextLogCase):

    def test_a_stream_is_logged_whole(self):
        url = self.logged()
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": "hello"}]
        status, said = self.post(url, chat("c1", messages, stream=True,
                                           reasoning_effort="low"))
        self.assertEqual(status, 200)
        self.assertIn(b'"ok"', said)
        [turn] = self.written()
        self.assertEqual(turn["messages"], messages)
        self.assertEqual(turn["model"], "fake-model")
        self.assertEqual(turn["build"], "b4242")
        self.assertEqual(turn["path"], "/v1/chat/completions")
        self.assertEqual(turn["answer"], {
            "content": "ok", "reasoning": "", "tool_calls": [],
            "finish": "stop", "cut": None})
        self.assertEqual(turn["effort"], "low")

    def test_a_whole_reply_is_logged(self):
        url = self.logged()
        messages = [{"role": "user", "content": "hello"}]
        status, said = self.post(url, chat("c2", messages))
        self.assertEqual(json.loads(said)["choices"][0]["message"]["content"],
                         "ok")
        [turn] = self.written()
        self.assertEqual(turn["answer"]["content"], "ok")
        self.assertEqual(turn["answer"]["finish"], "stop")

    def test_an_anthropic_stream_and_whole_reply_are_logged(self):
        url = self.logged()
        first = [{"role": "user", "content": "hello"}]
        self.post(url, anthropic(first, stream=True), path="/v1/messages")
        second = first + [{"role": "assistant", "content": "ok"},
                          {"role": "user", "content": "again"}]
        self.post(url, anthropic(second), path="/v1/messages")
        kept = self.written()
        self.assertEqual([t["messages"] for t in kept], [first, second])
        self.assertEqual([t["system"] for t in kept], [SYSTEM, SYSTEM])
        self.assertEqual([t["answer"]["content"] for t in kept], ["ok", "ok"])
        self.assertEqual([t["answer"]["finish"] for t in kept],
                         ["end_turn", "end_turn"])
        self.assertEqual(kept[1]["after"], kept[0]["id"])

    def test_the_conversation_is_rebuilt_from_the_lines(self):
        url = self.logged()
        tools = [{"type": "function", "function": {"name": "read"}}]
        one = [{"role": "user", "content": "a"}]
        two = one + [{"role": "assistant", "content": "ok"},
                     {"role": "user", "content": "b"}]
        three = [{"role": "user", "content": "a summary"}]
        for messages in (one, two, three):
            self.post(url, chat("c3", messages, tools=tools, stream=True))
        kept = self.written()
        self.assertEqual([t["messages"] for t in kept], [one, two, three])
        self.assertEqual([t["tools"] for t in kept], [tools] * 3)

    def test_headers_and_keys_are_never_kept(self):
        url = self.logged()
        self.post(url, chat("c4", [{"role": "user", "content": "hi"}]))
        self.written()
        text = self.text()
        self.assertIn('"hi"', text)
        for leak in (SECRET, "Bearer", AGENT):
            self.assertNotIn(leak, text)

    def test_curl_and_urllib_requests_are_left_out(self):
        url = self.logged()
        for agent in ("curl/8.5.0", None):     # None: urllib's own
            self.post(url, chat("c5", [{"role": "user", "content": "hi"}]),
                      agent=agent)
        self.assertEqual(self.written(), [])


class NeverInTheWay(TextLogCase):

    def test_a_write_error_does_not_fail_the_answer(self):
        blocker = self.dir / "a-file"
        blocker.write_text("")
        url = self.logged(TextLog(blocker / "texts"))
        with contextlib.redirect_stdout(self.said):
            status, said = self.post(url, chat("c6", [
                {"role": "user", "content": "hi"}], stream=True))
            self.assertTrue(self.texts.flush(10))
        self.assertEqual(status, 200)
        self.assertIn(b'"ok"', said)
        self.assertIn("text log: could not write", self.said.getvalue())

    def test_a_full_queue_does_not_fail_or_slow_the_answer(self):
        gate = threading.Event()
        self.addCleanup(gate.set)
        url = self.logged(TextLog(self.dir, maxsize=1))
        with contextlib.redirect_stdout(self.said), mock.patch.object(
                DayFiles, "write", side_effect=lambda *a: gate.wait(10)):
            began = time.monotonic()
            for n in range(4):
                status, said = self.post(url, chat("c7", [
                    {"role": "user", "content": f"hi {n}"}]))
                self.assertEqual(status, 200)
                self.assertEqual(json.loads(said)["choices"][0]["message"]
                                 ["content"], "ok")
            took = time.monotonic() - began
            gate.set()
            self.assertTrue(self.texts.flush(10))
        self.assertLess(took, 9)
        self.assertIn("the queue is full", self.said.getvalue())

if __name__ == "__main__":
    unittest.main()
