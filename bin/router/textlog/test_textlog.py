"""The text log is off unless set, leaves test requests out, and never
blocks or fails a turn."""

import contextlib
import io
import json
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from router.pool.turn import Ask
from router.textlog import TextLog
from router.textlog.files import DayFiles
from router.testing import make_pool

BODY = json.dumps({"model": "m", "messages": [
    {"role": "user", "content": "hi"}]}).encode()


class Client:
    def __init__(self, agent="opencode/1.0"):
        self.agent = agent


def record(text="hi", at=None):
    return {"time": time.time() if at is None else at, "conv": "c",
            "messages": [{"role": "user", "content": text}],
            "answer": {"content": "ok"}}


class TextLogCase(unittest.TestCase):

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="textlog-"))
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.said = io.StringIO()
        quiet = contextlib.redirect_stdout(self.said)
        quiet.__enter__()
        self.addCleanup(quiet.__exit__, None, None, None)


class OffByDefault(TextLogCase):

    def test_unset_is_off_and_starts_no_thread(self):
        before = {t.name for t in threading.enumerate()}
        log = TextLog.from_env({"TEXT_LOG_DIR": " "})
        self.assertFalse(log.on)
        self.assertIsNone(log.listen(Ask("/v1/chat/completions", BODY),
                                     Client()))
        log.keep(record())
        self.assertTrue(log.flush(1))
        self.assertNotIn("text-log", {t.name for t in threading.enumerate()}
                         - before)

    def test_a_pool_keeps_no_text_unless_it_is_given_a_log(self):
        pool = make_pool([{"name": "cpu", "url": "http://cpu"}], watch=False)
        self.assertFalse(pool.texts.on)

    def test_set_names_the_folder_and_the_limit(self):
        log = TextLog.from_env({"TEXT_LOG_DIR": str(self.dir / "t"),
                                "TEXT_LOG_LIMIT_GB": "2"})
        self.assertTrue(log.on)
        self.assertEqual(log.files.directory, self.dir / "t")
        self.assertEqual(log.files.limit, 2 * 1024 ** 3)

    def test_the_limit_is_50_gb_by_default(self):
        log = TextLog.from_env({"TEXT_LOG_DIR": str(self.dir)})
        self.assertEqual(log.files.limit, 50 * 1024 ** 3)


class WhatIsListenedTo(TextLogCase):

    def setUp(self):
        super().setUp()
        self.log = TextLog(self.dir)

    def test_a_chat_request_is_heard(self):
        for path in ("/v1/chat/completions", "/v1/messages"):
            self.assertIsNotNone(self.log.listen(Ask(path, BODY), Client()))

    def test_curl_and_urllib_are_left_out(self):
        for agent in ("curl/8.5.0", "Python-urllib/3.13"):
            self.assertIsNone(self.log.listen(
                Ask("/v1/chat/completions", BODY), Client(agent)))

    def test_a_body_without_messages_is_left_out(self):
        for body in (b'{"prompt": "hi"}', b"junk", b"[]"):
            self.assertIsNone(self.log.listen(
                Ask("/v1/completions", body), Client()))

    def test_a_typed_question_is_left_out(self):
        self.assertIsNone(self.log.listen(
            Ask("/v1/chat/completions", BODY, plan={"questions": []}),
            Client()))


class NeverInTheWay(TextLogCase):

    def test_a_full_queue_drops_with_one_line_and_does_not_block(self):
        gate = threading.Event()
        log = TextLog(self.dir, maxsize=1)
        with mock.patch.object(DayFiles, "write",
                               side_effect=lambda *a: gate.wait(10)):
            began = time.monotonic()
            for n in range(5):
                log.keep(record(f"q{n}"))
            took = time.monotonic() - began
            gate.set()
            self.assertTrue(log.flush(10))
        self.assertLess(took, 1.0)
        self.assertGreaterEqual(log.dropped, 3)
        self.assertEqual(self.said.getvalue().count("queue is full"),
                         log.dropped)

    def test_a_turn_that_began_yesterday_is_written_in_todays_file(self):
        """A turn that began before midnight and ended after one that began
        after it once opened yesterday's file again, and packed today's."""
        log = TextLog(self.dir)
        log.keep(record("today"))
        log.keep(record("began yesterday", at=time.time() - 86400))
        self.assertTrue(log.flush(10))
        self.assertEqual([p.suffix for p in self.dir.iterdir()], [".jsonl"])
        self.assertIn("began yesterday", next(self.dir.iterdir()).read_text())

    def test_a_write_error_gives_one_line_and_the_log_goes_on(self):
        log = TextLog(self.dir)
        full = OSError(28, "No space left on device")
        with mock.patch.object(DayFiles, "write", side_effect=full):
            log.keep(record("lost"))
            self.assertTrue(log.flush(10))
        self.assertEqual(self.said.getvalue().count("could not write"), 1)
        log.keep(record("kept"))
        self.assertTrue(log.flush(10))
        text = "".join(p.read_text() for p in self.dir.iterdir())
        self.assertIn("kept", text)
        # The conversation starts again: no line names one that was lost.
        turns = [json.loads(line) for line in text.splitlines() if line]
        self.assertEqual([t["after"] for t in turns], [None])

    def test_a_folder_that_cannot_be_made_gives_one_line(self):
        blocker = self.dir / "file"
        blocker.write_text("")
        log = TextLog(blocker / "texts")
        log.keep(record())
        self.assertTrue(log.flush(10))
        self.assertEqual(self.said.getvalue().count("could not write"), 1)


if __name__ == "__main__":
    unittest.main()
