"""The small parts of a turn: what it writes down, and how it says it started."""
import pathlib
import shutil
import tempfile
import unittest

import router
from router.testing import SANDBOX


class ARequestCanBeWrittenDown(unittest.TestCase):
    """A prompt that keeps re-reading is one whose start has changed.

    Nothing else in the router says what changed, so for debugging it can
    write the bodies down and let two turns be compared offline. Off unless a
    directory is named, because these hold the whole conversation."""

    def setUp(self):
        self.root = pathlib.Path(tempfile.mkdtemp(prefix="capture-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.keep = SANDBOX.tuning.capture_keep

    def test_nothing_is_written_when_no_directory_is_named(self):
        router.capture(None, "conv", b'{"a":1}', self.keep)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_the_body_is_written_when_a_directory_is_named(self):
        router.capture(self.root, "abc", b'{"a":1}', self.keep)
        written = list(self.root.glob("*.json"))
        self.assertEqual(len(written), 1)
        self.assertEqual(written[0].read_bytes(), b'{"a":1}')
        self.assertIn("abc", written[0].name)

    def test_only_the_newest_of_a_conversation_are_kept(self):
        for n in range(self.keep + 5):
            router.capture(self.root, "busy", b'{"n":%d}' % n, self.keep)
        self.assertEqual(len(list(self.root.glob("*.json"))), self.keep)

    def test_a_busy_conversation_does_not_push_out_a_quiet_one(self):
        """The quiet client is the one being looked for.

        OpenCode sends a turn an hour and Claude Code sends one a minute. Kept
        as one list, the hourly body was gone both times it was wanted."""
        router.capture(self.root, "quiet", b'{"quiet":1}', self.keep)
        for n in range(self.keep + 5):
            router.capture(self.root, "busy", b'{"n":%d}' % n, self.keep)
        self.assertEqual([p.read_bytes() for p in self.root.glob("*-quiet.json")],
                         [b'{"quiet":1}'])


class HowARequestStarted(unittest.TestCase):
    """The dashboard's caching view names what each request extended."""

    def test_its_own_copy_back_from_disk(self):
        self.assertEqual(router.how_started(False, True, False), "recalled")

    def test_a_saved_opening(self):
        self.assertEqual(router.how_started(False, False, True), "saved prompt")

    def test_its_own_cache_still_in_a_slot(self):
        self.assertEqual(router.how_started(True, False, False), "warm slot")

    def test_nothing(self):
        self.assertEqual(router.how_started(False, False, False), "cold")
