"""The two maps a run leaves: the copies of conversations, and the
openings."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import router

ROWS = [{"conv": "a", "file": "a.park", "tokens": 9, "bytes": 1, "turns": 1}]


class TheMapOfConversations(unittest.TestCase):

    def setUp(self):
        root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, root)
        self.store = router.Store(root)
        self.store.slots.mkdir()
        self.new = self.store.slots / "conversations.json"
        self.old = self.store.slots / "pins.json"

    def test_it_is_written_as_conversations_json(self):
        self.assertTrue(self.store.write_conversations(ROWS))
        self.assertEqual(json.loads(self.new.read_text()), ROWS)
        self.assertEqual(self.store.read_conversations(), ROWS)

    def test_a_pins_json_of_an_older_run_is_read_once_and_replaced(self):
        self.old.write_text(json.dumps(ROWS))
        self.assertEqual(self.store.read_conversations(), ROWS)
        self.assertEqual(json.loads(self.new.read_text()), ROWS)
        self.assertFalse(self.old.exists())
        self.assertEqual(self.store.read_conversations(), ROWS)

    def test_the_new_map_wins_over_an_old_one(self):
        self.new.write_text(json.dumps(ROWS))
        self.old.write_text(json.dumps([]))
        self.assertEqual(self.store.read_conversations(), ROWS)

    def test_the_old_map_stays_when_the_new_one_cannot_be_written(self):
        """Deleted first, the copies it vouched for are gone at the next
        start too."""
        self.old.write_text(json.dumps(ROWS))
        with mock.patch("os.replace", side_effect=OSError("disk full")):
            self.assertEqual(self.store.read_conversations(), ROWS)
        self.assertTrue(self.old.exists())
        self.assertFalse(self.new.exists())

    def test_no_map_is_no_rows(self):
        self.assertEqual(self.store.read_conversations(), [])
        self.assertFalse(self.new.exists())


if __name__ == "__main__":
    unittest.main()
