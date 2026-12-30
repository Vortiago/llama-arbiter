"""Each part of the feed that belongs to a turn names the turn's number.

The dashboard joins a turn's stages, its request row, its file moves and its
slot by that number. Before it had one, it matched them by time windows and
by name prefixes, and those guesses were wrong at the edges.
"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bin"))

import router
from test_turn import FakeClient, one_backend, parked_copy, prompt


def ask(conv, body=None):
    return router.Ask("/v1/chat/completions", body or prompt(10), conv)


class ATurnNamesItsNumber(unittest.TestCase):
    def test_its_stages_and_its_request_name_one_number(self):
        pool = one_backend()
        pool.turn(ask("c1"), FakeClient())
        status = pool.status()
        numbers = {row["turn"] for row in status["flow"]["log"]}
        self.assertEqual(numbers, {status["recent_requests"][0]["turn"]})
        self.assertIsInstance(numbers.pop(), int)

    def test_two_turns_have_two_numbers(self):
        pool = one_backend()
        pool.turn(ask("c1"), FakeClient())
        pool.turn(ask("c1"), FakeClient())
        first, second = (r["turn"] for r in pool.status()["recent_requests"])
        self.assertNotEqual(first, second)


if __name__ == "__main__":
    unittest.main()
