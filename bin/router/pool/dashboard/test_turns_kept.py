"""The dashboard keeps each turn whole for the Turns card's window."""
import unittest
from dataclasses import replace
from unittest import mock

import router
from router import kinds
from router.testing import SANDBOX, make_pool

KEEP = 600.0
TUNING = replace(SANDBOX.tuning, turns_keep=KEEP, flow_log=3, recent_requests=2,
                 recent_files=2, turns_most=50)


class Clock:
    """The router's clock, set by the case."""

    def __init__(self, at):
        self.at = at
        patcher = mock.patch("time.time", lambda: self.at)
        patcher.start()
        self.stop = patcher.stop


class TurnsKept(unittest.TestCase):
    def setUp(self):
        self.pool = make_pool([{"name": "cpu", "url": "http://cpu"}], tuning=TUNING, watch=False)
        self.be = self.pool.backends[0]
        self.clock = Clock(1000.0)
        self.addCleanup(self.clock.stop)

    def turn(self, number, took=10.0, park=True):
        """One turn of its own conversation, from now until `took` later."""
        note, turn = self.pool.dashboard, router.Turn(number, f"conv-{number}")
        note.note_stage(turn, "queued")
        note.note_file(kinds.RECALL, turn.conv, self.be, 0, 5, number)
        note.note_stage(turn, "prefill", "cpu", 0)
        self.clock.at += took
        note.note_request(turn.conv, self.be, "/v1/messages", took, 0.0, "cold", 10, turn=number)
        note.note_stage(turn, "done")
        if park:
            note.note_file(kinds.PARK, turn.conv, self.be, 0, 5, number)
        self.clock.at += 1.0
        return turn

    def rows(self, number):
        status = self.pool.status()
        lists = status["flow"]["log"], status["recent_requests"], status["recent_files"]
        return [[r["stage"] if "stage" in r else r.get("did", "request")
                 for r in rows if r["turn"] == number] for rows in lists]

    def test_a_turn_in_the_window_stays_whole_past_the_counts(self):
        self.turn(1, took=50.0)
        for number in range(2, 12):
            self.turn(number)
        self.assertEqual(self.rows(1), [["done", "prefill", "queued"], ["request"],
                                        [kinds.PARK, kinds.RECALL]])

    def test_a_turn_longer_than_the_window_keeps_its_first_file_move(self):
        """Its recall is older than the window and it saved nothing at its end:
        its end in the other lists keeps the recall."""
        self.turn(1, took=KEEP + 100.0, park=False)
        for number in range(2, 12):
            self.turn(number, took=1.0)
        self.assertEqual(self.rows(1), [["done", "prefill", "queued"], ["request"], [kinds.RECALL]])

    def test_a_turn_that_ended_before_the_window_goes(self):
        self.turn(1)
        self.clock.at += KEEP
        for number in range(2, 5):
            self.turn(number)
        self.assertEqual(self.rows(1), [[], [], []])

    def test_an_idle_router_keeps_its_last_window(self):
        """The Turns card ends at the last turn's end, so the rows stay
        while nothing new comes."""
        for number in range(1, 5):
            self.turn(number)
        self.clock.at += 10 * KEEP
        self.assertEqual(self.rows(1), [["done", "prefill", "queued"], ["request"],
                                        [kinds.PARK, kinds.RECALL]])

    def test_a_live_turn_stays_whatever_its_age(self):
        waits = router.Turn(1, "conv-1")
        self.pool.dashboard.note_stage(waits, "queued")
        for number in range(2, 6):
            self.turn(number)
        self.clock.at += 10 * KEEP
        self.assertEqual(self.rows(1)[0], ["queued"])

    def test_each_list_keeps_its_most_rows(self):
        for number in range(1, 30):
            self.turn(number, took=1.0)
        status = self.pool.status()
        for rows in status["flow"]["log"], status["recent_requests"], status["recent_files"]:
            self.assertLessEqual(len(rows), TUNING.turns_most)
        self.assertEqual(len(status["flow"]["log"]), TUNING.turns_most)

    def test_the_status_says_how_long_it_keeps_turns(self):
        self.assertEqual(self.pool.status()["turns_keep"], KEEP)


if __name__ == "__main__":
    unittest.main()
