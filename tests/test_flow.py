"""Tests for the flow recorder behind the flow dashboard.

A turn walks queued -> prefill -> generate -> done. The
recorder keeps one live row per turn and a newest-first log, so an
animation can replay transitions that happened between two payload pushes.
"""
import atexit
import pathlib
import shutil
import sys
import unittest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "bin"))

import tempfile
import router

class SANDBOX:
    """What this test run is wired to.

    A Pool is handed its store, its tuning and its event log, so there is no
    module state to redirect and nothing to put back. One sandbox serves the
    whole file, under the temporary directory, and a case wanting its own
    builds another. Without this a case would reach the checkout's own
    run/slots, where a live router keeps parked copies worth hundreds of
    gigabytes and a stray conversations.json tells adopt() to delete every copy it does
    not name.
    """

    store = router.Store(tempfile.mkdtemp(prefix="router-run-"))
    tuning = router.Tuning()
    events = router.EventLog(on=False)

# Nothing else deletes this. The path is read now rather than at exit, because
# a case may point SANDBOX.store somewhere else and put it back.
atexit.register(shutil.rmtree, SANDBOX.store.run, ignore_errors=True)


def make_pool(backends, **kw):
    """A Pool wired to the sandbox. A case that wants another store, tuning or
    event log passes it, and that one wins."""
    kw.setdefault("store", SANDBOX.store)
    kw.setdefault("tuning", SANDBOX.tuning)
    kw.setdefault("events", SANDBOX.events)
    return router.Pool(backends, **kw)


class ARowIsKeyedByItsTurnsNumber(unittest.TestCase):
    """A live row belongs to one turn. It shows the turn's conversation."""

    def setUp(self):
        self.flow = router.Flow()

    def test_a_turn_of_a_conversation_is_keyed_by_its_number(self):
        self.flow.note(router.Turn(7, "conv-a"), "prefill", "cpu0_0", 0)
        self.assertEqual(list(self.flow.live), [7])
        self.assertEqual(self.flow.report()["live"][0]["conv"], "conv-a")

    def test_a_turn_with_no_conversation_is_keyed_by_its_number(self):
        self.flow.note(router.Turn(8), "prefill", "cpu0_0", 0)
        self.assertEqual(list(self.flow.live), [8])
        self.assertIsNone(self.flow.report()["live"][0]["conv"])

    def test_two_turns_of_one_conversation_are_two_rows(self):
        ahead, behind = router.Turn(7, "conv-a"), router.Turn(8, "conv-a")
        self.flow.note(ahead, "generate", "cpu0_0", 0)
        self.flow.note(behind, "queued")
        self.flow.note(behind, "done")
        self.assertEqual([(r["turn"], r["stage"]) for r in self.flow.report()["live"]],
                         [(7, "generate")])


class ATurnWalksItsStages(unittest.TestCase):
    def setUp(self):
        self.flow = router.Flow()
        self.turn = router.Turn(7, "conv-a")

    def test_each_stage_lands_in_live_and_log(self):
        self.flow.note(self.turn, "queued")
        self.flow.note(self.turn, "prefill", "cpu0_0", 2)
        live = self.flow.report()["live"]
        self.assertEqual(len(live), 1)
        self.assertEqual(live[0]["stage"], "prefill")
        self.assertEqual(live[0]["backend"], "cpu0_0")
        self.assertEqual(live[0]["slot"], 2)
        log = self.flow.report()["log"]
        self.assertEqual([row["stage"] for row in log], ["prefill", "queued"])

    def test_since_survives_the_walk_and_changed_follows_it(self):
        self.flow.note(self.turn, "queued")
        since = self.flow.report()["live"][0]["since"]
        self.flow.note(self.turn, "generate", "gpu0_0", 0)
        row = self.flow.report()["live"][0]
        self.assertEqual(row["since"], since)
        self.assertGreaterEqual(row["changed"], since)

    def test_a_note_of_the_same_place_moves_nothing(self):
        self.flow.note(self.turn, "prefill", "cpu0_0", 1)
        self.flow.note(self.turn, "prefill", "cpu0_0", 1)
        self.assertEqual(len(self.flow.report()["log"]), 1)

    def test_done_leaves_live_and_ends_the_log(self):
        self.flow.note(self.turn, "queued")
        self.flow.note(self.turn, "generate", "gpu0_0", 0)
        self.flow.note(self.turn, "done")
        report = self.flow.report()
        self.assertEqual(report["live"], [])
        self.assertEqual(report["log"][0]["stage"], "done")
        self.assertEqual(report["log"][0]["backend"], "gpu0_0")

    def test_done_without_a_row_records_nothing(self):
        self.flow.note(self.turn, "done")
        self.assertEqual(self.flow.report(), {"live": [], "log": []})

    def test_every_row_of_a_typed_turn_wears_its_kind(self):
        typed = router.Turn(7, "conv-a", "typed")
        self.flow.note(typed, "prefill", "cpu0_0", 1)
        self.flow.note(typed, "generate", "cpu0_0", 1)
        self.assertEqual(self.flow.report()["live"][0]["kind"], "typed")
        self.flow.note(typed, "done")
        self.assertEqual([row["kind"] for row in self.flow.report()["log"]],
                         ["typed"] * 3)

    def test_an_ordinary_turn_wears_no_label(self):
        self.flow.note(self.turn, "prefill", "cpu0_0", 1)
        self.assertIsNone(self.flow.report()["live"][0]["kind"])


class ATurnWithNoConversation(unittest.TestCase):
    """The router ran it, so it has a row."""

    def setUp(self):
        self.flow = router.Flow()

    def test_it_has_a_live_row_and_its_place_names_it(self):
        self.flow.note(router.Turn(7), "prefill", "cpu0_0", 1)
        self.assertEqual([(r["conv"], r["turn"]) for r in self.flow.report()["live"]],
                         [(None, 7)])
        self.assertEqual(self.flow.turn_at("cpu0_0", 1), 7)

    def test_two_such_turns_are_two_rows(self):
        self.flow.note(router.Turn(7), "prefill", "cpu0_0", 0)
        self.flow.note(router.Turn(8), "prefill", "cpu0_0", 1)
        self.flow.note(router.Turn(7), "done")
        self.assertEqual([r["turn"] for r in self.flow.report()["live"]], [8])
        self.assertEqual(self.flow.report()["log"][0]["turn"], 7)

    def test_its_start_is_noted(self):
        self.flow.note(router.Turn(7), "prefill", "cpu0_0", 1)
        self.flow.note_start(router.Turn(7), "cold")
        self.assertEqual(self.flow.report()["live"][0]["started"], "cold")


class ARowNamesItsTurn(unittest.TestCase):
    """The dashboard joins a turn's parts by its number, not by time."""

    def setUp(self):
        self.flow = router.Flow()

    def test_every_stage_names_the_number(self):
        turn = router.Turn(7, "conv-a")
        for stage in ("queued", "prefill", "generate", "done"):
            self.flow.note(turn, stage, "cpu0_0", 1)
        report = self.flow.report()
        self.assertEqual([row["turn"] for row in report["log"]], [7] * 4)

    def test_the_next_turn_of_a_conversation_has_its_own_number(self):
        self.flow.note(router.Turn(7, "conv-a"), "queued")
        self.flow.note(router.Turn(7, "conv-a"), "done")
        self.flow.note(router.Turn(8, "conv-a"), "queued")
        self.assertEqual([row["turn"] for row in self.flow.report()["log"]], [8, 7, 7])

    def test_the_turn_in_a_place(self):
        self.flow.note(router.Turn(7, "conv-a"), "generate", "gpu0_0", 0)
        self.flow.note(router.Turn(8, "conv-b"), "prefill", "cpu0_0", 1)
        self.assertEqual([self.flow.turn_at("gpu0_0", 0), self.flow.turn_at("cpu0_0", 1),
                          self.flow.turn_at("cpu0_0", 0)], [7, 8, None])


class ALiveRowSaysHowItsTurnStarted(unittest.TestCase):
    """The router knows the start before the read, so the board need not guess it."""

    def setUp(self):
        self.flow = router.Flow()

    def test_the_start_stays_on_the_live_row_until_the_turn_ends(self):
        turn = router.Turn(7, "conv-a")
        self.flow.note(turn, "prefill", "cpu0_0", 1)
        self.assertIsNone(self.flow.report()["live"][0]["started"])
        self.flow.note_start(turn, "recall")
        self.flow.note(turn, "generate", "cpu0_0", 1)
        self.assertEqual(self.flow.report()["live"][0]["started"], "recall")
        self.assertTrue(all("started" not in row for row in self.flow.report()["log"]))

    def test_the_next_turn_starts_with_no_start(self):
        turn = router.Turn(7, "conv-a")
        self.flow.note(turn, "prefill", "cpu0_0", 1)
        self.flow.note_start(turn, "recall")
        self.flow.note(turn, "done")
        self.flow.note(router.Turn(8, "conv-a"), "queued")
        self.assertIsNone(self.flow.report()["live"][0]["started"])

    def test_a_turn_with_no_live_row_is_not_noted(self):
        self.flow.note_start(router.Turn(7, "conv-a"), "cold")
        self.assertEqual(self.flow.report(), {"live": [], "log": []})


class TwoTurnsOfOneConversation(unittest.TestCase):
    def test_the_next_turn_replaces_the_last_and_keeps_both_in_the_log(self):
        flow = router.Flow()
        first, second = router.Turn(7, "conv-a"), router.Turn(8, "conv-a")
        flow.note(first, "queued")
        flow.note(first, "generate", "gpu0_0", 0)
        flow.note(first, "done")
        flow.note(second, "queued")
        live = flow.report()["live"]
        self.assertEqual(len(live), 1)
        self.assertEqual(live[0]["stage"], "queued")
        log = flow.report()["log"]
        self.assertEqual([row["stage"] for row in log],
                         ["queued", "done", "generate", "queued"])

    def test_the_log_is_bounded(self):
        flow = router.Flow()
        for i in range(SANDBOX.tuning.flow_log + 40):
            flow.note(router.Turn(i, f"conv-{i}"), "queued")
        self.assertEqual(len(flow.report()["log"]), SANDBOX.tuning.flow_log)


if __name__ == "__main__":
    unittest.main()
