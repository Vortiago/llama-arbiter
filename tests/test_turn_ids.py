"""Each part of the feed that belongs to a turn names the turn's number.

The dashboard joins a turn's stages, its request row, its file moves and its
slot by that number. Before it had one, it matched them by time windows and
by name prefixes, and those guesses were wrong at the edges.
"""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bin"))

import router
from test_turn import FakeClient, make_pool, one_backend, parked_copy, prompt, with_system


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


class AFileMoveNamesTheTurnItServes(unittest.TestCase):
    def turn(self, pool, conv, body=None):
        pool.turn(ask(conv, body), FakeClient())
        return pool.dashboard.requests[0]["turn"]

    def test_a_recall_names_the_turn_it_starts(self):
        pool = one_backend()
        pool.pins["c1"] = parked_copy()
        number = self.turn(pool, "c1")
        self.assertEqual([(f["did"], f["turn"]) for f in pool.dashboard.files],
                         [("recall", number)])

    def test_a_recalled_opening_names_the_turn_it_starts(self):
        pool = one_backend()
        body = with_system("rules " * 500)
        cuts = router.prompt_cuts(router.fields_of(body))[0]
        pool.openings.shelf.files[cuts[0][1]] = "base-x.park"
        number = self.turn(pool, "c1", body)
        self.assertEqual([(f["did"], f["turn"]) for f in pool.dashboard.files],
                         [("recall opening", number)])

    def test_a_copy_names_the_turn_it_holds_when_a_later_turn_makes_it(self):
        """The copy is made when another conversation needs the slot, long
        after the turn it holds has ended."""
        pool = one_backend()
        pool.backends[0].update(slots=1)
        number = self.turn(pool, "c1", prompt(40_000))
        self.turn(pool, "c2")
        parks = [f for f in pool.dashboard.files if f["did"] == "park"]
        self.assertEqual([(f["name"], f["turn"]) for f in parks], [("c1", number)])


class AHandoffKeepsOneNumber(unittest.TestCase):
    """One slot reads the turn and another writes it. It is one turn."""

    def test_the_reader_the_generator_and_the_move_name_one_number(self):
        pool = make_pool([
            {"name": "cpu", "url": "http://cpu", "pref": 0, "generate": False},
            {"name": "gpu", "url": "http://gpu", "pref": 1, "prefill": False}])
        for be in pool.backends:
            be.update(up=True, n_ctx=150000)
        client = FakeClient()
        pool.turn(ask("c1"), client)
        self.assertEqual(client.relayed, ["gpu"])
        status = pool.status()
        log = status["flow"]["log"]
        self.assertEqual({(r["stage"], r["backend"]) for r in log} >= {("prefill", "cpu"), ("generate", "gpu")}, True)
        handoff = [f for f in status["recent_files"] if f["did"] == "handoff"]
        self.assertEqual(len(handoff), 1)
        number = status["recent_requests"][0]["turn"]
        self.assertEqual({r["turn"] for r in log} | {handoff[0]["turn"]}, {number})


class ATurnWithNoConversationIsATurn(unittest.TestCase):
    """The router runs it, so it is a turn. /v1/responses with no session
    header names no conversation. A backend that reads and generates needs
    no once key for it."""

    BODY = json.dumps({"input": "say hi"}).encode()

    def run_watched(self):
        pool = one_backend()
        seen = {}

        class Watching(FakeClient):
            def relay(self, link, be, fields, body=None, prefilled=None, begun=None):
                if begun:
                    begun()
                be["slots_detail"] = [{"id": s, "busy": True} for s in range(be["slots"])]
                seen.update(pool.status())
                return super().relay(link, be, fields, body, prefilled)

        pool.turn(router.Ask("/v1/responses", self.BODY), Watching())
        return pool, seen

    def test_its_live_row_and_its_slot_name_its_number(self):
        pool, seen = self.run_watched()
        number = pool.status()["recent_requests"][0]["turn"]
        self.assertEqual([(r["conv"], r["turn"]) for r in seen["flow"]["live"]],
                         [(None, number)])
        slots = seen["backends"][0]["slots_detail"]
        self.assertEqual([s["turn"] for s in slots if s["turn"] is not None], [number])

    def test_it_walks_its_stages_and_ends(self):
        pool, _ = self.run_watched()
        status = pool.status()
        self.assertEqual(status["flow"]["live"], [])
        self.assertEqual([r["stage"] for r in reversed(status["flow"]["log"])],
                         ["queued", "prefill", "generate", "done"])
        self.assertEqual({r["turn"] for r in status["flow"]["log"]},
                         {status["recent_requests"][0]["turn"]})

    def test_its_start_is_on_its_live_row(self):
        _, seen = self.run_watched()
        self.assertEqual(seen["flow"]["live"][0]["started"], "cold")


if __name__ == "__main__":
    unittest.main()
