"""What the dashboard needs to say what each part of a turn was.

The Turns card on the flow page draws each turn on a time axis. A stretch of
a turn that no step names shows as "not recorded". So the feed names the
model a turn asked for, why it waited at each moment, and the times of the
work it did before it read: saves, recalls and openings.
"""
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bin"))

import router
from router.card import Card
from test_turn import FakeClient, TurnLink, make_pool, parked_copy, prompt


class SlowLink(TurnLink):
    """A save and a restore take some time, as they do on a backend."""

    def save(self, be, slot, name, timeout=None):
        time.sleep(0.01)
        return super().save(be, slot, name, timeout)

    def restore(self, be, slot, name, timeout=None):
        time.sleep(0.01)
        return super().restore(be, slot, name, timeout)


def named_pool(model="alpha"):
    pool = make_pool([{"name": "cpu", "url": "http://cpu"}], model=model,
                     link=SlowLink())
    pool.backends[0].update(up=True, n_ctx=150000)
    return pool


def ask(conv, model=None):
    extra = {} if model is None else {"model": model}
    return router.Ask("/v1/chat/completions", prompt(10, **extra), conv)


class ATurnKeepsTheModelItAskedFor(unittest.TestCase):
    """A request for a served model names it. One for `current`, for no
    model or for a name no pool serves runs on the model on the card, and
    says `current`."""

    def asked(self, model):
        pool = named_pool()
        seen = {}

        class Watching(FakeClient):
            def relay(self, link, be, fields, body=None, begun=None, tap=None):
                seen.update(pool.status())
                return super().relay(link, be, fields, body, begun, tap)

        pool.turn(ask("c1", model), Watching())
        return pool.status()["recent_requests"][0], seen["flow"]["live"][0]

    def test_a_served_name_is_kept(self):
        request, live = self.asked("alpha")
        self.assertEqual((request["asked"], live["asked"]), ("alpha", "alpha"))

    def test_current_no_name_and_an_unknown_name_say_current(self):
        for model in ("current", None, "gpt-9"):
            request, live = self.asked(model)
            self.assertEqual((request["asked"], live["asked"]),
                             ("current", "current"), model)

    def test_the_waiting_list_names_it(self):
        pool = named_pool()
        turn = pool.waiting.begin("c1", 100, asked="alpha")
        self.addCleanup(pool.waiting.end, turn)
        with pool.cv:
            rows = pool.waiting.report(time.time())
        self.assertEqual([r["asked"] for r in rows], ["alpha"])

    def test_the_client_and_the_effort_are_on_its_rows(self):
        pool = named_pool()
        pool.turn(ask("c1"), FakeClient())
        request = pool.status()["recent_requests"][0]
        done = pool.status()["flow"]["log"][0]
        self.assertEqual((request["client"], done["client"]), ("test", "test"))
        self.assertIn("effort", done)


class AWaitSaysWhy(unittest.TestCase):
    """The flow log notes each change of why a turn waits, with its time."""

    def test_a_turn_behind_another_of_its_conversation_waits_for_it(self):
        pool = named_pool()
        ahead = pool.waiting.begin("c1", 100)
        self.assertTrue(ahead.claim())
        behind = pool.waiting.begin("c1", 100)
        got = []
        with pool.cv:
            pool.waiting.note_reason(behind.number)
            got = [(r["stage"], r["why"]) for r in pool.status()["flow"]["log"]
                   if r["turn"] == behind.number]
        pool.waiting.end(behind)
        behind.release()
        ahead.release()
        self.assertEqual(list(reversed(got)), [("queued", None), ("queued", "turn")])

    def test_one_reason_is_noted_once(self):
        pool = named_pool()
        turn = pool.waiting.begin("c1", 100)
        pool.backends[0]["up"] = False
        with pool.cv:
            for _ in range(3):
                pool.waiting.note_reason(turn.number)
            whys = [r["why"] for r in pool.dashboard.flow.log if r["turn"] == turn.number]
        pool.waiting.end(turn)
        turn.release()
        self.assertEqual(whys, ["down", None])

    def test_a_turn_whose_client_left_in_the_queue_leaves_the_board(self):
        pool = named_pool()
        ahead = pool.waiting.begin("c1", 100)
        self.assertTrue(ahead.claim())
        behind = pool.waiting.begin("c1", 100)
        self.assertFalse(behind.claim(alive=lambda: False))
        pool.waiting.end(behind)
        behind.release()
        ahead.release()
        self.assertEqual(pool.status()["flow"]["live"], [])


class TheWorkBeforeTheReadHasItsTimes(unittest.TestCase):
    """A recall, a save of the slot's last conversation and an opening are
    done before the read. The request row gives each one's times."""

    def whys(self, pool, conv, body=None):
        client = FakeClient()
        pool.turn(router.Ask("/v1/chat/completions", body or prompt(10), conv), client)
        row = pool.dashboard.requests[0]
        for why, began, ended in row["spans"]:
            self.assertLessEqual(row["arrived"], began)
            self.assertLessEqual(began, ended)
        return [why for why, _, _ in row["spans"]]

    def test_a_recall_is_one(self):
        pool = named_pool()
        pool.conversations.add("c1", parked_copy())
        self.assertEqual(self.whys(pool, "c1"), ["recall"])

    def test_a_save_of_the_slots_last_conversation_is_one(self):
        pool = named_pool()
        pool.backends[0].update(slots=1)
        self.whys(pool, "c1", prompt(40_000))
        self.assertEqual(self.whys(pool, "c2"), ["save"])

    def test_a_turn_that_did_none_has_none(self):
        self.assertEqual(self.whys(named_pool(), "c1"), [])

    def test_a_wait_for_the_card_is_one(self):
        wait = router.Wait()
        with wait.timed(lambda: 0.0, "card"):
            time.sleep(0.01)
        with wait.timed(lambda: 0.0):
            pass
        self.assertEqual([s[0] for s in wait.spans], ["card"])


class TheCardSaysItsLastSwaps(unittest.TestCase):
    """A wait for the card is a swap while a swap runs."""

    def test_an_ended_swap_has_its_times(self):
        card = Card(["alpha", "beta"], loaded="alpha",
                           swap=lambda old, new: time.sleep(0.02))
        before = time.time()
        self.assertEqual(card.enter("beta"), "beta")
        card.leave()
        [swap] = card.status()["swaps"]
        self.assertEqual((swap["from"], swap["to"], swap["ok"]), ("alpha", "beta", True))
        self.assertLessEqual(before, swap["since"])
        self.assertLess(swap["since"], swap["until"])


class FlowRowsNameTheirModel(unittest.TestCase):

    def test_each_flow_row_names_its_pools_model(self):
        import test_models
        models = router.build_models([test_models.row("a0", "alpha"), test_models.row("b0", "beta")],
                                     {}, "alpha", tuning=router.Tuning(),
                                     run=Path(make_pool([]).store.run), watch=False)
        pool = models.pools["beta"]
        pool.dashboard.flow.note(router.Turn(5, "c1"), "queued")
        self.assertEqual([r["model"] for r in models.status()["flow"]["log"]], ["beta"])


if __name__ == "__main__":
    unittest.main()
