"""A turn reads and answers on one backend.

Every backend of a pool reads and writes its own turns. A turn never moves
from the backend that read its prompt to another one, whatever the table
says of its rows.
"""
import json
import unittest

from test_turn import FakeClient, make_pool, parked_copy, prompt

import router

CHAT = "/v1/chat/completions"


def two_backends(*rows):
    """A pool of these rows, all up."""
    pool = make_pool(list(rows))
    for be in pool.backends:
        be.update(up=True, n_ctx=150000)
    return pool


class ATurnStaysOnTheBackendThatReadsIt(unittest.TestCase):

    def setUp(self):
        # The old role keys of a live table: they are ignored.
        self.pool = two_backends(
            {"name": "a", "url": "http://a", "pref": 0,
             "prefill": True, "generate": True},
            {"name": "b", "url": "http://b", "pref": 1,
             "prefill": True, "generate": True})
        # The conversation's cache is in its slot on b, so b takes the turn.
        self.pool.pins["c1"] = dict(parked_copy(), backend="b", slot=0)

    def test_the_reply_comes_from_the_backend_that_read_it(self):
        client = FakeClient()
        self.pool.turn(router.Ask(CHAT, prompt(10), "c1"), client)

        self.assertEqual(client.relayed, ["b"])
        self.assertEqual(json.loads(client.sent),
                         dict(json.loads(prompt(10)), id_slot=0))

    def test_nothing_is_saved_or_restored_to_move_it(self):
        self.pool.turn(router.Ask(CHAT, prompt(10), "c1"), FakeClient())

        self.assertEqual(self.pool.link.ops(), [])
        row = self.pool.dashboard.requests[0]
        self.assertEqual((row["backend"], row["serving"]), ("b", "b"))

    def test_a_typed_turn_reads_and_answers_on_one_backend(self):
        raw = json.dumps({"state": "x" * 40, "questions": {
            "one": {"type": "noul", "instructions": "one word"}}}).encode()
        plan = router.systemone_plan(raw)
        body = json.dumps(router.systemone_body(plan, plan["questions"][0]))
        self.pool.turn(router.Ask(router.SYSTEMONE, body.encode(), "c1", plan,
                                  raw), FakeClient())

        self.assertEqual({call[1] for call in self.pool.link.calls}, {"b"})
        self.assertNotIn("restore", self.pool.link.ops())
        self.assertEqual(self.pool.dashboard.requests[0]["serving"], "b")

if __name__ == "__main__":
    unittest.main()
