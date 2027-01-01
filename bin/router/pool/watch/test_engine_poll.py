"""Each poll reads an engine's /arbiter/state, and the status carries it."""
import unittest

import router
from router.testing import FakeLink, SANDBOX, backend, linked, make_pool
from router.web.live import parts_of

RELEASED = {"state": "released", "last_failed": False, "context": 4096,
            "build": {"version": "1.0.0"},
            "effort": {"levels": ["low", "high"], "default": "high",
                       "from": {"low": "low", "high": "high"}}}


class StateLink(FakeLink):
    """A backend that is away from the card: /props is a 503."""

    def __init__(self, said):
        super().__init__()
        self.said = said

    def props(self, be, timeout=None):
        return None

    def engine_state(self, be, timeout=None):
        self._note("engine_state", be)
        return self.said


class APollReadsTheState(unittest.TestCase):
    def setUp(self):
        self.pool = make_pool([backend("gpu", up=False)], watch=False)
        self.link = linked(self.pool, StateLink(RELEASED))
        self.be = self.pool.backends[0]

    def test_a_released_engine_is_down_and_says_released(self):
        self.pool.watch.poll(self.be)
        self.assertFalse(self.be["up"])
        self.assertEqual(self.be["state"], "released")
        self.assertEqual(self.be["engine_settings"]["context"], 4096)

    def test_no_answer_is_no_state_but_the_settings_stay(self):
        self.pool.watch.poll(self.be)
        self.link.said = None
        self.pool.watch.poll(self.be)
        self.assertIsNone(self.be["state"])
        self.assertEqual(self.be["engine_settings"]["context"], 4096)

    def test_a_failed_engine_says_why_it_is_down(self):
        self.be["up"] = True
        self.link.said = dict(RELEASED, state="failed",
                              last_failure={"text": "out of card memory", "time": 1})
        self.pool.watch.poll(self.be)
        self.pool.watch.poll(self.be)
        self.assertEqual(self.be["down_reason"], "out of card memory")


class TheStatusCarriesIt(unittest.TestCase):
    def models(self):
        models = router.build_models(
            [{"name": "gpu", "url": "http://gpu", "model": "a"}],
            {"a": {"effort_map": "medium=high"}}, "a",
            tuning=SANDBOX.tuning, run=SANDBOX.store.run, watch=False)
        pool = models.pools["a"]
        linked(pool, StateLink(RELEASED))
        pool.watch.poll(pool.backends[0])
        return models

    def test_the_backend_row_has_the_state(self):
        row = self.models().status()["backends"][0]
        self.assertEqual(row["state"], "released")
        self.assertNotIn("nodes", row)

    def test_the_settings_part_has_the_engines_settings(self):
        parts = parts_of(self.models().status())
        self.assertEqual(parts["settings"]["gpu"]["engine"]["context"], 4096)
        self.assertNotIn("engine_settings", parts["now"]["backends"][0])
        self.assertEqual(parts["now"]["backends"][0]["state"], "released")

    def test_each_model_says_its_effort_through_both_maps(self):
        model = self.models().status()["models"][0]
        self.assertEqual(model["effort"]["default"], "high")
        self.assertEqual(model["effort"]["ends"], [["low", "low"], ["high", "high"],
                                                   ["medium", "high"]])

    def test_a_model_with_no_engine_answer_has_no_effort(self):
        models = router.build_models(
            [{"name": "gpu", "url": "http://gpu", "model": "a"}], {}, "a",
            tuning=SANDBOX.tuning, run=SANDBOX.store.run, watch=False)
        self.assertIsNone(models.status()["models"][0]["effort"])


if __name__ == "__main__":
    unittest.main()
