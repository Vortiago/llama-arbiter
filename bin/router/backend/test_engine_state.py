"""What an engine's /arbiter/state answer becomes for the dashboard."""
import unittest

from router.backend.engine_state import effort_ends, state_of

EFFORT = {"levels": ["low", "high", "max"], "default": "high",
          "from": {"none": "low", "minimal": "low", "low": "low",
                   "medium": "high", "high": "high", "xhigh": "max",
                   "max": "max"}}


class TheStateAndTheSettings(unittest.TestCase):
    def test_the_state_word_comes_apart_from_the_settings(self):
        word, settings = state_of({"state": "released", "last_failed": False,
                                   "context": 4096, "build": {"version": "1"}})
        self.assertEqual(word, "released")
        self.assertEqual(settings, {"context": 4096, "build": {"version": "1"}})

    def test_no_answer_is_no_state_and_no_settings(self):
        self.assertEqual(state_of(None), (None, None))

    def test_an_answer_that_is_not_an_object_is_no_answer(self):
        self.assertEqual(state_of(["released"]), (None, None))
        self.assertEqual(state_of({"state": 3}), (None, None))


class WhatEachClientLevelBecomes(unittest.TestCase):
    """Both steps: the router's, then the engine's own map."""

    def ends(self, effort_map=()):
        return dict(effort_ends(EFFORT, effort_map)["ends"])

    def test_the_levels_and_the_default_are_the_engines(self):
        got = effort_ends(EFFORT, ())
        self.assertEqual(got["levels"], ["low", "high", "max"])
        self.assertEqual(got["default"], "high")

    def test_each_client_level_of_the_engine_is_a_row_in_its_order(self):
        got = effort_ends(EFFORT, ())
        self.assertEqual([asked for asked, _ in got["ends"]], list(EFFORT["from"]))

    def test_without_a_map_the_router_sends_low_medium_and_none_alone(self):
        """A higher level reaches the engine as no level: its default."""
        self.assertEqual(self.ends(), {"none": "low", "minimal": "high", "low": "low",
                                       "medium": "high", "high": "high",
                                       "xhigh": "high", "max": "high"})

    def test_the_routers_map_comes_first(self):
        ends = self.ends((("medium", "high"), ("xhigh", "max"), ("max", "max")))
        self.assertEqual((ends["medium"], ends["xhigh"], ends["max"]),
                         ("high", "max", "max"))

    def test_a_level_the_engine_does_not_know_is_refused(self):
        self.assertIsNone(self.ends((("high", "turbo"),))["high"])

    def test_a_level_only_the_map_names_is_a_row_too(self):
        got = effort_ends(EFFORT, (("turbo", "max"),))
        self.assertEqual(got["ends"][-1], ["turbo", "max"])

    def test_an_engine_without_levels_has_no_effort(self):
        self.assertIsNone(effort_ends(None, ()))
        self.assertIsNone(effort_ends({"levels": "low"}, ()))


if __name__ == "__main__":
    unittest.main()
