"""The averages since the last reset."""
import unittest

import router
from router.testing import make_pool


class RatesCanBeReset(unittest.TestCase):
    """A lifetime average carries every run since the backend started.

    After a change, the figure that matters is the one since the change. The
    counters are cumulative, so a baseline subtracted from them gives that."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "cpu1_1", "url": "http://cpu", "pref": 1, "prefill": True, "generate": True}],
            watch=False)
        self.cpu = self.pool.backends[0]

    def test_nothing_is_subtracted_before_a_reset(self):
        counters = {"prompt_tokens_total": 900.0, "prompt_seconds_total": 30.0}
        self.assertEqual(self.pool.watch.rates.since_reset(self.cpu, counters), counters)

    def test_a_reset_makes_the_counters_start_from_now(self):
        self.pool.watch.rates.reset({"prompt_tokens_total": 900.0,
                               "prompt_seconds_total": 30.0})
        later = {"prompt_tokens_total": 1500.0, "prompt_seconds_total": 50.0}
        seen = self.pool.watch.rates.since_reset(self.cpu, later)
        self.assertEqual(seen["prompt_tokens_total"], 600.0)
        self.assertEqual(seen["prompt_seconds_total"], 20.0)

    def test_a_counter_that_went_backwards_starts_again(self):
        """The backend restarted, so its counters did too."""
        self.pool.watch.rates.reset({"prompt_tokens_total": 900.0})
        seen = self.pool.watch.rates.since_reset(self.cpu, {"prompt_tokens_total": 10.0})
        self.assertEqual(seen["prompt_tokens_total"], 10.0)

    def test_it_says_when_the_count_started(self):
        self.assertIsNone(self.pool.watch.rates.since)
        self.pool.watch.rates.reset({})
        self.assertIsNotNone(self.pool.watch.rates.since)


class ARateNeedsEnoughToDivideBy(unittest.TestCase):
    """Just after a reset the elapsed time is near zero.

    A token or two against a fraction of a second is not a rate, it is an
    artefact. Report nothing until there is enough to divide by."""

    def test_a_fraction_of_a_second_is_not_a_rate(self):
        self.assertEqual(router.per_second(12, 0.004), 0)

    def test_enough_time_gives_a_rate(self):
        self.assertEqual(router.per_second(120, 4.0), 30.0)

    def test_no_time_at_all_gives_nothing(self):
        self.assertEqual(router.per_second(5, 0), 0)
