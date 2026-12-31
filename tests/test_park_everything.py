"""A stop parks every live cache within one setting, park_all_timeout: the
saves already running and the parks after them share that one clock."""
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bin"))

import router
import router.__main__ as main


class Models:
    """What park_everything asks of the models, and what it was given."""

    def __init__(self, saves_take=0.0):
        self.saves_take = saves_take
        self.asked = {}

    def wait_for_saves(self, timeout):
        self.asked["saves"] = timeout
        time.sleep(self.saves_take)
        return True

    def park_all(self, budget):
        self.asked["parks"] = budget
        return 0

    def save_conversations(self):
        return 0


class OneClockForAStop(unittest.TestCase):

    def test_the_saves_and_the_parks_share_park_all_timeout(self):
        models = Models(saves_take=0.3)
        main.park_everything(models, router.Tuning(park_all_timeout=10.0))
        self.assertEqual(models.asked["saves"], 10.0)
        self.assertLessEqual(models.asked["parks"], 9.7)
        self.assertGreater(models.asked["parks"], 9.0)

    def test_the_parks_get_a_second_when_the_saves_took_it_all(self):
        models = Models(saves_take=0.2)
        main.park_everything(models, router.Tuning(park_all_timeout=0.1))
        self.assertEqual(models.asked["parks"], 1.0)

    def test_the_default_fits_in_what_stop_all_gives_the_router(self):
        self.assertLess(router.Tuning().park_all_timeout, 90.0)


if __name__ == "__main__":
    unittest.main()
