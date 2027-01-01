"""Which rows of a turn the dashboard keeps: by the age of the turn."""
import unittest

from router.pool.dashboard.kept import kept


def row(turn, at):
    return {"turn": turn, "at": at}


class Kept(unittest.TestCase):
    def test_a_turn_that_ended_in_the_window_keeps_every_row(self):
        """Its first step is older than the window, and its last is not."""
        rows = [row(2, 900), row(1, 150), row(1, 50)]
        self.assertEqual(kept(rows, since=100, live=set(), last=0), rows)

    def test_a_turn_that_ended_before_the_window_goes_whole(self):
        rows = [row(2, 900), row(1, 90), row(1, 50)]
        self.assertEqual(kept(rows, since=100, live=set(), last=0), [row(2, 900)])

    def test_the_newest_rows_stay_whatever_their_age(self):
        rows = [row(3, 30), row(2, 20), row(1, 10)]
        self.assertEqual(kept(rows, since=100, live=set(), last=2), rows[:2])

    def test_a_live_turn_stays_whatever_its_age(self):
        rows = [row(2, 900), row(1, 10)]
        self.assertEqual(kept(rows, since=100, live={1}, last=0), rows)

    def test_a_row_that_names_no_turn_goes_by_its_own_age(self):
        rows = [row(None, 900), row(None, 10)]
        self.assertEqual(kept(rows, since=100, live=set(), last=0), [row(None, 900)])


if __name__ == "__main__":
    unittest.main()
