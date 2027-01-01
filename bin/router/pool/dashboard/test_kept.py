"""Which rows of a turn the dashboard keeps: by the age of the turn."""
import unittest

from router.pool.dashboard.kept import kept, stay


def row(turn, at):
    return {"turn": turn, "at": at}


class Stay(unittest.TestCase):
    def test_a_turn_stays_by_its_newest_row_in_any_list(self):
        """Its file move is older than the window, and its request is not."""
        files, requests = [row(1, 50)], [row(1, 150)]
        self.assertEqual(stay((files, requests), since=100, live=set()), {1})

    def test_a_turn_with_every_row_before_the_window_goes(self):
        self.assertEqual(stay(([row(1, 90)], [row(1, 50)]), since=100, live=set()), set())

    def test_a_live_turn_stays_whatever_its_age(self):
        self.assertEqual(stay(([row(1, 10)],), since=100, live={1}), {1})


class Kept(unittest.TestCase):
    def test_each_row_of_a_turn_that_stays_is_kept(self):
        rows = [row(2, 900), row(1, 150), row(1, 50)]
        self.assertEqual(kept(rows, since=100, turns={1, 2}, last=0), rows)

    def test_a_turn_that_goes_goes_whole(self):
        rows = [row(2, 900), row(1, 90), row(1, 50)]
        self.assertEqual(kept(rows, since=100, turns={2}, last=0), [row(2, 900)])

    def test_the_newest_rows_stay_whatever_their_age(self):
        rows = [row(3, 30), row(2, 20), row(1, 10)]
        self.assertEqual(kept(rows, since=100, turns=set(), last=2), rows[:2])

    def test_a_row_that_names_no_turn_goes_by_its_own_age(self):
        rows = [row(None, 900), row(None, 10)]
        self.assertEqual(kept(rows, since=100, turns=set(), last=0), [row(None, 900)])


if __name__ == "__main__":
    unittest.main()
