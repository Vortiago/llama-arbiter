"""The turn's record, and its claim on its conversation."""
import threading
import unittest

from router.testing import make_pool


class WaitingMakesTheRecord(unittest.TestCase):
    def setUp(self):
        self.pool = make_pool([{"name": "cpu", "url": "http://cpu"}],
                              watch=False)

    def test_the_record_holds_the_number_the_conversation_and_the_kind(self):
        turn = self.pool.waiting.begin("abc", 500, kind="typed")
        self.assertEqual((turn.conv, turn.kind), ("abc", "typed"))
        self.assertIsInstance(turn.number, int)

    def test_each_turn_has_its_own_number(self):
        first = self.pool.waiting.begin("abc", 500)
        second = self.pool.waiting.begin("abc", 500)
        self.assertLess(first.number, second.number)

    def test_a_turn_with_no_conversation_has_a_record(self):
        turn = self.pool.waiting.begin(None, 500)
        self.assertIsNone(turn.conv)
        self.assertIsNone(turn.kind)


class TheTurnHoldsItsClaim(unittest.TestCase):
    def setUp(self):
        self.pool = make_pool([{"name": "cpu", "url": "http://cpu"}],
                              watch=False)

    def test_a_claim_holds_the_conversation_until_the_release(self):
        turn = self.pool.waiting.begin("abc", 500)
        self.assertTrue(turn.claim())
        self.assertIs(self.pool.waiting.turns.get("abc"), turn)
        turn.release()
        self.assertNotIn("abc", self.pool.waiting.turns)

    def test_a_second_release_does_not_free_the_next_turn(self):
        first = self.pool.waiting.begin("abc", 500)
        first.claim()
        first.release()
        second = self.pool.waiting.begin("abc", 500)
        second.claim()
        first.release()
        self.assertIs(self.pool.waiting.turns.get("abc"), second)

    def test_a_turn_that_left_while_it_waited_frees_nothing(self):
        ahead = self.pool.waiting.begin("abc", 500)
        ahead.claim()
        behind = self.pool.waiting.begin("abc", 500)
        self.assertFalse(behind.claim(alive=lambda: False))
        behind.release()
        self.assertIs(self.pool.waiting.turns.get("abc"), ahead)

    def test_a_turn_with_no_conversation_claims_nothing(self):
        turn = self.pool.waiting.begin(None, 500)
        self.assertTrue(turn.claim())
        self.assertEqual(self.pool.waiting.turns, {})
        turn.release()

    def test_the_release_lets_the_turn_behind_in(self):
        ahead = self.pool.waiting.begin("abc", 500)
        ahead.claim()
        behind = self.pool.waiting.begin("abc", 500)
        got = threading.Event()
        thread = threading.Thread(
            target=lambda: behind.claim() and got.set(), daemon=True)
        thread.start()
        self.assertFalse(got.wait(0.3))
        ahead.release()
        self.assertTrue(got.wait(5))
        self.assertIs(self.pool.waiting.turns.get("abc"), behind)

    def test_the_record_releases_on_the_way_out_of_a_with(self):
        with self.pool.waiting.begin("abc", 500) as turn:
            turn.claim()
        self.assertNotIn("abc", self.pool.waiting.turns)


if __name__ == "__main__":
    unittest.main()
