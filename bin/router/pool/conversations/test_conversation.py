"""A conversation's record: its slot, its hold, its parked copy, and the rules
that read them."""
import time
import unittest
from dataclasses import replace

from router.pool.conversations import Conversation, Hold, ParkedCopy
from router.testing import SANDBOX, conversation


class ACopyIsCurrent(unittest.TestCase):
    """A copy is current when its hold has the slot's turn count. An older
    copy is a prefix, not a replacement for a newer one."""

    def test_a_copy_of_the_last_turn_is_current(self):
        self.assertTrue(conversation("cpu", turns=3, parked="a.park").copy_is_current())

    def test_a_copy_the_slot_has_run_past_is_not(self):
        record = conversation("cpu", turns=3, parked="a.park", copy_turns=2)
        self.assertFalse(record.copy_is_current())

    def test_no_copy_is_not_current(self):
        self.assertFalse(conversation("cpu").copy_is_current())


class ACopyWillDo(unittest.TestCase):
    """A sweep keeps a copy fewer than park_min_new_tokens behind."""

    least = replace(SANDBOX.tuning, park_min_new_tokens=1000)

    def record(self, behind, cuts=frozenset({"k1"}), copy_cuts=frozenset({"k1"})):
        return conversation("cpu", tokens=50_000, cuts=cuts, parked="a.park",
                            copy_turns=0, copy_tokens=50_000 - behind,
                            copy_cuts=copy_cuts)

    def test_a_copy_a_few_tokens_behind_will_do(self):
        self.assertTrue(self.record(999).copy_will_do(self.least))

    def test_one_far_behind_will_not(self):
        self.assertFalse(self.record(1000).copy_will_do(self.least))

    def test_a_prompt_that_went_back_is_written_again(self):
        self.assertFalse(self.record(-1).copy_will_do(self.least))

    def test_a_copy_with_a_cut_the_prompt_lost_is_written_again(self):
        record = self.record(10, copy_cuts=frozenset({"k1", "gone"}))
        self.assertFalse(record.copy_will_do(self.least))

    def test_a_copy_that_does_not_say_its_cuts_is_written_again(self):
        self.assertFalse(self.record(10, copy_cuts=None).copy_will_do(self.least))

    def test_nothing_will_do_when_the_rule_is_off(self):
        off = replace(self.least, park_min_new_tokens=0)
        self.assertFalse(self.record(10).copy_will_do(off))


class WhenItLastRan(unittest.TestCase):
    def test_a_copy_is_ranked_by_when_its_conversation_last_ran(self):
        self.assertGreater(conversation(last=200.0).last_used(),
                           conversation(last=100.0).last_used())

    def test_a_record_that_does_not_say_is_ranked_by_its_copy(self):
        record = conversation(last=None, parked="a.park", copy_at=50.0)
        self.assertEqual(record.last_used(), 50.0)

    def test_a_record_that_says_nothing_sorts_at_the_back(self):
        self.assertEqual(Conversation().last_used(), 0)

    def test_one_past_the_age_is_old(self):
        aged = replace(SANDBOX.tuning, park_max_age=60)
        self.assertTrue(conversation(last=time.time() - 61).aged_out(aged))
        self.assertFalse(conversation(last=time.time() - 59).aged_out(aged))

    def test_one_that_does_not_say_is_not_old(self):
        aged = replace(SANDBOX.tuning, park_max_age=60)
        self.assertFalse(conversation(last=None).aged_out(aged))


class WorthACopy(unittest.TestCase):
    def test_the_floor_is_read_in_prompt_tokens_not_the_estimate(self):
        """The hold's `tokens` carries reply_tokens of room for the reply. A
        floor spent against that number would be reply_tokens lower than it
        reads."""
        floor = SANDBOX.tuning.park_min_tokens + SANDBOX.tuning.reply_tokens
        self.assertTrue(conversation(tokens=floor).worth_keeping(SANDBOX.tuning))
        self.assertFalse(conversation(tokens=floor - 1).worth_keeping(SANDBOX.tuning))

    def test_nothing_is_refused_when_the_floor_is_off(self):
        off = replace(SANDBOX.tuning, park_min_tokens=0)
        self.assertTrue(conversation(tokens=0).worth_keeping(off))

    def test_one_past_the_age_earns_none(self):
        aged = replace(SANDBOX.tuning, park_max_age=60)
        self.assertFalse(conversation(last=time.time() - 61).worth_keeping(aged))


class ItsNamedChanges(unittest.TestCase):
    """Only these change a record."""

    def test_a_turn_on_the_same_backend_keeps_the_slot(self):
        record = conversation("cpu", turns=2, tokens=10)
        record.took_slot("cpu", tokens=20, turn=7, now=5.0)
        self.assertEqual(record.slot, "cpu")
        self.assertEqual((record.hold.tokens, record.hold.turns, record.hold.turn),
                         (20, 3, 7))
        self.assertEqual(record.last, 5.0)

    def test_a_turn_on_another_backend_has_no_slot_until_it_reads(self):
        record = conversation("cpu")
        record.took_slot("gpu", tokens=20, turn=1, now=5.0)
        self.assertIsNone(record.slot)
        record.cache_in("gpu")
        self.assertEqual(record.slot, "gpu")

    def test_a_turn_keeps_the_cuts_until_it_ends(self):
        record = conversation("cpu", cuts=frozenset({"k1"}))
        record.took_slot("cpu", tokens=20, turn=1, now=5.0)
        self.assertEqual(record.hold.cuts, {"k1"})
        record.held([(-1, "sys"), (0, "k2")])
        self.assertEqual(record.hold.cuts, {"sys", "k2"})
        self.assertEqual(record.hold.opening, "sys")

    def test_a_copy_written_says_the_copy_it_replaced(self):
        record = conversation("cpu", parked="a.park")
        hold = Hold(tokens=5, turns=1)
        self.assertEqual(record.copy_written(ParkedCopy("a~2.park", 9, 1.0, hold)),
                         "a.park")
        self.assertEqual(record.copy, ParkedCopy("a~2.park", 9, 1.0, hold))
        self.assertIsNone(record.copy_written(ParkedCopy("a~2.park", 9, 2.0, hold)))

    def test_a_dropped_copy_gives_its_name(self):
        record = conversation("cpu", parked="a.park")
        self.assertEqual(record.copy_dropped(), "a.park")
        self.assertIsNone(record.copy)

    def test_a_lost_slot_keeps_the_copy(self):
        record = conversation("cpu", parked="a.park")
        record.lost_slot()
        self.assertIsNone(record.slot)
        self.assertEqual(record.copy.name, "a.park")

    def test_a_park_reservation_holds_it_until_it_ends(self):
        record = conversation("cpu")
        record.park_started()
        self.assertTrue(record.parking)
        record.park_ended()
        self.assertFalse(record.parking)

    def test_a_record_from_a_copy_has_no_slot_and_the_copys_hold(self):
        copy = ParkedCopy("a.park", 9, 1.0, Hold(tokens=5, turns=2))
        record = Conversation.from_copy(copy, last=3.0)
        self.assertIsNone(record.slot)
        self.assertEqual(record.hold, copy.hold)
        self.assertTrue(record.copy_is_current())
        self.assertEqual(record.last, 3.0)


if __name__ == "__main__":
    unittest.main()
