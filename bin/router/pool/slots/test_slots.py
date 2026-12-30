"""Which slot a turn takes, and what the slot holds."""
import unittest

import router
from router.testing import make_pool, conversation


class TwoRequestsNeverShareASlot(unittest.TestCase):
    """A slot holds one thing, so two requests cannot both be given it.

    The router used to answer this from the backend poll, which is two seconds
    old, so requests arriving together were all told the same slot. One put
    the opening there, the next overwrote it, and the first then read its whole
    prompt from a slot holding somebody else's. Claude Code's own session title
    request is enough to do it: 1,461 tokens landing on top of a 17,000 token
    opening."""

    def setUp(self):
        self.pool = make_pool([{"name": "cpu", "url": "http://cpu"}], watch=False)
        self.be = self.pool.backends[0]
        self.be.update(slots_detail=[{"id": 0, "busy": False}])

    def test_a_second_conversation_is_refused_the_slot(self):
        self.assertIsNotNone(self.pool.slots.take(self.be, "one", tokens=10))
        self.assertIsNone(self.pool.slots.take(self.be, "two", tokens=10))

    def test_a_stale_poll_does_not_hand_the_slot_out_twice(self):
        """The slot still looks free, which is what the poll would say."""
        self.pool.slots.take(self.be, "one", tokens=10)
        self.be["slots_detail"][0]["busy"] = False
        self.assertIsNone(self.pool.slots.take(self.be, "two", tokens=10))

    def test_a_first_turn_claims_the_slot(self):
        """A conversation with no record yet still makes its claim, or the
        next turn is handed the slot it is reading in."""
        self.pool.slots.take(self.be, "one", tokens=10)
        self.assertTrue(self.pool.ledger.in_flight("one"))

    def test_the_slot_comes_back_when_the_request_ends(self):
        self.pool.slots.take(self.be, "one", tokens=10).release()
        self.assertIsNotNone(self.pool.slots.take(self.be, "two", tokens=10))


class SlotHistory(unittest.TestCase):
    """What a slot holds, so a later request can start from it."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "cpu", "url": "http://cpu"}], watch=False)
        self.cpu = self.pool.backends[0]

    def test_records_the_cuts_a_slot_now_holds(self):
        self.pool.conversations.add("a", conversation("cpu"))
        self.pool.holds.note("a", self.cpu, [(0, "k1"), (1, "k2")])
        self.assertEqual(self.pool.holds.slots["cpu"], {"k1", "k2"})

    def test_records_nothing_for_a_slot_it_does_not_know(self):
        self.pool.conversations.add("a", conversation(None))
        self.pool.holds.note("a", self.cpu, [(0, "k1")])
        self.assertEqual(self.pool.holds.slots, {})

    def test_a_later_request_replaces_what_the_slot_held(self):
        self.pool.conversations.add("a", conversation("cpu"))
        self.pool.holds.note("a", self.cpu, [(0, "k1")])
        self.pool.holds.note("a", self.cpu, [(0, "k9")])
        self.assertEqual(self.pool.holds.slots["cpu"], {"k9"})


class TheReadPassNamesNoSlot(unittest.TestCase):
    def test_the_read_pass_names_no_slot_of_its_own(self):
        """Which slot to read into is the turn's to decide, and it adds the
        field itself. See TheReadNamesTheSlotTheTurnPicked."""
        asked = router.read_only({"messages": [], "max_tokens": 900})
        self.assertNotIn("id_slot", asked)


class HowFarInASlotHolds(unittest.TestCase):
    """The dashboard says how far in another conversation could start from
    what a slot holds, in messages. -1 is the system prompt alone."""

    def test_status_names_the_deepest_cut_each_slot_holds(self):
        pool = make_pool([{"name": "cpu", "url": "http://cpu"}], watch=False)
        cpu = pool.backends[0]
        pool.slots.take(cpu, "conv1", tokens=500)
        pool.slots.note_slot("conv1", cpu)
        pool.holds.note("conv1", cpu, [(-1, "sys"), (0, "m0"), (3, "m3")])
        held = pool.status()["slots_hold"]
        self.assertEqual(held, [{"backend": "cpu", "cuts": 3, "through": 3}])

    def test_a_slot_holding_only_the_system_prompt_says_so(self):
        pool = make_pool([{"name": "cpu", "url": "http://cpu"}], watch=False)
        cpu = pool.backends[0]
        pool.slots.take(cpu, "conv1", tokens=500)
        pool.slots.note_slot("conv1", cpu)
        pool.holds.note("conv1", cpu, [(-1, "sys")])
        self.assertEqual(pool.status()["slots_hold"][0]["through"], -1)
