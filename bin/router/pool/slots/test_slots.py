"""Which slot a turn takes, and what the slot holds."""
import unittest

import router
from router.testing import make_pool, pin


class TwoRequestsNeverShareASlot(unittest.TestCase):
    """A slot holds one thing, so two requests cannot both be given it.

    The router used to answer this from the backend poll, which is two seconds
    old, so requests arriving together were all told the same slot. One put
    the opening there, the next overwrote it, and the first then read its whole
    prompt from a slot holding somebody else's. Claude Code's own session title
    request is enough to do it: 1,461 tokens landing on top of a 17,000 token
    opening."""

    def setUp(self):
        self.pool = make_pool([{"name": "cpu", "url": "http://cpu",
                                  "pref": 0}], watch=False)
        self.be = self.pool.backends[0]
        self.be.update(slots=2, slots_detail=[{"id": 0, "busy": False},
                                              {"id": 1, "busy": False}])
        self.leases = {}

    def taking(self, conv):
        self.leases[conv] = self.pool.slots.take(self.be, conv, tokens=10)
        return self.pool.ledger.pick_slot(self.be, conv)

    def test_two_conversations_are_given_different_slots(self):
        self.assertNotEqual(self.taking("one"), self.taking("two"))

    def test_a_stale_poll_does_not_hand_the_same_slot_out_twice(self):
        """Every slot still looks free, which is what the poll would say."""
        first = self.taking("one")
        for slot in self.be["slots_detail"]:
            slot["busy"] = False
        self.assertNotEqual(self.taking("two"), first)

    def test_a_first_turn_claims_the_slot_it_was_given(self):
        """A conversation with no pin yet has no record when the slot is
        picked. Its claim must still be made, or the next turn is handed
        the slot it is reading in."""
        first = self.pool.slots.take(self.be, "one", tokens=10).slot
        second = self.pool.slots.take(self.be, "two", tokens=10).slot
        self.assertNotEqual(first, second)

    def test_a_conversation_keeps_the_slot_its_cache_is_in(self):
        self.pool.slots.take(self.be, "keeper", tokens=10)
        self.pool.pins["keeper"]["slot"] = 1
        self.assertEqual(self.pool.ledger.pick_slot(self.be, "keeper"), 1)

    def test_a_slot_comes_back_when_the_request_ends(self):
        first = self.taking("one")
        self.leases["one"].release()
        self.assertEqual(self.taking("two"), first)


class SlotHistory(unittest.TestCase):
    """What a slot holds, so a later request can start from it."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "cpu", "url": "http://cpu", "pref": 0}], watch=False)
        self.cpu = self.pool.backends[0]

    def test_records_the_cuts_a_slot_now_holds(self):
        self.pool.pins["a"] = pin("cpu", slot=2)
        self.pool.holds.note("a", self.cpu, [(0, "k1"), (1, "k2")])
        self.assertEqual(self.pool.holds.slots[("cpu", 2)], {"k1", "k2"})

    def test_records_nothing_for_a_slot_it_does_not_know(self):
        self.pool.pins["a"] = pin("cpu", slot=None)
        self.pool.holds.note("a", self.cpu, [(0, "k1")])
        self.assertEqual(self.pool.holds.slots, {})

    def test_a_later_request_replaces_what_the_slot_held(self):
        self.pool.pins["a"] = pin("cpu", slot=2)
        self.pool.holds.note("a", self.cpu, [(0, "k1")])
        self.pool.holds.note("a", self.cpu, [(0, "k9")])
        self.assertEqual(self.pool.holds.slots[("cpu", 2)], {"k9"})


class WhichSlotReadIt(unittest.TestCase):
    """The router says which slot serves a read. It does not work it out.

    A reply only names its slot on some paths: the anthropic endpoint converts
    a body through a whitelist and drops anything not on it. Saying which slot
    works everywhere, and is a fact rather than an inference."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "cpu1_0", "url": "http://cpu", "pref": 1, "prefill": True, "generate": True}],
            watch=False)
        self.cpu = self.pool.backends[0]
        self.cpu.update(up=True, slots=2, n_ctx=150000,
                        slots_detail=[{"id": 0, "busy": True, "phase": "reading"},
                                      {"id": 1, "busy": False, "phase": "idle"}])

    def test_it_takes_a_slot_that_is_free(self):
        self.assertEqual(self.pool.ledger.pick_slot(self.cpu, "a"), 1)

    def test_it_keeps_the_slot_this_conversation_already_has(self):
        """Reading there extends the cache instead of starting again."""
        self.pool.pins["a"] = pin("cpu1_0", slot=0)
        self.assertEqual(self.pool.ledger.pick_slot(self.cpu, "a"), 0)

    def test_it_ignores_a_slot_held_on_another_backend(self):
        self.pool.pins["a"] = pin("elsewhere", slot=0)
        self.assertEqual(self.pool.ledger.pick_slot(self.cpu, "a"), 1)

    def test_it_falls_back_to_the_first_slot(self):
        """Nothing polled yet, or every slot busy. The backend queues it."""
        self.cpu["slots_detail"] = []
        self.assertEqual(self.pool.ledger.pick_slot(self.cpu, "a"), 0)

    def test_the_read_pass_names_no_slot_of_its_own(self):
        """Which slot to read into is the turn's to decide, and it adds the
        field itself. See TheReadNamesTheSlotTheTurnPicked."""
        asked = router.read_only({"messages": [], "max_tokens": 900})
        self.assertNotIn("id_slot", asked)


class HowFarInASlotHolds(unittest.TestCase):
    """The dashboard says how far in another conversation could start from
    what a slot holds, in messages. -1 is the system prompt alone."""

    def test_status_names_the_deepest_cut_each_slot_holds(self):
        pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0}], watch=False)
        cpu = pool.backends[0]
        pool.slots.take(cpu, "conv1", tokens=500)
        pool.slots.note_slot("conv1", 2)
        pool.holds.note("conv1", cpu, [(-1, "sys"), (0, "m0"), (3, "m3")])
        held = pool.status()["slots_hold"]
        self.assertEqual(held, [{"backend": "cpu", "slot": 2, "cuts": 3, "through": 3}])

    def test_a_slot_holding_only_the_system_prompt_says_so(self):
        pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0}], watch=False)
        cpu = pool.backends[0]
        pool.slots.take(cpu, "conv1", tokens=500)
        pool.slots.note_slot("conv1", 0)
        pool.holds.note("conv1", cpu, [(-1, "sys")])
        self.assertEqual(pool.status()["slots_hold"][0]["through"], -1)
