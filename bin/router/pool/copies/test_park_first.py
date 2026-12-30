"""The caches in the slots are safe before anything new lands."""
import shutil
import tempfile
import time
import unittest
from pathlib import Path

import router
from router.testing import FakeLink, SANDBOX, in_flight, linked, make_pool, conversation, with_link
from router.pool.copies import PARTIAL


class SlotDirCase(unittest.TestCase):
    """A test case whose slot files land in a temporary directory.

    STORE is the default store a Pool takes when it is handed none.
    A class that leaves it alone reads and deletes inside the checkout's own
    run/slots. A running router keeps parked copies there. Several of them
    are symlinks into the block directory that Store.drop follows. A fixture
    named like a live file would take a real copy with it, and adopt() would
    read the live map of copies. setUp replaces STORE. The cleanup puts it
    back."""

    def setUp(self):
        super().setUp()
        self.slot_root = Path(tempfile.mkdtemp())
        was = SANDBOX.store
        SANDBOX.store = router.Store(self.slot_root)
        SANDBOX.store.slots.mkdir(parents=True, exist_ok=True)
        self.addCleanup(lambda: setattr(SANDBOX, "store", was))
        self.addCleanup(shutil.rmtree, self.slot_root, True)

    def slot_dir(self):
        return SANDBOX.store.slots


class ParkIsReal(SlotDirCase):
    """A slot can change hands before the parker reaches it. The saved file
    then holds nothing, and must not be mistaken for a usable copy.

    Any real state for this model carries the recurrent state, which is a
    fixed ~112 MiB whatever the length. A small file means an empty slot."""

    def setUp(self):
        super().setUp()                    # a slot directory of its own
        self.pool = make_pool(
            [{"name": "cpu", "url": "http://cpu"}], watch=False)
        self.cpu = self.pool.backends[0]
        self.cpu.update(up=True, n_ctx=150000)
        self.pool.conversations.add("a", conversation("cpu", last=9.0))
        self.pool.conversations.add("b", conversation("cpu", last=1.0))

    def park(self, written, saved=3):
        link = FakeLink(written=written, saved=saved)
        return with_link(self.pool, link).copies.reserve_and_park(
            "b", self.cpu, PARTIAL)

    def test_keeps_a_copy_that_holds_real_state(self):
        self.assertTrue(self.park(120_000_000))
        self.assertEqual(self.pool.conversations["b"].copy.name, "b.park")

    def test_refuses_a_copy_from_an_empty_slot(self):
        self.assertFalse(self.park(120_000_000, saved=0))
        self.assertIsNone(self.pool.conversations["b"].copy)


class ParkBeforeAdmitting(SlotDirCase):
    """Nothing reaches a backend until the caches already there are safe.

    The router is the only client, so it knows when a slot is about to be
    reused. Copying first is what makes the cache portable instead of lost."""

    def setUp(self):
        super().setUp()                    # a slot directory of its own
        self.pool = make_pool(
            [{"name": "cpu", "url": "http://cpu"}], watch=False)
        self.cpu = self.pool.backends[0]
        self.cpu.update(up=True, n_ctx=150000)

    def saver(self, written=120_000_000, saved=3):
        return FakeLink(written=written, saved=saved)

    def test_copies_the_resident_before_letting_a_newcomer_in(self):
        self.pool.conversations.add("old", conversation("cpu", last=1.0))
        post = linked(self.pool, self.saver())
        self.pool.copies.parks.ensure_parked(self.cpu, "new")
        self.assertEqual(self.pool.conversations["old"].copy.name, "old.park")
        self.assertEqual(post.ops()[0], "save")

    def test_does_not_copy_the_conversation_being_admitted(self):
        self.pool.conversations.add("new", conversation("cpu", last=1.0))
        post = linked(self.pool, self.saver())
        self.pool.copies.parks.ensure_parked(self.cpu, "new")
        self.assertEqual(post.calls, [])

    def test_does_not_copy_again_what_is_already_on_disk(self):
        self.pool.conversations.add("old", conversation("cpu", last=1.0, parked="old.park"))
        post = linked(self.pool, self.saver())
        self.pool.copies.parks.ensure_parked(self.cpu, "new")
        self.assertEqual(post.calls, [])

    def test_copies_again_a_slot_that_has_run_past_its_copy(self):
        """A copy from an earlier turn is a prefix, not the slot.

        Asking only whether a copy existed froze it at the first park. A
        turn never leaves its backend, so nothing else writes one, and turn
        10 recalled turn 1 and read the nine turns between from cold."""
        self.pool.conversations.add("old", conversation("cpu", last=1.0, turns=4, parked="old.park", copy_turns=1))
        post = linked(self.pool, self.saver())
        self.pool.copies.parks.ensure_parked(self.cpu, "new")
        self.assertEqual(post.ops()[0], "save")
        self.assertEqual(self.pool.conversations["old"].copy.hold.turns, 4)

    def test_skips_a_conversation_that_is_working(self):
        self.pool.conversations.add("busy", conversation("cpu", last=1.0))
        in_flight(self.pool, "busy")
        post = linked(self.pool, self.saver())
        self.pool.copies.parks.ensure_parked(self.cpu, "new")
        self.assertEqual(post.calls, [])

    def test_stops_asking_when_the_cache_is_gone(self):
        """A slot that changed hands has nothing to give. Do not ask twice."""
        self.pool.conversations.add("old", conversation("cpu", last=1.0))
        post = linked(self.pool, self.saver(saved=0))
        self.pool.copies.parks.ensure_parked(self.cpu, "new")
        self.assertEqual(len(post.calls), 1)
        self.assertIsNone(self.pool.conversations["old"].slot)

    def test_a_turn_keeps_the_copy_it_has_moved_past(self):
        """Behind is still a prefix, and a prefix is what a read starts from.

        The slot has gone past that copy, but a slot is borrowed: whatever
        takes it next erases the turn, and then the conversation has nothing
        at all and reads its whole prompt again. Keeping it costs one file the
        next save overwrites under the same name."""
        copy = self.slot_dir() / "old.park"
        copy.write_bytes(b"state")
        self.pool.conversations.add("old", conversation("cpu", parked="old.park"))
        self.pool.slots.take(self.cpu, "old", tokens=10).release()
        self.assertEqual(self.pool.conversations["old"].copy.name, "old.park")
        self.assertTrue(copy.exists(), "the only copy on disk was deleted")

    def test_the_copy_is_not_restored_over_a_slot_that_still_holds_it(self):
        """Which is what made deleting it look necessary."""
        self.pool.conversations.add("old", conversation("cpu", parked="old.park"))
        self.pool.slots.take(self.cpu, "old", tokens=10).release()
        self.assertFalse(
            with_link(self.pool, self.saver()).copies.recall("old", self.cpu))

    def test_a_turn_with_no_copy_deletes_nothing(self):
        stranger = self.slot_dir() / "someone-else.park"
        stranger.write_bytes(b"state")
        lease = self.pool.slots.take(self.cpu, "old", tokens=10)
        lease.release()
        self.assertTrue(stranger.exists())


    def hold(self, name, size, last):
        self.pool.conversations.add(name, conversation(
            "cpu", last=last, parked=f"{name}.park", copy_bytes=size))

    def test_records_how_much_disk_a_copy_uses(self):
        self.pool.conversations.add("old", conversation("cpu", last=1.0))
        with_link(self.pool,
                  self.saver(written=200_000_000)).copies.parks.ensure_parked(self.cpu, "new")
        self.assertEqual(self.pool.conversations["old"].copy.bytes, 200_000_000)

    def test_the_copy_just_written_is_the_one_that_stays(self):
        """Whatever it is worth, and whatever it cost.

        The copy written here is the larger of the two, so by worth alone it
        goes first and the budget drops it the moment it lands. The sweep
        counts it before anything else instead."""
        removed = []
        half = SANDBOX.tuning.park_budget // 2
        self.pool.conversations.add("early", conversation("cpu", last=1.0))
        in_flight(self.pool, "early")
        self.hold("later", half, last=2.0)
        copies = with_link(self.pool, self.saver(written=half + 1)).copies
        copies.reserve_and_park("early", self.cpu, PARTIAL,
                                remove=removed.append)
        self.assertEqual(self.pool.conversations["early"].copy.name, "early.park")
        self.assertEqual(removed, ["later.park"])

    def test_a_copy_the_budget_drops_is_not_written_again(self):
        """One pass, one attempt each, whatever the budget does afterwards.

        cpu1_0 wrote the same 9.45 GiB copy 1,456 times over four and a half
        hours because the budget cleared the mark that says it is on disk."""
        self.pool.conversations.add("stuck", conversation("cpu", last=1.0))
        self.hold("big", SANDBOX.tuning.park_budget, last=2.0)
        post = linked(self.pool, self.saver(written=200_000_000))
        self.pool.copies.parks.ensure_parked(self.cpu, "new")
        written = post.files("save")
        self.assertEqual(len(written), len(set(written)))
        self.assertEqual(written.count("stuck.park"), 1)

    def test_keeps_the_copies_that_fit_the_budget(self):
        """Two copies that earn the same are separated by nothing else, so
        the older one goes. The budget still has to stop somewhere."""
        removed = []
        half = SANDBOX.tuning.park_budget // 2
        self.hold("old", half, last=1.0)
        self.hold("mid", half, last=2.0)
        self.pool.conversations.add("new", conversation("cpu", last=99.0))
        in_flight(self.pool, "new")
        copies = with_link(self.pool, self.saver(written=half)).copies
        copies.reserve_and_park("new", self.cpu, PARTIAL,
                                remove=removed.append)
        self.assertEqual(removed, ["old.park"])
        self.assertIsNone(self.pool.conversations["old"].copy)
        self.assertEqual(self.pool.conversations["mid"].copy.name, "mid.park")

    def test_keeps_the_newest_even_when_it_spends_the_budget_alone(self):
        removed = []
        self.pool.conversations.add("new", conversation("cpu", last=99.0))
        in_flight(self.pool, "new")
        budget = SANDBOX.tuning.park_budget
        copies = with_link(self.pool, self.saver(written=budget * 2)).copies
        copies.reserve_and_park("new", self.cpu, PARTIAL,
                                remove=removed.append)
        self.assertEqual(removed, [])
        self.assertEqual(self.pool.conversations["new"].copy.name, "new.park")

    def test_the_copy_nobody_has_come_back_to_goes_first(self):
        """Size does not decide it. A big copy of a conversation nobody has
        touched for days goes before a small one used a minute ago.

        Measured on 131 real copies at a 64 GiB budget: ordering on the
        tokens a copy holds against its bytes kept 19 of them and only 7 of
        the 16 conversations in use that week. Ordering on when each was last
        used kept 18, and all 16."""
        removed = []
        half = SANDBOX.tuning.park_budget // 2
        now = time.time()
        # The stale one is the SMALL one, so that any rule reading size keeps
        # it and drops the large copy somebody is still working in.
        self.hold("small_and_stale", half // 8, last=now - 3 * 86400)
        self.hold("big_and_fresh", half, last=now - 60)
        self.pool.conversations.add("new", conversation("cpu", last=now))
        in_flight(self.pool, "new")
        linked(self.pool, self.saver(written=half))
        self.pool.copies.reserve_and_park("new", self.cpu, PARTIAL,
                              remove=removed.append)
        self.assertEqual(removed, ["small_and_stale.park"])
        self.assertEqual(self.pool.conversations["big_and_fresh"].copy.name,
                         "big_and_fresh.park")

    def test_a_short_prompt_is_read_again_rather_than_copied(self):
        """A copy costs the same few hundred megabytes whatever it holds.
        Measured here, a recall under 1,024 tokens carried 36 of them."""
        short = conversation("cpu", last=1.0, tokens=SANDBOX.tuning.park_min_tokens - 1 + SANDBOX.tuning.reply_tokens)
        self.pool.conversations.add("short", short)
        post = linked(self.pool, self.saver())
        self.pool.copies.parks.ensure_parked(self.cpu, "new")
        self.assertEqual(post.calls, [], "a short prompt was copied to disk")
        self.assertFalse(short.parking, "the turn was left reserved")

    def test_a_long_prompt_still_is_copied(self):
        self.pool.conversations.add("long", conversation("cpu", last=1.0, tokens=SANDBOX.tuning.park_min_tokens + SANDBOX.tuning.reply_tokens))
        post = linked(self.pool, self.saver())
        self.pool.copies.parks.ensure_parked(self.cpu, "new")
        self.assertEqual(post.ops()[0], "save")
