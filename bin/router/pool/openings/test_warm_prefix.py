"""What a turn loads, reads or saves before its own prompt."""
import unittest

import router
from router.testing import FakeLink, SANDBOX, Said, in_flight, linked, make_pool, conversation
from .prefix_case import PrefixCase


class WarmPrefix(PrefixCase, unittest.TestCase):
    """What a request does about an opening.

    It loads one the router already has, which costs a file read. Where the
    opening it needs is most of its own prompt and nobody has it, it reads it
    and saves it: those are tokens this request was going to read anyway, so
    it pays only the save, and every session that starts behind it loads the
    result instead of reading the same tokens again."""

    def test_loads_the_deepest_saved_opening(self):
        self.pool.openings.shelf.files["k1"] = "base-k1.park"
        self.pool.openings.shelf.files["k2"] = "deep-k2.park"
        post = linked(self.pool, self.talker())
        self.assertTrue(self.warm(post, cuts=self.CUTS))
        self.assertEqual(self.paths(post), ["restore"])
        self.assertEqual(post.files()[0], "deep-k2.park")

    def refusing(self, error):
        talk = self.talker()

        def restore(be, slot, name, timeout=None):
            talk._note("restore", be, slot, name)
            raise error

        talk.restore = restore
        return talk

    def test_an_opening_the_backend_refuses_is_dropped(self):
        """A llama.cpp of another state version refuses every file the old
        one saved. Kept, the opening failed to load on every request, and
        nobody read a new one, because the router still had it."""
        self.pool.openings.shelf.files["k1"] = "base-k1.park"
        (SANDBOX.store.slots / "base-k1.park").write_bytes(b"old")
        post = self.refusing(router.Rejected(
            "400 on /slots/1?action=restore: invalid slot save file"))
        self.assertFalse(self.warm(post))
        self.assertNotIn("k1", self.pool.openings.shelf.files)
        self.assertFalse((SANDBOX.store.slots / "base-k1.park").exists())

        post = linked(self.pool, self.talker())
        self.assertTrue(self.warm(post, system="rules"))
        self.assertEqual(self.paths(post),
                         ["render", "render", "prefill", "save"])

    def test_an_opening_on_a_backend_that_is_down_is_kept(self):
        """No answer is not a refusal: the backend may be restarting."""
        self.pool.openings.shelf.files["k1"] = "base-k1.park"
        post = self.refusing(ConnectionRefusedError("connection refused"))
        self.assertFalse(self.warm(post))
        self.assertIn("k1", self.pool.openings.shelf.files)

    def test_reads_nothing_when_the_opening_is_already_on_the_shelf(self):
        self.pool.openings.shelf.files["k1"] = "base-k1.park"
        post = linked(self.pool, self.talker())
        self.assertTrue(self.warm(post))
        self.assertEqual(self.paths(post), ["restore"])

    def test_a_load_is_written_down_where_the_next_run_will_see_it(self):
        """In memory it is lost on the restart that needs it most. Nothing
        else writes this file often enough: a build happens once per opening,
        so without a write here the count and the order are a week stale."""
        self.pool.openings.shelf.files["k1"] = "base-k1.park"
        self.assertTrue(self.warm(self.talker()))
        self.assertEqual(SANDBOX.store.read_openings(),
                         [{"key": "k1", "file": "base-k1.park", "loads": 1}])

    def test_reads_the_system_prompt_nobody_has_and_saves_it(self):
        """It is the front of this request's own prompt either way, so the
        only cost is the save, and the next session loads it."""
        post = linked(self.pool, self.talker())
        self.assertTrue(self.warm(post, system="rules"))
        self.assertEqual(self.paths(post),
                         ["render", "render", "prefill", "save"])
        self.assertIn("k1", self.pool.openings.shelf.files)

    def test_the_read_of_an_opening_watches_the_client(self):
        """Reading an opening is the longest call the router makes: tens of
        minutes at ctx 150000. It went through the one door nothing can
        cancel, so a client that left was read for anyway, holding a prefill
        slot the whole time."""
        def left():
            return False

        post = linked(self.pool, self.talker())
        self.warm(post, system="rules", alive=left)
        watched = [call[-1] for call in post.calls
                   if call[0] in ("render", "prefill")]

        self.assertEqual(watched, [left, left, left],
                         "the opening was read with nobody waiting")

    def test_a_busy_machine_still_gets_the_opening_saved(self):
        """The request reads the opening on its own slot, so a machine busy
        elsewhere does not stop it."""
        for slot in self.cpu["slots_detail"]:
            slot["busy"] = True
        for slot in range(3):
            self.pool.ledger.claim_read(self.cpu)
        post = linked(self.pool, self.talker())
        self.assertTrue(self.warm(post, system="rules"))
        self.assertIn("k1", self.pool.openings.shelf.files)

    def test_a_save_of_nothing_is_not_kept(self):
        post = linked(self.pool, self.talker(saved=0))
        self.assertFalse(self.warm(post, system="rules"))
        self.assertNotIn("k1", self.pool.openings.shelf.files)

    def test_a_small_file_is_kept(self):
        """A small model's state file is small. Its size says nothing."""
        post = linked(self.pool, self.talker(written=1))
        self.assertTrue(self.warm(post, system="rules"))
        self.assertIn("k1", self.pool.openings.shelf.files)

    def test_it_measures_the_deeper_cut_and_reads_only_the_opening(self):
        """A deeper cut was built 0 times and loaded 0 times in 51 hours of
        real traffic. It is still found, because it is what the choice event
        measures the fork question with, but nothing reads it."""
        self.pool.openings.shelf.files["k1"] = "base-k1.park"
        self.pool.holds.slots["cpu"] = {"k1", "k2"}
        post = linked(self.pool, self.talker())
        self.warm(post, cuts=self.CUTS)
        self.assertEqual(self.paths(post), ["restore"])
        self.assertEqual(self.pool.holds.choices["new"]["shared"], 1,
                         "the fork is still seen, only not acted on")

    def test_it_measures_a_fork_against_a_parked_parent(self):
        """The one a slot cannot see. `shared` needs the parent resident, and
        this box has four slots against forty-four copies - so without this
        the logged fork rate is a floor of zero that means nothing."""
        self.pool.conversations.add("parent", conversation(
            None, parked="parent.park", copy_cuts={"k1", "k2", "k3"}))
        self.warm(self.talker(), cuts=self.CUTS)
        self.assertIsNone(self.pool.holds.choices["new"]["shared"],
                          "no slot holds it, which is the point")
        self.assertEqual(self.pool.holds.choices["new"]["copied"], 2)

    def test_a_conversation_is_not_measured_against_its_own_copy(self):
        self.pool.conversations.add("new", conversation(None, cuts={"k1", "k2", "k3"}))
        self.warm(self.talker(), cuts=self.CUTS)
        self.assertIsNone(self.pool.holds.choices["new"]["copied"])

    def test_does_nothing_without_a_cut(self):
        post = linked(self.pool, self.talker())
        self.assertFalse(self.warm(post, cuts=[]))
        self.assertEqual(post.calls, [])

    def test_leaves_a_conversation_that_has_its_own_cache(self):
        self.pool.conversations.add("new", conversation(None, parked="new.park"))
        post = linked(self.pool, self.talker())
        self.assertFalse(self.warm(post))
        self.assertEqual(post.calls, [])

    def test_leaves_a_conversation_that_already_holds_a_slot(self):
        self.pool.conversations.add("new", conversation("cpu"))
        post = linked(self.pool, self.talker())
        self.assertFalse(self.warm(post))
        self.assertEqual(post.calls, [])

    def test_a_failed_load_is_not_fatal(self):
        self.pool.openings.shelf.files["k1"] = "base-k1.park"
        self.pool.openings.shelf.files["k2"] = "deep-k2.park"
        self.assertFalse(self.warm(self.talker(fail_on="restore"),
                                   cuts=self.CUTS))

    def test_room_for_several_clients_and_projects(self):
        """Claude Code and OpenCode differ, and so does each project.

        Measured here: a system prompt block runs 0.58 to 3.68 GB, so the
        budget has to hold several of the big ones."""
        self.assertGreaterEqual(SANDBOX.tuning.block_budget, 4 * 4 * 1024 ** 3)

    def test_an_opening_in_use_is_not_the_next_one_dropped(self):
        """Loading an opening moves it to the end of the shelf, so the budget
        drops the one nobody has asked for rather than the one every session
        is starting from.

        The opening loaded has to be the one at the FRONT. Loading the one
        already last asserted the order it had been given, and passed with
        Shelf.load's move_to_end deleted."""
        self.pool.openings.shelf.files["k0"] = "base-k0.park"
        self.pool.openings.shelf.files["k1"] = "base-k1.park"
        self.warm(self.talker(), cuts=[(0, "k0")])
        self.assertEqual(list(self.pool.openings.shelf.files), ["k1", "k0"])


class WhatTheCachesDecided(unittest.TestCase):
    """The router must say what each slot holds and what it did about it.

    Without this the only way to ask why an opening was not built is to read
    the code and guess which of three branches it stopped at."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "cpu1_1", "url": "http://cpu"}],
            watch=False)
        self.cpu = self.pool.backends[0]
        self.cpu.update(up=True, slots=1, n_ctx=150000,
                        slots_detail=[{"id": 0, "busy": False, "phase": "idle"}])

    def test_it_reports_what_each_slot_holds(self):
        self.pool.conversations.add("a", conversation("cpu1_1"))
        self.pool.holds.note("a", self.cpu, [(0, "k1"), (1, "k2"), (2, "k3")])
        held = self.pool.status()["slots_hold"]
        self.assertEqual(held, [{"backend": "cpu1_1", "cuts": 3, "through": 2}])

    def test_it_reports_nothing_for_a_slot_that_holds_nothing(self):
        self.assertEqual(self.pool.status()["slots_hold"], [])

    def test_it_records_why_an_opening_was_not_cut_deeper(self):
        """The interesting case: a request shares only the system prompt."""
        self.pool.openings.shelf.files["k1"] = "base-k1.park"
        self.pool.conversations.add("new", conversation(None))
        in_flight(self.pool, "new")
        post = linked(self.pool, FakeLink())
        self.pool.openings.warm_prefix("new", [(0, "k1"), (1, "k2")], [], "", [],
                              self.cpu, 1, router.OPENAI)
        chose = self.pool.holds.choices.get("new")
        self.assertEqual(chose["cuts"], 2)
        self.assertEqual(chose["stored"], 0, "it loaded the system prompt")
        self.assertIsNone(chose["shared"], "nothing else held a deeper cut")

    def test_it_records_a_deeper_cut_when_a_slot_holds_one(self):
        self.pool.openings.shelf.files["k1"] = "base-k1.park"
        self.pool.holds.slots["cpu1_1"] = {"k1", "k2"}
        self.pool.conversations.add("new", conversation(None))
        in_flight(self.pool, "new")
        # The plan here is "load", which restores through the link. Without a
        # stand-in that is a real POST to http://cpu, swallowed by
        # Shelf.load's except, so the case passed while asking a live
        # backend to overwrite one of its slots.
        linked(self.pool, FakeLink())
        self.pool.openings.warm_prefix("new", [(0, "k1"), (1, "k2")], [{}, {}], "", [],
                              self.cpu, 1, router.OPENAI)
        self.assertEqual(self.pool.holds.choices["new"]["shared"], 1)

    def test_a_fork_is_logged_once_a_depth(self):
        """The same request comes each turn, and is the same fork."""
        self.pool.events = Said()
        self.pool.conversations.add("parent", conversation("cpu1_1"))
        self.pool.holds.slots["cpu1_1"] = {"k1", "k2", "k3"}
        for cuts in (["k1", "k2"], ["k1", "k2"], ["k1", "k2", "k3"]):
            self.pool.holds.note_choice("new", list(enumerate(cuts)), None,
                                        None, "read")
        self.assertEqual([row["depth"] for row in self.pool.events.of("fork")],
                         [1, 2])
