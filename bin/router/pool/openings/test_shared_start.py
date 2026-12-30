"""An opening made from the start that two first messages share."""
import unittest
from dataclasses import replace

import router
from router.testing import FakeLink, SANDBOX, in_flight, make_pool, conversation
from .prefix_case import PrefixCase


class StartCase(PrefixCase):
    """Requests with one system prompt, and a message that starts the same."""

    RUBRIC = "Judge the test by these rules.\n" * 120      # 3,720 characters

    def messages(self, case):
        return [{"role": "system", "content": "rules " * 400},
                {"role": "user", "content": self.RUBRIC + case}]

    def renders(self, fail_on=None):
        class Render(FakeLink):
            def render(inner, be, route, payload, alive, timeout=None):
                inner._note("render", be, route, alive)
                return {"prompt": "".join(f"<{m['role']}>{m['content']}</>"
                                          for m in payload["messages"])}

            def prefill(inner, be, blk, slot, alive, timeout=None):
                inner._note("prefill", be, slot, blk, alive)
                return {"timings": {"prompt_n": 900, "cache_n": 1700}}

            def save(inner, be, slot, name, timeout=None):
                inner._note("save", be, slot, name)
                return {"n_saved": 1, "n_written": 700_000_000}

        return Render(fail_on=fail_on)

    def ask(self, conv, case, fail_on=None):
        link = self.renders(fail_on)
        self.pool.conversations.add(conv, conversation(None))
        in_flight(self.pool, conv)
        self.pool.link = link
        cuts, messages, system, tools = router.prompt_cuts(
            {"messages": self.messages(case)})
        loaded = self.pool.openings.warm_prefix(conv, cuts, messages, system, tools,
                                       self.cpu, 1, router.OPENAI)
        return loaded, link

    def setUp(self):
        super().setUp()
        cuts, _, _, _ = router.prompt_cuts(
            {"messages": self.messages("x")})
        self.base = cuts[0][1]
        self.pool.openings.shelf.files[self.base] = f"base-{self.base}.park"


class TheSharedStartOfAMessage(StartCase, unittest.TestCase):
    """Two requests whose first message after the system prompt starts with
    the same long text. A cut can only fall where a message ends, so without
    this every one of them reads that text again.

    On production a test audit sends one state a call, and the first 4,800
    characters of every state are the same rubric. It was 1,000 of the 1,300
    tokens a call read, about 45 s of a 110 s call."""

    def test_the_first_request_has_nothing_to_share_with(self):
        loaded, link = self.ask("one", "case one")
        self.assertTrue(loaded)
        self.assertEqual(link.files(), [f"base-{self.base}.park"])

    def test_the_second_reads_and_keeps_what_both_start_with(self):
        self.ask("one", "case one")
        loaded, link = self.ask("two", "case two")
        self.assertTrue(loaded)
        self.assertEqual(link.ops(), ["restore", "render", "prefill", "save"])
        block = [call for call in link.calls if call[0] == "prefill"][0][3]
        self.assertTrue(block.endswith(self.RUBRIC), block[-60:])
        saved = link.files("save")[0]
        self.assertTrue(saved.startswith("deep-"), saved)

    def test_the_third_loads_it_and_reads_nothing(self):
        self.ask("one", "case one")
        _, made = self.ask("two", "case two")
        loaded, link = self.ask("three", "case three")
        self.assertTrue(loaded)
        self.assertEqual(link.ops(), ["restore"])
        self.assertEqual(link.files(), made.files("save"))

    def test_the_feed_names_the_park_of_an_opening(self):
        self.ask("one", "case one")
        self.ask("two", "case two")
        did = [f["did"] for f in self.pool.dashboard.files]
        self.assertEqual(did[0], "park opening")
        self.assertLessEqual(set(did), {"park opening", "recall opening"})

    def test_the_moves_of_an_opening_name_the_turn_in_the_slot(self):
        """An opening is no conversation's, so the turn that reads or
        recalls it is the one in its slot."""
        self.ask("one", "case one")
        self.pool.dashboard.note_stage(router.Turn(9, "two"), "prefill", "cpu", 1)
        self.ask("two", "case two")
        self.assertEqual({f["turn"] for f in list(self.pool.dashboard.files)[:2]}, {9})

    def test_a_short_shared_start_is_not_worth_a_file(self):
        self.RUBRIC = "Judge it.\n"
        self.ask("one", "case one")
        _, link = self.ask("two", "case two")
        self.assertEqual(link.files("save"), [])

    def test_it_is_still_there_after_a_restart(self):
        self.ask("one", "case one")
        _, made = self.ask("two", "case two")
        name = made.files("save")[0]
        (SANDBOX.store.slots / name).write_bytes(b"x")
        (SANDBOX.store.slots / f"base-{self.base}.park").write_bytes(b"x")
        self.pool.openings.shelf.save()
        again = make_pool([{"name": "cpu", "url": "http://cpu"}],
                          store=SANDBOX.store, watch=False)
        again.adopt(remove=lambda name: None)
        self.assertIn(name, again.openings.shelf.files.values())
        self.pool, self.cpu = again, again.backends[0]
        self.cpu.update(up=True, slots=3, n_ctx=150000, slots_detail=[])
        _, link = self.ask("four", "case four")
        self.assertEqual(link.files(), [name])


class TheSharedStartAfterAShortSystemPrompt(TheSharedStartOfAMessage):
    """The same, where the system prompt is too short to be a cut. A typed
    question's is a few lines, so the shared start is all there is to keep,
    and nothing is loaded before it is read."""

    def messages(self, case):
        return [{"role": "system", "content": "Answer with one letter."},
                {"role": "user", "content": self.RUBRIC + case}]

    def setUp(self):
        PrefixCase.setUp(self)
        cuts, _, _, _ = router.prompt_cuts(
            {"messages": self.messages("x")})
        self.assertEqual(cuts, [], "the system prompt became a cut after all")

    def test_the_first_request_has_nothing_to_share_with(self):
        loaded, link = self.ask("one", "case one")
        self.assertFalse(loaded)
        self.assertEqual(link.ops(), [])

    def test_the_second_reads_and_keeps_what_both_start_with(self):
        self.ask("one", "case one")
        loaded, link = self.ask("two", "case two")
        self.assertTrue(loaded)
        self.assertEqual(link.ops(), ["render", "prefill", "save"])
        block = [call for call in link.calls if call[0] == "prefill"][0][3]
        self.assertTrue(block.startswith("<system>Answer with one letter."))
        self.assertTrue(block.endswith(self.RUBRIC), block[-60:])

    def test_it_is_still_there_after_a_restart(self):
        self.ask("one", "case one")
        _, made = self.ask("two", "case two")
        name = made.files("save")[0]
        (SANDBOX.store.slots / name).write_bytes(b"x")
        self.pool.openings.shelf.save()
        again = make_pool([{"name": "cpu", "url": "http://cpu"}],
                          store=SANDBOX.store, watch=False)
        again.adopt(remove=lambda name: None)
        self.assertIn(name, again.openings.shelf.files.values())
        self.pool, self.cpu = again, again.backends[0]
        self.cpu.update(up=True, slots=3, n_ctx=150000, slots_detail=[])
        _, link = self.ask("four", "case four")
        self.assertEqual(link.files(), [name])

    def test_template_options_name_a_different_start(self):
        """They change what the template writes before the start."""
        self.ask("one", "case one")
        _, made = self.ask("two", "case two")
        self.pool.link = self.renders()
        self.pool.conversations.add("five", conversation(None))
        in_flight(self.pool, "five")
        cuts, messages, system, tools = router.prompt_cuts(
            {"messages": self.messages("case five")})
        self.pool.openings.warm_prefix("five", cuts, messages, system, tools,
                              self.cpu, 1, router.OPENAI,
                              template={"enable_thinking": False})
        self.assertNotIn(made.files("save")[0], self.pool.link.files())


class WhenTheStartIsNotRead(StartCase, unittest.TestCase):
    """The start is read on from the system prompt's opening, once."""

    def base_file(self):
        return f"base-{self.base}.park"

    def test_a_failed_save_leaves_the_base_opening_loaded(self):
        self.ask("one", "case one")
        loaded, _ = self.ask("two", "case two", fail_on="save")
        self.assertTrue(loaded, "the base is in the slot, and it said no")
        self.assertEqual(list(self.pool.openings.shelf.files), [self.base])

    def test_nothing_is_read_on_from_a_base_that_did_not_load(self):
        self.ask("one", "case one")
        loaded, link = self.ask("two", "case two", fail_on="restore")
        self.assertFalse(loaded)
        self.assertEqual(link.ops(), ["restore"])

    def test_a_system_prompt_with_no_opening_is_read_first(self):
        self.ask("one", "case one")
        self.pool.openings.shelf.files.clear()
        _, link = self.ask("two", "case two")
        self.assertEqual(link.files("save"), [self.base_file()])

    def test_another_message_of_that_length_does_not_load_it(self):
        self.ask("one", "case one")
        self.ask("two", "case two")
        self.RUBRIC = self.RUBRIC.replace("Judge", "Grade")
        _, link = self.ask("three", "case three")
        self.assertEqual(link.files(), [self.base_file()])

    def test_a_start_that_is_being_read_is_not_read_again(self):
        self.ask("one", "case one")
        self.ask("two", "case two")
        shelf = self.pool.openings.shelf
        key, _ = shelf.files.popitem()      # not kept yet: still being read
        self.pool.openings.builder.building[key] = 1.0
        _, link = self.ask("three", "case three")
        self.assertEqual(link.ops(), ["restore"])

    def test_a_dropped_start_is_forgotten(self):
        self.ask("one", "case one")
        self.ask("two", "case two")
        shelf = self.pool.openings.shelf
        self.assertEqual(len(shelf.starts), 1)
        self.pool.tuning = replace(self.pool.tuning, block_budget=1)
        shelf.keep("other", "base-other.park", 1, self.cpu, 1)
        self.assertEqual(shelf.starts, {})
