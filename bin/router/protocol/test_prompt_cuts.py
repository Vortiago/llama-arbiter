"""Where a prompt can be cut, so that two requests share what comes before."""
import unittest

import router
from router.pool.openings.render import render_block
from router.testing import FakeLink, SANDBOX, make_pool


class TheSystemPromptIsAlwaysWorthACut(unittest.TestCase):
    """The one cut every session of a client shares is its system prompt.

    Anything deeper carries the first user message, which differs from
    session to session, so if the system prompt does not get a cut of its own
    then nothing can ever be shared between two sessions."""

    def cuts(self, system, messages):
        return router.prompt_cuts({"system": system,
                                   "messages": messages})[0]

    def test_a_real_system_prompt_gets_its_own_cut(self):
        """Claude Code sends about 6,100 characters. At 30 tokens a second
        that is a minute of reading, against a fifth of a second to load the
        block, so it is worth keeping."""
        cuts = self.cuts("R" * 6107, [{"role": "user", "content": "hello"}])
        self.assertTrue(cuts, "no cut at all")
        self.assertEqual(cuts[0][0], -1,
                         "the first cut carries a message, so two sessions "
                         "cannot share it")

    def test_two_sessions_share_that_cut(self):
        a = self.cuts("R" * 6107, [{"role": "user", "content": "first task"}])
        b = self.cuts("R" * 6107, [{"role": "user", "content": "other task"}])
        self.assertEqual(a[0], b[0])

    def test_a_system_prompt_too_short_to_pay_for_itself_gets_none(self):
        cuts = self.cuts("short", [{"role": "user", "content": "hello"}])
        self.assertFalse([c for c in cuts if c[0] == -1])


class ToolsBelongToTheOpening(unittest.TestCase):
    """A client's tools are the biggest part of what every session shares.

    Claude Code sends 25 of them, 56,371 characters, the same in every
    session, and the template renders them inside the system block. Left out
    of the opening, the opening is 1,466 tokens of a 17,375 token prompt and
    loading it saves nothing.

    They also change - a client gains a tool, or the user turns one off - so
    two tool sets have to be two openings, which is what several shelves are
    for."""

    TOOLS = [{"name": "read", "description": "read a file",
              "input_schema": {"type": "object"}},
             {"name": "write", "description": "write a file",
              "input_schema": {"type": "object"}}]

    def cuts(self, system, tools):
        return router.prompt_cuts({
            "system": system, "tools": tools,
            "messages": [{"role": "user", "content": "hi"}]})[0]

    def test_the_same_tools_give_the_same_opening(self):
        a = self.cuts("R" * 3000, self.TOOLS)
        b = self.cuts("R" * 3000, list(self.TOOLS))
        self.assertEqual(a[0], b[0])

    def test_a_changed_tool_set_is_a_different_opening(self):
        fewer = self.TOOLS[:1]
        self.assertNotEqual(self.cuts("R" * 3000, self.TOOLS)[0],
                            self.cuts("R" * 3000, fewer)[0])

    def test_a_changed_description_is_a_different_opening(self):
        other = [dict(self.TOOLS[0], description="read a file, carefully"),
                 self.TOOLS[1]]
        self.assertNotEqual(self.cuts("R" * 3000, self.TOOLS)[0],
                            self.cuts("R" * 3000, other)[0])

    def openai_cuts(self, system, tools):
        """The same request as an openai client sends it.

        There is no system field: the system prompt is the first message."""
        return router.prompt_cuts({
            "tools": tools,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": "hi"}]})[0]

    def test_an_openai_opening_is_its_first_message(self):
        """Nothing can be rendered before that message.

        The tools on their own are not a prompt and the template refuses an
        empty one, so a cut before the messages saves nothing and the request
        reads its whole prompt from cold. The opening is the cut at the system
        message, which renders the rules and the tools together."""
        cuts = self.openai_cuts("R" * 3000, self.TOOLS)
        self.assertTrue(cuts, "an openai request shares no opening at all")
        self.assertEqual(cuts[0][0], 0)

    def test_the_tools_still_name_that_opening(self):
        """Two openai clients with different tools do not share an opening."""
        self.assertNotEqual(self.openai_cuts("R" * 3000, self.TOOLS)[0],
                            self.openai_cuts("R" * 3000, self.TOOLS[:1])[0])

    def test_the_opening_is_rendered_with_them(self):
        """Rendered without the tools it is not a prefix of the real prompt,
        because the template puts them inside the system block."""
        pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0}],
                           watch=False)
        sent = []

        class Rendering(FakeLink):
            def render(inner, be, route, payload, alive, timeout=None):
                sent.append(payload)
                return {"prompt": "rendered"}

        render_block("rules", self.TOOLS,
                           [{"role": "user", "content": "hi"}],
                           pool.backends[0], Rendering(), "/v1/messages",
                           lambda: True)
        self.assertTrue(sent, "it rendered nothing")
        for payload in sent:
            self.assertEqual(payload.get("tools"), self.TOOLS,
                             "the opening was rendered without the tools")


class ACutHasToBeSomewhereATemplateCanStop(unittest.TestCase):
    """An assistant message that calls a tool is the model mid-turn.

    The template will not close one: "Cannot continue an assistant message
    that contains tool calls". A cut there renders nothing, so the block never
    saves, and the whole conversation reads from cold instead. The tool result
    that answers it is the next cut, and that one renders."""

    LONG = "T" * SANDBOX.tuning.prefix_min_chars

    def cuts(self, messages):
        return router.prompt_cuts({"messages": messages})[0]

    def test_an_openai_tool_call_is_not_a_cut(self):
        cuts = self.cuts([
            {"role": "user", "content": self.LONG},
            {"role": "assistant", "content": None,
             "tool_calls": [{"id": "1", "type": "function",
                             "function": {"name": "read", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "1", "content": "the file"}])
        self.assertEqual([index for index, _ in cuts], [0, 2])

    def test_an_anthropic_tool_call_is_not_a_cut(self):
        cuts = self.cuts([
            {"role": "user", "content": self.LONG},
            {"role": "assistant",
             "content": [{"type": "tool_use", "id": "1", "name": "read",
                          "input": {}}]},
            {"role": "user",
             "content": [{"type": "tool_result", "tool_use_id": "1",
                          "content": "the file"}]}])
        self.assertEqual([index for index, _ in cuts], [0, 2])

    def test_an_assistant_that_only_talked_is_still_a_cut(self):
        cuts = self.cuts([
            {"role": "user", "content": self.LONG},
            {"role": "assistant", "content": "here you go"}])
        self.assertEqual([index for index, _ in cuts], [0, 1])


LONG = "You are a careful assistant. " * 400      # a client-sized system prompt


class CommonPrefix(unittest.TestCase):
    """The text two template renderings share is the system block."""

    def test_returns_the_shared_head(self):
        self.assertEqual(router.common_prefix("abcX", "abcY"), "abc")

    def test_returns_all_of_a_string_the_other_starts_with(self):
        self.assertEqual(router.common_prefix("abc", "abcdef"), "abc")

    def test_returns_nothing_when_they_differ_at_once(self):
        self.assertEqual(router.common_prefix("abc", "xyz"), "")


class PromptCuts(unittest.TestCase):
    """Every point in a request that another request could share.

    A restored slot cannot rewind, so a block has to be cut where messages end.
    Hashing each message onto the one before names every cut, and two requests
    that open the same way share the names of every cut in the opening."""

    def body(self, *messages, system=None):
        payload = {"messages": list(messages)}
        if system is not None:
            payload["system"] = system
        return payload

    def keys(self, *messages, **kw):
        cuts, _, _, _ = router.prompt_cuts(self.body(*messages, **kw))
        return [key for _, key in cuts]

    def tool_result(self, content):
        """One agentic turn as the router's own client sends it: the words
        sit under the block's own `content`, not at the top level."""
        return {"role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t1",
                             "content": content}]}

    def test_an_agentic_conversation_names_its_cuts(self):
        """Every turn of the router's own client is a tool_result. Measured by
        the top level `text` alone each one counted zero, so no message ever
        reached the bar and a conversation of any length named no cut."""
        got = self.keys({"role": "user", "content": "hello"},
                        {"role": "assistant", "content": "hi"},
                        self.tool_result([{"type": "text", "text": LONG}]),
                        {"role": "assistant", "content": "ok"},
                        self.tool_result([{"type": "text", "text": LONG}]))
        self.assertEqual(len(got), 3, "no cut was named in a 24,000 "
                                      "character conversation")

    def test_the_call_an_assistant_makes_is_measured_too(self):
        """A tool_use carries the arguments under `input`, and the template
        writes them into the prompt. Measured by two key names it counted
        zero, so the assistant half of every agentic turn was invisible.

        The cut lands on the message that answers the call, not on the call:
        a template cannot end a prompt on one. What matters is that it lands
        at all."""
        call = {"role": "assistant",
                "content": [{"type": "tool_use", "id": "t1", "name": "Write",
                             "input": {"file_path": "/a.py", "content": LONG}}]}
        got = self.keys({"role": "user", "content": "hello"}, call,
                        {"role": "user", "content": "go on"})
        self.assertEqual(len(got), 1, "an assistant turn of 12,000 "
                                      "characters named no cut")

    def test_a_base64_image_is_not_counted_as_words(self):
        """It is hundreds of times longer than what the vision encoder
        charges, which is why request_cost leaves it out as well."""
        shot = [{"type": "image",
                 "source": {"type": "base64", "media_type": "image/png",
                            "data": "A" * 40000}}]
        self.assertLess(router.content_size(shot), 200)

    def test_a_tool_result_that_carries_its_words_directly_counts_too(self):
        """The same block with a string where the list would be."""
        got = self.keys({"role": "user", "content": "hello"},
                        {"role": "assistant", "content": "hi"},
                        self.tool_result(LONG))
        self.assertEqual(len(got), 1)

    def test_names_a_cut_after_each_message(self):
        cuts = self.keys({"role": "system", "content": LONG},
                         {"role": "user", "content": LONG})
        self.assertEqual(len(cuts), 2)
        self.assertNotEqual(cuts[0], cuts[1])

    def test_two_requests_that_open_alike_share_their_cuts(self):
        head = [{"role": "system", "content": LONG},
                {"role": "user", "content": LONG}]
        one = self.keys(*head, {"role": "assistant", "content": "first"})
        two = self.keys(*head, {"role": "assistant", "content": "second"})
        self.assertEqual(one[:2], two[:2])
        self.assertNotEqual(one[2], two[2])

    def test_a_deeper_cut_comes_last(self):
        cuts, messages, _, _ = router.prompt_cuts(
            self.body({"role": "system", "content": LONG},
                      {"role": "user", "content": LONG}))
        self.assertEqual([index for index, _ in cuts], [0, 1])
        self.assertEqual(len(messages), 2)

    def test_ignores_an_opening_too_short_to_keep(self):
        self.assertEqual(self.keys({"role": "system", "content": "be brief"},
                                   {"role": "user", "content": "hi"}), [])

    def test_names_the_system_field_on_its_own(self):
        cuts, _, system, _ = router.prompt_cuts(
            self.body({"role": "user", "content": "hi"}, system=LONG))
        self.assertEqual(cuts[0][0], -1)      # before any message
        self.assertEqual(system, LONG)

    def test_ignores_a_body_that_is_not_a_request(self):
        for fields in (None, [1, 2], {"prompt": "hi"}, {"messages": "hi"}):
            self.assertEqual(router.prompt_cuts(fields), ([], [], "", []),
                             fields)


class AStepLeavesTheFieldsAsTheyWere(unittest.TestCase):
    """Every step of a turn reads the same parsed body, so one that changed
    it would change what the next one reads."""

    def request(self):
        return {"model": "m", "stream": True, "max_tokens": 9,
                "stream_options": {"include_usage": False},
                "reasoning_effort": "medium",
                "output_config": {"effort": "medium", "format": "text"},
                "chat_template_kwargs": {"enable_thinking": True},
                "messages": [{"role": "system", "content": LONG},
                             {"role": "user", "content": "hi"},
                             {"role": "system", "content": "tokens: 12"}]}

    def test_no_step_changes_what_it_was_given(self):
        efforts = (("medium", "high"),)
        for name, step in (
                ("hoist", router.hoist_system),
                ("anthropic effort", lambda fields:
                    router.with_template_effort(fields, "/v1/messages", efforts)),
                ("openai effort", lambda fields:
                    router.with_template_effort(fields, "/v1/completions", efforts)),
                ("cuts", router.prompt_cuts),
                ("read pass", router.read_only)):
            with self.subTest(step=name):
                fields = self.request()
                step(fields)
                self.assertEqual(fields, self.request())


class DeepestShared(unittest.TestCase):
    """Longest prefix match is one lookup per cut, deepest first."""

    CUTS = [(0, "a"), (1, "b"), (2, "c")]

    def test_takes_the_deepest_one_that_is_known(self):
        self.assertEqual(router.deepest_shared(self.CUTS, {"a", "b"}), (1, "b"))

    def test_takes_nothing_when_none_is_known(self):
        self.assertIsNone(router.deepest_shared(self.CUTS, {"z"}))

    def test_takes_nothing_from_an_empty_request(self):
        self.assertIsNone(router.deepest_shared([], {"a"}))
