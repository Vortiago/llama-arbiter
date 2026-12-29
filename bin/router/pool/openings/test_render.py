"""Where an opening ends, as the backend's template renders it."""
import unittest

import router
from router.pool.openings.render import render_block
from router.testing import FakeLink, make_pool, render as fake_render


class AnOpeningIsRenderedByItsOwnProtocol(unittest.TestCase):
    """A tool call written the anthropic way is not an openai message.

    /apply-template refuses tool_use and tool_result blocks, so an opening
    from /v1/messages has to be rendered by the route that converts them."""

    def test_the_anthropic_route_renders_an_anthropic_request(self):
        self.assertEqual(router.dialect_of("/v1/messages").template_route,
                         "/v1/messages/apply-template")

    def test_the_openai_route_renders_an_openai_request(self):
        self.assertEqual(router.dialect_of("/v1/chat/completions").template_route,
                         "/apply-template")

    def test_the_builder_asks_the_route_the_request_came_in_on(self):
        pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0}],
                           watch=False)
        asked = []

        class Rendering(FakeLink):
            def render(inner, be, route, payload, alive, timeout=None):
                asked.append(route)
                return {"prompt": "rendered"}

        render_block("rules", [], [{"role": "user", "content": "hi"}],
                           pool.backends[0], Rendering(), "/v1/messages",
                           lambda: True)
        self.assertEqual(set(asked), {"/v1/messages/apply-template"})


class AnOpeningIsWhatEveryNextTurnShares(unittest.TestCase):
    """The opening ends where the renderings the template accepts part:
    with a user turn next, and with no turn next (the generation prompt).

    Bonsai's template refuses messages with no user turn: "No user query
    found in messages". Its bare opening (system prompt and tools) never
    saved, 92 times in five days, so every new conversation read its system
    prompt from cold. A rendering the template refuses is no turn a real
    request can take, so it adds no bound."""

    @staticmethod
    def wants_a_user(messages):
        if not any(m.get("role") == "user" for m in messages):
            raise router.transport.Rejected(
                "500 on /apply-template: No user query found in messages.")
        return fake_render(messages)

    def block(self, template, head):
        pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0}],
                         watch=False)

        class Rendering(FakeLink):
            def render(inner, be, route, payload, alive, timeout=None):
                return {"prompt": template(payload["messages"])}

        return render_block("rules", [], head, pool.backends[0],
                                  Rendering(), "/v1/chat/completions",
                                  lambda: True)

    def test_a_bare_opening_renders_on_a_template_that_wants_a_user(self):
        self.assertEqual(self.block(self.wants_a_user, []),
                         "<|im_start|>system\nrules<|im_end|>\n"
                         "<|im_start|>user\n")

    @staticmethod
    def tools_before_the_user(messages):
        """Mistral 5's template: it writes the tools and the effort only
        when a user message follows, and it accepts none."""
        said = "[SYSTEM_PROMPT]rules[/SYSTEM_PROMPT]"
        users = [m for m in messages if m.get("role") == "user"]
        if users:
            said += "[AVAILABLE_TOOLS][read_file][/AVAILABLE_TOOLS]"
        return said + "".join(f"[INST]{m['content']}[/INST]" for m in users)

    def test_a_bare_opening_holds_what_comes_before_the_user_message(self):
        """Its opening ended before the tools: every new agent session read
        about 2,900 tokens that the one before it had read too."""
        self.assertEqual(self.block(self.tools_before_the_user, []),
                         "[SYSTEM_PROMPT]rules[/SYSTEM_PROMPT]"
                         "[AVAILABLE_TOOLS][read_file][/AVAILABLE_TOOLS]"
                         "[INST]")

    def test_after_a_user_message_the_answer_shares_it(self):
        """A short system prompt makes no cut, and the first cut can follow
        a user message. The assistant's turn comes next there, so the
        opening stops before the role."""
        for template in (fake_render, self.wants_a_user):
            block = self.block(template, [{"role": "user", "content": "hi"}])
            self.assertEqual(block, "<|im_start|>system\nrules<|im_end|>\n"
                                    "<|im_start|>user\nhi<|im_end|>\n"
                                    "<|im_start|>")


class AnOpeningRendersWithTheRequestsTemplateOptions(unittest.TestCase):
    """`chat_template_kwargs` change what the template writes, and not only
    at the end. Without `enable_thinking: false` this model's template puts
    a line about reasoning effort at the top of the system prompt. An opening
    rendered without the request's options shared 3 tokens with every typed
    question, which then read all 4150 from the start."""

    KWARGS = {"enable_thinking": False}

    def test_the_render_carries_them(self):
        pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0}],
                           watch=False)
        sent = []

        class Rendering(FakeLink):
            def render(inner, be, route, payload, alive, timeout=None):
                sent.append(payload.get("chat_template_kwargs"))
                return {"prompt": "rendered"}

        render_block("rules", [], [{"role": "user", "content": "hi"}],
                           pool.backends[0], Rendering(),
                           "/v1/chat/completions", lambda: True,
                           template=self.KWARGS)
        self.assertEqual(sent, [self.KWARGS, self.KWARGS])

    def test_they_name_a_different_opening(self):
        def keys(**extra):
            body = dict(extra, messages=[
                {"role": "system", "content": "rules " * 1000},
                {"role": "user", "content": "hi"}])
            cuts, _, _, _ = router.prompt_cuts(body)
            return [key for _, key in cuts]

        self.assertTrue(keys())
        self.assertNotEqual(keys(), keys(chat_template_kwargs=self.KWARGS))
