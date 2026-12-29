"""The keys a request gives, and the read pass made from it."""
import json
import unittest

import router


class TheKeysOfARequestNeverChange(unittest.TestCase):
    """These keys name the parked copies and the openings on disk. Another
    key for the same request orphans its files, and its prompt is read again.
    The values are what the router gave before it parsed a body once."""

    TOOLS = [{"name": "read", "description": "read a file",
              "input_schema": {"type": "object"}}]

    def keys(self, path, request):
        """Named as a turn names them: the conversation from the request as
        it came, the cuts from the request the backend gets."""
        came = router.fields_of(json.dumps(request).encode())
        sent = router.with_template_effort(router.hoist_system(came),
                                           router.dialect_of(path))[0]
        return router.conversation_id(came), router.prompt_cuts(sent)[0]

    def test_an_openai_request(self):
        self.assertEqual(self.keys("/v1/chat/completions", {
            "messages": [{"role": "system", "content": "rules " * 400},
                         {"role": "user", "content": "caf\u00e9 " * 2000}],
            "tools": self.TOOLS, "reasoning_effort": "low"}),
            ("d23911474719c1b73d36073560b20773"
             "caa566afa901668ce202abf1f318ccce",
             [(0, "c372edfbdff0de93"), (1, "7853af6b4a6fa3f0")]))

    def test_an_anthropic_request(self):
        self.assertEqual(self.keys("/v1/messages", {
            "system": [{"type": "text", "text": "rules " * 400,
                        "cache_control": {"type": "ephemeral"}}],
            "tools": self.TOOLS,
            "messages": [{"role": "user", "content": [
                             {"type": "text", "text": "word " * 2000}]},
                         {"role": "system", "content": "tokens: 12"}],
            "output_config": {"effort": "medium"}}),
            ("1873afa5467828bd3ad0eb3803460ddf"
             "8a7bc3076e382211286f23bcbfe6da3f",
             [(-1, "e079e7d583906902"), (0, "89c582d2e9b55344"),
              (1, "76dc0cf3b50f5748")]))


class ReadOnly(unittest.TestCase):
    """The first of the two calls: read the prompt, do not answer."""

    def ask(self, **extra):
        body = {"model": "q", "max_tokens": 900, "stream": True,
                "messages": [{"role": "user", "content": "hi"}], **extra}
        return router.read_only(body)

    def test_asks_for_no_tokens_at_all(self):
        """A generated token lands in the slot. The slot would then hold the
        prompt and one more, so the request that follows is a prefix of it and
        has to rewind. A restored slot carries no checkpoint to rewind to, so
        the backend re-reads everything instead."""
        self.assertEqual(self.ask()["max_tokens"], 0)

    def test_uses_the_field_the_request_already_has(self):
        """/completion counts tokens with n_predict, not max_tokens."""
        asked = router.read_only(
            {"prompt": "hello", "n_predict": 900, "stream": True})
        self.assertEqual(asked["n_predict"], 0)
        self.assertNotIn("max_tokens", asked)

    def test_asks_for_none_under_every_name_the_request_uses(self):
        """The server takes max_completion_tokens over max_tokens, and
        OpenCode sends that one. Left standing, the read pass wrote a whole
        reply that nobody read."""
        for name in ("max_completion_tokens", "max_output_tokens", "n_predict"):
            self.assertEqual(self.ask(**{name: 900})[name], 0, name)

    def test_does_not_stream_a_reply_it_throws_away(self):
        self.assertFalse(self.ask()["stream"])

    def test_asks_which_slot_served_it(self):
        self.assertTrue(self.ask()["verbose"])

    def test_leaves_the_prompt_alone(self):
        self.assertEqual(self.ask()["messages"],
                         [{"role": "user", "content": "hi"}])

    def test_ignores_a_body_that_is_not_a_request(self):
        self.assertIsNone(router.read_only(None))
        self.assertIsNone(router.read_only([1, 2]))

    def test_naming_a_conversation_ignores_one_too(self):
        # A body that is not an object reached the public port and raised
        # before any status line went out.
        for body in (b"not json", b"[1,2]", b"null", b'"hi"', b"5", b"true"):
            self.assertIsNone(
                router.conversation_id(router.fields_of(body)), body)
