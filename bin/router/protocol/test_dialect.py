"""The two chat protocols: the shapes each one asks of the router."""
import json
import unittest

import router

OPENAI_PATHS = ("/v1/chat/completions", "/v1/completions", "/completion")


class TheDialectComesFromThePath(unittest.TestCase):

    def test_the_messages_endpoint_speaks_anthropic(self):
        self.assertIs(router.dialect_of("/v1/messages"), router.ANTHROPIC)

    def test_every_other_endpoint_speaks_openai(self):
        for path in OPENAI_PATHS + (router.SYSTEMONE, None):
            self.assertIs(router.dialect_of(path), router.OPENAI, path)

    def test_an_ask_has_the_dialect_of_its_path(self):
        self.assertIs(router.Ask("/v1/messages", b"{}").dialect, router.ANTHROPIC)
        self.assertIs(router.Ask("/v1/completions", b"{}").dialect, router.OPENAI)


class TheRightPingForTheProtocol(unittest.TestCase):
    """Each protocol has its own keep-alive, and a client only accepts its own.

    An SSE comment keeps an OpenAI stream alive. The anthropic protocol has a
    ping event instead, and a comment is not data to its parser: a client that
    sees only comments reports a stream that ended before any data arrived."""

    def test_the_anthropic_endpoint_gets_a_ping_event(self):
        name, data = router.read_event(router.ANTHROPIC.ping)
        self.assertEqual((name, data), ("ping", {"type": "ping"}))
        self.assertTrue(router.ANTHROPIC.ping.endswith(b"\n\n"))

    def test_the_openai_endpoints_get_a_comment(self):
        self.assertEqual(router.OPENAI.ping, b": ping\n\n")


class AnErrorEndsTheStreamInItsOwnProtocol(unittest.TestCase):
    """A stream that has begun cannot be answered with a status.

    A bare data line is nothing an anthropic parser can place, once a
    message_start opened the stream in front of it."""

    def test_the_anthropic_stream_ends_in_an_error_event(self):
        raw = router.ANTHROPIC.stream_error("cpu0_0: it went wrong", 529)
        self.assertEqual(router.read_event(raw), ("error", {
            "type": "error", "error": {"type": "overloaded_error",
                                       "message": "cpu0_0: it went wrong"}}))

    def test_the_openai_stream_keeps_the_line_it_had(self):
        raw = router.OPENAI.stream_error("cpu0_0: it went wrong")
        self.assertEqual(raw, b'data: {"error": {"message": '
                              b'"cpu0_0: it went wrong"}}\n\n')


class AWholeErrorIsInItsOwnProtocol(unittest.TestCase):
    """An OpenAI client got the anthropic error shape on a 529."""

    def test_an_anthropic_529_says_overloaded(self):
        self.assertEqual(json.loads(router.ANTHROPIC.error_body(529, "busy")), {
            "type": "error", "error": {"type": "overloaded_error",
                                       "message": "busy"}})

    def test_any_other_anthropic_error_is_an_api_error(self):
        said = json.loads(router.ANTHROPIC.error_body(503, "no backend"))
        self.assertEqual(said["error"]["type"], "api_error")

    def test_an_openai_error_has_only_its_message(self):
        self.assertEqual(json.loads(router.OPENAI.error_body(529, "busy")),
                         {"error": {"message": "busy"}})


class TheUsageEventHasShortNames(unittest.TestCase):

    def test_the_anthropic_usage(self):
        said = router.ANTHROPIC.usage_event({
            "input_tokens": 5, "output_tokens": 7,
            "cache_read_input_tokens": 100, "cache_creation_input_tokens": 3,
            "service_tier": "standard"})
        self.assertEqual(said, {"input": 5, "output": 7, "cache_read": 100,
                                "cache_write": 3})

    def test_an_anthropic_count_that_is_not_a_number_is_left_out(self):
        said = router.ANTHROPIC.usage_event({"input_tokens": "5",
                                             "output_tokens": 7})
        self.assertEqual(said, {"output": 7})

    def test_the_openai_usage(self):
        said = router.OPENAI.usage_event({
            "prompt_tokens": 110, "completion_tokens": 7,
            "prompt_tokens_details": {"cached_tokens": 100}})
        self.assertEqual(said, {"input": 110, "output": 7, "cached": 100})

    def test_an_openai_usage_with_no_details(self):
        said = router.OPENAI.usage_event({"prompt_tokens": 110,
                                          "prompt_tokens_details": [1]})
        self.assertEqual(said, {"input": 110, "output": None, "cached": None})


class AWholeReplyIsReadOnce(unittest.TestCase):
    """A reply that is not streamed is read whole, rewritten, and read for
    the Reply."""

    def test_an_anthropic_reply_loses_its_timings_and_reports_the_write(self):
        body = json.dumps({
            "content": [{"type": "tool_use"}, {"type": "text"}],
            "stop_reason": "tool_use", "timings": {"predicted_n": 7},
            "usage": {"input_tokens": 5, "output_tokens": 7,
                      "cache_read_input_tokens": 100}}).encode()
        sent, reply = router.ANTHROPIC.read_whole(body, 40)
        said = json.loads(sent)
        self.assertNotIn("timings", said)
        self.assertEqual((said["usage"]["cache_read_input_tokens"],
                          said["usage"]["cache_creation_input_tokens"]), (60, 40))
        self.assertEqual(reply.timings, {"predicted_n": 7})
        self.assertEqual(reply.usage, said["usage"])
        self.assertEqual((reply.facts["tool_calls"], reply.facts["stop_reason"]),
                         (1, "tool_use"))
        self.assertIsNone(reply.fingerprint)

    def test_an_anthropic_body_that_is_not_a_reply_passes_as_it_came(self):
        sent, reply = router.ANTHROPIC.read_whole(b"[1, 2]", 40)
        self.assertEqual(sent, b"[1, 2]")
        self.assertEqual(reply, router.Reply(facts=None))

    def test_an_openai_reply_keeps_its_timings_and_moves_the_cached_tokens(self):
        body = json.dumps({
            "system_fingerprint": "b1-x", "timings": {"predicted_n": 7},
            "usage": {"prompt_tokens": 110,
                      "prompt_tokens_details": {"cached_tokens": 100}}}).encode()
        sent, reply = router.OPENAI.read_whole(body, 40)
        said = json.loads(sent)
        self.assertEqual(said["timings"], {"predicted_n": 7})
        self.assertEqual(said["usage"]["prompt_tokens_details"]["cached_tokens"], 60)
        self.assertEqual(reply, router.Reply(timings={"predicted_n": 7},
                                             usage=said["usage"],
                                             fingerprint="b1-x"))

    def test_an_openai_reply_with_no_usage_says_none(self):
        _, reply = router.OPENAI.read_whole(b'{"choices": []}', None)
        self.assertEqual(reply, router.Reply())


class AStreamTheRouterOpened(unittest.TestCase):
    """The router opens a stream before the reply, then puts the backend's
    stream onto it."""

    def test_openai_asks_for_the_usage_and_takes_it_out_again(self):
        fields, splice = router.OPENAI.for_stream({"stream": True})
        self.assertEqual(fields["stream_options"], {"include_usage": True})
        self.assertTrue(splice(None, True).strip)

    def test_openai_leaves_the_usage_a_client_asked_for(self):
        asked = {"stream": True, "stream_options": {"include_usage": True}}
        fields, splice = router.OPENAI.for_stream(asked)
        self.assertIs(fields, asked)
        self.assertFalse(splice(None, True).strip)

    def test_anthropic_reports_usage_unasked(self):
        asked = {"stream": True}
        fields, splice = router.ANTHROPIC.for_stream(asked)
        self.assertIs(fields, asked)
        self.assertIsInstance(splice(None, True), router.AnthropicSplice)

    def test_openai_reads_every_reply(self):
        for streamed in (True, False):
            self.assertIsInstance(router.OPENAI.splice(None, streamed),
                                  router.OaiUsageSplice)

    def test_anthropic_rewrites_an_event_stream_only(self):
        self.assertIsInstance(router.ANTHROPIC.splice(None, True),
                              router.AnthropicSplice)
        self.assertIsNone(router.ANTHROPIC.splice(None, False))


if __name__ == "__main__":
    unittest.main()
