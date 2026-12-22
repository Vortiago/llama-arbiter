"""The backend's stream, put onto the one the router already opened."""
import json
import unittest

import router
from router.protocol.splice import as_cache_write


class AnAnthropicStreamOpensWithAMessage(unittest.TestCase):
    """The event a stream of this protocol has to begin with.

    ping may sit anywhere inside an anthropic stream, but a stream that has
    only pinged has begun no message and the client abandons it. The router
    opens the stream tens of minutes before the reply arrives, so what it
    opens with is all the client has to hold on to."""

    def opening(self, path="/v1/messages", **extra):
        return router.opening_event(path, {
            "model": "qwen3.8-flash-next-mtp", "stream": True, **extra})

    def test_the_anthropic_endpoint_opens_with_a_message_start(self):
        raw = self.opening()
        self.assertTrue(raw.startswith(b"event: message_start\n"))
        self.assertTrue(raw.endswith(b"\n\n"))
        name, data = router.read_event(raw)
        self.assertEqual(name, "message_start")
        self.assertEqual(data["type"], "message_start")

    def test_the_message_carries_what_the_protocol_asks_of_it(self):
        _, data = router.read_event(self.opening())
        message = data["message"]
        self.assertEqual(message["type"], "message")
        self.assertEqual(message["role"], "assistant")
        self.assertEqual(message["content"], [])
        self.assertIsNone(message["stop_reason"])
        self.assertIsNone(message["stop_sequence"])
        self.assertEqual(message["usage"], {"input_tokens": 0, "output_tokens": 0})

    def test_it_names_the_model_the_request_asked_for(self):
        _, data = router.read_event(self.opening())
        self.assertEqual(data["message"]["model"], "qwen3.8-flash-next-mtp")

    def test_every_message_gets_an_id_of_its_own(self):
        first, _ = router.read_event(self.opening()), None
        ids = {router.read_event(self.opening())[1]["message"]["id"]
               for _ in range(5)}
        self.assertEqual(len(ids), 5, "two messages were given the same id")
        for one in ids:
            self.assertTrue(one.startswith("msg_"), one)

    def test_the_openai_endpoints_open_with_nothing(self):
        """A comment is legal at the head of an OpenAI stream, so that one
        needs no opening event and must not be given one."""
        for path in ("/v1/chat/completions", "/v1/completions", "/completion"):
            self.assertEqual(self.opening(path), b"", path)

    def test_a_body_that_is_not_a_request_still_opens_a_stream(self):
        for fields in (None, [1, 2]):
            self.assertTrue(router.opening_event("/v1/messages", fields))


class TheBackendsMessageStartIsTakenOut(unittest.TestCase):
    """Splice the backend's stream onto the one the router already opened.

    Two message_start events in a stream is not a message any parser will
    follow, so the backend's has to go. The only thing it carries that no
    later event does is the prompt token count, and a client sizes its
    context window with that, so it moves onto the message_delta."""

    START = (b'event: message_start\ndata: {"type": "message_start", "message": '
             b'{"id": "chatcmpl-x", "usage": {"input_tokens": 40, '
             b'"cache_read_input_tokens": 8, "output_tokens": 0}}}\n\n')
    DELTA = (b'event: content_block_delta\ndata: {"type": "content_block_delta", '
             b'"index": 0, "delta": {"type": "text_delta", "text": "hi"}}\n\n')
    END = (b'event: message_delta\ndata: {"type": "message_delta", "delta": '
           b'{"stop_reason": "end_turn"}, "usage": {"output_tokens": 3}}\n\n')
    STOP = b'event: message_stop\ndata: {"type": "message_stop"}\n\n'

    def through(self, splice, stream):
        return splice.feed(stream) + splice.tail()

    def test_the_first_message_start_is_dropped(self):
        splice = router.AnthropicSplice()
        out = self.through(splice, self.START + self.DELTA)
        self.assertNotIn(b"message_start", out)
        self.assertIn(b"content_block_delta", out)

    def test_everything_else_goes_through_byte_for_byte(self):
        splice = router.AnthropicSplice()
        self.assertEqual(self.through(splice, self.DELTA + self.STOP),
                         self.DELTA + self.STOP)

    def test_the_prompt_tokens_move_onto_the_message_delta(self):
        splice = router.AnthropicSplice()
        out = self.through(splice, self.START + self.END)
        _, data = router.read_event(out)
        self.assertEqual(data["usage"]["input_tokens"], 40)
        self.assertEqual(data["usage"]["cache_read_input_tokens"], 8)
        self.assertEqual(data["usage"]["output_tokens"], 3,
                         "the count of what was generated was overwritten")

    def test_a_part_event_waits_for_the_rest_of_itself(self):
        """A socket delivers whatever arrived, not whole events."""
        splice = router.AnthropicSplice()
        stream = self.START + self.DELTA + self.END + self.STOP
        out = b"".join(splice.feed(stream[n:n + 1]) for n in range(len(stream)))
        out += splice.tail()
        self.assertEqual(out.count(b"event: "), 3)
        self.assertNotIn(b"message_start", out)
        self.assertIn(b'"input_tokens": 40', out)

    def test_a_stream_with_no_message_start_is_left_alone(self):
        splice = router.AnthropicSplice()
        self.assertEqual(self.through(splice, self.END), self.END)

    def usage_after(self, prefilled):
        splice = router.AnthropicSplice(prefilled)
        _, data = router.read_event(self.through(splice, self.START + self.END))
        return data["usage"]

    def test_what_the_read_pass_prefilled_is_a_cache_write(self):
        """The generator restores the read and finds nearly all of it
        cached. The read pass is where the prompt was written."""
        usage = self.usage_after(prefilled=5)
        self.assertEqual(usage["cache_creation_input_tokens"], 5)
        self.assertEqual(usage["cache_read_input_tokens"], 3)
        self.assertEqual(usage["input_tokens"], 40)

    def test_the_three_input_counts_keep_their_sum(self):
        """Claude Code sizes the context from that sum. A larger one can
        start a compaction early."""
        for prefilled in (0, 5, 8, 100):
            usage = self.usage_after(prefilled)
            self.assertEqual(usage["input_tokens"]
                             + usage["cache_read_input_tokens"]
                             + usage.get("cache_creation_input_tokens", 0),
                             48, prefilled)

    def test_a_whole_reply_reports_the_cache_write_too(self):
        body = json.dumps({"type": "message", "usage": {
            "input_tokens": 4, "cache_read_input_tokens": 900,
            "output_tokens": 7}}).encode()
        usage = json.loads(router.with_cache_write(body, 300))["usage"]
        self.assertEqual((usage["input_tokens"],
                          usage["cache_read_input_tokens"],
                          usage["cache_creation_input_tokens"],
                          usage["output_tokens"]), (4, 600, 300, 7))

    def test_the_tool_calls_and_the_stop_reason_are_counted(self):
        tool = lambda index: router.sse_event("content_block_start", {
            "type": "content_block_start", "index": index,
            "content_block": {"type": "tool_use", "id": f"t{index}",
                              "name": "Read"}})
        end = router.sse_event("message_delta", {
            "type": "message_delta", "delta": {"stop_reason": "tool_use"},
            "usage": {"output_tokens": 9}})
        splice = router.AnthropicSplice()
        self.through(splice, self.START + tool(0) + tool(1) + end)
        self.assertEqual(splice.facts(),
                         {"tool_calls": 2, "stop_reason": "tool_use",
                          "output_tokens": 9, "thinking_tokens": None})

    def test_a_whole_reply_has_its_tool_calls_counted(self):
        body = json.dumps({"type": "message", "stop_reason": "tool_use",
                           "content": [{"type": "text", "text": "x"},
                                       {"type": "tool_use", "id": "t",
                                        "name": "Bash", "input": {}}]})
        self.assertEqual(router.reply_facts(body.encode()),
                         {"tool_calls": 1, "stop_reason": "tool_use",
                          "output_tokens": None, "thinking_tokens": None})

    TIMINGS = {"predicted_n": 40, "predicted_ms": 2000.0,
               "predicted_per_second": 20.0, "draft_n": 50,
               "draft_n_accepted": 25, "reasoning_budget_hit": True}
    PATCHED_END = router.sse_event("message_delta", {
        "type": "message_delta", "delta": {"stop_reason": "end_turn"},
        "usage": {"output_tokens": 40,
                  "output_tokens_details": {"thinking_tokens": 30}},
        "timings": TIMINGS})

    def test_the_timings_are_kept_and_not_sent_on(self):
        """A patched server puts `timings` on the closing message_delta.
        The client is told only anthropic fields."""
        splice = router.AnthropicSplice()
        out = self.through(splice, self.START + self.PATCHED_END)
        _, data = router.read_event(out)
        self.assertNotIn("timings", data)
        self.assertEqual(data["usage"]["output_tokens_details"],
                         {"thinking_tokens": 30})
        self.assertEqual(splice.timings, self.TIMINGS)

    def test_the_reply_says_its_thinking_and_output_tokens(self):
        splice = router.AnthropicSplice()
        self.through(splice, self.START + self.PATCHED_END)
        self.assertEqual(splice.facts(),
                         {"tool_calls": 0, "stop_reason": "end_turn",
                          "output_tokens": 40, "thinking_tokens": 30})

    def test_an_unpatched_stream_reports_what_it_has(self):
        splice = router.AnthropicSplice()
        self.through(splice, self.START + self.END)
        self.assertEqual(splice.timings, {})
        self.assertEqual(splice.facts()["output_tokens"], 3)
        self.assertIsNone(splice.facts()["thinking_tokens"])

    def test_a_whole_reply_keeps_its_timings_from_the_client(self):
        body = json.dumps({"type": "message", "content": [],
                           "usage": {"output_tokens": 40},
                           "timings": self.TIMINGS}).encode()
        sent, timings = router.take_timings(body)
        self.assertNotIn("timings", json.loads(sent))
        self.assertEqual(timings, self.TIMINGS)

    def test_a_whole_reply_without_timings_goes_through_as_it_came(self):
        body = b'{"type": "message", "content": []}'
        self.assertEqual(router.take_timings(body), (body, {}))

    def test_a_whole_reply_that_is_not_json_is_left_alone(self):
        self.assertEqual(router.with_cache_write(b"not json", 300), b"not json")

    def test_whatever_is_left_over_is_still_sent(self):
        """A backend that stops mid-event has still said something."""
        splice = router.AnthropicSplice()
        self.assertEqual(self.through(splice, b"data: half"), b"data: half")


class AnOpenAIUsageLosesTheReadPassFromItsCache(unittest.TestCase):
    """An openai usage has no field for a cache write. What the read pass
    prefilled leaves cached_tokens, and prompt_tokens stays the whole
    prompt."""

    USAGE = {"prompt_tokens": 500, "completion_tokens": 3,
             "prompt_tokens_details": {"cached_tokens": 480}}

    def chunk(self):
        return ("data: " + json.dumps({"choices": [], "usage": self.USAGE})
                + "\n\n").encode()

    def test_the_read_pass_is_taken_out_of_cached_tokens(self):
        usage = as_cache_write(self.USAGE, 300)
        self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], 180)
        self.assertEqual(usage["prompt_tokens"], 500)

    def test_cached_tokens_never_go_below_zero(self):
        usage = as_cache_write(self.USAGE, 900)
        self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], 0)

    def test_the_client_gets_the_usage_chunk_with_it(self):
        tee = router.OaiUsageSplice(strip=False, prefilled=300)
        out = tee.feed(self.chunk()) + tee.tail()
        self.assertTrue(out.startswith(b"data: "), out)
        usage = json.loads(out[len(b"data: "):])["usage"]
        self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], 180)
        self.assertEqual(tee.usage, usage)

    def test_a_chunk_the_client_did_not_ask_for_is_read_with_it(self):
        """The router logs tee.usage as what the client was told."""
        tee = router.OaiUsageSplice(strip=True, prefilled=300)
        self.assertEqual(tee.feed(self.chunk()) + tee.tail(), b"")
        self.assertEqual(tee.usage["prompt_tokens_details"]["cached_tokens"], 180)

    def test_a_stream_with_no_read_pass_goes_through_as_it_came(self):
        tee = router.OaiUsageSplice(strip=False)
        self.assertEqual(tee.feed(self.chunk()) + tee.tail(), self.chunk())

    def test_a_whole_reply_loses_it_too(self):
        body = json.dumps({"object": "chat.completion",
                           "usage": self.USAGE}).encode()
        usage = json.loads(router.with_cache_write(body, 300))["usage"]
        self.assertEqual((usage["prompt_tokens"],
                          usage["prompt_tokens_details"]["cached_tokens"]),
                         (500, 180))
