"""The relay against canned upstream bytes: what reaches the sink, and the
Reply it returns. No sockets."""
import contextlib
import io
import json
import unittest

import router
from router.web.relay import ClientLeft, relay


class Buffer:
    """A sink that keeps what it was given."""

    def __init__(self, streaming=False):
        self.streaming = streaming
        self.gone = False
        self.heads = []
        self.body = b""
        self.kept_alive = False
        self.ended = False
        self.broken = None

    def head(self, status, headers, length):
        self.heads.append((status, length))

    def put(self, data):
        self.body += data

    def keep_alive(self):
        self.kept_alive = True

    def end(self):
        self.ended = True

    def broke(self, message):
        self.broken = message


class Canned:
    """A backend's reply, from bytes, in the pieces it arrives in. `fail`
    is raised once the pieces run out."""

    def __init__(self, *pieces, status=200, reason="OK", fail=None,
                 headers=None):
        self.pieces = list(pieces)
        self.status, self.reason, self.fail = status, reason, fail
        self.headers = headers or {"Content-Type": "text/event-stream"}

    def read1(self, n):
        if self.pieces:
            return self.pieces.pop(0)
        if self.fail:
            raise self.fail
        return b""

    def read(self, n=None):
        whole = b"".join(self.pieces)
        self.pieces = []
        return whole

    def __enter__(self):
        return self

    def __exit__(self, *rest):
        return False


def event(name, data):
    return router.sse_event(name, data)


ANTHROPIC_STREAM = (
    event("message_start", {"type": "message_start", "message": {
        "usage": {"input_tokens": 3, "cache_read_input_tokens": 100}}}),
    event("content_block_start", {"type": "content_block_start",
                                  "content_block": {"type": "tool_use"}}),
    event("message_delta", {"type": "message_delta",
                            "delta": {"stop_reason": "tool_use"},
                            "usage": {"output_tokens": 9},
                            "timings": {"predicted_n": 9}}),
    event("message_stop", {"type": "message_stop"}),
)


def chunk(data):
    return b"data: " + json.dumps(data).encode() + b"\n\n"


class AnOpenedStream(unittest.TestCase):
    """The router opened the stream, so the backend's goes on inside it."""

    def test_an_anthropic_stream_loses_its_message_start(self):
        sink, begun = Buffer(streaming=True), []
        reply = relay(sink, Canned(*ANTHROPIC_STREAM), dialect=router.ANTHROPIC,
                      name="gpu", prefilled=40, begun=lambda: begun.append(1))
        self.assertNotIn(b"message_start", sink.body)
        self.assertNotIn(b"timings", sink.body)
        self.assertEqual((sink.heads, sink.ended, begun), ([], True, [1]))
        self.assertEqual(reply.timings, {"predicted_n": 9})
        self.assertEqual(reply.facts["tool_calls"], 1)
        self.assertEqual(reply.facts["stop_reason"], "tool_use")
        self.assertEqual((reply.usage["cache_read_input_tokens"],
                          reply.usage["cache_creation_input_tokens"],
                          reply.usage["output_tokens"]), (60, 40, 9))

    def test_an_openai_stream_loses_the_usage_the_router_asked_for(self):
        content = chunk({"choices": [{"delta": {"content": "hi"}}],
                         "system_fingerprint": "b1"})
        usage = chunk({"choices": [], "usage": {"prompt_tokens": 110},
                       "timings": {"predicted_n": 1}})
        sink = Buffer(streaming=True)
        reply = relay(sink, Canned(content, usage, b"data: [DONE]\n\n"),
                      dialect=router.OPENAI, name="gpu",
                      splice=router.OPENAI.for_stream({})[1])
        self.assertEqual(sink.body, content + b"data: [DONE]\n\n")
        self.assertEqual(reply, router.Reply(timings={"predicted_n": 1},
                                             usage={"prompt_tokens": 110},
                                             fingerprint="b1"))

    def test_an_event_cut_in_two_reaches_the_sink_whole(self):
        start, rest = ANTHROPIC_STREAM[1][:20], ANTHROPIC_STREAM[1][20:]
        sink = Buffer(streaming=True)
        relay(sink, Canned(start, rest), dialect=router.ANTHROPIC, name="gpu")
        self.assertEqual(sink.body, ANTHROPIC_STREAM[1])

    def test_a_refusal_is_said_inside_the_stream(self):
        sink = Buffer(streaming=True)
        refused = Canned(b'{"error": {"message": "too long"}}', status=400,
                         reason="Bad Request")
        reply = relay(sink, refused, dialect=router.ANTHROPIC, name="gpu")
        self.assertEqual((sink.broken, sink.body, reply),
                         ("gpu: too long", b"", router.Reply()))

    def test_a_backend_that_stops_mid_reply_is_named(self):
        sink = Buffer(streaming=True)
        with contextlib.redirect_stdout(io.StringIO()) as said:
            reply = relay(sink, Canned(ANTHROPIC_STREAM[1], fail=TimeoutError("timed out")),
                          dialect=router.ANTHROPIC, name="gpu")
        self.assertEqual((sink.broken, sink.ended, reply),
                         ("gpu: timed out", False, router.Reply()))
        self.assertIn("gpu stopped mid-reply: timed out", said.getvalue())

    def test_a_client_that_left_mid_reply_is_gone(self):
        sink = Buffer(streaming=True)
        sink.gone = True
        with self.assertRaises(ClientLeft):
            relay(sink, Canned(ANTHROPIC_STREAM[1], fail=BrokenPipeError()),
                  dialect=router.ANTHROPIC, name="gpu")

    def test_a_client_that_left_before_the_reply_began_left_the_read(self):
        sink = Buffer(streaming=True)
        sink.gone = True
        with self.assertRaises(router.Gone) as raised:
            relay(sink, Canned(fail=BrokenPipeError()), dialect=router.OPENAI,
                  name="gpu", begun=lambda: None)
        self.assertNotIsInstance(raised.exception, ClientLeft)


class AReplyWithItsOwnHead(unittest.TestCase):
    """No stream was opened, so the backend's status and headers go first."""

    def test_a_whole_json_reply_is_rewritten_and_counted(self):
        body = json.dumps({"usage": {"prompt_tokens": 110,
                                     "prompt_tokens_details": {"cached_tokens": 100}},
                           "system_fingerprint": "b1"}).encode()
        sink, begun = Buffer(), []
        reply = relay(sink, Canned(body, headers={"Content-Type": "application/json"}),
                      dialect=router.OPENAI, name="gpu", prefilled=40,
                      begun=lambda: begun.append(1), whole=True)
        said = json.loads(sink.body)
        self.assertEqual(said["usage"]["prompt_tokens_details"]["cached_tokens"], 60)
        self.assertEqual((sink.heads, begun), ([(200, len(sink.body))], [1]))
        self.assertEqual((reply.usage, reply.fingerprint), (said["usage"], "b1"))

    def test_a_counted_reply_passes_as_it_came(self):
        body = b'{"tokens": [1, 2]}'
        sink = Buffer()
        reply = relay(sink, Canned(body, headers={"Content-Type": "application/json",
                                                  "Content-Length": str(len(body))}),
                      dialect=router.OPENAI, name="gpu")
        self.assertEqual((sink.heads, sink.body, sink.kept_alive, sink.ended),
                         ([(200, str(len(body)))], body, False, True))
        self.assertEqual(reply, router.Reply())

    def test_an_event_stream_is_chunked_and_kept_alive(self):
        sink = Buffer()
        relay(sink, Canned(b": hi\n\n"), dialect=router.OPENAI, name="gpu")
        self.assertEqual((sink.heads, sink.kept_alive, sink.body),
                         ([(200, None)], True, b": hi\n\n"))


if __name__ == "__main__":
    unittest.main()
