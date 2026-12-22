"""An openai client is not told the read pass's tokens as cached.

The router reads a prompt in a pass of its own, then hands the slot to the
generator. The generator restores what the read wrote and counts nearly all
of the prompt as cached. An anthropic client is told the read as a cache
write (test_end_to_end.TheReadPassIsReportedAsACacheWrite). An openai usage
has no field for a write. So cached_tokens lose what the read pass read, and
prompt_tokens keep the whole prompt.
"""
import http.client
import json
import unittest
import urllib.parse

from test_end_to_end import EndToEnd, LONG_SYSTEM, SaidEvents, sse_events, wait_for

CHAT = "/v1/chat/completions"


class TheReadPassIsNoCacheHitOnOpenAI(EndToEnd):
    def ask(self, stream):
        self.said = SaidEvents()
        pool = self.pool([self.stub("cpu", 1, generate=False),
                          self.stub("gpu", 0, prefill=False)],
                         events=self.said)
        url = self.serve(pool)
        parts = urllib.parse.urlsplit(url)
        conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=30)
        self.addCleanup(conn.close)
        conn.request("POST", CHAT, json.dumps(
            {"model": "q", "stream": stream, "max_tokens": 16,
             "prompt_cache_key": "fresh",
             **({"stream_options": {"include_usage": True}} if stream else {}),
             "messages": [{"role": "system", "content": LONG_SYSTEM},
                          {"role": "user", "content": "hi"}]}),
            {"content-type": "application/json"})
        return conn.getresponse()

    def told(self, stream):
        """The usage the client was told."""
        reply = self.ask(stream)
        self.assertEqual(reply.status, 200)
        if not stream:
            return json.load(reply)["usage"]
        chunks = [data for _, data in sse_events(reply) if isinstance(data, dict)]
        (usage,) = [c["usage"] for c in chunks if c.get("usage")]
        return usage

    def check(self, usage):
        (read,) = self.cpu.probes
        (reply,) = self.gpu.answers
        self.assertGreater(read["read"], 0, "the read pass read nothing")
        self.assertGreater(reply["cached"], read["read"],
                           "the generator found less than the read wrote")
        self.assertEqual(usage["prompt_tokens"], reply["cached"] + reply["read"])
        self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"],
                         reply["cached"] - read["read"])

    def check_logged(self, usage):
        # Written after the last byte reaches the client.
        self.assertTrue(wait_for(lambda: self.said.of("usage")),
                        "no usage event was written")
        (logged,) = self.said.of("usage")
        self.assertEqual(logged["cached"],
                         usage["prompt_tokens_details"]["cached_tokens"])

    def test_a_stream_says_what_the_read_pass_read(self):
        self.check(self.told(stream=True))

    def test_a_whole_reply_says_it_too(self):
        self.check(self.told(stream=False))

    def test_the_usage_event_of_a_stream_logs_what_the_client_was_told(self):
        self.check_logged(self.told(stream=True))

    def test_the_usage_event_of_a_whole_reply_logs_it_too(self):
        self.check_logged(self.told(stream=False))


if __name__ == "__main__":
    unittest.main()
