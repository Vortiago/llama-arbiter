"""The dialect: which of the two chat protocols a client speaks, and the
shapes that differ between them."""

import json
import os
from functools import partial
from .body import anthropic_effort, openai_effort
from .reply import Reply
from .splice import (AnthropicSplice, OaiUsageSplice, read_anthropic, read_oai,
                     wants_usage, with_cache_write, with_usage)
from .sse import sse_data, sse_event


def dialect_of(path):
    """The dialect of the endpoint at this path. The one place that reads
    the path for the protocol."""
    return ANTHROPIC if "/messages" in (path or "") else OPENAI


class Anthropic:
    """The /v1/messages protocol."""

    # A parser reports a stream with only comments as ended before any data,
    # so the keep-alive is the protocol's own ping event.
    ping = b'event: ping\ndata: {"type": "ping"}\n\n'
    # This route converts the body first, so a tool call renders.
    template_route = "/v1/messages/apply-template"
    # The system prompt has a field of its own, where llama.cpp normalises it.
    system_apart = True

    def opening(self, fields):
        """The message_start a stream must begin with. A stream that has
        only pinged has begun no message, and the client reports a 502. The
        id is invented. AnthropicSplice moves the real usage onto the
        closing message_delta."""
        model = fields.get("model") if isinstance(fields, dict) else None
        return sse_event("message_start", {
            "type": "message_start",
            "message": {"id": "msg_" + os.urandom(12).hex(), "type": "message",
                        "role": "assistant", "model": model or "unknown",
                        "content": [], "stop_reason": None,
                        "stop_sequence": None,
                        "usage": {"input_tokens": 0, "output_tokens": 0}}})

    # The error types a turn can end in, by status, where one is not
    # api_error. Claude Code sends an overloaded turn again after a backoff.
    error_types = {529: "overloaded_error"}

    def _error(self, code, message):
        return {"type": "error", "error": {
            "type": self.error_types.get(code, "api_error"), "message": message}}

    def error_body(self, code, message):
        """The body of a whole reply that says the turn failed with `code`."""
        return json.dumps(self._error(code, message)).encode()

    def stream_error(self, message, code=None):
        """The event that ends a begun stream with an error."""
        return sse_event("error", self._error(code, message))

    effort = staticmethod(anthropic_effort)

    def for_stream(self, fields):
        """The fields to send for a stream the router opened, and the splice
        for its reply. This protocol reports usage unprompted."""
        return fields, self.splice

    def splice(self, prefilled, streamed):
        """What rewrites the backend's stream onto the one the router
        opened, or None. Only an event stream has a message_start to take
        out."""
        return AnthropicSplice(prefilled) if streamed else None

    def read_whole(self, body, prefilled):
        """A whole reply as the client gets it, and the Reply. `timings` is
        not a field of this protocol, so it comes out."""
        return read_anthropic(body, prefilled)

    def usage_event(self, usage):
        """The usage event's fields, under short names."""
        return {short: usage[full] for full, short in USAGE_NAMES.items()
                if isinstance(usage.get(full), int)}


USAGE_NAMES = {"input_tokens": "input", "output_tokens": "output",
               "cache_read_input_tokens": "cache_read",
               "cache_creation_input_tokens": "cache_write"}


class OpenAI:
    """The chat and completion protocol of every other endpoint."""

    # A comment keeps this protocol's stream alive.
    ping = b": ping\n\n"
    template_route = "/apply-template"
    system_apart = False

    def opening(self, fields):
        """Nothing: a comment is legal at the head of this stream."""
        return b""

    def error_body(self, code, message):
        """The body of a whole reply that says the turn failed. This protocol
        has no error type."""
        return json.dumps({"error": {"message": message}}).encode()

    def stream_error(self, message, code=None):
        """The data line that ends a begun stream with an error."""
        return sse_data({"error": {"message": message}})

    effort = staticmethod(openai_effort)

    def for_stream(self, fields):
        """The fields to send for a stream the router opened, and the splice
        for its reply. A stream reports no usage unless asked, so the router
        asks and takes it out again when the client did not."""
        if wants_usage(fields):
            return fields, self.splice
        return with_usage(fields), partial(self.splice, strip=True)

    def splice(self, prefilled, streamed, strip=False):
        return OaiUsageSplice(strip=strip, prefilled=prefilled)

    def read_whole(self, body, prefilled):
        body = with_cache_write(body, prefilled)
        usage, timings, fingerprint = read_oai(body)
        return body, Reply.of(timings, usage, fingerprint=fingerprint)

    def usage_event(self, usage):
        details = usage.get("prompt_tokens_details")
        details = details if isinstance(details, dict) else {}
        return {"input": usage.get("prompt_tokens"),
                "output": usage.get("completion_tokens"),
                "cached": details.get("cached_tokens")}


ANTHROPIC = Anthropic()
OPENAI = OpenAI()
