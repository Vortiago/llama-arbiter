"""Rewriting a backend's stream on its way to the client."""

import json, re
from .reply import Reply
from .sse import read_event, sse_data, sse_event

# SSE ends an event with a blank line. sse.py reads \r\n as well, so the
# framer has to: on \n\n alone a CRLF stream is never split at all.
EVENT_END = re.compile(rb"\r?\n\r?\n")


class Splice:
    """A backend's stream, rewritten one whole event at a time.

    feed() holds back a partial event, so that half a `data:` line never
    reaches the client. What a whole one becomes is _one()'s business.
    `began` says that one carried data. A comment is only a keep-alive."""

    def __init__(self):
        self.rest = b""
        self.began = False

    def feed(self, chunk):
        """What to pass on for this piece of the backend's stream."""
        self.rest += chunk
        out = []
        while True:
            end = EVENT_END.search(self.rest)
            if not end:
                break
            event, self.rest = self.rest[:end.end()], self.rest[end.end():]
            self.began = self.began or b"data:" in event
            out.append(self._one(event))
        return b"".join(out)

    def tail(self):
        """Whatever was left when the stream ended."""
        last, self.rest = self.rest, b""
        return last


def as_cache_write(usage, prefilled):
    """The usage with what the read pass prefilled reported as a cache
    write. The generator restores the read and finds it in the cache, so its
    own count calls it a cache read. The tokens move from
    cache_read_input_tokens, so the three input counts keep their sum:
    Claude Code sizes its context from that sum, and a larger one can start
    a compaction early.

    An openai usage has no field for a write. There the tokens leave
    prompt_tokens_details.cached_tokens, and prompt_tokens stays the whole
    prompt."""
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        moved = min(prefilled or 0, details.get("cached_tokens") or 0)
        if moved <= 0:
            return usage
        return dict(usage, prompt_tokens_details=dict(
            details, cached_tokens=details["cached_tokens"] - moved))
    moved = min(prefilled or 0, usage.get("cache_read_input_tokens") or 0)
    if moved <= 0:
        return usage
    return dict(usage,
                cache_read_input_tokens=usage["cache_read_input_tokens"] - moved,
                cache_creation_input_tokens=(
                    usage.get("cache_creation_input_tokens") or 0) + moved)


def with_cache_write(body, prefilled):
    """A whole reply with its usage as_cache_write, or the body as it came
    when that changes nothing or it is not one."""
    try:
        reply = json.loads(body)
    except ValueError:
        return body
    usage = reply.get("usage") if isinstance(reply, dict) else None
    if not isinstance(usage, dict):
        return body
    written = as_cache_write(usage, prefilled)
    if written is usage:
        return body
    reply["usage"] = written
    return json.dumps(reply).encode()


def reply_facts(body):
    """What a whole anthropic reply did, as AnthropicSplice.facts says it
    for a stream, or None when the body is not a reply."""
    try:
        reply = json.loads(body)
    except ValueError:
        return None
    return facts_of(reply) if isinstance(reply, dict) else None


def facts_of(reply):
    """reply_facts, for a reply already parsed."""
    content = reply.get("content")
    usage = reply.get("usage") if isinstance(reply.get("usage"), dict) else {}
    details = usage.get("output_tokens_details")
    details = details if isinstance(details, dict) else {}
    return {"tool_calls": sum(
                1 for block in (content if isinstance(content, list) else ())
                if isinstance(block, dict) and block.get("type") == "tool_use"),
            "stop_reason": reply.get("stop_reason"),
            "output_tokens": usage.get("output_tokens"),
            "thinking_tokens": details.get("thinking_tokens")}


def read_anthropic(body, prefilled):
    """A whole anthropic reply as the client gets it, with its usage
    as_cache_write and without `timings`, and the Reply. Parsed once."""
    try:
        reply = json.loads(body)
    except ValueError:
        return body, Reply()
    if not isinstance(reply, dict):
        return body, Reply()
    changed = "timings" in reply
    timings = reply.pop("timings", None)
    usage = reply.get("usage")
    if isinstance(usage, dict):
        written = as_cache_write(usage, prefilled)
        if written is not usage:
            reply["usage"] = usage = written
            changed = True
    if changed:
        body = json.dumps(reply).encode()
    return body, Reply.of(timings, usage, facts=facts_of(reply))


def take_timings(body):
    """A whole anthropic reply without the server's `timings`, which is
    not an anthropic field, and those timings. The body as it came, and an
    empty object, when it has none."""
    try:
        reply = json.loads(body)
    except ValueError:
        return body, {}
    if not isinstance(reply, dict) or "timings" not in reply:
        return body, {}
    timings = reply.pop("timings")
    return (json.dumps(reply).encode(),
            timings if isinstance(timings, dict) else {})


class AnthropicSplice(Splice):
    """Join a backend's stream onto one the router has already opened.

    The backend's message_start must come out: two in one stream break every
    parser. Its prompt token count moves onto the closing message_delta,
    with what the read pass `prefilled` reported as a cache write."""

    def __init__(self, prefilled=None):
        super().__init__()
        self.usage = None
        self.prefilled = prefilled
        # What the client ends up seeing.
        self.reported = {}
        self.tool_calls = 0
        self.stop_reason = None
        # The server's own numbers for the reply, from a server that puts
        # them on the closing message_delta. Empty from one that does not.
        self.timings = {}
        self.output_tokens = None
        self.thinking_tokens = None

    def reply(self):
        """The Reply, once the stream has ended."""
        return Reply.of(self.timings, self.reported, facts=self.facts())

    def facts(self):
        """What the reply did, for the request event: the tool calls it
        made, why it stopped, and the tokens it wrote and thought, as far as
        the server says them."""
        return {"tool_calls": self.tool_calls, "stop_reason": self.stop_reason,
                "output_tokens": self.output_tokens,
                "thinking_tokens": self.thinking_tokens}

    def _one(self, raw):
        name, data = read_event(raw)
        if name == "content_block_start":
            block = data.get("content_block")
            if isinstance(block, dict) and block.get("type") == "tool_use":
                self.tool_calls += 1
        if name == "message_start":
            if self.usage is None:
                self.usage = (data.get("message") or {}).get("usage") or {}
                self.reported.update(self.usage)
            return b""
        if name == "message_delta":
            return self._closing(raw, data)
        return raw

    def _closing(self, raw, data):
        """The message_delta that closes the reply: it says why the reply
        stopped and what it wrote. `timings` is not an anthropic field, so
        it is kept here and does not reach the client."""
        delta = data.get("delta")
        if isinstance(delta, dict) and delta.get("stop_reason"):
            self.stop_reason = delta["stop_reason"]
        timings = data.pop("timings", None)
        if isinstance(timings, dict):
            self.timings = timings
        self._count_output(data.get("usage"))
        if self.usage is not None:
            # The backend's own generation figures win.
            merged = as_cache_write(
                dict(self.usage, **(data.get("usage") or {})), self.prefilled)
            self.usage = {}
            # Only when there is something to say. An empty `usage` written
            # onto a delta that carried none is not what an anthropic parser
            # reads there: it wants output_tokens.
            if merged:
                data["usage"] = merged
                self.reported.update(merged)
                return sse_event("message_delta", data)
        return raw if timings is None else sse_event("message_delta", data)

    def _count_output(self, usage):
        """The tokens the reply wrote, and those of them it thought."""
        if not isinstance(usage, dict):
            return
        if isinstance(usage.get("output_tokens"), int):
            self.output_tokens = usage["output_tokens"]
        details = usage.get("output_tokens_details")
        if isinstance(details, dict) and isinstance(
                details.get("thinking_tokens"), int):
            self.thinking_tokens = details["thinking_tokens"]


def wants_usage(fields):
    """True when an openai stream request asked for the usage chunk itself."""
    opts = fields.get("stream_options") if isinstance(fields, dict) else None
    return bool(isinstance(opts, dict) and opts.get("include_usage"))


def with_usage(fields):
    """The same request with stream_options.include_usage set. A streamed
    openai reply carries no usage unless asked. The answer is a final chunk
    with no choices (probe-usage.py)."""
    opts = fields.get("stream_options")
    opts = dict(opts) if isinstance(opts, dict) else {}
    return dict(fields, stream_options=dict(opts, include_usage=True))


def read_oai(body):
    """The usage, timings and fingerprint in a whole (unstreamed) openai
    reply, or empty values when it is not one. A streamed reply is read by
    OaiUsageSplice; a non-streamed one has no events to frame. `usage` and
    `timings` are returned only when they are objects: a payload that sets
    one to a list or a string must not carry it into the turn record."""
    try:
        obj = json.loads(body)
    except (ValueError, TypeError):
        return {}, {}, None
    if not isinstance(obj, dict):
        return {}, {}, None
    usage, timings = obj.get("usage"), obj.get("timings")
    return (usage if isinstance(usage, dict) else {},
            timings if isinstance(timings, dict) else {},
            obj.get("system_fingerprint"))


class OaiUsageSplice(Splice):
    """Read the usage figures out of an openai stream as they pass. The
    chunk carrying them has no choices, so it can be removed. What the read
    pass `prefilled` leaves its cached_tokens (as_cache_write), in the chunk
    the client gets too.

    The final chunk also carries `timings`, the reply's own per-request
    numbers, and every chunk carries the backend's `system_fingerprint`. Both
    are kept for the turn record."""

    def __init__(self, strip=False, prefilled=None):
        super().__init__()
        self.strip = strip
        self.prefilled = prefilled
        self.usage = {}
        self.timings = {}
        self.system_fingerprint = None

    def reply(self):
        """The Reply, once the stream has ended."""
        return Reply.of(self.timings, self.usage,
                        fingerprint=self.system_fingerprint)

    def _one(self, raw):
        line = raw.strip()
        if line.startswith(b"data:") and (b'"usage"' in line
                                          or b'"system_fingerprint"' in line):
            try:
                obj = json.loads(line[5:])
            except ValueError:
                return raw
            # A payload that parses to a list or a string has no .get. Pass
            # it through rather than raising inside the stream.
            if not isinstance(obj, dict):
                return raw
            if obj.get("system_fingerprint"):
                self.system_fingerprint = obj["system_fingerprint"]
            if obj.get("choices") == [] and obj.get("usage"):
                usage = obj["usage"]
                self.usage = (as_cache_write(usage, self.prefilled)
                              if isinstance(usage, dict) else usage)
                timings = obj.get("timings")
                if isinstance(timings, dict) and timings:
                    self.timings = timings
                if self.strip:
                    return b""
                if self.usage is not usage:
                    return sse_data(dict(obj, usage=self.usage))
        return raw
