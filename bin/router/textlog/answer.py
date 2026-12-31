"""The answer, built from what the relay sends to the client.

The relay feeds each piece it sends. The reader keeps the text and leaves
the bytes as they are. Nothing here may raise into the relay.
"""

import json

from ..protocol.dialect import ANTHROPIC
from ..protocol.splice import Splice

# The finish reasons that mean the reply ran out of tokens.
LENGTH = {"length", "max_tokens"}


def reader_for(dialect):
    """A new answer reader for one reply in this dialect."""
    return AnthropicAnswer() if dialect is ANTHROPIC else OpenAIAnswer()


def event_of(raw):
    """The name and the json of one SSE event. Either can be None."""
    name, data = None, []
    for line in raw.split(b"\n"):
        line = line.rstrip(b"\r")
        if line.startswith(b"event:"):
            name = line[6:].strip().decode("utf-8", "replace")
        elif line.startswith(b"data:"):
            data.append(line[5:].strip())
    try:
        fields = json.loads(b"\n".join(data)) if data else None
    except ValueError:
        fields = None
    return name, fields if isinstance(fields, dict) else None


class Events(Splice):
    """Cuts the stream into whole events and gives each to `heard`."""

    def __init__(self, heard):
        super().__init__()
        self.heard = heard

    def _one(self, raw):
        self.heard(*event_of(raw))
        return b""


class Answer:
    """The parts of one answer. A dialect fills them."""

    def __init__(self):
        self.content = []
        self.reasoning = []
        self.calls = {}                    # index -> id, name, arguments
        self.finish = None
        self.error = False
        self.events = Events(self._guarded)

    def feed(self, data):
        """One piece of a streamed reply, as the client got it."""
        try:
            self.events.feed(data)
        except Exception:
            self.error = True

    def whole(self, body):
        """A whole reply, as the client got it."""
        try:
            reply = json.loads(body)
            if isinstance(reply, dict):
                self._whole(reply)
        except Exception:
            self.error = True

    def _guarded(self, name, fields):
        if fields is None:
            return
        try:
            self._event(name, fields)
        except Exception:
            self.error = True

    def _call(self, index, call_id=None, name=None, arguments=""):
        call = self.calls.setdefault(index, {"id": None, "name": None,
                                             "arguments": ""})
        call["id"] = call_id or call["id"]
        call["name"] = name or call["name"]
        if isinstance(arguments, str):
            call["arguments"] += arguments

    def answer(self, left=False):
        """The answer as the text log keeps it."""
        if left:
            cut = "client_left"
        elif self.error or self.finish is None:
            cut = "error"
        elif self.finish in LENGTH:
            cut = "length"
        else:
            cut = None
        return {"content": "".join(self.content),
                "reasoning": "".join(self.reasoning),
                "tool_calls": [self.calls[i] for i in sorted(self.calls, key=str)],
                "finish": self.finish, "cut": cut}


def _text(value):
    return value if isinstance(value, str) else ""


class OpenAIAnswer(Answer):
    """The chat protocol: a choice with a delta, or a whole message."""

    def _event(self, name, fields):
        if "error" in fields:
            self.error = True
        choices = fields.get("choices")
        if isinstance(choices, list) and choices:
            self._choice(choices[0], choices[0].get("delta"))

    def _whole(self, reply):
        if "error" in reply:
            self.error = True
        choices = reply.get("choices")
        if isinstance(choices, list) and choices:
            self._choice(choices[0], choices[0].get("message"))

    def _choice(self, choice, said):
        if isinstance(said, dict):
            self.content.append(_text(said.get("content")))
            self.reasoning.append(_text(said.get("reasoning_content")
                                        or said.get("reasoning")))
            for i, call in enumerate(said.get("tool_calls") or ()):
                function = call.get("function") or {}
                self._call(call.get("index", i), call.get("id"),
                           function.get("name"), function.get("arguments"))
        if choice.get("finish_reason"):
            self.finish = choice["finish_reason"]


class AnthropicAnswer(Answer):
    """The messages protocol: content blocks and their deltas."""

    def _event(self, name, fields):
        kind = name or fields.get("type")
        if kind == "error":
            self.error = True
        elif kind == "content_block_start":
            self._block(fields.get("index"), fields.get("content_block"))
        elif kind == "content_block_delta":
            self._delta(fields.get("index"), fields.get("delta"))
        elif kind == "message_delta":
            stop = (fields.get("delta") or {}).get("stop_reason")
            self.finish = stop or self.finish

    def _whole(self, reply):
        if reply.get("type") == "error":
            self.error = True
        for i, block in enumerate(reply.get("content") or ()):
            self._block(i, block, whole=True)
        self.finish = reply.get("stop_reason") or self.finish

    def _block(self, index, block, whole=False):
        if not isinstance(block, dict):
            return
        kind = block.get("type")
        if kind == "text":
            self.content.append(_text(block.get("text")))
        elif kind == "thinking":
            self.reasoning.append(_text(block.get("thinking")))
        elif kind == "tool_use":
            # A stream starts the input empty and sends it in pieces.
            given = block.get("input")
            self._call(index, block.get("id"), block.get("name"),
                       json.dumps(given) if whole or given else "")

    def _delta(self, index, delta):
        if not isinstance(delta, dict):
            return
        kind = delta.get("type")
        if kind == "text_delta":
            self.content.append(_text(delta.get("text")))
        elif kind == "thinking_delta":
            self.reasoning.append(_text(delta.get("thinking")))
        elif kind == "input_json_delta":
            self._call(index, arguments=delta.get("partial_json"))
