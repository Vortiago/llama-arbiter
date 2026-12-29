"""Server-sent events. protocol/dialect.py has the two chat protocols'
shapes."""

import json


def wait_comment(fields):
    """An SSE comment with what a request waited for. Clients of both
    protocols skip a comment line."""
    return (": router " + " ".join(f"{k}={v}" for k, v in fields.items())
            + "\n\n").encode()


def sse_event(name, data):
    """One named SSE event, laid out as the backends lay theirs out."""
    return (f"event: {name}\ndata: ".encode()
            + json.dumps(data).encode() + b"\n\n")


def sse_data(data):
    """One unnamed SSE data frame."""
    return b"data: " + json.dumps(data).encode() + b"\n\n"


def read_event(raw):
    """The name and the json of one SSE event, or (None, None)."""
    name, data = None, []
    for line in raw.split(b"\n"):
        if line.startswith(b"event:"):
            name = line[6:].strip().decode("utf-8", "replace")
        elif line.startswith(b"data:"):
            data.append(line[5:].strip())
    if name is None or not data:
        return None, None
    try:
        fields = json.loads(b"\n".join(data))
    except ValueError:
        return None, None
    return (name, fields) if isinstance(fields, dict) else (None, None)


def wants_ping(content_type, content_length):
    """True when extra bytes can be inserted into this reply safely: only a
    streamed event stream."""
    if content_length:
        return False
    return "text/event-stream" in (content_type or "")


def _say(line):
    print(line, flush=True)
