"""The relay: a backend's reply, passed on to a byte sink, and the Reply
record of what it said.

The sink is the port's socket in production and a buffer in a test. It
offers these:

    streaming          True when a stream is already open: its head went out
    gone               True once nothing more can reach the client
    head(status, headers, length)
                       the status line and the headers. `length` None means
                       a chunked body
    put(data)          a piece of the body
    keep_alive()       keep a quiet stream alive from now on
    end()              the reply is whole: stop the keep-alive, close the body
    broke(message)     end the reply with an error, in the way still open

A `tap` gets a copy of what the sink is given: whole(body) for a reply read
whole, and feed(data) for each piece of any other. It must not raise.
"""

import http.client
from ..protocol.reply import Reply
from ..protocol.sse import wants_ping
from ..transport import Gone, said_in


class ClientLeft(Gone, BrokenPipeError):
    """The client is gone, so its reply goes nowhere. Never the backend's
    fault. A broken pipe too, which is what the server already takes for a
    client that hung up."""

    def __init__(self):
        super().__init__("while its reply was being sent")


def left(begun):
    """What a reply to a client that left raises. `begun` is the callback
    still waiting for the reply to begin, or None."""
    return Gone("while its prompt was being read") if begun else ClientLeft()


def relay(sink, upstream, *, dialect, name, splice=None, begun=None,
          whole=False, tap=None):
    """Pass the backend's reply on to the sink, and return its Reply.

    `name` is the backend's. `splice` is what dialect.for_stream chose for
    a stream the router opened. `begun` is called once, when the reply
    begins. `whole` lets a json reply be read whole and rewritten. `tap`
    is told what the client gets, or None. Raises Gone when the client has
    left."""
    opened = sink.streaming

    def begins():
        nonlocal begun
        if begun:
            begun()
            begun = None

    if upstream.status >= 400:
        if opened:
            # No status left to send, and a refusal body is not an event.
            with upstream:
                reason = said_in(upstream.read()) or upstream.reason
            sink.broke(f"{name}: {reason}")
            return Reply()
    elif not opened:
        begins()                               # a whole reply comes at once

    if (not opened and whole and (upstream.headers.get("Content-Type")
                                  or "").startswith("application/json")):
        # The usage changes its length, so it is read whole first: a reply
        # that is not streamed is short.
        with upstream:
            body, reply = dialect.read_whole(upstream.read())
            sink.head(upstream.status, upstream.headers, len(body))
            sink.put(body)
        if tap:
            tap.whole(body)
        return reply

    with upstream:
        length = None if opened else upstream.headers.get("Content-Length") or None
        if not opened:
            sink.head(upstream.status, upstream.headers, length)
        # read1 returns what arrived. read waits for a full buffer.
        read = getattr(upstream, "read1", upstream.read)
        streamed = wants_ping(upstream.headers.get("Content-Type"), length)
        if streamed:
            # The backend can be quiet for an hour, and a client drops a
            # stream quiet for five minutes.
            sink.keep_alive()
        rewrite = (splice or dialect.splice)(streamed) if opened else None
        try:
            while True:
                chunk = read(8192)
                if not chunk:
                    break
                if rewrite:
                    chunk = rewrite.feed(chunk)
                    if rewrite.began:
                        begins()
                    if not chunk:
                        continue               # partial, or a dropped one
                sink.put(chunk)
                if tap:
                    tap.feed(chunk)
            last = rewrite.tail() if rewrite else b""
            if last:
                sink.put(last)
                if tap:
                    tap.feed(last)
            reply = rewrite.reply() if rewrite else Reply()
            sink.end()
            return reply
        except (OSError, http.client.HTTPException) as err:
            if sink.gone:
                raise left(begun) from err
            # The backend went away mid-reply. The status line is on the
            # wire, so there is no second reply.
            print(f"[router] {name} stopped mid-reply: {err}", flush=True)
            sink.broke(f"{name}: {err}")
            return Reply()
