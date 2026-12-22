"""Talking to a backend over HTTP."""

import http.client, http.server, json, socket, threading, urllib.error, urllib.parse, urllib.request

def http_post(url, path, payload, timeout=300.0):
    """POST json and read the reply. Used for the slot save and restore."""
    request = urllib.request.Request(
        url + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return json.load(reply)
    except urllib.error.HTTPError as err:
        # A backend puts the reason in the body.
        raise Rejected(f"{err.code} on {path}: {said(err)}") from None


def said(err):
    """The reason a backend gave, out of the body of its error reply.

    The same envelope said_in reads, so that one of them decoding it is the
    whole answer: the two paths reported different things when only one was
    taught a new shape."""
    try:
        body = err.read()
    except Exception:
        return err.reason
    return said_in(body) or err.reason


class Gone(Exception):
    """The client stopped waiting, so there is nobody to answer."""


class Rejected(OSError):
    """The backend answered, and the answer was an error. A backend that
    did not answer raises a plain OSError: it may be back soon."""


class Overloaded(Rejected):
    """No generator took the turn within generate_patience. The router did
    not fail: the queue was long, and the client may send the turn again."""


def reader_released(err):
    """Mark an exception from a handoff whose reader was already given back
    for the wait. The caller then releases nothing: another turn may read in
    that slot by now. Returns the exception, for `raise`."""
    err.reader_released = True
    return err


def holds_reader(err):
    """False when this exception says the reader was already given back."""
    return not getattr(err, "reader_released", False)


def connection(url, timeout):
    """A connection to this backend, not opened yet, and what its url puts
    in front of every path."""
    parts = urllib.parse.urlsplit(url)
    secure = parts.scheme == "https"
    opener = http.client.HTTPSConnection if secure else http.client.HTTPConnection
    conn = opener(parts.hostname, parts.port or (443 if secure else 80),
                  timeout=timeout)
    return conn, parts.path.rstrip("/")


def http_post_watched(url, path, payload, timeout, alive, every=2.0):
    """POST to a backend. Stop when nobody waits for the answer.

    Closing the connection cancels the task in llama.cpp and frees the slot.
    Use shutdown(), not close(): the reading thread holds the socket open
    through its file object, so close() alone never reaches the backend.
    Raises Gone when the client has left."""
    conn, prefix = connection(url, timeout)
    got = {}

    def run():
        try:
            conn.request("POST", prefix + path, json.dumps(payload).encode(),
                         {"Content-Type": "application/json"})
            reply = conn.getresponse()
            body = reply.read()
            if reply.status >= 400:
                got["error"] = Rejected(f"{reply.status} on {path}: "
                                         f"{said_in(body) or reply.reason}")
            else:
                got["answer"] = json.loads(body) if body else {}
        except Exception as err:
            got["error"] = err

    thread = threading.Thread(target=run, name="read", daemon=True)
    thread.start()
    while True:
        thread.join(every)
        if not thread.is_alive():
            break
        if not alive():
            try:
                conn.sock.shutdown(socket.SHUT_RDWR)   # the backend sees this
            except (OSError, AttributeError):
                pass                   # already gone
            conn.close()               # the backend cancels the task
            thread.join(10)
            raise Gone("while its prompt was being read")
    conn.close()
    if "error" in got:
        raise got["error"]
    return got.get("answer") or {}


def said_in(body):
    """The reason inside a backend's error body, or None."""
    try:
        trouble = json.loads(body).get("error")
    except Exception:
        return None
    if isinstance(trouble, dict):
        return trouble.get("message")
    return trouble
