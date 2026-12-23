"""The public port: what it serves and what it refuses."""

import hmac, http.client, http.server, io, ipaddress, json, os, select, socket
import threading, time
import urllib.parse
from pathlib import Path
from ..identity import client_facts, client_kind, session_key, short_key
from ..card import SwapFailed
from ..models import Models
from ..pool.turn import Ask, Wait
from ..protocol.body import fields_of, request_shape
from ..protocol.splice import (AnthropicSplice, OaiUsageSplice, read_oai,
                               reply_facts, take_timings, wants_usage,
                               with_cache_write, with_usage)
from ..protocol.sse import (_say, anthropic, ping_for, sse_event, wait_comment,
                             wants_ping)
from ..protocol.systemone import SYSTEMONE, Refused, systemone_body, systemone_plan
from ..store.benches import read_runs
from ..transport import Gone, said_in
from .config import CONFIG_FILES, client_config, host_only
from .live import NAMES, parts_of

def passed_paths(env=None):
    """The paths a client may reach through the router, for this run.

    PASS_THROUGH adds to the fixed list. The backends run with --agent, which
    is shell and file access with no key, so a path not named here must never
    be reachable from the public port.
    """
    env = os.environ if env is None else env
    return PASSED | {p.strip() for p in env.get("PASS_THROUGH", "").split(",")
                     if p.strip()}


# Endpoints that use a slot.
INFERENCE = {
    "/completion", "/completions", "/v1/completions",
    "/chat/completions", "/v1/chat/completions",
    "/infill", "/v1/messages", "/responses", "/v1/responses",
    "/embedding", "/embeddings", "/v1/embeddings",
    SYSTEMONE,
}


# An allowlist. The backends run with --agent, which is shell and file
# access with no key. A path not named here must never be reachable from
# the public port. PASS_THROUGH adds to it, comma separated.
PASSED = frozenset({
    "/health", "/props", "/slots", "/models", "/v1/models",
    "/tokenize", "/detokenize", "/apply-template",
    "/v1/messages/count_tokens", "/v1/messages/apply-template",
})


# The paths that list the models. With models named in the table the router
# answers them itself: one backend knows only its own model.
MODEL_LISTS = frozenset({"/models", "/v1/models"})


# The anthropic error types a turn can end in, by status, where one is not
# api_error. Claude Code sends an overloaded turn again after a backoff.
ERROR_TYPES = {529: "overloaded_error"}


# What a request waited for before a backend took it, on every reply to a
# request that reached _route and whose status line went out after the wait.
WAIT_HEADERS = {"queue_ms": "X-Router-Queue-Ms", "swap_ms": "X-Router-Swap-Ms",
                "wait_ms": "X-Router-Wait-Ms"}


DROP_HEADERS = {"connection", "keep-alive", "proxy-authenticate", "te", "trailers",
                "transfer-encoding", "upgrade", "content-length", "host"}


def own_names(env=None):
    """The names a browser may know this machine by. ROUTER_NAMES adds to
    them, comma separated."""
    env = os.environ if env is None else env
    name = socket.gethostname().lower()
    return ({"localhost", name, f"{name}.local"}
            | {n.strip().lower() for n in env.get("ROUTER_NAMES", "").split(",")
               if n.strip()})


def is_own_page(headers, names):
    """Whether the page that asks is the router's own: it came from the
    address it asks, and that address is this machine's. Any site can point a
    name of its own at this machine, and then its Origin and Host agree too."""
    try:
        page = urllib.parse.urlsplit(headers.get("Origin") or "")
        name = page.hostname
    except ValueError:
        return False
    if not name or page.netloc.lower() != (headers.get("Host") or "").lower():
        return False
    try:
        return name in names or bool(ipaddress.ip_address(name))
    except ValueError:
        return False                           # neither ours nor an address


def onward(headers, names):
    """The client's headers a backend gets. The router's own page is no
    stranger, so its Origin is left out: a backend knows only its own address
    and would refuse it. Any other page's Origin stays, for the backend to
    refuse."""
    own = is_own_page(headers, names)
    return {k: v for k, v in headers.items() if k.lower() not in DROP_HEADERS
            and not (own and k.lower() == "origin")}


# The dashboard, a static app. bin/router/web/handler.py -> bin/web:
# this package's own web/ is the port, that one is the page.
WEB = Path(__file__).resolve().parents[2] / "web"


MIME = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",  ".json": "application/json",
        ".svg": "image/svg+xml", ".ico": "image/x-icon", ".map": "application/json",
        ".woff2": "font/woff2"}


ON_THE_PAGE = ("lib", "views", "components", "fonts")   # directories the browser needs


PAGE_FILES = ("index.html", "shell.js", "shell.css")


def on_the_page(rel):
    """True for a path the browser needs. The web directory also holds
    node_modules, 31 MB that must not go on the wire."""
    rel = (rel or "").strip("/")
    if not rel:
        return True                       # a directory, answered by its index
    head = rel.split("/", 1)[0]
    return head in ON_THE_PAGE or rel in PAGE_FILES


def is_a_view(rel):
    """True for a path the page routes on (bin/web/shell.js): one word, where
    a file has an extension or a directory in front."""
    rel = rel.strip("/")
    return bool(rel) and "/" not in rel and "." not in rel


class ClientLeft(Gone, BrokenPipeError):
    """The client is gone, so its reply goes nowhere. Never the backend's
    fault. A broken pipe too, which is what the server already takes for a
    client that hung up."""

    def __init__(self):
        super().__init__("while its reply was being sent")


class ClientWriter(io.BufferedIOBase):
    """The one way out to a client, for one thread at a time: a chunk frame
    carries its own length, so half a frame makes the rest of the stream
    unreadable. For the same reason the first write that fails is the last."""

    def __init__(self, handler):
        self.handler = handler
        self.lock = threading.Lock()

    def write(self, data):
        with self.lock:
            if not self.handler.gone:
                try:
                    self.handler.connection.sendall(data)
                    return len(data)
                except OSError as err:
                    self.handler.lost(err)
        raise ClientLeft()


class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "qwen-router"
    # StreamRequestHandler.setup applies this to the connection, so it bounds
    # the request line and a read that arrives nothing. Without it a client
    # that connects and says nothing holds a thread for the life of the
    # process. It bounds each write too: a client that stops reading holds
    # the slot its turn runs in.
    timeout = 60

    def setup(self):
        super().setup()
        self.wfile = ClientWriter(self)

    def log_message(self, fmt, *args):
        pass                                   # the router prints its own line

    def do_GET(self):
        # Per request, not per connection: one handler serves a whole
        # keep-alive connection.
        self.streaming = False                 # a stream has already begun
        self.stop_ping = None                  # how to stop watching the client
        self.line = None                       # the call to a backend, if any
        self.timings = None                    # the reply's own timings, if any
        self.usage = None                      # an anthropic reply's usage
        self.reply_facts = None                # its tool calls and stop reason
        self.system_fingerprint = None         # what the backend says it is
        self.went = "closed its end"           # why the client stopped waiting
        self.kind = client_kind(self.headers)  # which client program asked
        self.facts = client_facts(self.headers)   # what it says about itself
        self.wait = None                       # a Wait once _route has read the body
        if self.path.rstrip("/") == "/router/json":
            return self._send(200, json.dumps(self._models().status(), indent=2).encode())
        if self.command == "GET" and self.path.split("?")[0] in ("", "/", "/router"):
            # The backends serve their own web ui at the root. /router needs
            # the trailing slash so relative urls resolve under /router/.
            # Exact matches only: /router/ must reach the static handler.
            return self._redirect("/router/")
        if self.path.startswith("/router/"):
            rest = self.path[len("/router/"):].split("?")[0]
            if rest == "events":
                return self._events()
            if rest == "live":
                return self._live()
            if rest == "stats":
                return self._stats()
            if rest == "bench-runs":
                return self._bench_runs()
            if rest.startswith("drain/") or rest.startswith("resume/"):
                return self._service(*rest.split("/", 1))
            if rest.startswith("hold/") or rest == "release":
                return self._hold(rest)
            if rest == "reset-rates":
                if not self._control():
                    return
                if self.command != "POST":
                    return self._error(405, "post to reset the rates")
                for pool in self._models().pools.values():
                    pool.watch.rates.reset(True)
                return self._send(200, json.dumps(
                    {"rates_since": self._models().default_pool.watch.rates.since}).encode())
            if rest.startswith("config/"):
                return self._config(rest[len("config/"):])
            return self._static(rest or "index.html")
        self._route()

    do_POST = do_DELETE = do_GET

    def _stats(self):
        """Each model over time, for the models view (store/stats.py)."""
        if self.server.stats is None:
            return self._error(404, "the event log is off, so there are no stats")
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        try:
            summary = self.server.stats.summary(query.get("range", ["day"])[0])
        except ValueError as err:
            return self._error(400, str(err))
        return self._send(200, json.dumps(summary).encode())

    def _bench_runs(self):
        """The bench runs of card holds, for the bench view (store/benches.py)."""
        try:
            runs = read_runs(self.server.benches)
        except Exception as e:      # tools/gen-bench.py or depth-bench.py, mid-edit
            return self._error(500, f"the bench runs did not read: {type(e).__name__}: {e}")
        return self._send(200, json.dumps({"runs": runs}).encode())

    def _models(self):
        """The models behind this port. A server given only `pool` serves
        that pool as its one model."""
        return self.server.models or Models.of(self.server.pool)

    def _control(self):
        """The shared secret that guards the endpoints which change the pool.
        Fail open: with no key set, the endpoints are open, for a box only the
        operator can reach. With a key set, the request must carry it in
        X-Router-Key. compare_digest, so the answer takes the same time
        whichever bytes match."""
        key = self.server.control_key
        if not key:
            return True
        given = self.headers.get("X-Router-Key") or ""
        if hmac.compare_digest(key.encode("utf-8"), given.encode("utf-8")):
            return True
        return self._error(401, "the control endpoints need X-Router-Key")

    def _service(self, what, name):
        """Drain a backend, or put it back. POST only: both change the pool."""
        if not self._control():
            return
        if self.command != "POST":
            return self._error(405, "post to drain or resume a backend")
        pool = self._models().holding(name)
        if pool is None:
            return self._error(404, f"no backend called {name}")
        if what == "resume":
            done = pool.resume(name)
            return (self._send(200, json.dumps({"backend": name, "serving": True}).encode())
                    if done else self._error(404, f"no backend called {name}"))
        report = pool.drain(name)
        if report is None:
            return self._error(404, f"no backend called {name}")
        # A drain that gave up, or whose saves failed, left caches only in
        # slots. Say so, or a script stops a backend that holds live caches.
        ok = report["quiet"] and not report["left"]
        return self._send(200 if ok else 409, json.dumps(report).encode())

    def _hold(self, rest):
        """POST /router/hold/<model>[?seconds=N]: take the card for one model
        until POST /router/release, or N seconds (default 1800). For a
        benchmark on a shared card: running turns finish, the others wait."""
        if not self._control():
            return
        if self.command != "POST":
            return self._error(405, "post to hold or release the card")
        card = self._models().card
        if card is None:
            return self._error(404, "the models do not take turns on a card")
        if rest == "release":
            return self._send(200, json.dumps({"released": card.release()}).encode())
        model = rest[len("hold/"):]
        if model not in card.models:
            return self._error(404, f"no model called {model}")
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        try:
            seconds = float(query.get("seconds", ["1800"])[0])
        except ValueError:
            seconds = None
        # threading.Timer cannot wait inf seconds, and 0 ends the hold at once.
        if seconds is None or not 0 < seconds < float("inf"):
            return self._error(400, "seconds must be a number above 0")
        try:
            card.hold(model, seconds)
        except ValueError as err:
            return self._error(409, str(err))
        except SwapFailed as err:
            return self._error(503, str(err))
        return self._send(200, json.dumps({"held": model, "seconds": seconds}).encode())

    def _redirect(self, where):
        self.send_response(301)
        self.send_header("Location", where)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def _config(self, kind):
        """Offer a ready client config, addressed to the host the reader used.
        The Host header is checked: the reader keeps the file for months."""
        host = host_only(self.headers.get("Host"))
        if not host or kind not in CONFIG_FILES:
            return self._error(404, "no such config")
        # The default model: a client that names it reaches it, and a name
        # no model serves goes there too.
        pool = self._models().default_pool
        with pool.cv:
            up = [be for be in pool.backends if be["up"]]
            model = pool.model or next((be["model"] for be in up if be["model"]),
                                       "qwen")
            n_ctx = min([be["n_ctx"] for be in up if be["n_ctx"]], default=150000)
        config = client_config(kind, host, model, n_ctx,
                               self.server.provider)
        if config is None:
            return self._error(404, "no such config")
        payload = json.dumps(config, indent=2).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Disposition",
                         f'attachment; filename="{CONFIG_FILES[kind]}"')
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _send(self, code, payload, content_type="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self._wait_headers()
        self.end_headers()
        self.wfile.write(payload)

    def _wait_headers(self):
        if self.wait is not None:
            for field, ms in self.wait.fields().items():
                self.send_header(WAIT_HEADERS[field], str(ms))

    def _error(self, code, message, say=None):
        """Answer with an error, and log it."""
        (say or _say)(f"[router] {code} on {self.command} "
                      f"{self.path.split('?')[0]}: {message}")
        self._send(code, json.dumps({"error": {"message": message}}).encode())

    def _static(self, rel):
        """Serve the dashboard from bin/web. Files are read per request, so
        editing the page needs no restart."""
        if self.command == "GET" and is_a_view(rel):
            rel = "index.html"
        if not on_the_page(rel):
            return self._error(404, f"no such file: {rel}")
        base = WEB.resolve()
        try:
            target = (base / rel).resolve()
            target.relative_to(base)              # no escaping the web dir
        except (ValueError, OSError):
            return self._error(403, "outside the web directory")
        if target.is_dir():
            target = target / "index.html"
        if not target.is_file():
            return self._error(404, f"no such file: {rel}")

        stat = target.stat()
        etag = f'"{int(stat.st_mtime)}-{stat.st_size}"'
        if self.headers.get("If-None-Match") == etag:
            self.send_response(304)
            self.send_header("ETag", etag)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", MIME.get(target.suffix, "application/octet-stream"))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("ETag", etag)
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _events(self):
        """Push the whole status when it changes, as unnamed events."""
        self._push(lambda: {None: self._models().status()})

    def _live(self):
        """Push the status in named parts (web/live.py), each when it changes.
        ?parts=now,turns asks for those alone."""
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        asked = query.get("parts", [",".join(NAMES)])[0].split(",")
        unknown = [name for name in asked if name not in NAMES]
        if unknown:
            return self._error(400, f"no part {unknown[0]!r}: one of {', '.join(NAMES)}")

        def read():
            parts = parts_of(self._models().status())
            return {name: parts[name] for name in asked}
        self._push(read)

    def _push(self, read):
        """Send read()'s {event name: value} as server-sent events, once a
        second, each only when it changed. The client's EventSource
        reconnects by itself."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        sent = {}
        try:
            while True:
                for name, value in read().items():
                    payload = json.dumps(value)
                    if sent.get(name) != payload:
                        event = f"event: {name}\n" if name else ""
                        self.wfile.write(f"{event}data: {payload}\n\n".encode())
                        sent[name] = payload
                self.wfile.flush()
                time.sleep(1.0)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass                                   # the viewer closed the tab

    def _pool_props(self, path):
        """Answer /props for the default model's pool and /slots for every
        backend. One backend's answer makes the router look like a one-slot
        server."""
        models = self._models()
        everyone = models.backends() if path == "/slots" else models.default_pool.backends
        live = [be for be in everyone if be["up"]]
        if not live:
            return self._error(503, "no backend is up")

        link = self.server.pool.link
        if path == "/slots":
            slots = []
            for be in live:
                part = link.slots(be, timeout=5)
                # Each row as well as the list: a proxy in front of a backend
                # answers 200 with whatever it likes, and assigning into a row
                # that is not an object raised out of do_GET with no status
                # line sent, so the client saw a reset rather than an answer.
                for slot in part if isinstance(part, list) else ():
                    if isinstance(slot, dict):
                        slot["backend"] = be["name"]
                        slots.append(slot)
            return self._send(200, json.dumps(slots).encode())

        props = link.props(live[0], timeout=5)
        # Not `is None`: a proxy in front of a backend answers 200 with a list,
        # and subscripting that raised out of do_GET with no status line sent,
        # so the client saw a reset instead of this 502.
        if not isinstance(props, dict):
            return self._error(502, f"{live[0]['name']} did not answer /props")
        props["total_slots"] = sum(be["slots"] for be in live)
        return self._send(200, json.dumps(props).encode())

    def _read_body(self, length):
        """Read one request body against a wall clock. read1 returns what has
        arrived, so the clock is checked as each piece lands rather than after
        the whole body: a client that trickles a byte at a time is answered
        408 instead of holding a thread. A body short of its count is a 400.
        Returns None, having answered, in either case."""
        deadline = time.monotonic() + self.server.pool.tuning.body_timeout
        chunks, left = [], length
        while left:
            try:
                piece = self.rfile.read1(min(1 << 20, left))
            except TimeoutError:
                self.close_connection = True
                return self._error(408, "the request body did not arrive "
                                        "in time")
            if not piece:
                self.close_connection = True
                return self._error(400, "the request body ended before its "
                                        "Content-Length")
            chunks.append(piece)
            left -= len(piece)
            if time.monotonic() > deadline:
                self.close_connection = True
                return self._error(408, "the request body did not arrive "
                                        "in time")
        return b"".join(chunks)

    def _route(self):
        # A client's header. int() on junk raised before a status line went
        # out, and BaseHTTPRequestHandler catches only TimeoutError.
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return self._error(400, "Content-Length is not a number")
        if length < 0:
            return self._error(400, "Content-Length is negative")
        # Checked before the body is read, or a header alone could ask
        # this process for arbitrary memory.
        if length > self.server.pool.tuning.max_body:
            self.close_connection = True
            return self._error(413, f"body of {length} bytes; this router "
                                    f"reads at most {self.server.pool.tuning.max_body}")
        # Nothing here decodes chunked. Read as an empty body, the unread
        # chunks become the next request line on this connection.
        if "chunked" in (self.headers.get("Transfer-Encoding") or "").lower():
            self.close_connection = True
            return self._error(411, "send the body with a Content-Length: "
                                    "this router does not read chunked requests")
        # The per-request cap above bounds one body; this bounds every body
        # being read at once, or a hundred slow clients each pin max_body.
        # Held across the read and given back in the finally, whatever way
        # _read_body returns.
        total = self.server.pool.tuning.body_total
        with self.server.body_lock:
            over = self.server.body_held + length > total
            if not over:
                self.server.body_held += length
        if over:
            self.close_connection = True
            return self._error(
                413, f"bodies of {length} bytes; this router reads "
                     f"{total} bytes at once")
        try:
            body = self._read_body(length) if length else b""
        finally:
            with self.server.body_lock:
                self.server.body_held -= length
        if body is None:
            return
        path = self.path.split("?")[0].rstrip("/") or "/"
        self.wait = Wait()

        if self.command == "GET" and path in ("/props", "/slots"):
            return self._pool_props(path)

        # Both chat apis are POST only. A bodiless GET took a slot, parked
        # every cache on the backend and restored gigabytes before the
        # backend answered 404. From an unauthenticated public port.
        if path in INFERENCE and self.command != "POST":
            return self._error(405, f"post to {path}")
        if path not in INFERENCE:
            # An allowlist, see passed_paths.
            if path not in self.server.passed:
                return self._error(404, f"this router does not serve {path}")
            models = self._models()
            if models.named and path in MODEL_LISTS:
                return self._send(200, json.dumps(self._model_list(models)).encode())
            # The tokenizer paths differ between models, so a body that
            # names a model reaches one of its backends.
            pool = models.select_for(Ask(path, body))
            be = next((b for b in pool.backends if b["up"]), None)
            if not be:
                return self._error(503, "no backend is up"
                                   + (f" for model {pool.model}" if pool.model else ""))
            try:
                return self._forward(be, None, None, body)
            finally:
                self.settle()

        # A typed question becomes an ordinary chat body: the rubric and
        # the state, which every question shares. The read pass carries the
        # first question, so that both phases send the same prompt. Reading
        # the state alone cost the first question a full re-read on
        # production: 351 tokens of a state of 348.
        plan, sent = None, None
        if path == SYSTEMONE:
            try:
                plan = systemone_plan(body)
                # What the client sent, kept for the capture: the body below
                # is rebuilt from the plan, and this one cannot be.
                sent = body
                body = json.dumps(
                    systemone_body(plan, plan["questions"][0])).encode()
            except Refused as err:
                return self._error(400, str(err))
        try:
            self._models().turn(
                Ask(path, body, session_key(self.headers), plan, sent), self)
        except SwapFailed as err:
            self.fail(503, str(err))         # in the stream, if one is open

    def _model_list(self, models):
        """/v1/models for every model the table names, the default first.
        Each entry is what one of its backends says of itself. A model with
        no backend up is listed with the standard fields alone: the status
        page says that it is down."""
        listed = []
        for model, pool in models.pools.items():
            up = next((be for be in pool.backends if be["up"]), None)
            said = pool.link.models(up, timeout=5) if up else None
            entry = next((dict(item) for item in (said or {}).get("data") or ()
                          if isinstance(item, dict)), None)
            entry = entry or {"object": "model", "created": 0,
                              "owned_by": "llama-arbiter"}
            entry["id"] = model
            if models.card:
                # As llama-server's own router mode says it.
                entry["status"] = {"value": "loaded" if model == models.card.loaded
                                   else "unloaded"}
            listed.append(entry)
        return {"object": "list", "data": listed}

    # -- the client a turn answers. See pool/turn.py for what each one owes.

    def answer(self, payload):
        """Send one whole reply the router composed. A typed question
        gathers its answers rather than forwarding a stream."""
        self._send(200, json.dumps(payload).encode())

    # For a handler that has not run do_GET: a write that fails reads gone,
    # and settle reads the other two.
    stop_ping = None                           # how to stop watching the client
    line = None
    gone = False                               # nothing more can reach it

    def lost(self, err):
        """A write to the client failed, so it is gone and so is its
        connection."""
        self.went = (f"stopped reading for {self.timeout:g}s"
                     if isinstance(err, TimeoutError)
                     else f"closed its end: {err}")
        self.gone = True
        self.close_connection = True

    def alive(self):
        """False once the client has closed its end, or a write to it has
        failed. The body is already read, so readable with nothing on it means
        gone. `self.went` records which case. poll, not select: select refuses
        a descriptor at or above FD_SETSIZE (1024) and raises ValueError for a
        live client."""
        if self.gone:
            return False
        try:
            watch = select.poll()
            watch.register(self.connection, select.POLLIN)
            if not watch.poll(0):
                return True
            if self.connection.recv(1, socket.MSG_PEEK):
                return True
            self.went = "closed its end"
        except (OSError, ValueError) as err:
            # fileno() is -1 on a closed socket, which poll refuses.
            self.went = f"{type(err).__name__}: {err}"
        return False

    def open(self, opening):
        """Begin the stream, and fill the silence until the reply starts.
        Once: a turn that waited for the card opened it already."""
        if self.streaming:
            return
        self._open_stream(opening)
        self.streaming = True
        self._attend(ping_for(self.path.split("?")[0]))

    def settle(self):
        """Stop watching the client, waiting for a ping in flight, and let go
        of the call to the backend. A turn calls this on every way out, so it
        has to bear being called twice."""
        if self.stop_ping:
            self.stop_ping()
            self.stop_ping = None
        if self.line:
            self.line.close()
            self.line = None

    def relay(self, be, fields, conv, body=None, prefilled=None, begun=None):
        waited = self.wait.fields()
        if not self.streaming:
            self._attend()
        elif waited["wait_ms"]:
            # The headers went out before the wait ended.
            self._chunk(wait_comment(waited))
        self._forward(be, fields, conv, body, prefilled, begun)

    def fail(self, code, message):
        """Say the turn cannot be served. Once a stream has begun there is no
        status line left to send, so the message goes in the stream. A 529
        says overloaded, in the anthropic shape, which a client sends again."""
        kind = ERROR_TYPES.get(code, "api_error")
        if self.streaming:
            return self._say_and_end(message, kind)
        if code not in ERROR_TYPES:
            return self._error(code, message)
        _say(f"[router] {code} on {self.command} "
             f"{self.path.split('?')[0]}: {message}")
        self._send(code, json.dumps({"type": "error", "error": {
            "type": kind, "message": message}}).encode())

    def _open_stream(self, opening=b""):
        """Answer the client now, before the prompt is read: a read sends
        nothing for tens of minutes, and a client drops a quiet stream. The
        stream opens with its protocol's opening event, not a keep-alive."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        if opening:
            self._chunk(opening)

    def _chunk(self, data):
        """One frame of a chunked reply."""
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))
        self.wrote = time.monotonic()

    def _attend(self, beat=None):
        """Watch the client until settle(), and hang up on the backend when
        the client leaves. `beat` is the keep-alive that fills a stream while
        it is quiet."""
        stop = threading.Event()
        every = self.server.pool.tuning.ping_every
        began = self.wrote = time.monotonic()

        def run():
            while not stop.wait(min(1.0, every)):
                if beat and time.monotonic() - self.wrote >= every:
                    try:
                        self._chunk(beat)
                    except ClientLeft:
                        # Without this the keep-alive stops silently.
                        print(f"[router] keep-alive stopped after "
                              f"{time.monotonic() - began:.0f}s: the "
                              f"client {self.went}", flush=True)
                if not self.alive():
                    return self._hang_up()

        thread = threading.Thread(target=run, daemon=True)
        thread.start()

        def done():
            stop.set()
            thread.join(5)
        self.stop_ping = done

    def _hang_up(self):
        """End the call to the backend: nobody waits for its reply. Shut down,
        not closed: the thread that reads the reply holds the socket open."""
        self.gone = True
        self.close_connection = True
        if self.line:
            try:
                self.line.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass                           # the reply is over

    def _say_and_end(self, message, kind="api_error"):
        """Put an error into a stream that has already started, and close it.
        An anthropic stream ends in its error event, of the type `kind`."""
        self.settle()                      # no keep-alive after the last word
        print(f"[router] {message}", flush=True)
        if anthropic(self.path.split("?")[0]):
            event = sse_event("error", {"type": "error",
                                        "error": {"type": kind,
                                                  "message": message}})
        else:
            event = b"data: " + json.dumps(
                {"error": {"message": message}}).encode() + b"\n\n"
        try:
            self._chunk(event)
            self.wfile.write(b"0\r\n\r\n")
        except Exception:
            pass                               # the client left

    def _send_whole_reply(self, be, conv, upstream, prefilled):
        """Send a whole reply, with what the read pass prefilled taken out of
        its cache hits (as_cache_write). The usage changes its length, so it
        is read whole first: a reply that is not streamed is short."""
        oai = not anthropic(self.path.split("?")[0])
        with upstream:
            body = with_cache_write(upstream.read(), prefilled)
            if oai:
                usage, timings, fingerprint = read_oai(body)
                self.system_fingerprint = fingerprint
            else:
                body, timings = take_timings(body)
                self.reply_facts = reply_facts(body)
            self.timings = timings or None
            self.send_response(upstream.status)
            for k, v in upstream.headers.items():
                if k.lower() not in DROP_HEADERS:
                    self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self._wait_headers()
            self.end_headers()
            self.wfile.write(body)
        if oai:
            if usage:
                self._note_oai_usage(be, conv, usage)
            return
        try:
            usage = json.loads(body).get("usage")
        except (ValueError, AttributeError):
            return                             # not a reply: nothing to log
        if isinstance(usage, dict):
            self._note_usage(be, conv, usage)

    def _note_usage(self, be, conv, usage):
        """Log the anthropic usage the client was told, under short names."""
        names = {"input_tokens": "input", "output_tokens": "output",
                 "cache_read_input_tokens": "cache_read",
                 "cache_creation_input_tokens": "cache_write"}
        self.server.pool.events.write(
            "usage", backend=be["name"],
            conv=short_key(conv) if conv else None,
            path=self.path.split("?")[0],
            **{short: usage[full] for full, short in names.items()
               if isinstance(usage.get(full), int)})
        self.usage = usage

    def _note_oai_usage(self, be, conv, usage):
        """Log the openai usage the client was told."""
        details = usage.get("prompt_tokens_details")
        details = details if isinstance(details, dict) else {}
        self.server.pool.events.write(
            "usage", backend=be["name"],
            conv=short_key(conv) if conv else None,
            path=self.path.split("?")[0],
            input=usage.get("prompt_tokens"),
            output=usage.get("completion_tokens"),
            cached=details.get("cached_tokens"))

    def _forward(self, be, fields, conv, body, prefilled=None, begun=None):
        """Send the backend's answer on to the client. `prefilled` is what a
        read pass wrote, which the reply does not report as a cache hit.
        `fields` is the request a turn parsed, and `body` the bytes that say
        it, or None when the router changed it. `begun` is called once, when
        the prompt is read and the reply begins. Raises Gone when the client
        has left. The caller settles."""
        opened = self.streaming

        def begins():
            nonlocal begun
            if begun:
                begun()
                begun = None

        def left():
            return (Gone("while its prompt was being read") if begun
                    else ClientLeft())

        def connected(sock):
            # A descriptor of its own. The reply's own is closed when the
            # reply ends, and its number may then be another connection's.
            self.line = socket.socket(fileno=os.dup(sock.fileno()))
            if self.gone:
                raise ClientLeft()

        headers = onward(self.headers, self.server.names)
        # llama-server 404s on a trailing slash, which a base url ending in
        # /v1 joined with /models produces.
        path, sep, query = self.path.partition("?")
        target = (path.rstrip("/") or "/") + sep + query
        # A streamed openai reply reports no usage unless asked. The router
        # asks, reads the figures and removes the chunk when the client did
        # not ask. The anthropic route reports usage unprompted.
        oai_tee = None
        if opened and not anthropic(path):
            asked = wants_usage(fields)
            oai_tee = OaiUsageSplice(strip=not asked, prefilled=prefilled)
            if not asked:
                fields, body = with_usage(fields), None
        if body is None:
            body = json.dumps(fields).encode()
        try:
            upstream = self.server.pool.link.open(
                be, target, body or None, headers, self.command,
                self.server.pool.tuning.forward_timeout, connected)
        except Exception as e:
            if self.gone:
                raise left() from e
            # With `opened` the status line went out long ago. A second HTTP
            # response inside the chunked body poisons the connection.
            if opened:
                return self._say_and_end(f"{be['name']}: {e}")
            return self._error(502, f"{be['name']}: {e}")

        if upstream.status >= 400:
            shape = request_shape(fields_of(body))
            print(f"[router] {be['name']} refused {self.path.split('?')[0]} "
                  f"with {upstream.status}: {shape}", flush=True)
            if opened:
                # No status left to send, and a refusal body is not an event.
                with upstream:
                    reason = said_in(upstream.read()) or upstream.reason
                return self._say_and_end(f"{be['name']}: {reason}")
        elif not opened:
            begins()                           # a whole reply comes at once

        if (not opened and path in INFERENCE
                and (upstream.headers.get("Content-Type")
                     or "").startswith("application/json")):
            return self._send_whole_reply(be, conv, upstream, prefilled)

        with upstream:
            # With `opened` the headers went out long ago.
            length = None if opened else upstream.headers.get("Content-Length")
            if not opened:
                self.send_response(upstream.status)
                for k, v in upstream.headers.items():
                    if k.lower() not in DROP_HEADERS:
                        self.send_header(k, v)
                if length:
                    self.send_header("Content-Length", length)
                else:
                    self.send_header("Transfer-Encoding", "chunked")
                self._wait_headers()
                self.end_headers()

            # read1 returns what arrived. read waits for a full buffer.
            read = getattr(upstream, "read1", upstream.read)

            put = self.wfile.write if length else self._chunk
            streamed = wants_ping(upstream.headers.get("Content-Type"), length)
            if streamed and not self.stop_ping:
                # The backend can be quiet for an hour, and a client drops a
                # stream quiet for five minutes.
                self._attend(ping_for(path))

            # The stream began with the router's own message_start.
            splice = (AnthropicSplice(prefilled)
                      if opened and streamed and anthropic(path) else None)
            rewrite = splice or oai_tee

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
                            continue           # partial, or a dropped one
                    put(chunk)
                last = rewrite.tail() if rewrite else b""
                if last:
                    put(last)
                if oai_tee:
                    # The reply's own per-request numbers, for the turn record.
                    self.timings = oai_tee.timings or None
                    self.system_fingerprint = oai_tee.system_fingerprint
                if splice:
                    self.timings = splice.timings or None
                    self.reply_facts = splice.facts()
                if splice and splice.reported:
                    self._note_usage(be, conv, splice.reported)
                if oai_tee and oai_tee.usage:
                    self._note_oai_usage(be, conv, oai_tee.usage)
                self.settle()
                if not length:
                    self.wfile.write(b"0\r\n\r\n")
            except (OSError, http.client.HTTPException) as err:
                if self.gone:
                    raise left() from err
                # The backend went away mid-reply. The status line is on the
                # wire, so there is no second reply: reaching _route's handler
                # wrote a whole HTTP response inside the one in flight.
                print(f"[router] {be['name']} stopped mid-reply: {err}", flush=True)
                if not length:
                    self._say_and_end(f"{be['name']}: {err}")
                else:
                    self.close_connection = True   # body short of its count
