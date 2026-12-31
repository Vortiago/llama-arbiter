"""The /router pages: the dashboard, what it reads, and the control
endpoints."""

import hmac, json, time
import urllib.parse
from pathlib import Path
from ..card import SwapFailed
from ..store.benches import read_runs
from .config import CONFIG_FILES, client_config, host_only
from .live import NAMES, parts_of

# The dashboard, a static app. bin/router/web/pages.py -> bin/web:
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


# /router/<name> by its whole name, or by the word before a slash. Each
# method takes the rest of the path. Anything else is a file of the page.
ROUTER_PAGES = {"events": "_events", "live": "_live", "stats": "_stats",
                "turns": "_turns",
                "bench-runs": "_bench_runs", "reset-rates": "_reset_rates",
                "release": "_hold", "hold/": "_hold", "drain/": "_service",
                "resume/": "_service", "config/": "_config"}


class RouterPages:
    """The /router pages of the Handler, which owns _send, _error and
    _models."""

    def _router_page(self, rest):
        head, slash, _ = rest.partition("/")
        page = ROUTER_PAGES.get(head + slash if slash else rest)
        if page is None:
            return self._static(rest or "index.html")
        return getattr(self, page)(rest)

    def _reset_rates(self, rest):
        if not self._control():
            return
        if self.command != "POST":
            return self._error(405, "post to reset the rates")
        return self._send(200, json.dumps(
            {"rates_since": self._models().reset_rates()}).encode())

    def _stats(self, rest):
        """Each model over time, for the models view (store/stats.py)."""
        if self.server.stats is None:
            return self._error(404, "the event log is off, so there are no stats")
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        try:
            summary = self.server.stats.summary(query.get("range", ["day"])[0])
        except ValueError as err:
            return self._error(400, str(err))
        return self._send(200, json.dumps(summary).encode())

    def _turns(self, rest):
        """Every kept turn of each model, for the stats view's dots
        (store/turn_points.py). No range: the whole kept log."""
        if self.server.stats is None:
            return self._error(404, "the event log is off, so there are no turns")
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        try:
            turns = self.server.stats.turns(query.get("range", [None])[0])
        except ValueError as err:
            return self._error(400, str(err))
        return self._send(200, json.dumps(turns, separators=(",", ":")).encode())

    def _bench_runs(self, rest):
        """The bench runs of card holds, for the bench view (store/benches.py)."""
        try:
            runs = read_runs(self.server.benches)
        except Exception as e:      # tools/gen-bench.py or depth-bench.py, mid-edit
            return self._error(500, f"the bench runs did not read: {type(e).__name__}: {e}")
        return self._send(200, json.dumps({"runs": runs}).encode())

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

    def _service(self, rest):
        """Drain a backend, or put it back. POST only: both change the pool."""
        what, name = rest.split("/", 1)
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
        """POST /router/hold/<model>[?seconds=N]: a card hold for one model
        until POST /router/release, or N seconds (default: the card's
        hold_seconds). For a benchmark on a shared card: running turns
        finish, the others wait."""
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
            seconds = float(query.get("seconds", [card.hold_seconds])[0])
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

    def _config(self, rest):
        """Offer a ready client config, addressed to the host the reader used.
        The Host header is checked: the reader keeps the file for months."""
        kind = rest[len("config/"):]
        host = host_only(self.headers.get("Host"))
        if not host or kind not in CONFIG_FILES:
            return self._error(404, "no such config")
        model, n_ctx = self._models().client_model()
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

    def _events(self, rest):
        """Push the whole status when it changes, as unnamed events."""
        self._push(lambda: {None: self._models().status()})

    def _live(self, rest):
        """Push the status in named parts (web/live.py), each when it changes.
        ?parts=now,turns asks for those alone. The first event, `clock`, is
        the router's time: {"at": unix seconds}."""
        query = urllib.parse.parse_qs(urllib.parse.urlsplit(self.path).query)
        asked = query.get("parts", [",".join(NAMES)])[0].split(",")
        unknown = [name for name in asked if name not in NAMES]
        if unknown:
            return self._error(400, f"no part {unknown[0]!r}: one of {', '.join(NAMES)}")

        def read():
            parts = parts_of(self._models().status())
            return {name: parts[name] for name in asked}
        self._push(read, clock=True)

    def _push(self, read, clock=False):
        """Send read()'s {event name: value} as server-sent events, once a
        second, each only when it changed. With `clock`, a `clock` event
        goes first. The client's EventSource reconnects by itself."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        sent = {}
        try:
            if clock:
                payload = json.dumps({"at": time.time()})
                self.wfile.write(f"event: clock\ndata: {payload}\n\n".encode())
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
