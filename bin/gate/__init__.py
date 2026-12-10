"""The model gate: one public port for several models that take turns on the card.

Only one model is loaded at a time. Each model has its own router and gpu
instance, started and stopped as a whole by a swap command (bin/swap-model.sh).
The gate reads the "model" field of a JSON request and holds the request until
that model is loaded:

- A request for the loaded model, or one naming no known model, goes through.
- A request for another model waits. The swap runs when the loaded model has
  no request running. If such a request has waited max_wait seconds, the
  loaded model takes no new requests, so its running ones end and the swap
  comes. One swap serves every waiting request of that model.
- Everything that is not a JSON request (the dashboard, /health, its event
  stream) goes straight through and never holds up a swap.

/v1/models and /models list every model, with the load state that llama-server
reports in its own router mode. /gate/json is the gate's state for the
dashboard.
"""
import collections
import http.client
import json
import socket
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOP_BY_HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
              "te", "trailers", "transfer-encoding", "upgrade", "host", "content-length"}


class Gate:
    def __init__(self, models, loaded, upstream, swap, max_wait=300.0):
        """models: model set -> model id, as the backend reports it.
        swap(old, new) stops the old model's stack and starts the new one,
        and raises if the new one did not come up."""
        if loaded not in models:
            raise ValueError(f"loaded model {loaded!r} is not one of {sorted(models)}")
        self.models = dict(models)
        self.loaded = loaded
        self.upstream = upstream
        self.swap = swap
        self.max_wait = float(max_wait)
        self.cv = threading.Condition()
        self.running = 0
        self.waiting = {m: [] for m in models}   # arrival times, oldest first
        self.swapping = None                     # the model a swap is loading
        self.failed = {}                         # model -> (swap start, message)
        self.swaps = collections.deque(maxlen=50)
        self.names = {}
        for name, mid in self.models.items():
            for alias in (name, mid, mid.removesuffix("-mtp")):
                self.names[alias.lower()] = name

    def model_set(self, name):
        """The model a request names, or None for no known model."""
        if not isinstance(name, str):
            return None
        return self.names.get(name.strip().lower())

    def _closed(self, now):
        """The loaded model takes no new work: another has waited too long."""
        return any(times and now - times[0] >= self.max_wait
                   for m, times in self.waiting.items() if m != self.loaded)

    def _next(self):
        """The model to load next: the one whose request waited longest."""
        heads = [(times[0], m) for m, times in self.waiting.items()
                 if times and m != self.loaded]
        return min(heads)[1] if heads else None

    def enter(self, want):
        """Block until `want` (None: any) is loaded and open. Returns None to go
        on, or an error message when the swap to it failed."""
        with self.cv:
            key = want or self.loaded
            arrived = time.monotonic()
            self.waiting[key].append(arrived)
            try:
                while True:
                    now = time.monotonic()
                    fail = self.failed.get(want)
                    if fail and arrived <= fail[0]:
                        return fail[1]
                    if self.swapping is None and not self._closed(now) and \
                            (want is None or want == self.loaded):
                        self.running += 1
                        return None
                    if self.swapping is None and self.running == 0 and \
                            want == self._next():
                        self._swap_to(want)
                        continue
                    self.cv.wait(0.1)
            finally:
                self.waiting[key].remove(arrived)
                self.cv.notify_all()

    def leave(self):
        with self.cv:
            self.running -= 1
            self.cv.notify_all()

    def _swap_to(self, new):
        """Called with the lock held; drops it while the swap runs."""
        old, started = self.loaded, time.monotonic()
        self.swapping = new
        self.cv.release()
        error = None
        try:
            self.swap(old, new)
        except Exception as e:   # noqa: BLE001 - any failure is reported to the waiters
            error = f"loading {new} failed: {e}"
            try:
                self.swap(new, old)
            except Exception as e2:   # noqa: BLE001
                error += f"; loading {old} again failed too: {e2}"
        finally:
            self.cv.acquire()
        self.swapping = None
        if error is None:
            self.loaded = new
            self.failed.pop(new, None)
        else:
            self.failed[new] = (time.monotonic(), error)
        self.swaps.append({"from": old, "to": new, "ok": error is None,
                           "seconds": round(time.monotonic() - started, 2),
                           "at": time.strftime("%Y-%m-%d %H:%M:%S"), "error": error})
        self.cv.notify_all()

    def status(self):
        with self.cv:
            now = time.monotonic()
            return {"loaded": self.loaded, "models": dict(self.models),
                    "swapping": self.swapping is not None, "swap_to": self.swapping,
                    "waiting": {m: len(t) for m, t in self.waiting.items()},
                    "oldest_wait": {m: round(now - t[0], 1) if t else 0
                                    for m, t in self.waiting.items()},
                    "running": self.running, "max_wait": self.max_wait,
                    "swaps": list(self.swaps)}

    def model_list(self):
        created = int(time.time())
        with self.cv:
            loaded = self.loaded
        return {"object": "list", "data": [
            {"id": mid, "object": "model", "created": created, "owned_by": "llamacpp",
             "status": {"value": "loaded" if name == loaded else "unloaded"}}
            for name, mid in self.models.items()]}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    gate: Gate = None

    def log_message(self, *a):
        pass

    def _json(self, code, obj):
        out = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def _error(self, code, message):
        self._json(code, {"error": {"code": code, "message": message,
                                    "type": "unavailable_error"}})

    def _handle(self):
        path = urllib.parse.urlsplit(self.path).path
        if self.command == "GET" and path in ("/v1/models", "/models"):
            return self._json(200, self.gate.model_list())
        if self.command == "GET" and path == "/gate/json":
            return self._json(200, self.gate.status())
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else b""
        request = None
        if body:
            try:
                request = json.loads(body)
            except ValueError:
                pass
        if not isinstance(request, dict):
            return self._forward(body)
        error = self.gate.enter(self.gate.model_set(request.get("model")))
        if error:
            return self._error(503, error)
        try:
            self._forward(body)
        finally:
            self.gate.leave()

    def _forward(self, body):
        up = urllib.parse.urlsplit(self.gate.upstream)
        conn = http.client.HTTPConnection(up.hostname, up.port)
        headers = {k: v for k, v in self.headers.items() if k.lower() not in HOP_BY_HOP}
        headers["Content-Length"] = str(len(body))
        try:
            conn.request(self.command, self.path, body=body, headers=headers)
            r = conn.getresponse()
        except OSError as e:
            conn.close()
            return self._error(503, f"the router is not up ({e}); a model swap may be running")
        try:
            self.send_response(r.status, r.reason)
            length = r.getheader("Content-Length")
            for k, v in r.getheaders():
                if k.lower() not in HOP_BY_HOP:
                    self.send_header(k, v)
            if length is not None:
                self.send_header("Content-Length", length)
                self.end_headers()
                while chunk := r.read(65536):
                    self.wfile.write(chunk)
            else:
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                while chunk := r.read1(65536):
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(chunk), chunk))
                    self.wfile.flush()
                self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except OSError:
            self.close_connection = True   # the client went away; dropping upstream stops the work
        finally:
            conn.close()

    do_GET = do_POST = do_PUT = do_DELETE = do_PATCH = _handle

    def do_HEAD(self):
        self._forward(b"")


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def server_bind(self):
        if self.address_family == socket.AF_INET6:   # "::" takes IPv4 too
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        super().server_bind()


def serve(gate, host, port):
    """Start the gate on a thread; returns the server."""
    handler = type("GateHandler", (Handler,), {"gate": gate})
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    server = type("GateServer", (Server,), {"address_family": family})((host, port), handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
