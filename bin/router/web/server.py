"""The HTTP server, and stamped output."""

import http.client, http.server, socket, sys, threading, time
from .handler import PASSED, own_names

class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    # What a Handler reads. __main__ sets the pool and the pass-through
    # list; a test sets the pool and leaves the rest, and `provider` unset
    # means client_config names the machine itself. They are here rather than
    # in the module so that two servers in one process cannot share them by
    # accident.
    pool = None
    # The pool of every model, or None for a server given only `pool`.
    models = None
    # Each model over time (store/stats.py), or None with the event log off.
    stats = None
    # Where card holds write their bench runs (store/benches.py). __main__ sets it.
    benches = None
    passed = PASSED
    names = own_names({})
    provider = None
    # The shared secret the control endpoints need, or None. None leaves them
    # open: set it only where the router is reachable by others.
    control_key = None

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # Across every connection: _route holds here the sum of the request
        # bodies it is reading at once, so one slow client cannot pin
        # max_body on its own.
        self.body_lock = threading.Lock()
        self.body_held = 0

    def server_bind(self):
        # Accept IPv4 on the IPv6 socket. Tailscale gives a machine both,
        # and macOS clients try IPv6 first.
        if self.address_family == socket.AF_INET6:
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        super().server_bind()

    def handle_error(self, request, address):
        """A client hanging up is not an error worth a traceback. Python's
        request loop is reading the next request line when a client drops
        its keep-alive connection."""
        if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError,
                                          ConnectionAbortedError)):
            return
        super().handle_error(request, address)


class Stamped:
    """Put the time in front of every line the router prints. Every print
    in this file goes through this."""

    def __init__(self, out):
        self.out = out
        self.fresh = True

    def write(self, text):
        for piece in text.splitlines(keepends=True):
            if self.fresh and piece.strip():
                self.out.write(time.strftime("%m-%d %H:%M:%S "))
            self.out.write(piece)
            self.fresh = piece.endswith("\n")

    def flush(self):
        self.out.flush()
