"""The HTTP server, and stamped output."""

import http.client, http.server, socket, sys, threading, time
from .handler import PASSED, own_names
from .port import PortSettings

class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, handler, *, models=None, port=None,
                 stats=None, benches=None, passed=PASSED, names=None,
                 provider=None, control_key=None):
        """What a Handler reads, each on this server so that two servers in
        one process share nothing.

        `models` is the pool of every model. `stats` is each model over time
        (store/stats.py), or None with the event log off. `benches` is where
        card holds write their bench runs. `provider` unset means
        client_config names the machine itself. `control_key` is the shared
        secret the control endpoints need; None leaves them open."""
        super().__init__(address, handler)
        self.models = models
        self.port = port or PortSettings()
        self.stats = stats
        self.benches = benches
        self.passed = passed
        self.names = own_names({}) if names is None else names
        self.provider = provider
        self.control_key = control_key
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
