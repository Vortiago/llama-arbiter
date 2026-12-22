"""The public port: what it serves, how it keeps a stream alive and how it ends
one.
"""
import io
import os
import socket
import sys
import threading
import unittest
import urllib.error
import urllib.request

import router


class AClosedConnectionIsNotAFault(unittest.TestCase):
    """A client that hangs up is ordinary, and must not print a traceback.

    Every client keeps its connection open for the next request and drops it
    when it is done. Python answers that with a ConnectionResetError traceback
    from its own request loop, so a healthy session leaves several in the log.
    They are the first thing anyone reads when something is wrong, and they
    are about nothing."""

    def setUp(self):
        self.said = io.StringIO()
        self.kept, sys.stderr = sys.stderr, self.said
        self.addCleanup(lambda: setattr(sys, "stderr", self.kept))

    def server(self):
        made = router.Server.__new__(router.Server)
        return made

    def test_a_reset_by_the_client_says_nothing(self):
        try:
            raise ConnectionResetError(104, "Connection reset by peer")
        except ConnectionResetError:
            self.server().handle_error(None, ("127.0.0.1", 1))
        self.assertEqual(self.said.getvalue(), "")

    def test_a_broken_pipe_says_nothing_either(self):
        try:
            raise BrokenPipeError(32, "Broken pipe")
        except BrokenPipeError:
            self.server().handle_error(None, ("127.0.0.1", 1))
        self.assertEqual(self.said.getvalue(), "")

    def test_anything_else_is_still_reported(self):
        try:
            raise ValueError("this one is a fault")
        except ValueError:
            self.server().handle_error(None, ("127.0.0.1", 1))
        self.assertIn("this one is a fault", self.said.getvalue())


class WantsPing(unittest.TestCase):
    """A silent stream is aborted by the client after five minutes. The router
    fills the silence, but only where extra bytes are safe to insert."""

    def test_pings_a_streamed_event_stream(self):
        self.assertTrue(router.wants_ping("text/event-stream", None))

    def test_ignores_the_charset_on_the_content_type(self):
        self.assertTrue(router.wants_ping("text/event-stream; charset=utf-8", None))

    def test_does_not_ping_a_plain_json_reply(self):
        """Inserting bytes into a json body would corrupt it."""
        self.assertFalse(router.wants_ping("application/json", None))

    def test_does_not_ping_when_the_length_is_known(self):
        """A counted body has no room for extra bytes."""
        self.assertFalse(router.wants_ping("text/event-stream", "1024"))

    def test_a_missing_content_type_is_not_a_stream(self):
        self.assertFalse(router.wants_ping(None, None))


class OnlyTheDashboardIsServed(unittest.TestCase):
    """The web directory holds the page and the things used to build it.

    The router serves that directory to any browser that reaches it, so only
    the page belongs on the wire. node_modules alone is 31 MB of someone
    else's code."""

    def test_the_page_and_its_parts_are_served(self):
        for path in ("index.html", "shell.js", "shell.css",
                     "lib/render.js", "views/registry.js",
                     "views/now/now.html", "components/x.js",
                     "fonts/chakra-petch-600.woff2"):
            self.assertTrue(router.on_the_page(path), path)

    def test_the_toolchain_is_not(self):
        for path in ("package.json", "package-lock.json", "tsconfig.json",
                     "node_modules/typescript/package.json",
                     "node_modules/.package-lock.json",
                     "tools/check.mjs", "README.md"):
            self.assertFalse(router.on_the_page(path), path)

    def test_a_directory_asks_for_its_index(self):
        self.assertTrue(router.on_the_page(""))


class AViewHasItsOwnAddress(unittest.TestCase):
    """The page routes on the path: /router/caches is its caches view. A
    bookmark or a reload asks the router for that path, and no file is there."""

    def setUp(self):
        server = router.Server(("127.0.0.1", 0), router.Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.root = f"http://127.0.0.1:{server.server_address[1]}/router/"

    def ask(self, path, method="GET"):
        request = urllib.request.Request(self.root + path, method=method)
        try:
            with urllib.request.urlopen(request, timeout=10) as reply:
                return reply.status, reply.headers["Content-Type"], reply.read()
        except urllib.error.HTTPError as err:
            with err:
                return err.code, err.headers["Content-Type"], err.read()

    def test_a_view_path_gets_the_page(self):
        page = self.ask("")
        self.assertEqual(page[0], 200)
        for path in ("caches", "caches/", "caches?range=week"):
            self.assertEqual(self.ask(path), page, path)

    def test_a_missing_file_is_still_missing(self):
        """A broken import that got a page of html would hide the fault."""
        for path in ("nope.js", "lib/nope", "views/nope.js"):
            self.assertEqual(self.ask(path)[0], 404, path)

    def test_a_post_to_a_name_that_is_not_there_is_refused(self):
        self.assertEqual(self.ask("relaese", "POST")[0], 404)

    def test_the_font_says_what_it_is(self):
        self.assertEqual(self.ask("fonts/chakra-petch-600.woff2")[:2], (200, "font/woff2"))


class TheNamesOfThisMachine(unittest.TestCase):
    def test_router_names_adds_to_them(self):
        own = router.own_names({})
        self.assertIn("localhost", own)
        self.assertEqual(router.own_names({"ROUTER_NAMES": "Box.example, gate"}) - own,
                         {"box.example", "gate"})
        self.assertNotIn("", own)


class TheRightPingForTheProtocol(unittest.TestCase):
    """Each protocol has its own keep-alive, and a client only accepts its own.

    An SSE comment keeps an OpenAI stream alive. The anthropic protocol has a
    ping event instead, and a comment is not data to its parser: a client that
    sees only comments reports a stream that ended before any data arrived."""

    def test_the_anthropic_endpoint_gets_a_ping_event(self):
        beat = router.ping_for("/v1/messages")
        self.assertIn(b"event: ping", beat)
        self.assertIn(b'"type": "ping"', beat)
        self.assertTrue(beat.endswith(b"\n\n"))

    def test_the_openai_endpoints_get_a_comment(self):
        for path in ("/v1/chat/completions", "/v1/completions", "/completion"):
            self.assertTrue(router.ping_for(path).startswith(b":"), path)

    def test_a_ping_event_is_not_a_comment(self):
        self.assertNotEqual(router.ping_for("/v1/messages"),
                            router.ping_for("/v1/chat/completions"))


class AnIdleClientIsStillThere(unittest.TestCase):
    """alive aborts a read when it answers False.

    A read is the only slow thing on this box, so a false positive would end
    every long one. A live client sends nothing for the whole read, and that
    silence must not read as a departure."""

    def peer(self):
        """A handler holding one end of a real socket, and the other end."""
        mine, theirs = socket.socketpair()
        self.addCleanup(mine.close)
        self.addCleanup(theirs.close)
        handler = router.Handler.__new__(router.Handler)
        handler.connection = mine
        return handler, theirs

    def test_a_client_that_sends_nothing_is_still_there(self):
        handler, theirs = self.peer()
        for _ in range(3):
            self.assertTrue(handler.alive())

    def test_a_client_that_closed_its_end_has_gone(self):
        handler, theirs = self.peer()
        theirs.close()
        self.assertFalse(handler.alive())

    def test_a_client_that_said_something_is_still_there(self):
        """A pipelined request arrives on the same socket. It is not a
        departure, and a byte waiting to be read must not read as one."""
        handler, theirs = self.peer()
        theirs.sendall(b"POST /v1/messages HTTP/1.1\r\n")
        self.assertTrue(handler.alive())

    def test_a_socket_that_is_gone_altogether_reads_as_gone(self):
        handler, theirs = self.peer()
        handler.connection.close()
        self.assertFalse(handler.alive())

    def test_a_client_on_a_high_descriptor_is_still_there(self):
        """select cannot be given a descriptor at or above FD_SETSIZE, 1024.

        It raises ValueError for one, on a socket that is open and whose
        client is waiting - and read as a departure that drops the request out
        from under them. Only reachable on a router holding that many
        descriptors at once, which is why it wants a test rather than luck."""
        handler, theirs = self.peer()
        high = 1500
        try:
            os.dup2(handler.connection.fileno(), high)
        except OSError as err:
            self.skipTest(f"no descriptor free at {high}: {err}")
        self.addCleanup(os.close, high)
        handler.connection = socket.socket(fileno=high)
        # detach, or closing this wrapper closes the descriptor addCleanup has
        self.addCleanup(handler.connection.detach)
        self.assertTrue(handler.alive())
        theirs.sendall(b"POST /v1/messages HTTP/1.1\r\n")
        self.assertTrue(handler.alive())


class AnErrorEndsTheStreamInItsOwnProtocol(unittest.TestCase):
    """A stream that has begun cannot be answered with a status.

    The router opens the stream before it knows whether it can serve the
    request at all, so whatever goes wrong after that has to be said inside
    the stream. A bare data line is nothing an anthropic parser can place,
    now that a message_start opened the stream in front of it."""

    def sent(self, path):
        wrote = []

        class Quiet(router.Handler):
            def __init__(inner):
                inner.path = path

            def _chunk(inner, data):
                wrote.append(data)

            @property
            def wfile(inner):
                return io.BytesIO()

        router.Handler._say_and_end(Quiet(), "cpu0_0: it went wrong")
        return b"".join(wrote)

    def test_the_anthropic_stream_ends_in_an_error_event(self):
        name, data = router.read_event(self.sent("/v1/messages"))
        self.assertEqual(name, "error")
        self.assertEqual(data["type"], "error")
        self.assertIn("it went wrong", data["error"]["message"])

    def test_the_openai_stream_keeps_the_line_it_had(self):
        raw = self.sent("/v1/chat/completions")
        self.assertTrue(raw.startswith(b"data: "), raw)
        self.assertIn(b"it went wrong", raw)


class EveryRefusalIsWrittenDown(unittest.TestCase):
    """An error sent to a client must leave a trace on this side of it.

    A 502 that logs nothing cannot be diagnosed from the router's own log, and
    the only person who can see it is the one it was sent to."""

    def test_an_error_says_what_it_was_and_where(self):
        said = []

        class Loud(router.Handler):
            def __init__(inner):
                inner.path = "/v1/messages"
                inner.command = "POST"

            def _send(inner, code, payload, content_type="application/json"):
                pass

        loud = Loud()
        router.Handler._error(loud, 502, "cpu1_1: it went wrong",
                              say=said.append)
        self.assertEqual(len(said), 1)
        self.assertIn("502", said[0])
        self.assertIn("cpu1_1: it went wrong", said[0])
        self.assertIn("/v1/messages", said[0])
