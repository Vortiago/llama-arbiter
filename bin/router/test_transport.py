"""How a call to a backend fails."""
import http.server
import json
import socket
import threading
import unittest

import router


class ABackendThatAnswersNoIsNotDown(unittest.TestCase):
    """A slot file call raises either way, and the caller needs to know
    which: a refused file is dead, an unreachable backend may come back."""

    def serve(self, code, body):
        class Answer(http.server.BaseHTTPRequestHandler):
            def do_POST(inner):
                inner.rfile.read(int(inner.headers["Content-Length"]))
                inner.send_response(code)
                inner.send_header("Content-Type", "application/json")
                inner.end_headers()
                inner.wfile.write(json.dumps(body).encode())

            def log_message(inner, *args):
                pass

        server = http.server.HTTPServer(("127.0.0.1", 0), Answer)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}"

    def test_an_error_reply_is_a_rejection_with_the_reason(self):
        url = self.serve(400, {"error": {"message": "invalid slot save file"}})
        with self.assertRaises(router.Rejected) as said:
            router.http_post(url, "/slots/0?action=restore", {}, timeout=5)
        self.assertIsInstance(said.exception, OSError)
        self.assertIn("invalid slot save file", str(said.exception))

    def test_no_answer_is_no_rejection(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        with self.assertRaises(OSError) as said:
            router.http_post(f"http://127.0.0.1:{port}", "/slots/0", {},
                             timeout=5)
        self.assertNotIsInstance(said.exception, router.Rejected)
