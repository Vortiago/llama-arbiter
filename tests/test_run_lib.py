"""Process control in bin/run-lib.sh: how fast a start sees its server."""
import http.server
import socket
import subprocess
import tempfile
import threading
import time
import unittest
from pathlib import Path

BIN = Path(__file__).resolve().parent.parent / "bin"


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class WaitFor(unittest.TestCase):
    def test_a_server_that_answers_is_seen_within_a_second(self):
        """A swap waits here for the new backend. A 3 s sleep between
        checks added up to 3 s to every swap (17 Dec 2026)."""
        port = free_port()
        with tempfile.TemporaryDirectory() as run:
            alive = subprocess.Popen(["sleep", "30"])
            Path(run, "fake.pid").write_text(str(alive.pid))

            def serve_later():
                time.sleep(0.5)
                server = http.server.HTTPServer(("127.0.0.1", port),
                                                http.server.SimpleHTTPRequestHandler)
                server.timeout = 5
                for _ in range(10):
                    server.handle_request()

            threading.Thread(target=serve_later, daemon=True).start()
            start = time.monotonic()
            done = subprocess.run(
                ["bash", "-c", f'source "{BIN}/run-lib.sh"; wait_for {port} fake 30 /'],
                env={"PATH": "/usr/bin:/bin", "RUN": run, "ROOT": str(BIN.parent)},
                capture_output=True, text=True)
            took = time.monotonic() - start
            alive.kill()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertLess(took, 1.5)


class StopServer(unittest.TestCase):
    def test_a_server_that_exits_at_once_is_seen_gone_at_once(self):
        """A swap stops the old backend here. A 1 s sleep between checks
        added up to 1 s to every swap (17 Dec 2026)."""
        with tempfile.TemporaryDirectory() as run:
            server = Path(run, "llama-server")
            server.write_text("#!/bin/bash\ntrap 'exit 0' TERM\nwhile :; do sleep 0.05; done\n")
            server.chmod(0o755)
            proc = subprocess.Popen([str(server)])
            # Reaped at once, as the server's real parent does: a zombie
            # still answers kill -0.
            threading.Thread(target=proc.wait, daemon=True).start()
            Path(run, "fake.pid").write_text(str(proc.pid))
            time.sleep(0.2)
            start = time.monotonic()
            done = subprocess.run(
                ["bash", "-c", f'source "{BIN}/run-lib.sh"; stop_server fake'],
                env={"PATH": "/usr/bin:/bin", "RUN": run, "ROOT": str(BIN.parent)},
                capture_output=True, text=True)
            took = time.monotonic() - start
            proc.wait(5)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("stopping fake", done.stdout)
        self.assertLess(took, 0.6)


if __name__ == "__main__":
    unittest.main()
