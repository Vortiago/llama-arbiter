"""The fakes of the test_check_build files.

A temporary root has a fake launch script, a fake bin/restart-backend.sh and a
small HTTP server as llama-server. The router is a fake on a free port around
the real card (bin/router/card.py). The fakes write what happens to one file,
so a test sees the order.
"""
import fcntl
import http.server
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
for folder in ("tools", "tests", "bin"):
    sys.path.insert(0, str(ROOT / folder))
from check_build import card, gap_lock, server  # noqa: E402
from ports import free_ports  # noqa: E402
from router.card import Card as RouterCard  # noqa: E402

# FAKE says how it behaves: ok, dies (at the start), hangs (never listens),
# deaf (does not end on SIGTERM), cold (the warm-up never ends), or crashes (at the first chat). It gives one
# answer to every request: SAYS is the text, STEP_MS the time of one round, and
# WAIT the seconds before a chat answer.
FAKE_SERVER = f"""#!{sys.executable}
import http.server, json, os, signal, sys, time
how = os.environ.get("FAKE", "ok")
print("pin_pending: pinned 30.28 GiB of experts in 114 ranges (0 failed) in 3.5 s", flush=True)
if how == "dies":
    print("alloc_buffer: failed to allocate 9000 MiB", flush=True)
    print("error loading model", flush=True)
    print("bye", flush=True)
    sys.exit(1)
if how == "hangs":
    time.sleep(600)
if how == "deaf":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(b"ok")
    def do_POST(self):
        print("POST", self.path, flush=True)
        self.rfile.read(int(self.headers.get("Content-Length", 0)))
        if how == "cold":
            time.sleep(600)
        if "chat" in self.path:
            if how == "crashes":
                print("GGML_ASSERT(n_tokens > 0) failed", flush=True)
                os._exit(1)
            time.sleep(float(os.environ.get("WAIT", 0)))
        step = float(os.environ.get("STEP_MS", 50))
        body = json.dumps(dict(
            tokens=[1, 2, 3],
            choices=[dict(message=dict(role="assistant", content=os.environ.get("SAYS", "42")), finish_reason="stop")],
            timings=dict(prompt_n=100, prompt_per_second=200.0, predicted_n=300, predicted_ms=100 * step,
                         predicted_per_second=60.0, gen_steps=100))).encode()
        self.send_response(200); self.end_headers(); self.wfile.write(body)
    def log_message(self, *a): pass
port = int(sys.argv[sys.argv.index("--port") + 1])
http.server.ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
"""
FAKE_LAUNCH = '#!/bin/bash\nexec "$SERVER_MTP" --port "$PORT" --slot-save-path "$SLOT_DIR/"\n'


def script(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


def alive(pid):
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def env_of(pid):
    pairs = Path(f"/proc/{pid}/environ").read_text().split("\0")
    return dict(p.split("=", 1) for p in pairs if "=" in p)


def fake_root(test):
    """A temporary root with the fake launch script and the real run-lib.sh."""
    root = Path(tempfile.mkdtemp(prefix="check-build-"))
    test.addCleanup(shutil.rmtree, root, ignore_errors=True)
    script(root / "bin" / "launch.sh", FAKE_LAUNCH)
    for name in ("run-lib.sh", "bash4.sh"):
        (root / "bin" / name).symlink_to(ROOT / "bin" / name)
    for build in ("live", "new"):
        script(root / build / "llama-server", FAKE_SERVER)
    return root


RESTART = """#!/bin/bash
root=$(cd "$(dirname "$0")/.." && pwd)
[[ -n ${1:-} ]] || { echo "usage: $0 a|b" >&2; exit 2; }
resume() { [[ ${KEEP_DRAINED:-0} == 1 ]] || curl -s -X POST "$ROUTER/router/resume/$1"; }
echo "restart $1" >> "$root/events"
[[ -e $root/slow ]] && sleep 1
if [[ -s $root/failures ]]; then
  sed -i 1d "$root/failures"; resume "$1"; exit 1
fi
nohup "$root/live/llama-server" --port "$(cat "$root/port")" > "$root/live.log" 2>&1 &
echo $! > "$root/live.pid"
until curl -sf "http://127.0.0.1:$(cat "$root/port")/health"; do sleep 0.05; done
resume "$1"
"""


class FakeRouter:
    def __init__(self, port, live_port, events):
        self.events, self.draining, self.drain_code, self.silent = events, set(), 200, 0
        self.on_drain = lambda: None      # what happens while the router drains
        self.card = RouterCard(["alpha", "beta"], "alpha", self.swap, idle=0)
        self.swap_ends = threading.Event()
        self.swap_ends.set()
        self.rows = [{"name": "a", "model": "alpha", "url": f"http://127.0.0.1:{live_port}"},
                     {"name": "b", "model": "beta", "url": "http://127.0.0.1:1"}]
        fake = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if fake.silent:
                    fake.silent -= 1
                    return self.close_connection
                code, reply = fake.answer(self.command, self.path)
                body = json.dumps(reply).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            do_POST = do_GET

            def log_message(self, *args):
                pass

        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler)
        self.httpd.daemon_threads = True
        self.httpd.handle_error = lambda *args: None      # a client that a signal cut off
        self.url = f"http://127.0.0.1:{port}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def swap(self, old, new):
        self.note(f"swap {new}")
        self.swap_ends.wait(30)

    def note(self, what):
        with open(self.events, "a") as out:
            out.write(what + "\n")

    def answer(self, command, path):
        if path == "/router/json":
            return 200, {"card": self.card.status(),
                         "backends": [{**row, "draining": row["name"] in self.draining} for row in self.rows]}
        assert command == "POST", path
        what, _, name = path[len("/router/"):].split("?")[0].partition("/")
        self.note(f"{what} {name}".strip())
        if what == "hold":
            try:
                self.card.hold(name, float(path.split("seconds=")[1]))
            except ValueError as err:
                return 409, {"error": str(err)}
        elif what == "release":
            return 200, {"released": self.card.release()}
        elif what == "drain":
            self.draining.add(name)
            self.on_drain()
            return self.drain_code, {"quiet": self.drain_code == 200, "left": 0}
        elif what == "resume":
            self.draining.discard(name)
        return 200, {}


@unittest.skipUnless(sys.platform == "linux", "reads /proc")
class CardCase(unittest.TestCase):
    def setUp(self):
        self.root = fake_root(self)
        script(self.root / "bin" / "restart-backend.sh", RESTART)
        self.events_file = self.root / "events"
        own = mock.patch.object(gap_lock, "CHECKOUT", self.root / "worktree")
        own.start()
        self.addCleanup(own.stop)
        first = free_ports(3)
        self.live_port, self.test_port = first, first + 1
        (self.root / "port").write_text(str(first))
        self.router = FakeRouter(first + 2, first, self.events_file)
        self.addCleanup(self.router.httpd.server_close)
        self.addCleanup(self.router.httpd.shutdown)
        self.addCleanup(self.stop_live)
        subprocess.run([self.root / "bin" / "restart-backend.sh", "a"], check=True, capture_output=True,
                       env={"PATH": os.environ["PATH"], "ROUTER": self.router.url})
        self.events_file.write_text("")

    def stop_live(self):
        pid = self.live_pid()
        if alive(pid):
            os.kill(pid, signal.SIGKILL)

    def live_pid(self):
        return int((self.root / "live.pid").read_text())

    def events(self):
        return self.events_file.read_text().split("\n")[:-1]

    def the_card(self, **options):
        self.said = []
        return card.Card(self.router.url, self.root / "gap.lock", self.root,
                         **{"poll": 0.05, "quiet": 0, "say": self.said.append, **options})

    def wait(self, true, looks=3000):
        """The limit is a number of looks: a test run that stood still for a time did not use them."""
        for _ in range(looks):
            if true():
                return
            time.sleep(0.02)
        self.fail(f"it did not come. Events: {self.events()}")

    def code_of(self, child):
        """The exit code of a child that ends by itself."""
        self.wait(lambda: child.poll() is not None)
        return child.returncode

    def lock_is_free(self):
        with open(self.root / "gap.lock", "a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            return True

    def assert_live_again(self, before):
        self.assertNotEqual(self.live_pid(), before)
        self.assertTrue(server.healthy(self.live_port))
        self.assertIsNone(self.router.card.held)
        self.assertEqual(self.router.draining, set())
        self.assertTrue(self.lock_is_free())
