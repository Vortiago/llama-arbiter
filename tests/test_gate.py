"""The model gate: one public port in front of the router of whichever model
is loaded on the card.

The upstream is a stub router on a real socket, and the swap is a callable
that records its calls and points the stub at the other model, so the threads
and the timing are real and the file runs in a few seconds.
"""
import http.client
import json
import sys
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bin"))

import gate

MODELS = {"qwen4": "qwen4-35b-a3b-mtp", "qwen38": "qwen3.8-flash-next-mtp"}


class StubRouter:
    """Answers every request with the model it runs and the body it got.

    `hold` makes POST /slow wait until `release` is set, to keep a request
    running while the test sends others.
    """

    def __init__(self, model):
        self.model = model
        self.seen = []
        self.release = threading.Event()
        stub = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def _answer(self, body):
                if self.path == "/stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for i in range(3):
                        self.wfile.write(f"data: {i}\n\n".encode())
                        self.wfile.flush()
                        time.sleep(0.02)
                    self.close_connection = True
                    return
                if self.path == "/slow":
                    stub.release.wait(10)
                out = json.dumps({"model": stub.model, "path": self.path,
                                  "body": body}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

            def do_GET(self):
                stub.seen.append(("GET", self.path, None))
                self._answer(None)

            def do_POST(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n).decode()
                stub.seen.append(("POST", self.path, body))
                self._answer(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.server.daemon_threads = True
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.release.set()
        self.server.shutdown()
        self.server.server_close()


class GateCase(unittest.TestCase):
    max_wait = 30.0
    swap_seconds = 0.05

    def setUp(self):
        self.stub = StubRouter(MODELS["qwen4"])
        self.swaps = []

        def swap(old, new):
            self.swaps.append((old, new))
            time.sleep(self.swap_seconds)
            self.stub.model = MODELS[new]

        self.gate = gate.Gate(MODELS, loaded="qwen4", upstream=self.stub.url,
                              swap=swap, max_wait=self.max_wait)
        self.server = gate.serve(self.gate, "127.0.0.1", 0)
        self.port = self.server.server_address[1]

    def tearDown(self):
        self.stub.close()
        self.server.shutdown()
        self.server.server_close()

    def request(self, method, path, body=None, timeout=10):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        data = json.dumps(body).encode() if isinstance(body, dict) else body
        headers = {"Content-Type": "application/json"} if data is not None else {}
        c.request(method, path, body=data, headers=headers)
        r = c.getresponse()
        raw = r.read()
        c.close()
        return r.status, raw

    def post(self, path, body, **kw):
        status, raw = self.request("POST", path, body, **kw)
        return status, json.loads(raw)

    def in_thread(self, fn, *args):
        out = {}

        def run():
            out["result"] = fn(*args)

        t = threading.Thread(target=run, daemon=True)
        t.start()
        return t, out

    def wait_until(self, cond, timeout=5):
        end = time.time() + timeout
        while time.time() < end:
            if cond():
                return True
            time.sleep(0.01)
        return False


class ModelList(GateCase):
    def test_lists_every_model_with_its_load_state(self):
        for path in ("/v1/models", "/models"):
            status, raw = self.request("GET", path)
            self.assertEqual(status, 200)
            listing = json.loads(raw)
            self.assertEqual(listing["object"], "list")
            got = {m["id"]: m for m in listing["data"]}
            self.assertEqual(set(got), set(MODELS.values()))
            for m in got.values():
                self.assertEqual(m["object"], "model")
            self.assertEqual(got[MODELS["qwen4"]]["status"]["value"], "loaded")
            self.assertEqual(got[MODELS["qwen38"]]["status"]["value"], "unloaded")
        self.assertEqual(self.stub.seen, [], "the list is the gate's own")


class Routing(GateCase):
    def test_loaded_model_passes_through_unchanged(self):
        body = {"model": MODELS["qwen4"], "messages": [{"role": "user", "content": "hi"}]}
        status, got = self.post("/v1/chat/completions", body)
        self.assertEqual(status, 200)
        self.assertEqual(got["model"], MODELS["qwen4"])
        self.assertEqual(json.loads(got["body"]), body)
        self.assertEqual(self.swaps, [])

    def test_missing_or_unknown_model_goes_to_the_loaded_one(self):
        for body in ({"prompt": "x"}, {"model": "gpt-4", "prompt": "x"}):
            status, got = self.post("/v1/completions", body)
            self.assertEqual(status, 200)
            self.assertEqual(got["model"], MODELS["qwen4"])
        self.assertEqual(self.swaps, [])

    def test_a_model_is_named_by_id_by_set_or_by_id_without_mtp(self):
        for name in ("qwen3.8-flash-next-mtp", "qwen38", "Qwen3.8-Flash-Next"):
            self.assertEqual(self.gate.model_set(name), "qwen38", name)
        self.assertEqual(self.gate.model_set("qwen4-35b-a3b"), "qwen4")
        self.assertIsNone(self.gate.model_set("gpt-4"))
        self.assertIsNone(self.gate.model_set(None))

    def test_other_model_swaps_then_passes_through(self):
        status, got = self.post("/v1/chat/completions",
                                {"model": "qwen3.8-flash-next", "messages": []})
        self.assertEqual(status, 200)
        self.assertEqual(got["model"], MODELS["qwen38"])
        self.assertEqual(self.swaps, [("qwen4", "qwen38")])
        self.assertEqual(self.gate.status()["loaded"], "qwen38")

    def test_non_json_and_get_paths_pass_through(self):
        status, raw = self.request("GET", "/router/json")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["path"], "/router/json")
        status, raw = self.request("POST", "/tokenize", b"not json")
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(raw)["body"], "not json")

    def test_streams_pass_through_as_they_come(self):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        c.request("POST", "/stream", body=b"{}", headers={"Content-Type": "application/json"})
        r = c.getresponse()
        self.assertEqual(r.status, 200)
        self.assertEqual(r.read(), b"data: 0\n\ndata: 1\n\ndata: 2\n\n")
        c.close()


class Batching(GateCase):
    """A swap waits for the loaded model's work, unless the other model has
    waited longer than max_wait."""
    max_wait = 0.5

    def test_swap_waits_for_running_work_on_the_loaded_model(self):
        slow, slow_out = self.in_thread(self.post, "/slow", {"model": "qwen4"})
        self.assertTrue(self.wait_until(lambda: self.gate.status()["running"] == 1))
        other, other_out = self.in_thread(self.post, "/v1/completions", {"model": "qwen38"})
        self.assertTrue(self.wait_until(lambda: self.gate.status()["waiting"]["qwen38"] == 1))
        time.sleep(0.1)
        self.assertEqual(self.swaps, [], "no swap while the loaded model works")
        self.stub.release.set()
        slow.join(5)
        other.join(5)
        self.assertEqual(slow_out["result"][1]["model"], MODELS["qwen4"])
        self.assertEqual(other_out["result"][1]["model"], MODELS["qwen38"])
        self.assertEqual(self.swaps, [("qwen4", "qwen38")])

    def test_loaded_model_keeps_taking_work_until_the_other_waited_max_wait(self):
        slow, _ = self.in_thread(self.post, "/slow", {"model": "qwen4"})
        self.assertTrue(self.wait_until(lambda: self.gate.status()["running"] == 1))
        other, other_out = self.in_thread(self.post, "/v1/completions", {"model": "qwen38"})
        self.assertTrue(self.wait_until(lambda: self.gate.status()["waiting"]["qwen38"] == 1))
        # before max_wait: a new qwen4 request still runs at once
        status, got = self.post("/v1/completions", {"model": "qwen4"}, timeout=2)
        self.assertEqual(got["model"], MODELS["qwen4"])
        time.sleep(self.max_wait + 0.2)
        # after max_wait: a new qwen4 request waits behind the swap
        late, late_out = self.in_thread(self.post, "/v1/completions", {"model": "qwen4"})
        time.sleep(0.2)
        self.assertNotIn("result", late_out, "qwen4 closed while qwen38 waits too long")
        self.stub.release.set()
        for t in (slow, other, late):
            t.join(5)
        self.assertEqual(other_out["result"][1]["model"], MODELS["qwen38"])
        self.assertEqual(late_out["result"][1]["model"], MODELS["qwen4"])
        self.assertEqual(self.swaps, [("qwen4", "qwen38"), ("qwen38", "qwen4")])

    def test_one_swap_serves_every_waiting_request_of_a_model(self):
        slow, _ = self.in_thread(self.post, "/slow", {"model": "qwen4"})
        self.assertTrue(self.wait_until(lambda: self.gate.status()["running"] == 1))
        others = [self.in_thread(self.post, "/v1/completions", {"model": "qwen38"})
                  for _ in range(3)]
        self.assertTrue(self.wait_until(lambda: self.gate.status()["waiting"]["qwen38"] == 3))
        self.stub.release.set()
        for t, out in others:
            t.join(5)
            self.assertEqual(out["result"][1]["model"], MODELS["qwen38"])
        self.assertEqual(self.swaps, [("qwen4", "qwen38")])


class FailedSwap(GateCase):
    def test_a_failed_swap_answers_503_and_brings_the_old_model_back(self):
        calls = []

        def swap(old, new):
            calls.append((old, new))
            if new == "qwen38":
                raise RuntimeError("qwen38 did not start")

        self.gate.swap = swap
        status, got = self.post("/v1/completions", {"model": "qwen38"})
        self.assertEqual(status, 503)
        self.assertIn("qwen38 did not start", got["error"]["message"])
        self.assertEqual(calls, [("qwen4", "qwen38"), ("qwen38", "qwen4")])
        self.assertEqual(self.gate.status()["loaded"], "qwen4")
        status, got = self.post("/v1/completions", {"model": "qwen4"})
        self.assertEqual(status, 200)


class Status(GateCase):
    def test_status_reports_loaded_queues_and_swaps(self):
        self.post("/v1/completions", {"model": "qwen38"})
        status, raw = self.request("GET", "/gate/json")
        self.assertEqual(status, 200)
        s = json.loads(raw)
        self.assertEqual(s["loaded"], "qwen38")
        self.assertEqual(s["models"], MODELS)
        self.assertFalse(s["swapping"])
        self.assertEqual(s["waiting"], {"qwen4": 0, "qwen38": 0})
        self.assertEqual(s["running"], 0)
        self.assertEqual(s["max_wait"], self.max_wait)
        last = s["swaps"][-1]
        self.assertEqual((last["from"], last["to"]), ("qwen4", "qwen38"))
        self.assertTrue(last["ok"])
        self.assertGreaterEqual(last["seconds"], self.swap_seconds)


if __name__ == "__main__":
    unittest.main()
