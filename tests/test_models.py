"""Two models that take turns on the card: the router's model scheduler
(router/models.py), and the router serving both through it.

The scheduler is driven by threads with a swap that records its calls. The
router cases put the real Handler in front of two pools, one stub backend
each, and swap by pointing the server at the other pool, as __main__ does
after the real swap has restarted the backend.
"""
import http.client
import json
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bin"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from router.models import Models
from test_end_to_end import EndToEnd, wait_for, pool_threads

MODELS = {"qwen4": "qwen4-35b-a3b-mtp", "qwen38": "qwen3.8-flash-next-mtp"}


class Scheduler(unittest.TestCase):
    max_wait = 30.0

    def setUp(self):
        self.swaps = []
        self.models = Models(MODELS, loaded="qwen4", swap=self.swap, max_wait=self.max_wait)

    def swap(self, old, new):
        self.swaps.append((old, new))
        time.sleep(0.05)

    def work(self, want, hold=None):
        """Run one request for `want` on a thread: enter, wait for `hold`,
        leave. The thread's result is (error, the model loaded while it ran)."""
        out = {}

        def run():
            error = self.models.enter(self.models.model_set(want))
            if error:
                out["result"] = (error, None)
                return
            out["result"] = (None, self.models.loaded)
            if hold:
                hold.wait(10)
            self.models.leave()

        t = threading.Thread(target=run, daemon=True)
        t.start()
        return t, out

    def status(self):
        return self.models.status()

    def test_a_model_is_named_by_id_by_set_or_by_id_without_mtp(self):
        for name in ("qwen3.8-flash-next-mtp", "qwen38", "Qwen3.8-Flash-Next"):
            self.assertEqual(self.models.model_set(name), "qwen38", name)
        self.assertEqual(self.models.model_set("qwen4-35b-a3b"), "qwen4")
        self.assertIsNone(self.models.model_set("gpt-4"))
        self.assertIsNone(self.models.model_set(None))

    def test_no_known_model_runs_on_the_loaded_one(self):
        t, out = self.work(None)
        t.join(5)
        self.assertEqual(out["result"], (None, "qwen4"))
        self.assertEqual(self.swaps, [])

    def test_lists_every_model_with_its_load_state(self):
        listing = self.models.model_list()
        self.assertEqual(listing["object"], "list")
        got = {m["id"]: m["status"]["value"] for m in listing["data"]}
        self.assertEqual(got, {MODELS["qwen4"]: "loaded", MODELS["qwen38"]: "unloaded"})

    def test_swap_waits_for_running_work_on_the_loaded_model(self):
        hold = threading.Event()
        slow, _ = self.work("qwen4", hold)
        self.assertTrue(wait_for(lambda: self.status()["running"] == 1))
        other, out = self.work("qwen38")
        self.assertTrue(wait_for(lambda: self.status()["waiting"]["qwen38"] == 1))
        time.sleep(0.1)
        self.assertEqual(self.swaps, [], "no swap while the loaded model works")
        hold.set()
        slow.join(5)
        other.join(5)
        self.assertEqual(out["result"], (None, "qwen38"))
        self.assertEqual(self.swaps, [("qwen4", "qwen38")])

    def test_one_swap_serves_every_waiting_request_of_a_model(self):
        hold = threading.Event()
        slow, _ = self.work("qwen4", hold)
        self.assertTrue(wait_for(lambda: self.status()["running"] == 1))
        others = [self.work("qwen38") for _ in range(3)]
        self.assertTrue(wait_for(lambda: self.status()["waiting"]["qwen38"] == 3))
        hold.set()
        for t, out in others:
            t.join(5)
            self.assertEqual(out["result"], (None, "qwen38"))
        self.assertEqual(self.swaps, [("qwen4", "qwen38")])

    def test_status_reports_loaded_queues_and_swaps(self):
        t, _ = self.work("qwen38")
        t.join(5)
        s = self.status()
        self.assertEqual(s["loaded"], "qwen38")
        self.assertEqual(s["models"], MODELS)
        self.assertFalse(s["swapping"])
        self.assertEqual(s["waiting"], {"qwen4": 0, "qwen38": 0})
        self.assertEqual(s["running"], 0)
        self.assertEqual(s["max_wait"], self.max_wait)
        last = s["swaps"][-1]
        self.assertEqual((last["from"], last["to"], last["ok"]), ("qwen4", "qwen38", True))
        self.assertGreaterEqual(last["seconds"], 0.05)

    def test_each_swap_is_reported_with_the_requests_it_kept_waiting(self):
        reported = []
        self.models.on_swap = reported.append
        hold = threading.Event()
        slow, _ = self.work("qwen4", hold)
        self.assertTrue(wait_for(lambda: self.status()["running"] == 1))
        others = [self.work("qwen38") for _ in range(2)]
        self.assertTrue(wait_for(lambda: self.status()["waiting"]["qwen38"] == 2))
        time.sleep(0.2)
        hold.set()
        for t, _ in others:
            t.join(5)
        self.assertEqual(len(reported), 1)
        r = reported[0]
        self.assertEqual((r["from"], r["to"], r["ok"], r["waiters"]), ("qwen4", "qwen38", True, 2))
        self.assertGreaterEqual(r["oldest_wait"], 0.2)
        self.assertGreaterEqual(r["oldest_wait"], r["seconds"])

    def test_a_failed_swap_answers_its_waiters_and_brings_the_old_model_back(self):
        calls = []

        def swap(old, new):
            calls.append((old, new))
            if new == "qwen38":
                raise RuntimeError("qwen38 did not start")

        self.models.swap = swap
        t, out = self.work("qwen38")
        t.join(5)
        error, _ = out["result"]
        self.assertIn("qwen38 did not start", error)
        self.assertEqual(calls, [("qwen4", "qwen38"), ("qwen38", "qwen4")])
        self.assertEqual(self.status()["loaded"], "qwen4")
        self.assertFalse(self.status()["swaps"][-1]["ok"])


class MaxWait(Scheduler):
    max_wait = 0.5

    def test_loaded_model_keeps_taking_work_until_the_other_waited_max_wait(self):
        hold = threading.Event()
        slow, _ = self.work("qwen4", hold)
        self.assertTrue(wait_for(lambda: self.status()["running"] == 1))
        other, other_out = self.work("qwen38")
        self.assertTrue(wait_for(lambda: self.status()["waiting"]["qwen38"] == 1))
        # before max_wait: a new qwen4 request runs at once
        early, early_out = self.work("qwen4")
        early.join(2)
        self.assertEqual(early_out["result"], (None, "qwen4"))
        time.sleep(self.max_wait + 0.2)
        # after max_wait: a new qwen4 request waits behind the swap
        late, late_out = self.work("qwen4")
        time.sleep(0.2)
        self.assertNotIn("result", late_out, "qwen4 is closed while qwen38 waits too long")
        hold.set()
        for t in (slow, other, late):
            t.join(5)
        self.assertEqual(other_out["result"], (None, "qwen38"))
        self.assertEqual(late_out["result"], (None, "qwen4"))
        self.assertEqual(self.swaps, [("qwen4", "qwen38"), ("qwen38", "qwen4")])


class RouterServesBoth(EndToEnd):
    """The Handler with a Models: /v1/models, the request's model, a swap."""

    def setUp(self):
        super().setUp()
        self.pools_by_model = {
            "qwen4": self.pool([self.stub("q4", 0, model=MODELS["qwen4"])]),
            "qwen38": self.pool([self.stub("q38", 0, model=MODELS["qwen38"])]),
        }
        self.swaps = []

        def swap(old, new):
            self.swaps.append((old, new))
            self.server.pool = self.pools_by_model[new]

        self.url = self.serve(self.pools_by_model["qwen4"])
        self.server = self.servers[-1][0]
        self.server.models = Models(MODELS, loaded="qwen4", swap=swap, max_wait=30)

    def request(self, method, path, body=None):
        port = int(self.url.rsplit(":", 1)[1])
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        data = json.dumps(body).encode() if body is not None else None
        c.request(method, path, body=data,
                  headers={"Content-Type": "application/json"} if data else {})
        r = c.getresponse()
        raw = r.read()
        c.close()
        return r.status, raw

    def chat(self, model):
        body = {"messages": [{"role": "user", "content": "hello"}], "max_tokens": 2}
        if model:
            body["model"] = model
        return self.request("POST", "/v1/chat/completions", body)

    def test_v1_models_lists_both_models(self):
        for path in ("/v1/models", "/models"):
            status, raw = self.request("GET", path)
            self.assertEqual(status, 200)
            got = {m["id"]: m["status"]["value"] for m in json.loads(raw)["data"]}
            self.assertEqual(got, {MODELS["qwen4"]: "loaded", MODELS["qwen38"]: "unloaded"})

    def test_the_loaded_model_answers_without_a_swap(self):
        for model in (MODELS["qwen4"], None, "gpt-4"):
            status, _ = self.chat(model)
            self.assertEqual(status, 200)
        self.assertEqual(self.swaps, [])
        self.assertEqual(len(self.q38.answers), 0)

    def test_the_other_model_swaps_and_answers_there(self):
        status, _ = self.chat("qwen3.8-flash-next")
        self.assertEqual(status, 200)
        self.assertEqual(self.swaps, [("qwen4", "qwen38")])
        self.assertEqual(len(self.q38.answers), 1)
        self.assertEqual(len(self.q4.answers), 0)
        status, raw = self.request("GET", "/router/models")
        self.assertEqual(json.loads(raw)["loaded"], "qwen38")

    def test_stats_serve_each_models_numbers_for_a_range(self):
        import tempfile
        from router.store.stats import ModelStats
        tmp = Path(tempfile.mkdtemp(prefix="router-stats-"))
        day = time.strftime("%Y%m%d")
        for m in MODELS:
            (tmp / m).mkdir()
        (tmp / "qwen4" / f"cache-events-{day}.jsonl").write_text(json.dumps(
            {"ts": time.time(), "event": "request", "read_prompt_n": 10, "gen_n": 2}) + "\n")
        self.server.stats = ModelStats({m: tmp / m for m in MODELS}, ids=MODELS)
        status, raw = self.request("GET", "/router/stats?range=hour")
        self.assertEqual(status, 200)
        got = {m["name"]: m["totals"]["requests"] for m in json.loads(raw)["models"]}
        self.assertEqual(got, {"qwen4": 1, "qwen38": 0})
        status, _ = self.request("GET", "/router/stats?range=year")
        self.assertEqual(status, 400)
        status, raw = self.request("GET", "/router/stats")
        self.assertEqual((status, json.loads(raw)["range"]), (200, "day"))

    def test_without_an_event_log_there_are_no_stats(self):
        self.server.stats = None
        status, _ = self.request("GET", "/router/stats")
        self.assertEqual(status, 404)

    def test_without_models_there_is_no_model_state(self):
        self.server.models = None
        status, raw = self.request("GET", "/router/models")
        self.assertEqual(status, 404)


class PoolClose(EndToEnd):
    def test_close_stops_the_watch_loop(self):
        made = self.pool([self.stub("a", 0)])
        self.assertTrue(pool_threads())
        made.close()
        self.assertTrue(wait_for(lambda: not pool_threads(), patience=5.0))



class SwapWiring(EndToEnd):
    """__main__.model_swapper: a swap parks, runs SWAP_CMD and points the
    server at a pool on the new model's RUN."""

    def test_swap_runs_the_command_and_moves_the_server_to_the_new_models_pool(self):
        import tempfile
        import router.__main__ as main
        spec = self.stub("gpu0_0", 0, model=MODELS["qwen4"])
        tmp = Path(tempfile.mkdtemp(prefix="router-models-"))
        table = tmp / "backends.json"
        table.write_text(json.dumps([dict(spec, node=0)]))
        calls = tmp / "calls"
        cmd = tmp / "swap.sh"
        cmd.write_text(f'#!/bin/sh\necho "$1 $2" >> {calls}\n')
        cmd.chmod(0o755)
        runs = {m: tmp / m for m in MODELS}
        for r in runs.values():
            (r / "slots").mkdir(parents=True)
        env = {"ROUTER_BACKENDS": str(table), "RUN": str(runs["qwen4"]),
               "SWAP_CMD": str(cmd), "MODEL_SET": "qwen4", "MODEL_STATE": str(tmp / "loaded"),
               "ROUTER_MODELS": json.dumps({m: {"id": MODELS[m], "run": str(runs[m]),
                                                "block_dir": str(runs[m] / "blocks")}
                                            for m in MODELS})}
        old = self.pool([spec])

        class Srv:
            pool = old

        server = Srv()
        models = main.model_swapper(server, env)
        self.assertEqual((tmp / "loaded").read_text(), "qwen4\n")
        models.swap("qwen4", "qwen38")
        self.pools.append(server.pool)
        self.assertIsNot(server.pool, old)
        self.assertTrue(old.closed)
        self.assertEqual(Path(server.pool.store.run), runs["qwen38"])
        self.assertIs(server.pool.history, old.history)
        self.assertEqual(calls.read_text(), "qwen4 qwen38\n")
        self.assertEqual((tmp / "loaded").read_text(), "qwen38\n")
        # A swap goes into the event log of the model now loaded, which the
        # models view reads (router/store/stats.py).
        models.on_swap({"from": "qwen4", "to": "qwen38", "ok": True, "seconds": 1.5,
                        "waiters": 1, "oldest_wait": 2.0, "at": "x", "error": None})
        server.pool.events.flush()
        rows = [json.loads(line) for f in runs["qwen38"].glob("cache-events-*.jsonl")
                for line in f.read_text().splitlines()]
        swaps = [r for r in rows if r["event"] == "swap"]
        self.assertEqual([(s["from"], s["to"], s["seconds"], s["waiters"]) for s in swaps],
                         [("qwen4", "qwen38", 1.5, 1)])

    @staticmethod
    def pool_logging_to(directory, on=True):
        """What model_stats reads of a pool: its event log."""
        from types import SimpleNamespace
        return SimpleNamespace(events=SimpleNamespace(on=on, directory=Path(directory)))

    def test_stats_read_each_models_event_log(self):
        import router.__main__ as main
        sets = {m: {"id": MODELS[m], "run": f"/runs/{m}", "block_dir": None} for m in MODELS}
        stats = main.model_stats({"ROUTER_MODELS": json.dumps(sets)}, self.pool_logging_to("/runs/qwen4"))
        self.assertEqual({m: str(d) for m, d in stats.directories.items()},
                         {m: f"/runs/{m}" for m in MODELS})
        self.assertEqual(stats.ids, MODELS)

    def test_one_model_has_stats_from_its_pool_log(self):
        import router.__main__ as main
        stats = main.model_stats({}, self.pool_logging_to("/run"))
        self.assertEqual(list(stats.directories.values()), [Path("/run")])

    def test_no_event_log_no_stats(self):
        import router.__main__ as main
        self.assertIsNone(main.model_stats({}, self.pool_logging_to("/run", on=False)))

    def test_one_model_needs_no_swapper(self):
        import router.__main__ as main
        self.assertIsNone(main.model_swapper(object(), {}))

    def test_each_model_has_its_own_backend_table(self):
        # Both models' processes stay alive, so each has its own port.
        import tempfile
        import router.__main__ as main
        q4 = self.stub("gpu0_0", 0, model=MODELS["qwen4"])
        q38 = self.stub("gpu0_0", 0, model=MODELS["qwen38"])
        tmp = Path(tempfile.mkdtemp(prefix="router-models-"))
        tables = {}
        for m, spec in (("qwen4", q4), ("qwen38", q38)):
            tables[m] = tmp / f"backends-{m}.json"
            tables[m].write_text(json.dumps([dict(spec, node=0)]))
            (tmp / m / "slots").mkdir(parents=True)
        cmd = tmp / "swap.sh"
        cmd.write_text("#!/bin/sh\n")
        cmd.chmod(0o755)
        env = {"ROUTER_BACKENDS": str(tables["qwen4"]), "RUN": str(tmp / "qwen4"),
               "SWAP_CMD": str(cmd), "MODEL_SET": "qwen4",
               "ROUTER_MODELS": json.dumps({m: {"id": MODELS[m], "run": str(tmp / m),
                                                "block_dir": None, "backends": str(tables[m])}
                                            for m in MODELS})}
        old = self.pool([q4])

        class Srv:
            pool = old

        server = Srv()
        main.model_swapper(server, env).swap("qwen4", "qwen38")
        self.pools.append(server.pool)
        self.assertEqual([be["url"] for be in server.pool.backends], [q38["url"]])


if __name__ == "__main__":
    unittest.main()
