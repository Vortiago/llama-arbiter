"""The logic of tools/path-bench.py that needs no server.

Each case gives the rows or replies a run would see and checks what the tool
makes of them: which request events count, the rates it reports, and the
order of the reads in a round.
"""
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "path_bench", Path(__file__).resolve().parent.parent / "tools" / "path-bench.py")
path_bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(path_bench)

BUILD = "11472 (0084821ea)"


def event(**over):
    base = {"event": "request", "ts": 100.0, "build": BUILD, "path": "/v1/chat/completions",
            "backend": "gpu0_0", "serving": "gpu0_0", "took": 10.0}
    base.update(over)
    return base


class RequestRows(unittest.TestCase):
    def write(self, lines):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "cache-events-20261202.jsonl"
        path.write_text("".join(lines))
        return [str(path)]

    def test_keeps_requests_of_the_build_inside_the_window(self):
        files = self.write([
            json.dumps(event(ts=50.0)) + "\n",                      # before the window
            json.dumps(event(ts=150.0)) + "\n",                     # inside
            json.dumps(event(ts=150.0, build="other")) + "\n",      # other build
            json.dumps({"event": "sample", "ts": 150.0}) + "\n",    # not a request
            json.dumps(event(ts=250.0)) + "\n",                     # after
        ])
        rows = path_bench.request_rows(files, BUILD, 100.0, 200.0)
        self.assertEqual([r["ts"] for r in rows], [150.0])

    def test_reads_compact_and_spaced_json_alike(self):
        files = self.write([json.dumps(event(ts=150.0), separators=(",", ":")) + "\n",
                            json.dumps(event(ts=160.0)) + "\n"])
        self.assertEqual(len(path_bench.request_rows(files, BUILD, 0.0, 1e12)), 2)


class RequestSummary(unittest.TestCase):
    def test_read_rate_counts_reads_of_1000_tokens_or_more(self):
        rows = [event(backend="cpu1_0", read_prompt_n=2000, pre_ms=50_000.0),
                event(backend="cpu1_0", read_prompt_n=999, pre_ms=1.0)]
        out = path_bench.summarize_requests(rows)
        self.assertEqual(out["read"]["cpu1_0"], [40.0])

    def test_generate_rate_by_server_and_reader_load(self):
        rows = [event(gen_n=300, gen_ms=10_000.0, readers_on_node=1),
                event(gen_n=63, gen_ms=1_000.0, readers_on_node=0),
                event(path="/v1/systemone", gen_n=300, gen_ms=1_000.0)]
        out = path_bench.summarize_requests(rows)
        self.assertEqual(out["generate"], {("gpu0_0", 1): [30.0]})

    def test_systemone_seconds_by_reader(self):
        rows = [event(path="/v1/systemone", backend="cpu0_0", took=40.0)]
        self.assertEqual(path_bench.summarize_requests(rows)["systemone"], {"cpu0_0": [40.0]})

    def test_acceptance_is_kept_as_the_router_logs_it(self):
        # the router logs acceptance in percent already
        out = path_bench.summarize_requests([event(accept=72.0)])
        self.assertEqual(out["acceptance"], [72.0])


class ReadRate(unittest.TestCase):
    def test_rate_and_size_from_completion_timings(self):
        reply = {"timings": {"prompt_n": 14704, "prompt_ms": 346_282.0, "cache_n": 0}}
        self.assertEqual(path_bench.read_rate(reply), (14704, 14704 / 346.282, 0))


class ReadOrder(unittest.TestCase):
    def test_odd_rounds_go_up_and_even_rounds_go_down(self):
        self.assertEqual(path_bench.read_order(1, [3500, 12000]), [3500, 12000])
        self.assertEqual(path_bench.read_order(2, [3500, 12000]), [12000, 3500])
        self.assertEqual(path_bench.read_order(3, [3500, 12000]), [3500, 12000])


if __name__ == "__main__":
    unittest.main()
