"""Per-model statistics over time (router/store/stats.py), read from the
event log each model's pool already writes: one `request` event per turn,
one `sample` event a minute while the model is on the card, and one `swap`
event per swap."""
import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bin"))

from router.store.stats import ModelStats, RANGES

HOUR = 3600
NOW = 1_000_000 * HOUR + 30 * 60      # half past the hour, so buckets are easy to name
DAY = time.strftime("%Y%m%d", time.localtime(NOW))   # the log file the router writes for NOW


def request(ts, read=0, cached=0, pre_ms=None, gen=0, gen_ms=None, tg=None, client=None):
    row = {"ts": ts, "event": "request", "path": "/v1/chat/completions",
           "read_prompt_n": read, "read_cache_n": cached, "gen_n": gen}
    for k, v in (("pre_ms", pre_ms), ("gen_ms", gen_ms), ("tg", tg), ("client", client)):
        if v is not None:
            row[k] = v
    return row


class Stats(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="stats-"))
        self.dirs = {"qwen4": self.tmp / "q4", "qwen38": self.tmp / "q38"}
        for d in self.dirs.values():
            d.mkdir()
        self.stats = ModelStats(self.dirs, ids={"qwen4": "qwen4-35b-a3b-mtp"}, utc_offset=0)

    def write(self, model, rows, end="\n"):
        path = self.dirs[model] / f"cache-events-{DAY}.jsonl"
        with path.open("a") as f:
            f.write("\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + end)

    def model(self, summary, name):
        return next(m for m in summary["models"] if m["name"] == name)

    def test_ranges_end_at_the_bucket_that_holds_now(self):
        s = self.stats.summary("hour", now=NOW)
        self.assertEqual(s["step"], 60)
        t = self.model(s, "qwen4")["buckets"]["t"]
        self.assertEqual(len(t), RANGES["hour"][1])
        self.assertEqual(t[-1], NOW)                 # the bucket in progress
        self.assertEqual(t[1] - t[0], 60)
        with self.assertRaises(ValueError):
            self.stats.summary("year", now=NOW)

    def test_counts_requests_and_tokens_per_bucket_and_model(self):
        self.write("qwen4", [request(NOW - 30, read=100, cached=900, gen=10),
                             request(NOW + 5, read=50, gen=20),
                             request(NOW - 7200, read=1)])           # outside the hour
        self.write("qwen38", [request(NOW - 125, read=7, gen=3)])
        s = self.stats.summary("hour", now=NOW)
        q4, q38 = self.model(s, "qwen4"), self.model(s, "qwen38")
        self.assertEqual(q4["id"], "qwen4-35b-a3b-mtp")
        self.assertEqual(q38["id"], "qwen38")                       # no id given: the name
        self.assertEqual(q4["buckets"]["requests"][-2:], [1, 1])
        self.assertEqual(q38["buckets"]["requests"][-4], 1)        # [NOW-180, NOW-120)
        self.assertEqual(q4["totals"]["requests"], 2)
        self.assertEqual((q4["totals"]["tokens_read"], q4["totals"]["tokens_cached"],
                          q4["totals"]["tokens_out"]), (150, 900, 30))
        self.assertEqual(q4["buckets"]["tokens_out"][-2:], [10, 20])

    def test_rates_skip_turns_too_short_to_measure(self):
        # Prefill: 256 tokens or more. Generate: 16 tokens or more.
        self.write("qwen4", [request(NOW + 1, read=1000, pre_ms=2000, gen=100, tg=60.0),
                             request(NOW + 2, read=3000, pre_ms=6000 / 1.5, gen=50, tg=40.0),
                             request(NOW + 3, read=2000, pre_ms=4000, gen=200, tg=50.0),
                             request(NOW + 4, read=40, pre_ms=1000, gen=4, tg=5.0)])
        q4 = self.model(self.stats.summary("hour", now=NOW), "qwen4")
        self.assertEqual(q4["buckets"]["gen_tps"][-1], [40.0, 50.0, 60.0])
        self.assertEqual(q4["buckets"]["pre_tps"][-1], [500.0, 500.0, 750.0])
        self.assertEqual(q4["totals"]["gen_tps"], [40.0, 50.0, 60.0])
        self.assertIsNone(q4["buckets"]["gen_tps"][0])               # nothing measured there

    def test_card_time_comes_from_samples_split_at_bucket_edges(self):
        # A sample covers the `seconds` before its ts.
        self.write("qwen4", [{"ts": NOW + 30, "event": "sample", "seconds": 60.0}])
        q4 = self.model(self.stats.summary("hour", now=NOW), "qwen4")
        self.assertEqual(q4["buckets"]["card_s"][-2:], [30.0, 30.0])
        self.assertEqual(q4["totals"]["card_s"], 60.0)

    def test_swaps_in_the_range_from_every_log(self):
        self.write("qwen38", [{"ts": NOW - 100, "event": "swap", "from": "qwen4", "to": "qwen38",
                               "ok": True, "seconds": 21.7, "waiters": 2, "oldest_wait": 23.0}])
        self.write("qwen4", [{"ts": NOW - 50, "event": "swap", "from": "qwen38", "to": "qwen4",
                              "ok": True, "seconds": 17.1},
                             {"ts": NOW - 7200, "event": "swap", "from": "qwen4", "to": "qwen38",
                              "ok": True, "seconds": 9.0}])
        s = self.stats.summary("hour", now=NOW)
        self.assertEqual([(w["ts"], w["to"], w["seconds"]) for w in s["swaps"]],
                         [(NOW - 100, "qwen38", 21.7), (NOW - 50, "qwen4", 17.1)])
        self.assertEqual(s["swaps"][0]["waiters"], 2)

    def test_reads_only_what_was_appended_and_never_half_a_line(self):
        self.write("qwen4", [request(NOW + 1, gen=1)])
        self.assertEqual(self.model(self.stats.summary("hour", now=NOW), "qwen4")["totals"]["requests"], 1)
        self.write("qwen4", [request(NOW + 2, gen=1)], end="")       # no newline yet
        self.assertEqual(self.model(self.stats.summary("hour", now=NOW), "qwen4")["totals"]["requests"], 1)
        with (self.dirs["qwen4"] / f"cache-events-{DAY}.jsonl").open("a") as f:
            f.write("\n")
        self.assertEqual(self.model(self.stats.summary("hour", now=NOW), "qwen4")["totals"]["requests"], 2)

    def test_reads_json_with_any_spacing(self):
        path = self.dirs["qwen4"] / f"cache-events-{DAY}.jsonl"
        path.write_text(json.dumps(request(NOW + 1, gen=1)) + "\n"
                        + json.dumps({"ts": NOW + 30, "event": "sample", "seconds": 60.0}) + "\n")
        q4 = self.model(self.stats.summary("hour", now=NOW), "qwen4")
        self.assertEqual((q4["totals"]["requests"], q4["totals"]["card_s"]), (1, 60.0))

    def test_counts_requests_per_client(self):
        self.write("qwen4", [request(NOW + 1, client="curl"), request(NOW + 2, client="curl"),
                             request(NOW + 3)])
        q4 = self.model(self.stats.summary("hour", now=NOW), "qwen4")
        self.assertEqual(q4["totals"]["clients"], {"curl": 2, "other": 1})

    def test_last_used_is_the_newest_request_even_before_the_range(self):
        self.write("qwen38", [request(NOW - 5 * HOUR)])
        q38 = self.model(self.stats.summary("hour", now=NOW), "qwen38")
        self.assertEqual(q38["totals"]["requests"], 0)
        self.assertEqual(q38["last_used"], NOW - 5 * HOUR)


if __name__ == "__main__":
    unittest.main()
