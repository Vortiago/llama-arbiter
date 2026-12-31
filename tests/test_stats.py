"""Per-model statistics over time (router/store/stats.py), read from the
router's event log: one `request` event per turn, one `sample` event a minute
per model's pool, and one `swap` event per swap (router/card.py). A row names
its model; a row with no model is the default model's."""
import json
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bin"))

from router.store.events import EventLog
from router.store.stats import ModelStats, RANGES, usual_swap

HOUR = 3600
NOW = 1_000_000 * HOUR + 30 * 60      # half past the hour, so buckets are easy to name
DAY = time.strftime("%Y%m%d", time.localtime(NOW))   # the log file the router writes for NOW


def request(ts, model=None, read=0, cached=0, pre_ms=None, gen=0, tg=None, client=None):
    row = {"ts": ts, "event": "request", "path": "/v1/chat/completions",
           "read_prompt_n": read, "read_cache_n": cached, "gen_n": gen}
    for k, v in (("model", model), ("pre_ms", pre_ms), ("tg", tg), ("client", client)):
        if v is not None:
            row[k] = v
    return row


def sample(ts, model=None, seconds=60.0, up=1):
    """As Samples writes it: model, seconds and up first."""
    row = {"ts": ts, "event": "sample"}
    if model is not None:
        row["model"] = model
    row.update(seconds=seconds, up=up, machine={"cpu": 1})
    return row


def swap(ts, to, seconds, ok=True):
    return {"ts": ts, "event": "swap", "from": "x", "to": to, "ok": ok,
            "seconds": seconds}


class UsualSwap(unittest.TestCase):
    """usual_swap over swap rows as ModelStats keeps them: (ts, fields)."""

    def rows(self, *swaps):
        return [(r["ts"], r) for r in swaps]

    def test_only_the_last_30_days_count(self):
        rows = self.rows(swap(NOW - 31 * 86400, "beta", 50.0), swap(NOW - 10, "beta", 20.0))
        self.assertEqual(usual_swap(rows, NOW), {"beta": 20.0})
        self.assertEqual(usual_swap(rows, NOW, days=40), {"beta": 35.0})

    def test_a_failed_swap_does_not_count(self):
        rows = self.rows(swap(NOW - 10, "beta", 600.0, ok=False))
        self.assertEqual(usual_swap(rows, NOW), {})


class Stats(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="stats-"))
        self.log = EventLog(self.tmp, on=False)
        self.stats = ModelStats(self.log, ["alpha", "beta"], "alpha", utc_offset=0)

    def write(self, rows, end="\n", spacing=(",", ":")):
        with (self.tmp / f"cache-events-{DAY}.jsonl").open("a") as f:
            f.write("\n".join(json.dumps(r, separators=spacing) for r in rows) + end)

    def model(self, summary, name):
        return next(m for m in summary["models"] if m["name"] == name)

    def hour(self, name):
        return self.model(self.stats.summary("hour", now=NOW), name)

    def test_each_model_names_its_colour(self):
        """The stats view gives each model the colour the status does."""
        stats = ModelStats(self.log, ["alpha", "beta"], "alpha", utc_offset=0,
                           colours={"alpha": None, "beta": "green"})
        self.assertEqual([(m["name"], m["colour"]) for m in
                          stats.summary("hour", now=NOW)["models"]],
                         [("alpha", None), ("beta", "green")])
        self.assertIsNone(self.hour("beta")["colour"])

    def test_ranges_end_at_the_bucket_that_holds_now(self):
        s = self.stats.summary("hour", now=NOW)
        self.assertEqual(s["step"], 60)
        t = self.model(s, "alpha")["buckets"]["t"]
        self.assertEqual(len(t), RANGES["hour"][1])
        self.assertEqual(t[-1], NOW)                 # the bucket in progress
        self.assertEqual(t[1] - t[0], 60)
        with self.assertRaises(ValueError):
            self.stats.summary("year", now=NOW)

    def test_counts_requests_and_tokens_per_bucket_and_model(self):
        self.write([request(NOW - 30, "alpha", read=100, cached=900, gen=10),
                    request(NOW + 5, "alpha", read=50, gen=20),
                    request(NOW - 7200, "alpha", read=1),             # outside the hour
                    request(NOW - 125, "beta", read=7, gen=3)])
        alpha, beta = self.hour("alpha"), self.hour("beta")
        self.assertEqual(alpha["buckets"]["requests"][-2:], [1, 1])
        self.assertEqual(beta["buckets"]["requests"][-4], 1)          # [NOW-180, NOW-120)
        self.assertEqual(alpha["totals"]["requests"], 2)
        self.assertEqual((alpha["totals"]["tokens_read"], alpha["totals"]["tokens_cached"],
                          alpha["totals"]["tokens_out"]), (150, 900, 30))
        self.assertEqual(alpha["buckets"]["tokens_out"][-2:], [10, 20])

    def test_a_row_without_a_model_is_the_default_models(self):
        self.write([request(NOW + 1, gen=1), request(NOW + 2, "gone", gen=1)])
        self.assertEqual((self.hour("alpha")["totals"]["requests"],
                          self.hour("beta")["totals"]["requests"]), (1, 0))

    def test_rates_skip_turns_too_short_to_measure(self):
        # Prefill: 256 tokens or more. Generate: 16 tokens or more.
        self.write([request(NOW + 1, read=1000, pre_ms=2000, gen=100, tg=60.0),
                    request(NOW + 2, read=3000, pre_ms=6000 / 1.5, gen=50, tg=40.0),
                    request(NOW + 3, read=2000, pre_ms=4000, gen=200, tg=50.0),
                    request(NOW + 4, read=40, pre_ms=1000, gen=4, tg=5.0)])
        alpha = self.hour("alpha")
        self.assertEqual(alpha["buckets"]["gen_tps"][-1], [40.0, 50.0, 60.0])
        self.assertEqual(alpha["buckets"]["pre_tps"][-1], [500.0, 500.0, 750.0])
        self.assertEqual(alpha["totals"]["gen_tps"], [40.0, 50.0, 60.0])
        self.assertIsNone(alpha["buckets"]["gen_tps"][0])            # nothing measured there

    def test_card_time_comes_from_samples_with_a_backend_up(self):
        # A sample covers the `seconds` before its ts, split at bucket edges.
        self.write([sample(NOW + 30, "alpha"), sample(NOW + 30, "beta", up=0)])
        alpha, beta = self.hour("alpha"), self.hour("beta")
        self.assertEqual(alpha["buckets"]["card_s"][-2:], [30.0, 30.0])
        self.assertEqual(alpha["totals"]["card_s"], 60.0)
        self.assertEqual(beta["totals"]["card_s"], 0)

    def test_an_older_sample_with_no_up_counts(self):
        """Before samples said `up`, a pool sampled only while it ran."""
        self.write([{"ts": NOW + 30, "event": "sample", "seconds": 60.0}])
        self.assertEqual(self.hour("alpha")["totals"]["card_s"], 60.0)

    def test_swaps_in_the_range(self):
        self.write([{"ts": NOW - 7200, "event": "swap", "from": "alpha", "to": "beta",
                     "ok": True, "seconds": 9.0},
                    {"ts": NOW - 100, "event": "swap", "from": "alpha", "to": "beta",
                     "ok": True, "seconds": 21.7, "waiters": 2, "oldest_wait": 23.0},
                    {"ts": NOW - 50, "event": "swap", "from": "beta", "to": "alpha",
                     "ok": True, "seconds": 17.1}])
        s = self.stats.summary("hour", now=NOW)
        self.assertEqual([(w["ts"], w["to"], w["seconds"]) for w in s["swaps"]],
                         [(NOW - 100, "beta", 21.7), (NOW - 50, "alpha", 17.1)])
        self.assertEqual(s["swaps"][0]["waiters"], 2)

    def test_the_usual_swap_is_the_median_of_the_good_swaps_to_each_model(self):
        self.write([swap(NOW - 31 * 86400, "beta", 99.0),       # too old to keep
                    swap(NOW - 30.5 * 86400, "beta", 99.0),     # kept, past 30 days
                    swap(NOW - 900, "beta", 20.0),
                    swap(NOW - 800, "beta", 30.0, ok=False),
                    swap(NOW - 700, "beta", 24.0),
                    swap(NOW - 600, "beta", 22.0),
                    swap(NOW - 500, "alpha", 10.0),
                    swap(NOW - 400, "alpha", 13.0)])
        self.assertEqual(self.stats.usual_swap(now=NOW), {"beta": 22.0, "alpha": 11.5})

    def test_no_swaps_is_no_usual_swap(self):
        self.assertEqual(self.stats.usual_swap(now=NOW), {})

    def test_reads_only_what_was_appended_and_never_half_a_line(self):
        self.write([request(NOW + 1, gen=1)])
        self.assertEqual(self.hour("alpha")["totals"]["requests"], 1)
        self.write([request(NOW + 2, gen=1)], end="")                 # no newline yet
        self.assertEqual(self.hour("alpha")["totals"]["requests"], 1)
        with (self.tmp / f"cache-events-{DAY}.jsonl").open("a") as f:
            f.write("\n")
        self.assertEqual(self.hour("alpha")["totals"]["requests"], 2)

    def test_reads_json_with_any_spacing(self):
        self.write([request(NOW + 1, gen=1), sample(NOW + 30)], spacing=(", ", ": "))
        alpha = self.hour("alpha")
        self.assertEqual((alpha["totals"]["requests"], alpha["totals"]["card_s"]), (1, 60.0))

    def test_counts_requests_per_client(self):
        self.write([request(NOW + 1, client="curl"), request(NOW + 2, client="curl"),
                    request(NOW + 3)])
        self.assertEqual(self.hour("alpha")["totals"]["clients"], {"curl": 2, "other": 1})

    def test_counts_what_each_request_started_from(self):
        """The caches view: how many turns read their whole prompt again."""
        self.write([dict(request(NOW + 1), started="cold"),
                    dict(request(NOW + 2), started="recall"),
                    dict(request(NOW + 3), started="recall"), request(NOW + 4)])
        self.assertEqual(self.hour("alpha")["totals"]["starts"],
                         {"cold": 1, "recall": 2, "other": 1})

    def test_a_start_in_the_old_words_counts_as_the_new_word(self):
        """The history files of an older router name the starts in its words."""
        self.write([dict(request(NOW + 1), started="warm slot"),
                    dict(request(NOW + 2), started="slot"),
                    dict(request(NOW + 3), started="recalled"),
                    dict(request(NOW + 4), started="saved prompt"),
                    dict(request(NOW + 5), started="opening")])
        self.assertEqual(self.hour("alpha")["totals"]["starts"],
                         {"slot": 2, "recall": 1, "opening": 2})

    def test_last_used_is_the_newest_request_even_before_the_range(self):
        self.write([request(NOW - 5 * HOUR, "beta")])
        beta = self.hour("beta")
        self.assertEqual(beta["totals"]["requests"], 0)
        self.assertEqual(beta["last_used"], NOW - 5 * HOUR)

    def test_the_first_read_can_run_in_the_background(self):
        self.write([request(NOW + 1, gen=1)])
        thread = self.stats.read_in_background(now=NOW)
        thread.join(5)
        self.assertEqual(self.hour("alpha")["totals"]["requests"], 1)
        self.assertIsInstance(thread, threading.Thread)


class Endpoint(unittest.TestCase):
    """GET /router/stats?range=... through the real Handler."""

    def serve(self, stats):
        import router
        server = router.Server(("127.0.0.1", 0), router.Handler, stats=stats)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def get(self, url):
        try:
            with urllib.request.urlopen(url, timeout=10) as reply:
                return reply.status, json.load(reply)
        except urllib.error.HTTPError as err:
            return err.code, None

    def test_answers_the_summary_of_a_range(self):
        tmp = Path(tempfile.mkdtemp(prefix="stats-endpoint-"))
        url = self.serve(ModelStats(EventLog(tmp, on=False), ["alpha"], "alpha"))
        status, said = self.get(url + "/router/stats?range=week")
        self.assertEqual((status, said["range"], said["models"][0]["name"]),
                         (200, "week", "alpha"))
        self.assertEqual(self.get(url + "/router/stats")[1]["range"], "day")
        self.assertEqual(self.get(url + "/router/stats?range=year")[0], 400)

    def test_without_an_event_log_there_are_no_stats(self):
        self.assertEqual(self.get(self.serve(None) + "/router/stats")[0], 404)


if __name__ == "__main__":
    unittest.main()
