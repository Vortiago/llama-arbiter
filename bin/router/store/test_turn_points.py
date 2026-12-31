"""Every kept turn as a point, per model (store/turn_points.py), and
GET /router/turns."""
import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from router.store.events import EventLog
from router.store.stats import KEEP, ModelStats

NOW = 1_000_000 * 3600 + 1800
DAY = time.strftime("%Y%m%d", time.localtime(NOW))


def request(ts, model=None, **fields):
    row = {"ts": ts, "event": "request", "path": "/v1/chat/completions"}
    if model is not None:
        row["model"] = model
    row.update(fields)
    return row


class TurnPoints(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="turns-"))
        self.stats = ModelStats(EventLog(self.tmp, on=False), ["alpha", "beta"],
                                "alpha", utc_offset=0)

    def write(self, *rows):
        with (self.tmp / f"cache-events-{DAY}.jsonl").open("a") as f:
            f.write("".join(json.dumps(r) + "\n" for r in rows))

    def model(self, name, range_name=None):
        turns = self.stats.turns(range_name, now=NOW)
        return next(m for m in turns["models"] if m["name"] == name)

    def test_the_whole_kept_log_by_default(self):
        turns = self.stats.turns(now=NOW)
        self.assertEqual((turns["start"], turns["now"]), (NOW - KEEP, NOW))

    def test_models_in_the_routers_order_even_with_no_turns(self):
        self.write(request(NOW - 5, "beta", gen_n=1))
        turns = self.stats.turns(now=NOW)
        self.assertEqual([m["name"] for m in turns["models"]], ["alpha", "beta"])
        self.assertEqual(turns["models"][0], {"name": "alpha", "t": [], "write": [],
                                              "read": [], "ctx": [], "wait": []})

    def test_one_column_entry_per_turn(self):
        self.write(request(NOW - 100, read_prompt_n=1000, pre_ms=2000, gen_n=100,
                           tg=60.04, ctx=5000, waited=1.26),
                   request(NOW - 50.7, read_prompt_n=3000, pre_ms=7000, gen_n=50,
                           tg=40.0, ctx=9000, waited=0.0))
        alpha = self.model("alpha")
        self.assertEqual(alpha["t"], [KEEP - 100, KEEP - 51])
        self.assertEqual(alpha["write"], [60.0, 40.0])
        self.assertEqual(alpha["read"], [500.0, 428.6])
        self.assertEqual(alpha["ctx"], [5000, 9000])
        self.assertEqual(alpha["wait"], [1.3, 0.0])

    def test_a_turn_too_short_to_measure_has_no_rate(self):
        # The same rules as the summary's rates: 256 tokens read, 16 written.
        self.write(request(NOW - 3, read_prompt_n=256, pre_ms=1000, gen_n=16, tg=30.0),
                   request(NOW - 2, read_prompt_n=255, pre_ms=1000, gen_n=15, tg=30.0),
                   request(NOW - 1, read_prompt_n=1000, gen_n=100))
        alpha = self.model("alpha")
        self.assertEqual(alpha["write"], [30.0, None, None])
        self.assertEqual(alpha["read"], [256.0, None, None])

    def test_an_older_row_has_no_context_or_wait(self):
        self.write(request(NOW - 1, gen_n=1))
        alpha = self.model("alpha")
        self.assertEqual((alpha["ctx"], alpha["wait"]), ([None], [None]))

    def test_the_wait_is_the_whole_wait_card_and_swap_included(self):
        # waited is only the wait for a backend; wait_ms adds the card and swaps.
        self.write(request(NOW - 1, gen_n=1, waited=0.5, wait_ms=42_340))
        self.assertEqual(self.model("alpha")["wait"], [42.3])

    def test_a_row_without_the_whole_wait_has_the_backend_wait(self):
        self.write(request(NOW - 1, gen_n=1, waited=1.26))
        self.assertEqual(self.model("alpha")["wait"], [1.3])

    def test_a_row_of_no_wait_at_all_shows_none(self):
        self.write(request(NOW - 1, gen_n=1, ctx=100))
        self.assertEqual(self.model("alpha")["wait"], [None])

    def test_a_row_of_a_model_no_longer_served_is_dropped(self):
        self.write(request(NOW - 2, "gone", gen_n=1), request(NOW - 1, "beta", gen_n=1))
        turns = self.stats.turns(now=NOW)
        self.assertEqual([len(m["t"]) for m in turns["models"]], [0, 1])

    def test_a_range_cuts_the_start(self):
        self.write(request(NOW - 7200, gen_n=1), request(NOW - 10, gen_n=1))
        turns = self.stats.turns("hour", now=NOW)
        self.assertEqual(turns["start"], NOW - 3600)
        self.assertEqual(self.model("alpha", "hour")["t"], [3590])

    def test_an_unknown_range_is_refused(self):
        with self.assertRaises(ValueError):
            self.stats.turns("year", now=NOW)


class Endpoint(unittest.TestCase):
    """GET /router/turns through the real Handler."""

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

    def test_answers_the_columns_of_each_model(self):
        tmp = Path(tempfile.mkdtemp(prefix="turns-endpoint-"))
        url = self.serve(ModelStats(EventLog(tmp, on=False), ["alpha"], "alpha"))
        status, said = self.get(url + "/router/turns")
        self.assertEqual(status, 200)
        self.assertEqual(set(said), {"start", "now", "models"})
        self.assertEqual(set(said["models"][0]),
                         {"name", "t", "write", "read", "ctx", "wait"})
        status, said = self.get(url + "/router/turns?range=week")
        self.assertEqual(status, 200)
        self.assertAlmostEqual(said["now"] - said["start"], 7 * 86400, delta=1)

    def test_a_bad_range_is_refused(self):
        tmp = Path(tempfile.mkdtemp(prefix="turns-endpoint-"))
        url = self.serve(ModelStats(EventLog(tmp, on=False), ["alpha"], "alpha"))
        self.assertEqual(self.get(url + "/router/turns?range=year")[0], 400)

    def test_without_an_event_log_there_are_no_turns(self):
        self.assertEqual(self.get(self.serve(None) + "/router/turns")[0], 404)


if __name__ == "__main__":
    unittest.main()
