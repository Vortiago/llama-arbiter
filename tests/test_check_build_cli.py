"""tools/check-build.py: the whole run, against a fake router, fake servers and
a fake llama-perplexity."""
import contextlib
import functools
import importlib.util
import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_build_fakes import ROOT, CardCase, alive, card, script, server  # noqa: E402
from check_build import steps  # noqa: E402
from test_check_build_scores import LOG  # noqa: E402

CLI = ROOT / "tools" / "check-build.py"
spec = importlib.util.spec_from_file_location("check_build_cli", CLI)
cli = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cli)

# KLD is the distance that it prints, and SLEEP the seconds that a run takes.
PERPLEXITY = f"""#!{sys.executable}
import json, os, sys, time
here = os.path.dirname(os.path.abspath(__file__))
with open(os.path.dirname(here) + "/scores.jsonl", "a") as out:
    out.write(json.dumps(dict(build=os.path.basename(here), pid=os.getpid(), args=sys.argv, env=dict(os.environ))) + "\\n")
time.sleep(float(os.environ.get("SLEEP", 0)))
if "--save-all-logits" in sys.argv:
    open(sys.argv[-1], "w").write("reference")
else:
    print({LOG!r}.replace("0.001081", os.environ.get("KLD", "0.001081")))
"""
ONE_HOLD = ["hold alpha", "drain a", "restart a", "resume a", "release"]
NO_STOP = ["hold alpha", "drain a", "resume a", "release"]


class CliCase(CardCase):
    def setUp(self):
        super().setUp()
        for build in ("live", "new"):
            script(self.root / build / "llama-perplexity", PERPLEXITY)
        (self.root / "new" / "libold.so").symlink_to("gone")
        self.out = self.root / "out"
        self.router.rows[1]["url"] = self.router.rows[0]["url"]
        self.rows("live-rows.json")
        for module, name, value in ((steps, "EVERY", 0.05), (steps, "TRIES", 2), (server, "LOOK_EVERY", 0.05)):
            patch = mock.patch.object(module, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def rows(self, name, *words):
        launch = " ".join(["launch.sh", f"SERVER_MTP={self.root}/live/llama-server", *words])
        path = self.root / name
        path.write_text(json.dumps({"models": {"alpha": {"effort_map": "medium=high"}}, "backends": [
            {"name": row, "model": model, "url": f"http://127.0.0.1:{self.live_port}", "launch": launch}
            for row, model in (("a", "alpha"), ("b", "beta"))]}))
        return path

    def check(self, *more, models="a", out=None, **card_options):
        """Run the command. Returns its exit code and what it printed."""
        said = io.StringIO()
        argv = ["run", "--new", self.root / "new", "--root", self.root, "--router", self.router.url,
                "--lock", self.root / "gap.lock", "--port", self.test_port, "--rows", self.root / "live-rows.json",
                "--models", models, "--out", out or self.out, *more]
        a_card = functools.partial(card.Card, **{"poll": 0.05, "quiet": 0, **card_options})
        with contextlib.redirect_stdout(said), contextlib.redirect_stderr(said):
            try:
                code = cli.main([str(word) for word in argv], card=a_card)
            except SystemExit as end:
                code = end.code
        return code, said.getvalue()

    def new_rows(self, *words):
        return "--new-rows", self.rows("new-rows.json", *words)

    def score_runs(self):
        path = self.root / "scores.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def marks(self, said, row="a"):
        """{check: PASS, FAIL or NOT RUN} from the table."""
        lines = [line.split("  ") for line in said.splitlines() if f"  {row}  " in line]
        return {next(filter(None, line[2:])).strip(): line[0].strip() for line in lines}


class TheRun(CliCase):
    def test_a_build_like_the_live_one_passes_in_one_hold(self):
        before = self.live_pid()
        code, said = self.check()
        self.assertEqual(code, 0, said)
        self.assertEqual(self.events(), ONE_HOLD)
        self.assert_live_again(before)
        self.assertEqual(set(self.marks(said).values()), {"PASS"})
        self.assertEqual(len(self.marks(said)), 11)
        self.assertRegex(said, r"(?m)^PASS: all 11 checks")
        self.assertRegex(said, r"(?m)^Not checked: b$")
        self.assertNotIn("quality-bench.py run", said)
        self.assertEqual(sorted(p.name for p in (self.out / "a").glob("*.json")),
                         sorted(f"{step}.json" for step in steps.STEPS))

    def test_a_finished_run_is_not_repeated_and_report_reads_it(self):
        first = self.check()[1]
        self.events_file.write_text("")
        code, said = self.check()
        self.assertEqual((code, self.events(), len(self.score_runs())), (0, [], 6))
        self.assertEqual(self.marks(said), self.marks(first))
        done = subprocess.run([sys.executable, CLI, "report", self.out], capture_output=True, text=True)
        self.assertEqual((done.returncode, self.marks(done.stdout)), (0, self.marks(first)), done.stderr)

    def test_live_is_first_and_each_build_has_its_own_settings(self):
        self.rows("live-rows.json", "OLD=1", "SAME=1")
        lib = self.root / "lib"
        lib.mkdir()
        started = []
        real = server.TestServer.__enter__

        def enter(self):
            started.append(self.values)
            return real(self)
        with mock.patch.object(server.TestServer, "__enter__", enter):
            code, said = self.check(*self.new_rows("SAME=1", "AHEAD=8"), "--new-lib", lib)
        self.assertEqual(code, 0, said)
        self.assertEqual([(v["SERVER_MTP"], v.get("OLD"), v.get("AHEAD"), v.get("LD_LIBRARY_PATH")) for v in started],
                         [(f"{self.root}/live/llama-server", "1", None, None),
                          (f"{self.root}/new/llama-server", None, "8", str(lib))])
        scored = [(r["build"], r["env"].get("AHEAD"), r["env"].get("LD_LIBRARY_PATH")) for r in self.score_runs()]
        self.assertEqual(set(scored), {("live", None, None), ("new", "8", str(lib))})

    def test_another_file_for_the_scores_of_one_row(self):
        named, given = (str(script(self.root / name, "")) for name in ("named.gguf", "given.gguf"))
        table = self.root / "live-rows.json"
        rows = json.loads(table.read_text())
        rows["backends"][0]["score_model"] = named
        table.write_text(json.dumps(rows))
        with mock.patch.object(steps, "run_scores", side_effect=RuntimeError("seen")) as scores:
            for options, want in (((), named), (("--score-model", f"a={given}"), given)):
                self.check(*options, out=self.root / Path(want).stem)
                self.assertEqual(scores.call_args.kwargs["score_model"], want)

    def test_two_models_have_a_hold_each_and_a_failure_does_not_stop_the_next_one(self):
        script(self.root / "new" / "llama-perplexity", "#!/bin/bash\necho 'failed to load'; exit 1\n")
        code, said = self.check(models="a,b")
        self.assertEqual(code, 1)
        self.assertEqual([e for e in self.events() if e.startswith(("hold", "restart"))],
                         ["hold alpha", "restart a", "hold beta", "restart b"])
        self.assertNotIn("Not checked", said)
        for row in "ab":
            self.assertEqual({self.marks(said, row)[check] for check in ("scores", "tool calls, valid")},
                             {"FAIL", "PASS"})
        self.assertIn("failed to load", said)


class AFail(CliCase):
    def test_worse_scores_fail_and_ask_for_the_long_quality_tasks(self):
        code, said = self.check(*self.new_rows("KLD=0.5"))
        self.assertEqual(code, 1)
        failed = {check for check, mark in self.marks(said).items() if mark == "FAIL"}
        self.assertEqual(failed, {"scores large, distance", "scores small, distance"})
        self.assertRegex(said, r"(?m)^FAIL: 2 of 11 checks failed")
        self.assertRegex(said, rf"quality-bench.py run --url http://127.0.0.1:{self.test_port} --model alpha ")

    def test_a_leaked_tool_call_fails_and_asks_for_them_too(self):
        code, said = self.check(*self.new_rows("SAYS=<tool_call>"))
        self.assertEqual((code, self.marks(said)["tool calls, valid"]), (1, "FAIL"))
        self.assertIn("quality-bench.py run", said)

    def test_a_slower_build_fails_and_does_not_ask_for_them(self):
        code, said = self.check(*self.new_rows("STEP_MS=60"))
        self.assertEqual((code, self.marks(said)["speed, round"]), (1, "FAIL"))
        self.assertNotIn("quality-bench.py run", said)

    def test_a_server_that_crashes_is_a_fail_with_the_line_of_its_log(self):
        code, said = self.check(*self.new_rows("FAKE=crashes"))
        self.assertEqual((code, self.marks(said)["tool calls"], self.marks(said)["speed"]), (1, "FAIL", "FAIL"))
        self.assertEqual(said.count("the server ended by itself: GGML_ASSERT(n_tokens > 0) failed"), 2)
        self.assertNotIn("quality-bench.py run", said)      # it cannot run on this build

    def test_the_next_run_tries_only_what_has_no_result(self):
        with mock.patch.object(steps, "run_tools", side_effect=KeyError("message")):
            code, said = self.check()
        self.assertEqual((code, self.marks(said)["tool calls"], self.marks(said)["speed, round"]), (1, "FAIL", "PASS"))
        self.assertIn("KeyError", said)
        with mock.patch.object(steps, "run_speed", side_effect=AssertionError("again")):
            code, said = self.check()
        self.assertEqual((code, len(self.score_runs())), (0, 6), said)

    def test_a_check_that_did_not_run_is_no_pass(self):
        self.check()
        (self.out / "a" / "new-speed.json").unlink()
        done = subprocess.run([sys.executable, CLI, "report", self.out], capture_output=True, text=True)
        self.assertEqual((done.returncode, self.marks(done.stdout)["speed"]), (1, "NOT RUN"))
        self.assertRegex(done.stdout, r"(?m)^FAIL: 0 of 9 checks failed, 1 did not run")


class TheWayOut(CliCase):
    def test_a_client_is_served_and_the_check_goes_on_with_the_next_open_step(self):
        self.rows("live-rows.json", "WAIT=0.03")

        def client():
            self.wait((self.out / "a" / "scores-small.json").exists)
            self.wait(lambda: server.healthy(self.test_port))
            self.router.card.enter("beta")
            self.router.note("reply")
            self.router.card.leave()
        thread = threading.Thread(target=client)
        thread.start()
        code, said = self.check()
        thread.join()
        self.assertEqual(code, 0, said)
        self.assertEqual(self.events(), [*ONE_HOLD, "swap beta", "reply", "hold alpha", "swap alpha", *ONE_HOLD[1:]])
        self.assertEqual(len(self.score_runs()), 6)

    def test_clients_that_never_stop_end_the_check_of_the_model(self):
        with mock.patch.object(card.Card, "client_waits", lambda self: True):
            code, said = self.check()
        self.assertEqual((code, self.events()), (1, NO_STOP * 2))
        self.assertRegex(said, "2 holds.*a client waits")
        self.assertEqual(set(self.marks(said).values()), {"NOT RUN"})
        self.assertEqual(self.check()[0], 0)

    def test_a_client_does_not_wait_for_a_new_build_that_hangs_at_its_start(self):
        log = self.out / "a" / "new-server.log"
        with mock.patch.object(card.Card, "client_waits", lambda self: log.exists()):
            code, said = self.check(*self.new_rows("FAKE=hangs"))
        self.assertEqual((code, self.events()), (1, ONE_HOLD + NO_STOP * 2))
        self.assertEqual(self.marks(said)["tool calls"], "NOT RUN")

    def test_a_step_that_is_longer_than_a_hold_is_not_tried_for_ever(self):
        before = self.live_pid()
        self.live_sleeps()
        code, said = self.check(margin=steps.HOLD - 1)
        self.assertEqual((code, self.events()), (1, ONE_HOLD))
        self.assertIn("nearly over", said)
        self.assertFalse(alive(self.score_runs()[-1]["pid"]))
        self.assert_live_again(before)

    def test_a_step_hears_that_it_must_not_go_on(self):
        heard, end = [], time.monotonic() + 5

        def work(told):
            while not told() and time.monotonic() < end:
                time.sleep(0.01)
            heard.append(told())
        with self.assertRaises(card.ClientWaits):
            steps.attend(work, lambda: True, lambda: None)
        self.assertEqual(heard, [True])

    def test_a_signal_stops_the_step_and_brings_the_live_server_back(self):
        before = self.live_pid()
        self.live_sleeps()

        def stop():
            self.wait(self.score_runs)
            os.kill(os.getpid(), signal.SIGTERM)
        threading.Thread(target=stop).start()
        self.assertEqual(self.check()[0], 128 + signal.SIGTERM)
        self.assertFalse(alive(self.score_runs()[-1]["pid"]))
        self.assertEqual(self.events(), ONE_HOLD)
        self.assert_live_again(before)

    def live_sleeps(self):
        text = PERPLEXITY.replace('os.environ.get("SLEEP", 0)', "60")
        script(self.root / "live" / "llama-perplexity", text)

    def test_a_card_that_cannot_be_taken_stops_the_run(self):
        self.router.drain_code = 409
        code, said = self.check(models="a,b")
        self.assertEqual((code, self.events()), (1, ["hold alpha", "drain a", "resume a", "release"]))
        self.assertRegex(said.splitlines()[-1], "STOPPED: .*drain")
        self.assertEqual(set(self.marks(said, "b").values()), {"NOT RUN"})

    def test_a_live_server_of_another_build_than_its_row_is_not_judged(self):
        before = self.live_pid()
        script(self.root / "other" / "llama-server", "")
        script(self.root / "other" / "llama-perplexity", "")
        path = self.root / "live-rows.json"
        path.write_text(path.read_text().replace("/live/", "/other/"))
        code, said = self.check()
        self.assertEqual((code, self.events()), (1, ["hold alpha", "release"]))
        self.assertRegex(said, "STOPPED: .*other/llama-server")
        self.assertEqual((self.live_pid(), alive(before)), (before, True))


if __name__ == "__main__":
    unittest.main()
