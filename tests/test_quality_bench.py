"""tools/quality-bench.py: the task files, the prompt it sends, the rows it
writes, and the scorecard it makes of them.

Runs go to a stub OpenAI-compatible server on an ephemeral port.
"""
import http.server
import importlib.util
import io
import json
import shutil
import subprocess
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("quality_bench", ROOT / "tools" / "quality-bench.py")
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)

ANSWER_TASK = '''id = "a1"
set = "t"
category = "math"
kind = "math"
language = "en"
prompt = "What is 6 * 7?"

[scoring]
method = "answer"
want = ["42"]
'''
CODE_TASK = """id = "c1"
set = "t"
category = "coding"
kind = "feature"
language = "en"
prompt = '''
Here:
{source}
Add g.'''

[scoring]
method = "checks"
source = '''
def f():
    return 1
'''
checks = ["g() == 2", "f() == 1"]
"""


def tmp():
    d = tempfile.mkdtemp()
    unittest.addModuleCleanup(shutil.rmtree, d)
    return Path(d)


def task_dir(*texts):
    d = tmp()
    for i, text in enumerate(texts):
        (d / "t").mkdir(exist_ok=True)
        (d / "t" / f"{i}.toml").write_text(text)
    return d


class Stub:
    """An OpenAI-compatible chat endpoint. reply(body) gives (content,
    finish_reason), or raises to answer HTTP 500."""

    def __init__(self, reply):
        self.bodies = []
        stub = self

        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.bodies.append(body)
                try:
                    content, finish = reply(body)
                except Exception:
                    self.send_response(500)
                    self.end_headers()
                    return
                out = json.dumps({"choices": [{"message": {"content": content, "reasoning_content": "hm"},
                                               "finish_reason": finish}],
                                  "usage": {"completion_tokens": 7, "prompt_tokens": 3,
                                            "completion_tokens_details": {"reasoning_tokens": 2}},
                                  "timings": {"predicted_per_second": 20.0}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(out)))
                self.end_headers()
                self.wfile.write(out)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def good(body):
    p = body["messages"][0]["content"]
    if "6 * 7" in p:
        return "ANSWER: 42", "stop"
    return "```python\ndef f():\n    return 1\n\ndef g():\n    return 2\n```", "stop"


def rows(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


class TaskFiles(unittest.TestCase):
    def test_the_shipped_tasks_load_and_hold_together(self):
        tasks = bench.load_tasks(bench.TASK_DIR)
        ids = [t["id"] for t in tasks]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual({t["set"] for t in tasks}, {"s1", "h", "x2"})
        for t in tasks:
            with self.subTest(t["id"]):
                for key in ("category", "kind", "language", "prompt", "scoring"):
                    self.assertIn(key, t)
                self.assertIn(t["scoring"]["method"], bench.Q.METHODS)
                for old, new in t["scoring"].get("mutants", []):
                    bench.Q.mutate(t["scoring"]["source"], old, new)

    def test_a_set_filter(self):
        tasks = bench.load_tasks(bench.TASK_DIR, sets=["h"])
        self.assertTrue(tasks)
        self.assertEqual({t["set"] for t in tasks}, {"h"})

    def test_the_source_goes_into_the_prompt(self):
        [t] = bench.load_tasks(task_dir(CODE_TASK))
        self.assertEqual(bench.render(t), "Here:\ndef f():\n    return 1\nAdd g.")

    def test_a_corpus_comes_from_a_git_commit_and_its_hash_is_checked(self):
        repo = tmp()
        git = ["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t"]
        subprocess.run(git[:3] + ["init", "-q"], check=True)
        (repo / "a.py").write_text("x = 1\n")
        subprocess.run(git + ["add", "a.py"], check=True)
        subprocess.run(git + ["commit", "-qm", "a"], check=True)
        commit = subprocess.run(git + ["rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
        text = "=== FILE: a.py ===\nx = 1\n\n"
        t = {"prompt": "Read:\n{corpus}\nQ?", "scoring": {"method": "answer", "want": ["1"]},
             "corpus": {"commit": commit, "files": ["a.py"], "sha256": bench.sha256(text)}}
        self.assertEqual(bench.render(t, repo), "Read:\n" + text + "\nQ?")
        t["corpus"]["sha256"] = "0" * 64
        with self.assertRaises(SystemExit):
            bench.render(t, repo)

    def test_the_router_corpus_renders_here(self):
        long = [t for t in bench.load_tasks(bench.TASK_DIR, sets=["x2"]) if "corpus" in t]
        self.assertTrue(long)
        commit = long[0]["corpus"]["commit"]
        if subprocess.run(["git", "-C", str(ROOT), "cat-file", "-e", commit], capture_output=True).returncode:
            self.skipTest(f"commit {commit} is not in this clone")
        self.assertIn("=== FILE: bin/router/card.py ===", bench.render(long[0]))


class Run(unittest.TestCase):
    def setUp(self):
        self.out = tmp() / "r.jsonl"
        self.tasks = bench.load_tasks(task_dir(ANSWER_TASK, CODE_TASK))

    def run_bench(self, stub, **kw):
        args = dict(url=stub.url, model="m", out=self.out, runs=1, max_tokens=99,
                    sampling={"temperature": 1.0, "top_p": 0.9})
        args.update(kw)
        with redirect_stdout(io.StringIO()):
            bench.run(self.tasks, **args)

    def test_one_row_per_task_run_with_score_and_finish(self):
        stub = Stub(good)
        self.run_bench(stub, runs=2)
        stub.close()
        got = rows(self.out)
        self.assertEqual([(r["id"], r["rep"]) for r in got], [("a1", 0), ("c1", 0), ("a1", 1), ("c1", 1)])
        for r in got:
            self.assertEqual(r["score"], 1.0)
            self.assertEqual(r["finish"], "stop")
            self.assertEqual((r["set"], r["model"]), ("t", "m"))
            self.assertIn("wall_s", r)
            self.assertEqual(r["timings"], {"predicted_per_second": 20.0})
            self.assertEqual((r["completion_tokens"], r["prompt_tokens"], r["reasoning_tokens"]), (7, 3, 2))

    def test_the_request_carries_model_sampling_and_max_tokens(self):
        stub = Stub(good)
        self.run_bench(stub)
        stub.close()
        b = stub.bodies[0]
        self.assertEqual((b["model"], b["max_tokens"], b["temperature"], b["top_p"]), ("m", 99, 1.0, 0.9))
        self.assertEqual(b["messages"], [{"role": "user", "content": "What is 6 * 7?"}])

    def test_resume_skips_finished_task_runs_and_retries_errors(self):
        calls = {"n": 0}

        def flaky(body):
            calls["n"] += 1
            if "6 * 7" in body["messages"][0]["content"] and calls["n"] == 1:
                raise RuntimeError
            return good(body)

        stub = Stub(flaky)
        self.run_bench(stub)
        self.assertIn("error", rows(self.out)[0])
        self.run_bench(stub)
        stub.close()
        got = rows(self.out)
        self.assertEqual([(r["id"], "error" in r) for r in got], [("a1", True), ("c1", False), ("a1", False)])
        self.assertEqual(len(stub.bodies), 3)

    def test_a_length_cut_off_is_recorded(self):
        stub = Stub(lambda body: ("ANSWER: 4", "length"))
        self.run_bench(stub)
        stub.close()
        self.assertEqual([r["finish"] for r in rows(self.out)], ["length", "length"])

    def test_production_sampling_comes_from_the_table(self):
        self.assertEqual(bench.sampling_for("qwen4-35b-a3b-mtp", None),
                         {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0})
        self.assertEqual(bench.sampling_for("other", '{"temperature": 0.6}'), {"temperature": 0.6})
        with self.assertRaises(SystemExit):
            bench.sampling_for("other", None)


def row(model, id_, rep, score, set_="x2", category="coding", **kw):
    return {"model": model, "id": id_, "rep": rep, "score": score, "set": set_, "category": category,
            "kind": "k", "finish": "stop", "content": "", **kw}


class Report(unittest.TestCase):
    def test_mean_spread_runs_cut_offs_and_errors(self):
        rs = [row("m", "a", 0, 1.0), row("m", "b", 0, 0.0, finish="length"),
              row("m", "a", 1, 1.0), row("m", "b", 1, 1.0),
              row("m", "c", 0, 0.0, error="boom")]
        [line] = bench.summarize(rs, by="category")
        self.assertEqual(line["model"], "m")
        self.assertEqual((line["set"], line["group"]), ("x2", "coding"))
        self.assertAlmostEqual(line["mean"], 0.75)
        self.assertAlmostEqual(line["spread"], 0.5)
        self.assertEqual((line["runs"], line["n"], line["cutoffs"], line["errors"]), (2, 4, 1, 1))

    def test_the_last_row_of_a_task_run_counts(self):
        rs = [row("m", "a", 0, 0.0, error="boom"), row("m", "a", 0, 1.0)]
        [line] = bench.summarize(rs, by="category")
        self.assertEqual((line["mean"], line["n"], line["errors"]), (1.0, 1, 0))

    def test_groups_per_model_set_and_category(self):
        rs = [row("m", "a", 0, 1.0), row("m", "p", 0, 0.5, category="pm"), row("n", "a", 0, 0.0)]
        lines = bench.summarize(rs, by="category")
        self.assertEqual([(x["model"], x["group"]) for x in lines], [("m", "coding"), ("m", "pm"), ("n", "coding")])

    def test_the_table_names_build_and_settings(self):
        rs = [row("m", "a", 0, 1.0), row("m", "a", 1, 0.5)]
        text = bench.table(bench.summarize(rs, by="category"), build="rel10-one", settings="max_tokens 16384")
        self.assertIn("rel10-one", text)
        self.assertIn("max_tokens 16384", text)
        self.assertIn("| m | x2 | coding | 75.0 | 50.0 | 2 | 2 | 0 | 0 | - | - | - | - | - | - |", text)

    def test_one_run_has_no_spread(self):
        text = bench.table(bench.summarize([row("m", "a", 0, 1.0)], by="category"))
        self.assertIn("| m | x2 | coding | 100.0 | - | 1 | 1 | 0 | 0 | - | - | - | - | - | - |", text)

    def test_time_and_output_per_task(self):
        rs = [row("m", str(i), 0, 1.0, wall_s=float(i), usage={"completion_tokens": 100 * i, "prompt_tokens": 5})
              for i in range(1, 11)]
        rs.append(row("m", "e", 0, 0.0, error="boom", wall_s=999.0))
        [line] = bench.summarize(rs, by="category")
        self.assertEqual((line["wall_median"], line["wall_p90"]), (5.5, 9.0))
        self.assertEqual((line["out_median"], line["out_p90"], line["out_max"], line["out_sum"]),
                         (550, 900, 1000, 5500))
        text = bench.table([line])
        self.assertIn("| 5.5 | 9.0 | 550 | 900 | 1000 | 5500 |", text)
        self.assertIn("includes", text)

    def test_tokens_come_from_the_row_or_its_usage(self):
        self.assertEqual(bench.output_tokens({"completion_tokens": 7, "usage": {"completion_tokens": 9}}), 7)
        self.assertEqual(bench.output_tokens({"usage": {"completion_tokens": 9}}), 9)
        self.assertIsNone(bench.output_tokens({}))

    def test_rescore_uses_the_current_rules(self):
        tasks = {t["id"]: t for t in bench.load_tasks(task_dir(ANSWER_TASK))}
        old = {"model": "m", "id": "a1", "rep": 0, "score": 0.0, "content": "ANSWER: 42", "finish": "stop"}
        [r] = bench.rescore([old], tasks)
        self.assertEqual((r["score"], r["set"], r["category"]), (1.0, "t", "math"))


if __name__ == "__main__":
    unittest.main()
