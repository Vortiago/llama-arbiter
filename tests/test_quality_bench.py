"""tools/quality-bench.py: the task files, the prompt it sends, the rows it
writes, and the scorecard it makes of them.

Runs go to a stub OpenAI-compatible server on an ephemeral port.
"""
import http.server
import importlib.util
import io
import json
import shutil
import struct
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from unittest import mock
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

    def __init__(self, reply, headers=None, timings=None):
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
                                  "timings": timings or {"predicted_per_second": 20.0}}).encode()
                self.send_response(200)
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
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


rows = bench.J.read_jsonl


class TaskFiles(unittest.TestCase):
    def test_the_shipped_tasks_load_and_hold_together(self):
        tasks = bench.load_tasks(bench.TASK_DIR)
        ids = [t["id"] for t in tasks]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual({t["set"] for t in tasks}, {"s1", "h", "x2", "top"})
        for t in tasks:
            with self.subTest(t["id"]):
                for key in ("category", "kind", "language", "prompt", "scoring"):
                    self.assertIn(key, t)
                self.assertIn(t["scoring"]["method"], bench.Q.METHODS)
                for old, new in t["scoring"].get("mutants", []):
                    bench.Q.mutate(t["scoring"]["source"], old, new)

    def test_every_x2_and_top_task_has_a_reference_that_scores_full_marks(self):
        for t in bench.load_tasks(bench.TASK_DIR, sets=["x2", "top"]):
            with self.subTest(t["id"]):
                self.assertIn("reference", t)
                self.assertEqual(bench.Q.score(t["scoring"], t["reference"]), 1.0)

    def test_a_set_filter(self):
        tasks = bench.load_tasks(bench.TASK_DIR, sets=["h"])
        self.assertTrue(tasks)
        self.assertEqual({t["set"] for t in tasks}, {"h"})

    def test_the_source_goes_into_the_prompt(self):
        [t] = bench.load_tasks(task_dir(CODE_TASK))
        self.assertEqual(bench.render(t), "Here:\ndef f():\n    return 1\nAdd g.")

    def test_a_corpus_comes_from_its_file_and_its_hash_is_checked(self):
        d = task_dir()
        (d / "c").mkdir()
        text = "=== FILE: a.py ===\nx = 1\n\n"
        (d / "c" / "a.txt").write_bytes(text.encode())
        t = {"prompt": "Read:\n{corpus}\nQ?", "scoring": {"method": "answer", "want": ["1"]},
             "corpus": {"file": "c/a.txt", "sha256": bench.sha256(text)}}
        self.assertEqual(bench.render(t, d), "Read:\n" + text + "\nQ?")
        t["corpus"]["sha256"] = "0" * 64
        with self.assertRaises(SystemExit):
            bench.render(t, d)

    def test_the_router_corpus_renders_from_a_plain_checkout_without_git(self):
        long = [t for t in bench.load_tasks(bench.TASK_DIR, sets=["x2"]) if "corpus" in t]
        self.assertEqual(len(long), 8)

        def no_git(*a, **k):
            raise AssertionError("the corpus must not call git")
        with mock.patch("subprocess.run", no_git):
            for t in long:
                self.assertIn("=== FILE: bin/router/card.py ===", bench.render(t))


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
            self.assertEqual(r["usage"], {"completion_tokens": 7, "prompt_tokens": 3,
                                          "completion_tokens_details": {"reasoning_tokens": 2}})

    def test_the_routers_wait_and_the_servers_timings_go_into_the_row(self):
        stub = Stub(good, headers={"X-Router-Queue-Ms": "1500", "X-Router-Swap-Ms": "40000",
                                   "X-Router-Wait-Ms": "41500"},
                    timings={"prompt_ms": 250.5, "predicted_ms": 9000.0})
        self.run_bench(stub)
        stub.close()
        r = rows(self.out)[0]
        self.assertEqual((r["queue_ms"], r["swap_ms"], r["wait_ms"]), (1500, 40000, 41500))
        self.assertEqual(r["timings"], {"prompt_ms": 250.5, "predicted_ms": 9000.0})
        self.assertAlmostEqual(r["model_s"], r["wall_s"] - 41.5, delta=0.11)

    def test_without_the_routers_headers_there_is_no_model_time(self):
        stub = Stub(good)
        self.run_bench(stub)
        stub.close()
        r = rows(self.out)[0]
        self.assertEqual((r["queue_ms"], r["swap_ms"], r["wait_ms"], r["model_s"]), (None,) * 4)

    def test_the_request_carries_model_sampling_and_max_tokens(self):
        stub = Stub(good)
        self.run_bench(stub)
        stub.close()
        b = stub.bodies[0]
        self.assertEqual((b["model"], b["max_tokens"], b["temperature"], b["top_p"]), ("m", 99, 1.0, 0.9))
        self.assertEqual(b["messages"], [{"role": "user", "content": "What is 6 * 7?"}])

    def test_effort_and_quant_go_into_request_and_row(self):
        stub = Stub(good)
        effort = {"reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": True}}
        quant = {"file": "m.gguf", "size_gb": 1.0, "groups": {"experts": "Q8_0"}}
        self.run_bench(stub, effort=effort, quant=quant)
        stub.close()
        b = stub.bodies[0]
        self.assertEqual((b["reasoning_effort"], b["chat_template_kwargs"]), ("high", {"enable_thinking": True}))
        r = rows(self.out)[0]
        self.assertEqual((r["effort"], r["quant"], r["max_tokens"]), (effort, quant, 99))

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

    def test_a_blank_line_in_the_file_is_skipped_on_resume(self):
        stub = Stub(good)
        self.run_bench(stub)
        with open(self.out, "a") as f:
            f.write("\n")
        self.run_bench(stub)
        stub.close()
        self.assertEqual(len(stub.bodies), 2)

    def test_a_reply_whose_scoring_fails_keeps_its_content(self):
        """The reply cost the model minutes: keep it, so `report` can score
        it again once the scorer is fixed, and do not ask again."""
        stub = Stub(good)
        with mock.patch.object(bench.Q, "score", side_effect=TypeError("bad scorer")):
            self.run_bench(stub)
        got = rows(self.out)
        self.assertTrue(all(r["content"] for r in got))
        self.assertEqual({r["score"] for r in got}, {0.0})
        self.assertEqual({r.get("score_error") for r in got}, {"TypeError: bad scorer"})
        self.assertFalse(any("error" in r for r in got))
        self.run_bench(stub)
        stub.close()
        self.assertEqual(len(stub.bodies), 2)

    def test_rows_of_another_model_in_the_file_do_not_skip_a_run(self):
        stub = Stub(good)
        self.run_bench(stub, model="m")
        self.run_bench(stub, model="n")
        self.run_bench(stub, model="n")
        stub.close()
        self.assertEqual([b["model"] for b in stub.bodies], ["m", "m", "n", "n"])

    def test_rows_of_another_effort_in_the_file_do_not_skip_a_run(self):
        stub = Stub(good)
        self.run_bench(stub, effort={"reasoning_effort": "high"})
        self.run_bench(stub, effort={"reasoning_effort": "low"})
        self.run_bench(stub, effort={"reasoning_effort": "low"})
        stub.close()
        self.assertEqual([b["reasoning_effort"] for b in stub.bodies], ["high", "high", "low", "low"])

    def test_a_length_cut_off_is_recorded(self):
        stub = Stub(lambda body: ("ANSWER: 4", "length"))
        self.run_bench(stub)
        stub.close()
        self.assertEqual([r["finish"] for r in rows(self.out)], ["length", "length"])

    def test_without_sampling_none_is_sent_so_the_backend_row_sets_it(self):
        stub = Stub(good)
        with redirect_stdout(io.StringIO()):
            bench.main(["run", "--url", stub.url, "--model", "any-model", "--out", str(self.out),
                        "--sets", "s1", "--only", "m01", "--runs", "1"])
        stub.close()
        self.assertFalse({"temperature", "top_p", "top_k", "min_p"} & set(stub.bodies[0]))
        self.assertIsNone(rows(self.out)[0]["sampling"])


def row(model, id_, rep, score, set_="x2", category="coding", **kw):
    return {"model": model, "id": id_, "rep": rep, "score": score, "set": set_, "category": category,
            "kind": "k", "finish": "stop", "content": "", **kw}


def gguf_string(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def gguf_value(v):
    """A str, an int (uint32), or a list of either."""
    if isinstance(v, list):
        et = 8 if v and isinstance(v[0], str) else 4
        return struct.pack("<IIQ", 9, et, len(v)) + b"".join(gguf_value(x)[4:] for x in v)
    return struct.pack("<I", 8) + gguf_string(v) if isinstance(v, str) else struct.pack("<II", 4, v)


def write_gguf(path, kv, tensors):
    """A GGUF v3 header: kv of gguf_value values, tensors as (name, dims, type)."""
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv) + 1)
    for k, v in kv.items():
        out += gguf_string(k) + gguf_value(v)
    out += gguf_string("tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + gguf_string("a") + gguf_string("b")
    for name, dims, typ in tensors:
        out += gguf_string(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
        out += struct.pack("<IQ", typ, 0)
    Path(path).write_bytes(out + b"\0" * 1000)


class Quant(unittest.TestCase):
    def test_types_per_tensor_group_from_gguf_metadata(self):
        d = tmp()
        kv = {"general.architecture": "qwen35moe", "qwen35moe.block_count": 3, "qwen35moe.nextn_predict_layers": 1}
        write_gguf(d / "m-00001-of-00002.gguf", kv, [
            ("token_embd.weight", [64, 100], 8),
            ("blk.0.attn_q.weight", [64, 64], 8), ("blk.0.attn_norm.weight", [64], 0),
            ("blk.0.ssm_out.weight", [64, 64], 8),
            ("blk.0.ffn_up_exps.weight", [64, 32, 8], 12), ("blk.1.ffn_up_exps.weight", [64, 32, 8], 14),
            ("blk.1.ffn_up_exps.weight2", [64, 32, 24], 12), ("blk.1.ffn_gate_inp_exps.weight", [2, 2], 0),
            ("blk.0.ffn_up_shexp.weight", [64, 32], 8),
        ])
        write_gguf(d / "m-00002-of-00002.gguf", {}, [("blk.2.ffn_up_exps.weight", [64, 32, 8], 143),
                                                    ("output.weight", [64, 100], 1)])
        q = bench.gguf_quant(d / "m-00001-of-00002.gguf")
        self.assertEqual(q["file"], "m-00001-of-00002.gguf")
        self.assertEqual(q["shards"], 2)
        self.assertAlmostEqual(q["size_gb"], sum(p.stat().st_size for p in d.iterdir()) / 1e9)
        g = q["groups"]
        self.assertEqual(g["embeddings"], "Q8_0")
        self.assertEqual(g["attention"], "Q8_0")
        self.assertEqual(g["experts"], "Q4_K 80%, Q6_K 20%")
        self.assertEqual(g["shared_expert"], "Q8_0")
        self.assertEqual(g["mtp"], "PTQ1_0")
        self.assertEqual(g["output"], "F16")

    def test_arrays_over_16_values_are_skipped_and_the_rest_still_read(self):
        d = tmp()
        write_gguf(d / "m.gguf", {"general.architecture": "x", "x.merges": [f"a b{i}" for i in range(40)],
                                  "x.types": list(range(40)), "x.short": [1, 2, 3], "x.block_count": 1},
                   [("blk.0.ffn_up_exps.weight", [8, 8, 2], 8)])
        kv, tensors = bench.gguf_header(d / "m.gguf")
        self.assertEqual((kv["x.merges"], kv["x.types"], kv["x.short"], kv["x.block_count"]), (None, None, [1, 2, 3], 1))
        self.assertEqual(kv["tokenizer.ggml.tokens"], ["a", "b"])
        self.assertEqual(tensors, [("blk.0.ffn_up_exps.weight", (8, 8, 2), 8)])

    def test_a_separate_draft_file_is_the_mtp_group(self):
        d = tmp()
        write_gguf(d / "m.gguf", {"general.architecture": "x", "x.block_count": 1},
                   [("blk.0.ffn_up_exps.weight", [8, 8, 2], 8)])
        write_gguf(d / "draft.gguf", {"general.architecture": "x", "x.block_count": 1},
                   [("blk.0.ffn_up_exps.weight", [8, 8, 2], 30)])
        q = bench.gguf_quant(d / "m.gguf", d / "draft.gguf")
        self.assertEqual((q["groups"]["experts"], q["groups"]["mtp"], q["draft"]), ("Q8_0", "BF16", "draft.gguf"))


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

    def test_a_row_of_another_effort_is_another_task_run(self):
        rs = [row("m", "a", 0, 1.0, effort={"reasoning_effort": "high"}), row("m", "a", 0, 0.0, effort={})]
        [line] = bench.summarize(rs, by="category")
        self.assertEqual((line["n"], line["mean"]), (2, 0.5))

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
        self.assertEqual((line["time_median"], line["time_p90"], line["time_from_wall"]), (5.5, 9.0, 10))
        self.assertEqual((line["out_median"], line["out_p90"], line["out_max"], line["out_sum"]),
                         (550, 900, 1000, 5500))
        text = bench.table([line])
        self.assertIn("| 5.5* | 9.0* | 550 | 900 | 1000 | 5500 |", text)

    def test_time_is_model_time_less_the_routers_wait(self):
        rs = [row("m", str(i), 0, 1.0, wall_s=100.0 + i, wait_ms=100000, model_s=float(i))
              for i in range(1, 11)]
        [line] = bench.summarize(rs, by="category")
        self.assertEqual((line["time_median"], line["time_p90"], line["time_from_wall"]), (5.5, 9.0, 0))
        text = bench.table([line])
        self.assertIn("| 5.5 | 9.0 |", text)
        self.assertIn("less the router's wait", text)

    def test_one_row_without_the_wait_marks_its_group(self):
        rs = [row("m", "a", 0, 1.0, wall_s=50.0, model_s=2.0), row("m", "b", 0, 1.0, wall_s=4.0)]
        [line] = bench.summarize(rs, by="category")
        self.assertEqual((line["time_median"], line["time_from_wall"]), (3.0, 1))
        self.assertIn("| 3.0* |", bench.table([line]))

    def test_gen_speed_and_draft_acceptance_from_the_servers_timings(self):
        rs = [row("m", "a", 0, 1.0, timings={"predicted_n": 300, "predicted_ms": 10000.0,
                                             "draft_n": 200, "draft_n_accepted": 150}),
              row("m", "b", 0, 1.0, timings={"predicted_n": 100, "predicted_ms": 10000.0,
                                             "draft_n": 100, "draft_n_accepted": 30}),
              row("m", "c", 0, 1.0)]
        [line] = bench.summarize(rs, by="category")
        self.assertAlmostEqual(line["gen_tps"], 20.0)
        self.assertAlmostEqual(line["draft_acc"], 0.6)
        text = bench.table([line])
        self.assertIn("gen tok/s | draft acc % |", text)
        self.assertIn("| 20.0 | 60.0 |", text)

    def test_rows_without_timings_show_a_dash_for_speed(self):
        [line] = bench.summarize([row("m", "a", 0, 1.0)], by="category")
        self.assertEqual((line["gen_tps"], line["draft_acc"]), (None, None))
        self.assertIn("| - | - |\n", bench.table([line]))

    def test_a_table_of_model_settings(self):
        q = {"file": "m.gguf", "size_gb": 36.9, "groups": {"experts": "Q8_0", "attention": "Q8_0",
                                                           "shared_expert": "Q8_0", "embeddings": "Q8_0", "mtp": "BF16"}}
        rs = [row("m", "a", 0, 1.0, max_tokens=32768, sampling={"temperature": 1.0},
                  effort={"reasoning_effort": "high"}, quant=q)]
        text = bench.table(bench.summarize(rs, by="category"), models=bench.model_settings(rs))
        self.assertIn('| m | 32768 | {"temperature": 1.0} | {"reasoning_effort": "high"} | m.gguf | 36.9 | '
                      'Q8_0 | Q8_0 | Q8_0 | Q8_0 | BF16 |', text)

    def test_old_rows_without_settings_show_a_dash(self):
        self.assertEqual(bench.model_settings([row("m", "a", 0, 1.0)]),
                         [{"model": "m", "max_tokens": "-", "sampling": "-", "effort": "-", "quant": "-"}])

    def test_rescore_uses_the_current_rules(self):
        tasks = {t["id"]: t for t in bench.load_tasks(task_dir(ANSWER_TASK))}
        old = {"model": "m", "id": "a1", "rep": 0, "score": 0.0, "content": "ANSWER: 42", "finish": "stop"}
        [r] = bench.rescore([old], tasks)
        self.assertEqual((r["score"], r["set"], r["category"]), (1.0, "t", "math"))


if __name__ == "__main__":
    unittest.main()
