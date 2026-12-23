"""The bench runs that card holds made, read from their folders
(store/benches.py), and GET /router/bench-runs.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from router.store import benches
from router.store.benches import read_runs


HOME = "/home/checkout"                 # the checkout the paths start with
SERVER = HOME + "/llama.cpp-a/build/bin/llama-server"
BASE = {"args": [SERVER, "--model", "/models/m.gguf", "--alias", "model-a",
                 "--ctx-size", "131072", "--threads", "36", "--jinja",
                 "--temp", "-1"],
        "env": {"GGML_A": "1", "LLAMA_B": "x", "PATH": "/bin"}}


def row(prompt, temp, rep, tps, steps=100, wall=5000.0, tokens=50, **more):
    """One line of gen-<config>.jsonl, as tools/gen-bench.py writes it."""
    line = {"label": "a", "prompt": prompt, "temp": temp, "rep": rep, "gen_tps": tps,
            "predicted_n": 200, "prompt_tokens": tokens, "prompt_tps": 100.0,
            "gen_steps": steps, "gen_wall_ms": wall, "gen_decode_ms": wall * 4 // 5,
            "gen_draft_ms": wall // 10, "gen_decode_per_step_ms": 40.0,
            "draft_n": 150, "draft_n_accepted": 100}
    line.update(more)
    return json.dumps(line)


def real_row(task, tps, prompt_n=80):
    """One line of real-<config>.jsonl, as run/exp/perf-dec22/real-bench.py
    writes it: one real task, with the server's own timings."""
    timings = {"predicted_n": 201, "gen_steps": 100, "gen_decode_ms": 2000.0,
               "gen_draft_ms": 500.0, "draft_n": 150, "draft_n_accepted": 100}
    return json.dumps({"row": "a", "task": task, "gen_tps": tps, "predicted_n": 201,
                       "prompt_n": prompt_n, "prompt_tps": 200.0 + prompt_n,
                       "draft_n": 150, "draft_acc": 100, "step_ms": 25.0, "timings": timings})


def depth_row(depth, temp, rep, tps, kept=True, **more):
    """One line of depth-<config>.jsonl, as tools/depth-bench.py writes it:
    a short question read after a restored prefix of depth tokens."""
    line = json.loads(row(None, temp, rep, tps, tokens=31, **more))
    del line["prompt"]
    line.update(depth=depth, suffix_only=kept)
    return json.dumps(line)


def untraced(line):
    """A bench line from a build without the gen_* step trace (core/0043):
    the server's own tok/s, and no step parts."""
    return json.dumps({key: value for key, value in json.loads(line).items()
                       if key == "gen_tps" or not key.startswith("gen_")})


class Runs(unittest.TestCase):
    """A run is a folder RUN/exp/<experiment>/e2e/<run>/ with a run.log. The
    hold script writes base.json (the command it benches against), one
    cfg-<config>.json per config, and a gen-<config>.jsonl per gen bench."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="benches-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)

    def run_folder(self, experiment, tag, configs=(), log="", started=1000.0):
        """A run folder. configs is (name, args, env) in the order they ran."""
        folder = self.root / experiment / "e2e" / tag
        folder.mkdir(parents=True)
        (folder / "base.json").write_text(json.dumps(BASE))
        os.utime(folder / "base.json", (started, started))
        for i, (name, args, env) in enumerate(configs):
            path = folder / f"cfg-{name}.json"
            path.write_text(json.dumps({"args": args, "env": env}))
            os.utime(path, (started + 10 + i, started + 10 + i))
        (folder / "run.log").write_text(log)
        os.utime(folder / "run.log", (started + 100, started + 100))
        return folder

    def one(self, configs, log="", files=None):
        """The run of one folder. files is {file name: lines} of its benches."""
        folder = self.run_folder("x", "r", configs, log)
        for name, lines in (files or {}).items():
            (folder / name).write_text("\n".join(lines) + "\n")
        return read_runs(self.root, HOME)[0]

    def test_runs_come_newest_first_from_every_experiment(self):
        self.run_folder("alpha", "old", started=1000.0)
        self.run_folder("beta", "new", started=3000.0)
        self.run_folder("alpha", "mid", started=2000.0)
        runs = read_runs(self.root, HOME)
        self.assertEqual([r["id"] for r in runs], ["beta/new", "alpha/mid", "alpha/old"])
        self.assertEqual((runs[0]["started"], runs[0]["ended"]), (3000.0, 3100.0))

    def test_a_folder_without_a_run_log_is_not_a_run(self):
        (self.root / "x" / "e2e" / "empty").mkdir(parents=True)
        self.assertEqual(read_runs(self.root, HOME), [])

    def test_no_experiments_is_no_runs(self):
        self.assertEqual(read_runs(self.root / "missing", HOME), [])

    def test_the_configs_come_in_the_order_they_ran(self):
        run = self.one([("b", BASE["args"], BASE["env"]), ("a", BASE["args"], BASE["env"])])
        self.assertEqual([c["name"] for c in run["configs"]], ["b", "a"])

    def test_a_config_names_its_model_and_build(self):
        other = ["/elsewhere/v3/llama-server"] + BASE["args"][1:]
        run = self.one([("a", BASE["args"], BASE["env"]), ("b", other, BASE["env"])])
        self.assertEqual([(c["model"], c["build"]) for c in run["configs"]],
                         [("model-a", "llama.cpp-a/build/bin"), ("model-a", "/elsewhere/v3")])

    def test_a_config_without_an_alias_is_named_by_its_model_file(self):
        args = [a for a in BASE["args"] if a not in ("--alias", "model-a")]
        self.assertEqual(self.one([("a", args, BASE["env"])])["configs"][0]["model"], "m.gguf")

    def test_a_config_says_what_it_changes_from_the_base(self):
        args = [SERVER, "--model", "/models/m.gguf", "--alias", "model-a",
                "--ctx-size", "262144", "--threads", "36", "--temp", "-1",
                "--spec-draft-n-max", "3", "--no-mmap"]
        env = {"GGML_A": "2", "PATH": "/bin", "LD_LIBRARY_PATH": HOME + "/run/v3"}
        changes = self.one([("a", args, env)])["configs"][0]["changes"]
        self.assertEqual(changes, ["--ctx-size 262144", "--spec-draft-n-max 3", "--no-mmap",
                                   "without --jinja", "GGML_A=2", "LD_LIBRARY_PATH=run/v3",
                                   "without LLAMA_B"])

    def test_paths_are_shown_from_the_folder_that_holds_run(self):
        """The router reads RUN/exp, and a hold names its paths in the checkout
        that holds RUN. A router started from a worktree must say the same."""
        home = self.root / "home"
        exp = home / "run" / "exp"
        folder = exp / "x" / "e2e" / "r"
        folder.mkdir(parents=True)
        args = [f"{home}/llama.cpp-b/build/bin/llama-server", "--alias", "m"]
        (folder / "base.json").write_text(json.dumps({"args": args, "env": {}}))
        (folder / "cfg-a.json").write_text(json.dumps(
            {"args": args, "env": {"LD_LIBRARY_PATH": f"{home}/run/v3"}}))
        (folder / "run.log").write_text("")
        config = read_runs(exp)[0]["configs"][0]
        self.assertEqual((config["build"], config["changes"]),
                         ("llama.cpp-b/build/bin", ["LD_LIBRARY_PATH=run/v3"]))

    def test_the_same_command_as_the_base_changes_nothing(self):
        self.assertEqual(self.one([("a", BASE["args"], BASE["env"])])["configs"][0]["changes"], [])

    def test_without_a_base_the_changes_are_unknown(self):
        folder = self.run_folder("x", "r", [("a", BASE["args"], BASE["env"])])
        (folder / "base.json").unlink()
        run = read_runs(self.root, HOME)[0]
        self.assertIsNone(run["configs"][0]["changes"])
        self.assertEqual(run["started"], run["ended"])     # the run.log is all there is

    def test_the_result_and_the_card_memory_come_from_the_run_log(self):
        log = "\n".join([
            "[01:00:00] ok: start /x",
            "ok start: 15735 MiB, 16376 MiB",
            "[01:10:00] ok: survived",
            "[01:11:00] boom: start /x",
            "boom start: 14000 MiB, 16376 MiB",
            "[01:12:00] boom: CRASHED: CUDA error: an illegal memory access",
            "[01:13:00] late: start /x",
            "[01:14:00] late: did not come up: cudaMalloc failed: out of memory",
            "[01:15:00] open: start /x"]) + "\n"
        configs = [(n, BASE["args"], BASE["env"]) for n in ("ok", "boom", "late", "open")]
        got = [(c["result"], c["why"], c["vram_mib"]) for c in self.one(configs, log)["configs"]]
        self.assertEqual(got, [("survived", None, 15735),
                               ("crashed", "CUDA error: an illegal memory access", 14000),
                               ("did not start", "cudaMalloc failed: out of memory", None),
                               (None, None, None)])

    def test_a_config_name_is_matched_whole(self):
        """f-n3 must not take the lines of f-n3-262k."""
        log = "f-n3-262k start: 15631 MiB, 16376 MiB\n[05:59:00] f-n3-262k: survived\n"
        configs = [("f-n3", BASE["args"], BASE["env"]), ("f-n3-262k", BASE["args"], BASE["env"])]
        got = [(c["result"], c["vram_mib"]) for c in self.one(configs, log)["configs"]]
        self.assertEqual(got, [(None, None), ("survived", 15631)])

    def test_a_config_without_benches_has_none(self):
        self.assertEqual(self.one([("a", BASE["args"], BASE["env"])])["configs"][0]["benches"], [])

    def test_the_gen_numbers_count_only_the_first_round(self):
        """A second round at temp 0 meets the same text again, and the n-gram
        draft takes it from its cache: Flash's edit prompt went from 8.6 to
        20.1 tok/s on 23 Dec 2026. The step numbers are gen-bench's own
        (breakdown): a step is the sum of its parts, and the first token,
        which comes from the prompt's logits, is no step's token."""
        lines = [row("code", 0.0, 0, 10.0, steps=100, wall=5000.0),
                 row("edit", 0.0, 0, 20.0, steps=100, wall=7000.0, tokens=1200,
                     prompt_tps=50.0),
                 row("code", 1.0, 0, 9.0),
                 row("edit", 1.0, 0, 11.0, tokens=1200, prompt_tps=70.0),
                 row("code", 0.0, 1, 99.0), row("edit", 0.0, 1, 99.0, tokens=1200)]
        cold, warm = self.bench(lines)
        self.assertEqual([(b["bench"], b["temp"], b["depth"]) for b in (cold, warm)],
                         [("gen", 0.0, None), ("gen", 1.0, None)])
        # Parts: 4000 + 500 and 5600 + 700 ms in 200 steps, for 2 x 199 tokens.
        self.assertEqual((cold["ms_step"], cold["tok_step"]), (54.0, 1.99))
        self.assertAlmostEqual(cold["tps"], 398 / 10.8)
        self.assertEqual(cold["prompts"], [["code", 10.0], ["edit", 20.0]])
        self.assertAlmostEqual(cold["acceptance"], 100 / 150)
        self.assertEqual(cold["parts"], {"decode": 48.0, "draft": 6.0})
        self.assertAlmostEqual(warm["tps"], 398 / 9.0)
        # Prefill is the rate of reading the bench's largest prompt.
        self.assertEqual((cold["prefill"], warm["prefill"]),
                         ({"tokens": 1200, "tps": 50.0}, {"tokens": 1200, "tps": 70.0}))

    def bench(self, lines, file="gen-a.jsonl"):
        """The benches of a config with one bench file."""
        run = self.one([("a", BASE["args"], BASE["env"])], files={file: lines})
        return run["configs"][0]["benches"]

    def test_a_real_bench_is_one_round_of_real_tasks(self):
        """real-bench sends each task once per server start, with the
        model's own sampling, so it has no temperature and no later round."""
        (real,) = self.bench([real_row("c01", 40.0), real_row("q01", 30.0, prompt_n=900)],
                             "real-a.jsonl")
        self.assertEqual((real["bench"], real["temp"], real["depth"]), ("real", None, None))
        # Parts: 2 x (2000 + 500) ms in 200 steps, for 2 x 200 tokens.
        self.assertEqual((real["ms_step"], real["tok_step"], real["parts"]),
                         (25.0, 2.0, {"decode": 20.0, "draft": 5.0}))
        self.assertAlmostEqual(real["tps"], 400 / 5.0)
        self.assertAlmostEqual(real["acceptance"], 200 / 300)
        self.assertEqual(real["prompts"], [["c01", 40.0], ["q01", 30.0]])
        self.assertEqual(real["prefill"], {"tokens": 900, "tps": 1100.0})

    def test_a_depth_bench_counts_the_first_round_of_each_depth(self):
        """depth-bench restores a long prefix and asks a short question after
        it. It keeps a rep only if the restore held, so it read the question
        alone. Its second round meets the n-gram cache, as gen-bench's does:
        Bonsai at 32k gave 69.3 tok/s, then 164.9."""
        lines = [depth_row(32768, 1.0, 0, 50.0, wall=6000.0), depth_row(4096, 1.0, 0, 70.0),
                 depth_row(4096, 0.0, 0, 80.0, kept=False), depth_row(4096, 1.0, 1, 99.0)]
        short, deep = self.bench(lines, "depth-a.jsonl")
        self.assertEqual([(b["bench"], b["depth"], b["temp"]) for b in (short, deep)],
                         [("depth", 4096, 1.0), ("depth", 32768, 1.0)])
        # Parts: 4800 + 600 ms in 100 steps. The question is no prompt to
        # compare, and the prefix was restored, not read.
        self.assertEqual((deep["ms_step"], deep["prompts"], deep["prefill"]), (54.0, [], None))

    def test_the_benches_come_gen_then_real_then_depth(self):
        files = {"depth-a.jsonl": [depth_row(4096, 0.0, 0, 70.0)],
                 "real-a.jsonl": [real_row("c01", 40.0)],
                 "gen-a.jsonl": [row("code", 1.0, 0, 9.0), row("code", 0.0, 0, 10.0)]}
        run = self.one([("a", BASE["args"], BASE["env"])], files=files)
        self.assertEqual([(b["bench"], b["temp"]) for b in run["configs"][0]["benches"]],
                         [("gen", 0.0), ("gen", 1.0), ("real", None), ("depth", 0.0)])

    def test_a_config_without_a_draft_has_no_acceptance(self):
        """gen-bench writes null draft counts for a server with no draft."""
        (bench,) = self.bench([row("code", 0.0, 0, 10.0, draft_n=None, draft_n_accepted=None)])
        self.assertIsNone(bench["acceptance"])

    def test_a_bench_without_the_step_trace_still_has_its_tok_s(self):
        """With no step parts, tok/s is the median of the server's own, as
        gen-bench's summary gives it then. A depth bench has no other."""
        files = {"gen-a.jsonl": [untraced(row(p, 0.0, 0, tps)) for p, tps
                                 in (("code", 10.0), ("prose", 30.0), ("json", 14.0))],
                 "depth-a.jsonl": [untraced(depth_row(4096, 1.0, 0, 20.0))]}
        gen, deep = self.one([("a", BASE["args"], BASE["env"])], files=files)["configs"][0]["benches"]
        self.assertEqual([(b["bench"], b["tps"], b["ms_step"], b["tok_step"], b["parts"]) for b in (gen, deep)],
                         [("gen", 14.0, None, None, {}), ("depth", 20.0, None, None, {})])

    def test_a_row_without_its_numbers_leaves_out_only_those(self):
        """gen-bench and real-bench write null for a number the server did
        not give. The prefill is that of the rows that have one."""
        files = {"gen-a.jsonl": [row("code", 0.0, 0, None, tokens=None, prompt_tps=None),
                                 row("edit", 0.0, 0, 12.0, tokens=60)],
                 "gen-b.jsonl": [row("code", 0.0, 0, 10.0, tokens=None, prompt_tps=None)],
                 "real-a.jsonl": [json.dumps({"task": "c01"})]}
        run = self.one([("a", BASE["args"], BASE["env"]), ("b", BASE["args"], BASE["env"])], files=files)
        (gen, real), (other,) = (c["benches"] for c in run["configs"])
        self.assertEqual((gen["prefill"], gen["prompts"]), ({"tokens": 60, "tps": 100.0}, [["code", None], ["edit", 12.0]]))
        self.assertEqual((real["tps"], real["prefill"], real["prompts"]), (None, None, [["c01", None]]))
        self.assertIsNone(other["prefill"])

    def test_a_half_written_line_is_left_out(self):
        """A hold that is still running is still writing its gen file."""
        (bench,) = self.bench([row("code", 0.0, 0, 10.0), '{"prompt": "ed'])
        self.assertEqual(bench["prompts"], [["code", 10.0]])

    def test_a_config_file_that_does_not_read_is_left_out(self):
        folder = self.run_folder("x", "r", [("a", BASE["args"], BASE["env"])])
        (folder / "cfg-b.json").write_text('{"args": ')
        self.assertEqual([c["name"] for c in read_runs(self.root, HOME)[0]["configs"]], ["a"])


class Endpoint(unittest.TestCase):
    """GET /router/bench-runs through the real Handler."""

    def serve(self, benches):
        import router
        server = router.Server(("127.0.0.1", 0), router.Handler)
        server.benches = benches
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_address[1]}"

    def get(self, url):
        try:
            with urllib.request.urlopen(url, timeout=10) as reply:
                return reply.status, json.load(reply)
        except urllib.error.HTTPError as err:
            return err.code, json.load(err)

    def test_answers_the_runs(self):
        root = Path(tempfile.mkdtemp(prefix="benches-endpoint-"))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        folder = root / "x" / "e2e" / "r"
        folder.mkdir(parents=True)
        (folder / "run.log").write_text("")
        status, said = self.get(self.serve(root) + "/router/bench-runs")
        self.assertEqual((status, [r["id"] for r in said["runs"]]), (200, ["x/r"]))

    def test_a_bench_tool_that_does_not_load_breaks_only_the_bench_runs(self):
        """tools/gen-bench.py and tools/depth-bench.py are scripts that people
        edit. One that does not load answers this request with its error."""
        root = Path(tempfile.mkdtemp(prefix="benches-endpoint-"))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        folder = root / "x" / "e2e" / "r"
        folder.mkdir(parents=True)
        (folder / "cfg-a.json").write_text(json.dumps(BASE))
        (folder / "gen-a.jsonl").write_text(row("code", 0.0, 0, 10.0) + "\n")
        (folder / "run.log").write_text("")
        url = self.serve(root)
        with mock.patch.object(benches, "tool", side_effect=SyntaxError("invalid syntax")):
            status, said = self.get(url + "/router/bench-runs")
        self.assertEqual(status, 500)
        self.assertIn("invalid syntax", said["error"]["message"])


class Start(unittest.TestCase):
    def test_the_router_starts_without_loading_a_bench_tool(self):
        """A bench tool that does not load must not stop the router: the
        reader loads one only when the bench runs are asked for."""
        loaded = subprocess.run(
            [sys.executable, "-c", "import router, router.store.benches as b; "
                                   "print(b.tool.cache_info().currsize)"],
            cwd=Path(__file__).resolve().parents[2], capture_output=True, text=True, check=True)
        self.assertEqual(loaded.stdout.strip(), "0")


if __name__ == "__main__":
    unittest.main()
