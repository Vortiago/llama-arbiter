"""The bench runs that card holds made, read from their folders
(store/benches.py), and GET /router/bench-runs.
"""
import json
import os
import shutil
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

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

    def one(self, configs, log="", gens=None):
        folder = self.run_folder("x", "r", configs, log)
        for name, lines in (gens or {}).items():
            (folder / f"gen-{name}.jsonl").write_text("\n".join(lines) + "\n")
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

    def test_a_config_without_a_gen_bench_has_no_numbers(self):
        self.assertIsNone(self.one([("a", BASE["args"], BASE["env"])])["configs"][0]["gen"])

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
        gen = self.one([("a", BASE["args"], BASE["env"])], gens={"a": lines})["configs"][0]["gen"]
        cold = gen["temps"][0]
        # Parts: 4000 + 500 and 5600 + 700 ms in 200 steps, for 2 x 199 tokens.
        self.assertEqual((cold["temp"], cold["ms_step"], cold["tok_step"]), (0.0, 54.0, 1.99))
        self.assertAlmostEqual(cold["tps"], 398 / 10.8)
        self.assertEqual(cold["prompts"], [["code", 10.0], ["edit", 20.0]])
        self.assertAlmostEqual(cold["acceptance"], 100 / 150)
        self.assertEqual(cold["parts"], {"decode": 48.0, "draft": 6.0})
        self.assertEqual(gen["temps"][1]["temp"], 1.0)
        self.assertAlmostEqual(gen["temps"][1]["tps"], 398 / 9.0)
        # The largest prompt, read in each first-round row of it.
        self.assertEqual(gen["prefill"], {"tokens": 1200, "tps": 60.0})

    def test_a_config_without_a_draft_has_no_acceptance(self):
        """gen-bench writes null draft counts for a server with no draft."""
        lines = [row("code", 0.0, 0, 10.0, draft_n=None, draft_n_accepted=None)]
        gen = self.one([("a", BASE["args"], BASE["env"])], gens={"a": lines})["configs"][0]["gen"]
        self.assertIsNone(gen["temps"][0]["acceptance"])

    def test_a_half_written_line_is_left_out(self):
        """A hold that is still running is still writing its gen file."""
        lines = [row("code", 0.0, 0, 10.0), '{"prompt": "ed']
        gen = self.one([("a", BASE["args"], BASE["env"])], gens={"a": lines})["configs"][0]["gen"]
        self.assertEqual(gen["temps"][0]["prompts"], [["code", 10.0]])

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
            return err.code, None

    def test_answers_the_runs(self):
        root = Path(tempfile.mkdtemp(prefix="benches-endpoint-"))
        self.addCleanup(shutil.rmtree, root, ignore_errors=True)
        folder = root / "x" / "e2e" / "r"
        folder.mkdir(parents=True)
        (folder / "run.log").write_text("")
        status, said = self.get(self.serve(root) + "/router/bench-runs")
        self.assertEqual((status, [r["id"] for r in said["runs"]]), (200, ["x/r"]))

    def test_without_a_folder_there_are_no_runs_to_show(self):
        self.assertEqual(self.get(self.serve(None) + "/router/bench-runs")[0], 404)


if __name__ == "__main__":
    unittest.main()
