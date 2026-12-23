"""tools/check_build/scores.py: the llama-perplexity runs, against a fake
program, and the reading of real log text."""
import json
import os
import signal
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from check_build import scores  # noqa: E402
from check_build.card import ClientWaits  # noqa: E402

LOG = """\
0.57.330.340 I kl_divergence: computing over 4 chunks, n_ctx=8192, batch_size=2048, n_seq=1

chunk             PPL               ln(PPL(Q)/PPL(base))          KL Divergence              Δp RMS            Same top p
   4       3.1922 ±    0.0523       0.00094 ±    0.00051       0.00108 ±    0.00003     0.979 ±  0.060 %    98.895 ±  0.082 %

====== Perplexity statistics ======
Mean PPL(Q)                   :   3.192192 ±   0.052260
Mean PPL(base)                :   3.189184 ±   0.052131
Cor(ln(PPL(Q)), ln(PPL(base))):  99.95%
Mean ln(PPL(Q)/PPL(base))     :   0.000943 ±   0.000509
Mean PPL(Q)/PPL(base)         :   1.000943 ±   0.000509
Mean PPL(Q)-PPL(base)         :   0.003008 ±   0.001627

====== KL divergence statistics ======
Mean    KLD:   0.001081 ±   0.000034
Maximum KLD:   0.349605
Median  KLD:   0.000165

====== Token probability statistics ======
Mean    Δp: -0.015 ± 0.008 %
Same top p: 98.895 ± 0.082 %
"""
FROM_LOG = {"kld": 0.001081, "kld_err": 0.000034, "same_top": 98.895, "same_top_err": 0.082,
            "ppl": 3.192192, "ln_ppl_ratio": 0.000943, "ln_ppl_ratio_err": 0.000509}
LOAD_ERROR = """\
0.00.871.547 W model has unused tensor blk.64.nextn.hnorm.weight (size = 20480 bytes) -- ignoring
0.00.955.558 E llama_model_load: error loading model: check_tensor_dims: tensor 'blk.64.x' has wrong shape
0.00.955.605 E llama_perplexity: unable to load model
"""

# Writes the reference, or needs it. Each run adds a line to calls.jsonl.
FAKE = """\
#!{python}
import json, os, sys, time
args = sys.argv[1:]
here = os.path.dirname(os.path.abspath(__file__))
top = os.path.dirname(here)
fds = [os.path.realpath("/proc/self/fd/" + n) for n in os.listdir("/proc/self/fd")]
with open(top + "/calls.jsonl", "a") as f:
    f.write(json.dumps({{"build": os.path.basename(here), "args": args, "env": dict(os.environ), "fds": fds,
                        "pid": os.getpid()}}) + "\\n")
number = sum(1 for _ in open(top + "/calls.jsonl"))
if number == int(os.environ.get("FAIL_AT", 0)):
    print(open(top + "/error.log").read()); sys.exit(1)
if "--save-all-logits" in args:
    open(args[args.index("--save-all-logits") + 1], "w").write("reference")
    print("Final estimate: PPL = 3.1892 +/- 0.05213"); sys.exit(0)
assert open(args[args.index("--kl-divergence-base") + 1]).read() == "reference"
if os.environ.get("HANG"): time.sleep(60)
print(open(top + "/scores.log").read())
"""
LIVE_ARGS = """/opt/live/llama-server --model /m/trunk-00001-of-00002.gguf --alias a-model --threads 36 --numa distribute
    --parallel 1 --flash-attn auto --jinja --agent --metrics --fit off --cache-ram 0 --checkpoint-min-step 2048
    --ctx-checkpoints 8 --no-cache-idle-slots -lv 4 --host 127.0.0.1 --port 1 --slot-save-path /s/ --temp 1.0
    --top-p 0.95 --top-k -1 --min-p 0.0 --model-draft /m/draft.gguf --spec-type ngram-mod,draft-mtp
    --spec-draft-n-max 3 --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 16 --mmproj /m/mmproj.gguf
    --no-mmproj-offload --n-gpu-layers 99 --n-cpu-moe 38 --backend-sampling --cpu-moe-draft
    --cache-type-k q8_0 --cache-type-v q8_0 --ctx-size 262144 --batch-size 512 --ubatch-size 512""".split()


class ParseLog(unittest.TestCase):
    def test_the_values_of_a_log(self):
        self.assertEqual(scores.parse_log(LOG), FROM_LOG)

    def test_an_identical_build(self):
        log = LOG.replace("0.001081 ±   0.000034", "-0.000000 ±   0.000000").replace("98.895 ± 0.082 %\n", "100.000 ± 0.000 %\n")
        got = scores.parse_log(log)
        self.assertEqual((got["kld"], got["kld_err"], got["same_top"], got["same_top_err"]), (0, 0, 100, 0))

    def test_nan_is_a_value(self):
        got = scores.parse_log(LOG.replace("0.001081 ±   0.000034", "nan ±       -nan"))
        self.assertNotEqual(got["kld"], got["kld"])
        self.assertNotEqual(got["kld_err"], got["kld_err"])

    def test_a_log_without_scores_is_refused_with_its_error(self):
        with self.assertRaisesRegex(ValueError, "wrong shape"):
            scores.parse_log(LOAD_ERROR)
        with self.assertRaisesRegex(ValueError, "computing over 4 chunks"):
            scores.parse_log(LOG.splitlines()[0])


class RunScores(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.top = Path(folder.name)
        self.work = self.top / "work"
        self.work.mkdir()
        (self.top / "scores.log").write_text(LOG)
        (self.top / "error.log").write_text(LOAD_ERROR)
        for build in ("live", "new"):
            program = self.top / build / "llama-perplexity"
            program.parent.mkdir()
            program.write_text(textwrap.dedent(FAKE).format(python=sys.executable))
            program.chmod(0o755)
        self.live = SimpleNamespace(name="gpu_a", args=LIVE_ARGS, env={"PATH": os.environ["PATH"], "LLAMA_MOE_SPLIT": "32"})

    def run_scores(self, new_env=None, **options):
        return scores.run_scores(self.live, self.top / "live", self.top / "new", new_env or {},
                                 self.top / "text.txt", self.work, **options)

    def calls(self):
        path = self.top / "calls.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []

    def value(self, call, flag):
        self.assertEqual(call["args"].count(flag), 1, flag)
        return call["args"][call["args"].index(flag) + 1]

    def test_the_runs_and_the_result(self):
        self.assertEqual(self.run_scores(), {"large": {"noise": FROM_LOG, "new": FROM_LOG},
                                             "small": {"live": FROM_LOG, "new": FROM_LOG}})
        self.assertEqual([(c["build"], self.value(c, "-c"), self.value(c, "-ub"), "--save-all-logits" in c["args"])
                          for c in self.calls()],
                         [("live", "8192", "512", True), ("live", "8192", "256", False), ("new", "8192", "512", False),
                          ("live", "2048", "512", True), ("live", "2048", "3", False), ("new", "2048", "3", False)])
        for call in self.calls():
            self.assertEqual((self.value(call, "-b"), self.value(call, "--chunks"), self.value(call, "-f")),
                             ("2048", "4", str(self.top / "text.txt")))

    def test_one_shape_alone(self):
        self.assertEqual(self.run_scores(shapes=("small",)), {"small": {"live": FROM_LOG, "new": FROM_LOG}})
        self.assertEqual({self.value(c, "-c") for c in self.calls()}, {"2048"})

    def test_the_model_settings_stay_and_the_server_and_draft_flags_go(self):
        self.run_scores()
        for call in self.calls():
            flags = call["args"][:call["args"].index("-f")]
            self.assertEqual(flags, "--model /m/trunk-00001-of-00002.gguf --threads 36 --numa distribute "
                                    "--flash-attn auto --fit off --n-gpu-layers 99 --n-cpu-moe 38 "
                                    "--cache-type-k q8_0 --cache-type-v q8_0".split())

    def test_another_file_for_the_scores(self):
        self.run_scores(score_model="/m/full-head.gguf")
        self.assertEqual({self.value(c, "--model") for c in self.calls()}, {"/m/full-head.gguf"})

    def test_each_build_has_the_settings_of_its_server_and_no_other_library_path(self):
        self.live.env["OLD"] = "1"
        self.run_scores({"GGML_MOE_AHEAD": "8", "OLD": None, "LD_LIBRARY_PATH": "/copied"})
        for call in self.calls():
            env = call["env"]
            self.assertEqual(env.get("LD_LIBRARY_PATH"), "/copied" if call["build"] == "new" else None)
            self.assertEqual(env["LLAMA_MOE_SPLIT"], "32")
            self.assertEqual((env.get("GGML_MOE_AHEAD"), env.get("OLD")),
                             ("8", None) if call["build"] == "new" else (None, "1"))
        self.assertEqual(self.live.env["OLD"], "1")

    def test_the_reference_goes_and_the_logs_stay(self):
        self.run_scores()
        self.assertEqual(sorted(p.name for p in self.work.iterdir()),
                         ["large-new.log", "large-noise.log", "large-reference.log",
                          "small-live.log", "small-new.log", "small-reference.log"])

    def test_a_failed_run_names_its_error_and_leaves_no_reference(self):
        for number, name in ((1, "large-reference"), (3, "large-new")):
            (self.top / "calls.jsonl").unlink(missing_ok=True)
            self.live.env["FAIL_AT"] = str(number)
            with self.subTest(name), self.assertRaisesRegex(RuntimeError, f"{name}.*wrong shape"):
                self.run_scores()
            self.assertEqual(len(self.calls()), number)
            self.assertEqual(list(self.work.glob("*.kld")), [])

    def test_a_file_that_the_live_build_does_not_load_asks_for_another_one(self):
        self.live.env["FAIL_AT"] = "1"
        with self.assertRaisesRegex(RuntimeError, '"score_model" in the row gpu_a'):
            self.run_scores()
        # The live build loaded it, so the file is good.
        (self.top / "calls.jsonl").unlink()
        self.live.env["FAIL_AT"] = "3"
        with self.assertRaises(RuntimeError) as caught:
            self.run_scores()
        self.assertNotIn("score_model", str(caught.exception))

    def test_a_waiting_client_stops_it_between_two_runs(self):
        answers = iter([False, False, True])
        with self.assertRaises(ClientWaits):
            self.run_scores(waits=lambda: next(answers))
        self.assertEqual(len(self.calls()), 2)
        self.assertEqual(list(self.work.glob("*.kld")), [])

    def test_a_run_does_not_get_the_lock(self):
        lock = self.top / "lock"
        with open(lock, "w") as f:
            os.set_inheritable(f.fileno(), True)
            self.run_scores()
        self.assertTrue(self.calls())
        for call in self.calls():
            self.assertNotIn(str(lock.resolve()), call["fds"])

    def test_a_signal_ends_the_run(self):
        self.live.env["HANG"] = "1"

        class Stop(Exception):
            pass

        def stop(*_):
            if len(self.calls()) < 2:
                signal.setitimer(signal.ITIMER_REAL, 0.2)
                return
            raise Stop

        self.addCleanup(signal.signal, signal.SIGALRM, signal.signal(signal.SIGALRM, stop))
        signal.setitimer(signal.ITIMER_REAL, 0.2)
        with self.assertRaises(Stop):
            self.run_scores()
        with self.assertRaises(ProcessLookupError):
            os.kill(self.calls()[-1]["pid"], 0)
        self.assertEqual(list(self.work.glob("*.kld")), [])


if __name__ == "__main__":
    unittest.main()
