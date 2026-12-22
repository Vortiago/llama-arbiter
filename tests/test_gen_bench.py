"""The summary math of tools/gen-bench.py.

No server: each case gives the rows a run would write and checks the
numbers the summary prints from them.
"""
import importlib.util
import tempfile
import pathlib
import unittest
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "gen_bench", Path(__file__).resolve().parent.parent / "tools" / "gen-bench.py")
gen_bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(gen_bench)


def row(**over):
    base = {"label": "a", "prompt": "code", "temp": 0.0, "rep": 0,
            "gen_tps": 30.0, "prompt_tps": 100.0, "acceptance": 0.75,
            "predicted_n": 256, "predicted_ms": 1000.0}
    base.update(over)
    return base


class Median(unittest.TestCase):
    def test_odd(self):
        self.assertEqual(gen_bench.median([3, 1, 2]), 2)

    def test_even_is_the_mean_of_the_middle_two(self):
        self.assertEqual(gen_bench.median([4, 1, 3, 2]), 2.5)

    def test_empty_is_none(self):
        self.assertIsNone(gen_bench.median([]))


class Acceptance(unittest.TestCase):
    def test_accepted_over_drafted(self):
        self.assertEqual(gen_bench.acceptance({"draft_n": 40, "draft_n_accepted": 30}), 0.75)

    def test_no_draft_is_none(self):
        self.assertIsNone(gen_bench.acceptance({}))
        self.assertIsNone(gen_bench.acceptance({"draft_n": 0, "draft_n_accepted": 0}))


class PerPromptSummary(unittest.TestCase):
    def test_median_and_spread_per_label_prompt_and_temp(self):
        rows = [row(gen_tps=30.0, acceptance=0.7), row(gen_tps=20.0, acceptance=0.8),
                row(gen_tps=25.0, acceptance=0.9), row(temp=1.0, gen_tps=10.0)]
        out = gen_bench.summarize(rows)
        greedy = out[("a", "code", 0.0)]
        self.assertEqual(greedy["n"], 3)
        self.assertEqual(greedy["gen_tps"], 25.0)
        self.assertEqual(greedy["gen_tps_min"], 20.0)
        self.assertEqual(greedy["gen_tps_max"], 30.0)
        # spread: (max - min) / median
        self.assertAlmostEqual(greedy["gen_tps_spread"], 0.4)
        self.assertAlmostEqual(greedy["acceptance"], 0.8)
        self.assertEqual(out[("a", "code", 1.0)]["n"], 1)

    def test_missing_acceptance_is_skipped(self):
        out = gen_bench.summarize([row(acceptance=None), row(acceptance=0.5)])
        self.assertEqual(out[("a", "code", 0.0)]["acceptance"], 0.5)


class StepBreakdown(unittest.TestCase):
    def test_pooled_over_runs_per_label_and_temp(self):
        # two runs: 10 + 30 steps, 40 steps in all
        r1 = row(gen_steps=10, gen_draft_ms=20.0, gen_decode_ms=60.0, gen_emit_ms=20.0,
                 predicted_n=21, predicted_ms=100.0)
        r2 = row(gen_steps=30, gen_draft_ms=60.0, gen_decode_ms=180.0, gen_emit_ms=60.0,
                 predicted_n=61, predicted_ms=300.0, prompt="prose")
        out = gen_bench.breakdown([r1, r2])
        b = out[("a", 0.0)]
        self.assertEqual(b["steps"], 40)
        self.assertAlmostEqual(b["parts"]["draft"]["ms_per_step"], 2.0)
        self.assertAlmostEqual(b["parts"]["decode"]["ms_per_step"], 6.0)
        self.assertAlmostEqual(b["parts"]["decode"]["pct"], 60.0)
        self.assertAlmostEqual(b["ms_per_step"], 10.0)
        # tokens after the first, per step: (20 + 60) / 40
        self.assertAlmostEqual(b["tokens_per_step"], 2.0)
        self.assertAlmostEqual(b["tps"], 200.0)
        # the parts against the server's own predicted_ms
        self.assertAlmostEqual(b["coverage"], 1.0)
        self.assertNotIn("gap", b["parts"])

    def test_rows_without_trace_are_left_out(self):
        self.assertEqual(gen_bench.breakdown([row()]), {})

    def test_decode_wait_is_a_share_of_decode_not_a_part(self):
        r = row(gen_steps=4, gen_decode_ms=8.0, gen_decode_wait_ms=2.0, gen_emit_ms=2.0,
                predicted_n=9, predicted_ms=10.0)
        b = gen_bench.breakdown([r])[("a", 0.0)]
        self.assertNotIn("decode_wait", b["parts"])
        self.assertAlmostEqual(b["decode_wait_ms_per_step"], 0.5)
        self.assertAlmostEqual(b["ms_per_step"], 2.5)


class ABOrder(unittest.TestCase):
    def test_order_alternates_per_rep(self):
        self.assertEqual(gen_bench.ab_order(["a", "b"], 0), ["a", "b"])
        self.assertEqual(gen_bench.ab_order(["a", "b"], 1), ["b", "a"])
        self.assertEqual(gen_bench.ab_order(["a"], 1), ["a"])


def fake_post(url, path, body, timeout=900):
    """A server whose tokenizer makes one token of each 4 characters of a
    line and one of its newline."""
    if path == "/tokenize":
        toks = []
        for line in body["content"].splitlines(keepends=True):
            text = line.rstrip("\n")
            toks += [text[i:i + 4] for i in range(0, len(text), 4)]
            toks += ["\n"] * (len(line) - len(text))
        return {"tokens": toks}
    if path == "/detokenize":
        return {"content": "".join(body["tokens"])}
    raise AssertionError(path)


class HeadTokens(unittest.TestCase):
    def setUp(self):
        self.real_post = gen_bench.post
        gen_bench.post = fake_post

    def tearDown(self):
        gen_bench.post = self.real_post

    def assert_reaches(self, text, target):
        head = gen_bench.head_tokens("", text, target)
        self.assertTrue(text.startswith(head))
        n = gen_bench.n_tokens("", head)
        self.assertLessEqual(n, target)
        self.assertGreaterEqual(n, target - 2)

    def test_a_long_early_line_does_not_end_the_cut(self):
        self.assert_reaches("short\n" + "x" * 40000 + "\n" + "y = 1\n" * 1000, 4096)

    def test_a_first_cut_a_little_over_the_target_is_not_empty(self):
        # 51 tokens a 200-character line: the first cut of 4 characters a
        # token is under 1% over 4096 tokens.
        self.assert_reaches(("z" * 199 + "\n") * 500, 4096)

    def test_a_short_text_is_taken_whole(self):
        text = "a = 1\n" * 10
        self.assertEqual(gen_bench.head_tokens("", text, 4096), text)


class Prompts(unittest.TestCase):
    def test_a_code_cut_mid_line_still_closes_its_fence_on_a_line_of_its_own(self):
        def post(url, path, body, timeout=900):
            if path == "/apply-template":
                return {"prompt": body["messages"][0]["content"]}
            return fake_post(url, path, body, timeout)
        real, gen_bench.post = gen_bench.post, post
        try:
            with tempfile.TemporaryDirectory() as d:
                f = pathlib.Path(d) / "m.py"
                f.write_text("def a_long_function_name(self):\n    return 1\n" * 400)
                prompts = gen_bench.build_prompts("", str(f), 30, str(f))
        finally:
            gen_bench.post = real
        for pid in ("summary", "edit"):
            with self.subTest(pid):
                self.assertTrue(prompts[pid].endswith("\n```"))
                self.assertFalse(prompts[pid].endswith("\n\n```"))


class Sampling(unittest.TestCase):
    def test_greedy_ignores_the_overrides(self):
        self.assertEqual(gen_bench.sampling(0.0, {"top_p": 1.0, "temperature": 0.7}), {"temperature": 0.0})

    def test_temp_1_without_overrides_leaves_the_rest_to_the_backend(self):
        """A backend's defaults are its row's sampling. Sent from here, Qwen's
        top-p, top-k and min-p measured Nano at Qwen's sampling."""
        self.assertEqual(gen_bench.sampling(1.0, {}), {"temperature": 1.0})

    def test_temp_1_sends_only_the_overrides_given(self):
        self.assertEqual(gen_bench.sampling(1.0, {"min_p": 0.005}),
                         {"temperature": 1.0, "min_p": 0.005})

    def test_the_args_give_only_the_overrides_set(self):
        import argparse
        ap = argparse.ArgumentParser()
        gen_bench.add_sampling_args(ap)
        self.assertEqual(gen_bench.sampling_overrides(ap.parse_args([])), {})
        a = ap.parse_args(["--temperature", "0.8", "--top-p", "1.0", "--top-k", "0", "--min-p", "0.005"])
        self.assertEqual(gen_bench.sampling_overrides(a),
                         {"temperature": 0.8, "top_p": 1.0, "top_k": 0, "min_p": 0.005})

    def test_a_request_sends_the_sampling_it_is_given(self):
        sent = []
        real = gen_bench.post
        gen_bench.post = lambda url, path, body, timeout=900: sent.append(body) or {"timings": {}}
        try:
            gen_bench.run_one("", "p", gen_bench.sampling(1.0, {"min_p": 0.005}), 1, 8)
        finally:
            gen_bench.post = real
        self.assertEqual(sent[0]["min_p"], 0.005)
        self.assertNotIn("top_p", sent[0])


if __name__ == "__main__":
    unittest.main()
