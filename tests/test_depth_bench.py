"""The summary math and the guards of tools/depth-bench.py.

No server: each case gives the rows a run would write, or a path, and checks
what the tool computes or refuses.
"""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("depth_bench", ROOT / "tools" / "depth-bench.py")
depth_bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(depth_bench)


def row(depth, decode_ms, draft_ms=10.0, steps=100, **over):
    """A rep at one depth: steps generate steps, each with the given parts."""
    base = {"label": "a", "temp": 0.0, "depth": depth, "rep": 0,
            "gen_steps": steps, "gen_decode_ms": decode_ms * steps, "gen_draft_ms": draft_ms * steps,
            "predicted_n": 2 * steps + 1, "predicted_ms": (decode_ms + draft_ms) * steps,
            "gen_tps": 20.0, "suffix_only": True}
    base.update(over)
    return base


class Fit(unittest.TestCase):
    def test_a_line_through_the_points(self):
        slope, intercept, r2 = depth_bench.fit([(0, 1.0), (1, 3.0), (2, 5.0)])
        self.assertAlmostEqual(slope, 2.0)
        self.assertAlmostEqual(intercept, 1.0)
        self.assertAlmostEqual(r2, 1.0)

    def test_one_depth_has_no_slope(self):
        self.assertEqual(depth_bench.fit([(4096, 1.0), (4096, 2.0)]), (None, None, None))


class ByDepth(unittest.TestCase):
    def test_parts_per_step_at_each_depth(self):
        bd = depth_bench.by_depth([row(4096, 80.0), row(4096, 82.0, rep=1), row(65536, 110.0)])
        self.assertAlmostEqual(bd[("a", 0.0, 4096)]["parts"]["decode"]["ms_per_step"], 81.0)
        self.assertAlmostEqual(bd[("a", 0.0, 65536)]["parts"]["decode"]["ms_per_step"], 110.0)
        self.assertAlmostEqual(bd[("a", 0.0, 65536)]["ms_per_step"], 120.0)

    def test_a_rep_that_read_the_prefix_again_is_left_out(self):
        bd = depth_bench.by_depth([row(4096, 80.0), row(4096, 500.0, rep=1, suffix_only=False)])
        self.assertAlmostEqual(bd[("a", 0.0, 4096)]["parts"]["decode"]["ms_per_step"], 80.0)


class Slopes(unittest.TestCase):
    def test_ms_per_step_per_1000_tokens_for_each_part_and_the_step(self):
        rows = [row(4096, 80.0), row(36864, 96.0), row(69632, 112.0)]
        s = depth_bench.slopes(rows)[("a", 0.0)]
        self.assertAlmostEqual(s["decode"][0], 16.0 / 32.768)
        self.assertAlmostEqual(s["draft"][0], 0.0)
        self.assertAlmostEqual(s["step"][0], 16.0 / 32.768)


class SuffixOnly(unittest.TestCase):
    def test_the_suffix_and_a_little_more_is_a_restore(self):
        self.assertTrue(depth_bench.suffix_only(prompt_n=40, suffix_n=32))

    def test_more_than_the_slack_is_a_reread(self):
        self.assertFalse(depth_bench.suffix_only(prompt_n=4000, suffix_n=32))

    def test_no_count_is_not_a_restore(self):
        self.assertFalse(depth_bench.suffix_only(prompt_n=None, suffix_n=32))


class SlotDir(unittest.TestCase):
    def test_the_routers_slot_dir_is_refused(self):
        with self.assertRaises(SystemExit):
            depth_bench.check_slot_dir(ROOT / "run" / "slots" / "bench")

    def test_a_scratch_dir_is_taken(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(depth_bench.check_slot_dir(Path(d)), Path(d).resolve())

    def test_the_slot_name_says_what_it_holds(self):
        self.assertEqual(depth_bench.slot_name("b", 32768), "depth-bench-b-32768.bin")


class Text(unittest.TestCase):
    def default_text(self):
        return [Path(p) for p in depth_bench.parser().parse_args(["u", "--slot-dir", "d"]).text]

    def test_a_change_to_the_router_does_not_change_the_default_text(self):
        for path in self.default_text():
            self.assertNotIn(ROOT / "bin", path.resolve().parents)

    def test_the_default_text_fills_the_deepest_default_depth(self):
        """At least 4 characters for each token of the deepest default depth."""
        depths = depth_bench.parser().parse_args(["u"]).depths
        need = 4 * max(int(d) for d in depths.split(","))
        self.assertGreaterEqual(sum(len(p.read_text()) for p in self.default_text()), need)


class Sampling(unittest.TestCase):
    def test_a_rep_sends_the_sampling_it_is_given(self):
        sent = []

        def fake(url, path, body, timeout=900):
            sent.append((path, body))
            return {"timings": {}} if path == "/completion" else {"n_restored": 1}

        with mock.patch.object(depth_bench, "post", fake), mock.patch.object(depth_bench.gen_bench, "post", fake):
            depth_bench.run_rep("", 0, "pre", "q", 1, "s.bin",
                                depth_bench.gen_bench.sampling(1.0, {"top_p": 1.0, "top_k": 0}), 1, 8)
        body = dict(sent)["/completion"]
        self.assertEqual((body["top_p"], body["top_k"], body["temperature"]), (1.0, 0, 1.0))

    def test_the_tool_takes_the_sampling_args(self):
        a = depth_bench.parser().parse_args(["u", "--slot-dir", "d", "--top-p", "1.0", "--min-p", "0.005"])
        self.assertEqual(depth_bench.gen_bench.sampling_overrides(a), {"top_p": 1.0, "min_p": 0.005})


if __name__ == "__main__":
    unittest.main()
