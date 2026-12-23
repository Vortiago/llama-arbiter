"""tools/check_build/verdict.py: the limits, on numbers that real runs gave."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from check_build import verdict  # noqa: E402

NAN = float("nan")


def S(kld, kld_err, same_top, same_top_err, ppl, ln, ln_err):
    return {"kld": kld, "kld_err": kld_err, "same_top": same_top, "same_top_err": same_top_err,
            "ppl": ppl, "ln_ppl_ratio": ln, "ln_ppl_ratio_err": ln_err}


# Three models, each with a new build that gave the same answers as the live one.
MEASURED = {
    "a": {"large": {"noise": S(0.011655, 0.000292, 96.374, 0.146, 3.063682, 0.000498, 0.001463),
                    "new": S(-0.0, 0.0, 99.994, 0.006, 3.063378, 0.000399, 0.000365)},
          "small": {"live": S(0.018319, 0.000619, 93.573, 0.383, 6.305546, 0.003506, 0.003644),
                    "new": S(0.018058, 0.000674, 93.939, 0.373, 6.258782, -0.003938, 0.003433)}},
    "b": {"large": {"noise": S(0.000121, 0.000005, 99.585, 0.050, 3.749245, 0.000231, 0.000282),
                    "new": S(-0.0, 0.0, 100.0, 0.0, 3.750204, 0.000486, 0.000233)},
          "small": {"live": S(0.000130, 0.000008, 99.462, 0.114, 8.027667, -0.000097, 0.000298),
                    "new": S(0.000151, 0.000013, 99.462, 0.114, 8.027702, -0.000093, 0.000301)}},
    "c": {"large": {"noise": S(0.001030, 0.000023, 98.883, 0.082, 3.190824, 0.000514, 0.000521),
                    "new": S(0.001081, 0.000034, 98.895, 0.082, 3.192192, 0.000943, 0.000509)},
          "small": {"live": S(0.001544, 0.000047, 98.167, 0.210, 7.304757, 0.000770, 0.001027),
                    "new": S(0.001488, 0.000047, 98.412, 0.195, 7.306075, 0.000951, 0.000994)}},
}


def failed(checks):
    return [c["check"] for c in checks if not c["ok"]]


class Scores(unittest.TestCase):
    def changed(self, model, shape, **values):
        scores = json.loads(json.dumps(MEASURED[model]))
        scores[shape]["new"].update(values)
        return failed(verdict.judge_scores(scores))

    def test_the_measured_builds_pass(self):
        for model, scores in MEASURED.items():
            with self.subTest(model):
                checks = verdict.judge_scores(scores)
                self.assertEqual(failed(checks), [])
                self.assertEqual(len(checks), 6)
                self.assertEqual({frozenset(c) for c in checks}, {frozenset(("check", "ok", "why"))})

    def test_the_live_build_as_the_new_one_passes(self):
        for model, scores in MEASURED.items():
            with self.subTest(model):
                same = {"large": dict(scores["large"], new=scores["large"]["noise"]),
                        "small": dict(scores["small"], new=scores["small"]["live"])}
                self.assertEqual(failed(verdict.judge_scores(same)), [])

    def test_a_larger_distance_fails(self):
        self.assertEqual(self.changed("c", "large", kld=0.00125), ["scores large, distance"])
        self.assertEqual(self.changed("a", "small", kld=0.0225), ["scores small, distance"])

    def test_a_few_very_wrong_tokens_fail(self):
        # 8 of 16380 tokens with a KLD of 5. They raise the error of the new
        # build too, so an error taken from the new build would hide them.
        self.assertEqual(self.changed("c", "large", kld=0.00347, kld_err=0.00086), ["scores large, distance"])
        self.assertEqual(self.changed("a", "large", kld=0.01410, kld_err=0.00091), ["scores large, distance"])
        # One such token, in a model with little noise.
        self.assertEqual(self.changed("b", "large", kld=0.00043, kld_err=0.00031), ["scores large, distance"])

    def test_another_top_token_more_often_fails(self):
        self.assertEqual(self.changed("c", "large", same_top=98.4), ["scores large, top token"])

    def test_a_changed_perplexity_fails_in_both_directions(self):
        self.assertEqual(self.changed("c", "large", ln_ppl_ratio=0.004), ["scores large, perplexity"])
        self.assertEqual(self.changed("c", "large", ln_ppl_ratio=-0.003), ["scores large, perplexity"])

    def test_live_without_noise_leaves_room_for_rounding(self):
        exact = S(0.0, 0.0, 100.0, 0.0, 6.006379, 0.0005, 0.000003)
        scores = {"large": {"noise": exact, "new": S(0.00008, 0.000004, 99.6, 0.05, 6.007, 0.0009, 0.0003)},
                  "small": {"live": exact, "new": exact}}
        self.assertEqual(failed(verdict.judge_scores(scores)), [])
        scores["large"]["new"] = S(0.017191, 0.000812, 94.624, 0.499, 6.02, 0.0030, 0.004947)
        self.assertEqual(len(failed(verdict.judge_scores(scores))), 3)

    def test_what_is_not_a_number_fails(self):
        for value in (NAN, float("inf")):
            broken = S(*[value] * 7)
            for side in ("noise", "new"):
                scores = json.loads(json.dumps(MEASURED["c"]))
                scores["large"][side] = broken
                with self.subTest(value=value, side=side):
                    self.assertEqual(len(failed(verdict.judge_scores(scores))), 3)

    def test_the_reason_has_the_numbers(self):
        why = {c["check"]: c["why"] for c in verdict.judge_scores(MEASURED["c"])}
        self.assertEqual(why["scores large, distance"], "KLD 0.001081, live 0.001030, limit 0.001128")
        self.assertEqual(why["scores large, top token"], "another top token 1.105 %, live 1.117 %, limit 1.465 %")
        self.assertEqual(why["scores large, perplexity"],
                         "ln(PPL new / live) +0.000429, limit 0.002210 up or down")


def tool_rows(right, valid=48, total=48):
    return [{"id": f"case{i // 2}", "seed": i % 2, "valid": i < valid, "good": i < right, "why": "read"}
            for i in range(total)]


class Tools(unittest.TestCase):
    def test_the_measured_builds_pass(self):
        for live, new in ((43, 42), (41, 41)):
            checks = verdict.judge_tools(tool_rows(live), tool_rows(new))
            self.assertEqual(failed(checks), [])
        self.assertEqual([c["check"] for c in checks], ["tool calls, valid", "tool calls, right"])

    def test_one_invalid_call_fails_when_all_of_live_are_valid(self):
        checks = verdict.judge_tools(tool_rows(43), tool_rows(43, valid=47))
        self.assertEqual(failed(checks), ["tool calls, valid"])
        self.assertIn("case23/1 (read)", checks[0]["why"])

    def test_as_many_invalid_calls_as_live_pass(self):
        self.assertEqual(failed(verdict.judge_tools(tool_rows(43, valid=46), tool_rows(43, valid=46))), [])

    def test_fewer_right_calls_fail_only_beyond_chance(self):
        limit = [new for new in range(49) if not failed(verdict.judge_tools(tool_rows(43), tool_rows(new)))]
        self.assertEqual(limit, list(range(36, 49)))
        checks = verdict.judge_tools(tool_rows(43), tool_rows(35))
        self.assertEqual(failed(checks), ["tool calls, right"])
        self.assertIn("35 of 48, live 43 of 48, p 0.0", checks[1]["why"])

    def test_fisher_gives_the_known_value(self):
        self.assertAlmostEqual(verdict.fisher_lower(1, 4, 3, 4), 17 / 70)
        self.assertEqual(verdict.fisher_lower(48, 48, 48, 48), 1.0)

    def test_missing_rows_fail(self):
        for live, new in ((tool_rows(43), tool_rows(30, total=30)), (tool_rows(30, total=30), tool_rows(43)), ([], [])):
            checks = verdict.judge_tools(live, new)
            self.assertEqual([(c["check"], c["ok"]) for c in checks], [("tool calls, complete", False)])


ROUNDS, TOKENS = (58, 614, 38, 330), (200, 1682, 138, 878)      # a measured live run


def speed_rows(steps, prefill, rounds=ROUNDS, tokens=TOKENS):
    """Rows of the tasks c01 and q01, without and with tools, then the 32k prompt."""
    keys = [("c01", False), ("q01", False), ("c01", True), ("q01", True), ("prefill", False)]
    return [{"task": task, "tools": tools, "step_ms": step, "prompt_tps": tps, "prompt_n": n, "gen_steps": count,
             "predicted_n": made, "gen_tps": step and 1000 * made / count / step}
            for (task, tools), step, tps, n, count, made in zip(
                keys, [*steps, None], prefill, (83, 304, 776, 997, 32768), [*rounds, None], [*tokens, 1])]


class Speed(unittest.TestCase):
    STEPS = (35.69, 35.70, 39.43, 39.26)
    LIVE = speed_rows(STEPS, (151, 355, 411, 437, 450))

    def judge(self, steps, prefill=(151, 355, 411, 437, 450), **made):
        return failed(verdict.judge_speed(self.LIVE, speed_rows(steps, prefill, **made)))

    def test_a_measured_faster_build_passes(self):
        new = speed_rows((29.69, 29.96, 31.16, 31.54), (197, 431, 465, 498, 520),
                         (91, 765, 38, 188), (310, 1966, 138, 545))
        checks = verdict.judge_speed(self.LIVE, new)
        self.assertEqual([(c["check"], c["ok"]) for c in checks],
                         [("speed, round", True), ("speed, tokens a round", True), ("speed, prefill", True)])
        self.assertIn("c01 35.7/29.7", checks[0]["why"])
        self.assertIn("c01 with tools 39.4/31.2", checks[0]["why"])

    def test_two_starts_of_one_build_pass(self):
        same = (70, 1320, 142, 493), (234, 3473, 484, 1233)
        first = speed_rows((63.08, 65.58, 68.76, 65.20), (111, 203, 227, 222, 400), *same)
        second = speed_rows((63.64, 66.63, 69.75, 70.74), (113, 199, 225, 192, 376), *same)
        self.assertEqual(failed(verdict.judge_speed(first, second)), [])
        self.assertEqual(failed(verdict.judge_speed(second, first)), [])

    def test_all_tasks_a_little_slower_fails(self):
        self.assertEqual(self.judge([1.07 * s for s in (35.69, 35.70, 39.43, 39.26)]), ["speed, round"])

    def test_one_task_much_slower_fails(self):
        self.assertEqual(self.judge((35.69, 35.70, 39.43, 1.15 * 39.26)), ["speed, round"])

    def test_a_task_with_few_rounds_does_not_fail_a_good_build(self):
        # One live build gave the same case 146 rounds of 25.4 ms, and 114 of 33.5 ms with another seed.
        self.assertEqual(self.judge((35.69, 35.70, 39.43 * 33.5 / 25.4, 39.26), rounds=(58, 614, 114, 330)), [])
        # The new build has few rounds, where live has many.
        self.assertEqual(self.judge((35.69, 35.70, 39.43, 1.15 * 39.26), rounds=(58, 614, 38, 110),
                                    tokens=(200, 1682, 138, 293)), [])

    def test_a_build_that_accepts_no_draft_fails(self):
        self.assertEqual(self.judge(self.STEPS, tokens=ROUNDS), ["speed, tokens a round"])

    def test_a_few_tokens_less_a_round_pass_and_many_less_fail(self):
        # Two good builds: 2.787 and 2.735 tokens a round. The lowest pair, of two tasks, had 0.905 of live.
        for share, wrong in ((1.05, []), (0.905, []), (0.8, ["speed, tokens a round"])):
            self.assertEqual(self.judge(self.STEPS, tokens=[share * n for n in TOKENS]), wrong, share)

    def test_the_reason_has_the_tokens_a_second(self):
        why = verdict.judge_speed(self.LIVE, speed_rows(self.STEPS, (151, 355, 411, 437, 450), tokens=ROUNDS))[1]["why"]
        self.assertIn("1.000 tokens a round, live 2.787, limit 2.369", why)
        self.assertIn("c01 96.6/28.0", why)

    def test_a_slower_long_prompt_fails(self):
        self.assertEqual(self.judge((35.69, 35.70, 39.43, 39.26), (151, 355, 411, 437, 390)), ["speed, prefill"])

    def test_a_slow_read_of_a_short_prompt_does_not_fail_a_good_build(self):
        # Two starts of one build read the same 1137 tokens at 222 and at 192 tokens a second.
        self.assertEqual(self.judge((35.69, 35.70, 39.43, 39.26), (151, 355, 411 / 1.21, 437, 450)), [])

    def test_a_missing_task_fails(self):
        self.assertEqual(self.judge((35.69, 35.70, 39.43, None)), ["speed, round"])
        self.assertEqual(failed(verdict.judge_speed(self.LIVE, self.LIVE[:4])), ["speed, prefill"])
        self.assertEqual(failed(verdict.judge_speed([], [])),
                         ["speed, round", "speed, tokens a round", "speed, prefill"])

    def test_a_value_that_is_not_a_number_fails(self):
        self.assertEqual(self.judge((35.69, 35.70, 39.43, NAN)), ["speed, round"])


if __name__ == "__main__":
    unittest.main()
