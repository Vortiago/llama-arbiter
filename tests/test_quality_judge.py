"""The blind pairwise judge of tools/quality-bench.py: packets, blinding,
the verdict rules and the scores. No model is called."""
import contextlib
import importlib.util
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import quality_judge as J  # noqa: E402

SPEC = importlib.util.spec_from_file_location("quality_bench", ROOT / "tools" / "quality-bench.py")
bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(bench)

LENGTH_RULE = "Do not reward length; a shorter answer that covers the same is better."


def tmp():
    d = tempfile.mkdtemp()
    unittest.addModuleCleanup(shutil.rmtree, d)
    return Path(d)


class Rubrics(unittest.TestCase):
    def test_every_x2_kind_has_a_rubric_with_the_length_rule(self):
        kinds = {t["kind"] for t in bench.load_tasks(bench.TASK_DIR, sets=["x2"])}
        for kind in sorted(kinds):
            with self.subTest(kind):
                text = J.rubric(kind)
                self.assertIn(LENGTH_RULE, text)
                self.assertIn(kind, text.splitlines()[0])

    def test_a_kind_without_a_rubric_is_refused(self):
        with self.assertRaises(SystemExit):
            J.rubric("math")


class Blind(unittest.TestCase):
    def test_thinking_is_dropped(self):
        self.assertEqual(J.blind("<think>I am Qwen, hmm</think>\nThe answer."), "The answer.")
        self.assertEqual(J.blind("plan first\n</think>\n\nThe answer."), "The answer.")

    def test_model_and_vendor_names_are_replaced(self):
        text = J.blind("Qwen thinks so. Alibaba Cloud, Mistral AI, NVIDIA Nano, Bonsai and ChatGPT agree.")
        for name in ("Qwen", "Alibaba", "Mistral", "NVIDIA", "Nano", "Bonsai", "ChatGPT"):
            self.assertNotIn(name.lower(), text.lower())
        self.assertIn("[model] thinks so.", text)

    def test_words_that_only_contain_a_name_stay(self):
        self.assertEqual(J.blind("It takes 5 nanoseconds."), "It takes 5 nanoseconds.")

    def test_self_reference_lines_are_dropped(self):
        text = J.blind("As an AI language model, I cannot be sure.\nI am Qwen, made by Alibaba.\nThe answer is 4.")
        self.assertEqual(text, "The answer is 4.")

    def test_names_listed_with_the_rule(self):
        for name in ("Qwen", "Alibaba", "Mistral", "Nano", "Bonsai"):
            self.assertIn(name, J.NAMES)

    def test_formatting_is_normalised_outside_code(self):
        text = J.blind("## Plan\r\n\r\n**Step one**: do __this__.  \n* item\n+ other\n\n\n\n---\nEnd")
        self.assertEqual(text, "Plan\n\nStep one: do this.\n- item\n- other\n\nEnd")

    def test_code_blocks_keep_their_formatting(self):
        code = "```python\n# comment\ndef __init__(self, **kw):\n    return 2 ** 3  \n```"
        self.assertEqual(J.blind("## Code\n" + code), "Code\n" + code)

    def test_inline_code_keeps_its_formatting(self):
        self.assertEqual(J.blind("Call `__init__` with `**kw`."), "Call `__init__` with `**kw`.")

    def test_a_name_in_code_is_replaced_too(self):
        self.assertNotIn("Qwen", J.blind("```python\n# written by Qwen\nx = 1\n```"))


def task(tid="s01", kind="stories", reference="Story: A\nAs a user, I want x.\nGiven a When b Then c", **scoring):
    t = {"id": tid, "set": "x2", "category": "coding" if kind in ("feature", "tests", "review") else "pm",
         "kind": kind, "prompt": f"Prompt of {tid}.", "scoring": {"method": "stories", **scoring}}
    if reference is not None:
        t["reference"] = reference
    return t


def answer(model, tid, rep, content, effort=None, **kw):
    return {"model": model, "id": tid, "rep": rep, "content": content, "effort": effort or {}, **kw}


def pack(tasks, rows, seed=1, kinds=None):
    out = tmp()
    J.pack(tasks, rows, out, seed=seed, kinds=kinds, render=lambda t: t["prompt"])
    return out, json.loads((out / "key.json").read_text())


ROWS = [answer("qwen4-35b-a3b-mtp", "s01", 0, "I am Qwen.\nStory: one\nGiven x When y Then z"),
        answer("qwen4-35b-a3b-mtp", "s01", 1, "Story: two"),
        answer("nano", "s01", 0, "Story: three", effort={"reasoning_effort": "high"}),
        answer("bonsai-2.5-27b-mtp", "s01", 0, "", error="boom")]


class Pack(unittest.TestCase):
    def test_one_packet_per_task_with_prompt_rubric_and_answers(self):
        out, key = pack([task()], ROWS)
        self.assertEqual(sorted(p.name for p in (out / "packets").iterdir()), ["s01.md"])
        text = (out / "packets" / "s01.md").read_text()
        self.assertIn("Prompt of s01.", text)
        self.assertIn(J.rubric("stories"), text)
        self.assertIn('"winner": "<X, Y or tie>"', text)
        labels = key["packets"]["s01"]["labels"]
        self.assertEqual(len(labels), 5)
        for label in labels:
            self.assertIn(f"=== Answer {label} ===", text)

    def test_a_contestant_is_model_effort_and_run_and_errors_are_left_out(self):
        _, key = pack([task()], ROWS)
        got = sorted((c["model"], json.dumps(c["effort"]), c["rep"])
                     for c in key["packets"]["s01"]["labels"].values() if "model" in c)
        self.assertEqual(got, [("nano", '{"reasoning_effort": "high"}', 0),
                               ("qwen4-35b-a3b-mtp", "{}", 0), ("qwen4-35b-a3b-mtp", "{}", 1)])

    def test_the_last_row_of_a_task_run_counts(self):
        rows = [answer("m", "s01", 0, "Story: old"), answer("m", "s01", 0, "Story: new")]
        out, _ = pack([task()], rows)
        text = (out / "packets" / "s01.md").read_text()
        self.assertIn("Story: new", text)
        self.assertNotIn("Story: old", text)

    def test_every_pair_comes_in_both_orders_in_shuffled_order(self):
        out, key = pack([task()], ROWS)
        pairs = key["packets"]["s01"]["pairs"]
        labels = sorted(key["packets"]["s01"]["labels"])
        want = sorted(f"{a}-{b}" for a in labels for b in labels if a != b)
        self.assertEqual(sorted(pairs), want)
        self.assertNotEqual(pairs, want)
        text = (out / "packets" / "s01.md").read_text()
        self.assertIn("\n".join(pairs), text)

    def test_the_same_seed_gives_the_same_packets(self):
        a, ka = pack([task()], ROWS, seed=7)
        b, kb = pack([task()], ROWS, seed=7)
        self.assertEqual(ka, kb)
        self.assertEqual((a / "packets" / "s01.md").read_text(), (b / "packets" / "s01.md").read_text())

    def test_the_key_is_never_in_a_packet(self):
        out, key = pack([task()], ROWS)
        self.assertFalse((out / "packets" / "key.json").exists())
        text = (out / "packets" / "s01.md").read_text()
        for word in ("qwen", "nano", "reasoning_effort", "reference", "weak", "calibration", '"rep"'):
            self.assertNotIn(word, text.lower())

    def test_answers_are_blinded(self):
        out, _ = pack([task()], ROWS)
        text = (out / "packets" / "s01.md").read_text()
        self.assertNotIn("I am", text)
        self.assertIn("Story: one\nGiven x When y Then z", text)

    def test_a_reference_and_a_weak_answer_are_planted(self):
        out, key = pack([task()], ROWS)
        labels = key["packets"]["s01"]["labels"]
        self.assertEqual(sorted(c["calibration"] for c in labels.values() if "calibration" in c),
                         ["reference", "weak"])
        text = (out / "packets" / "s01.md").read_text()
        self.assertIn("As a user, I want x.\nGiven a When b Then c", text)

    def test_answer_lengths_go_into_the_key(self):
        _, key = pack([task()], ROWS)
        p = key["packets"]["s01"]
        [label] = [k for k, c in p["labels"].items() if c.get("rep") == 1]
        self.assertEqual(p["lengths"][label], len("Story: two"))

    def test_a_task_without_a_reference_is_refused(self):
        with self.assertRaises(SystemExit) as e:
            pack([task(), task("s02", reference=None)], [*ROWS, answer("m", "s02", 0, "Story: x")])
        self.assertIn("s02", str(e.exception))

    def test_review_and_longctx_are_left_out_unless_asked(self):
        tasks = [task(), task("v01", kind="review", reference="ANSWER: x")]
        rows = [*ROWS, answer("m", "v01", 0, "ANSWER: y")]
        out, key = pack(tasks, rows)
        self.assertEqual(list(key["packets"]), ["s01"])
        out, key = pack(tasks, rows, kinds=["review"])
        self.assertEqual(list(key["packets"]), ["v01"])

    def test_a_task_without_answers_gets_no_packet(self):
        _, key = pack([task(), task("s02")], ROWS)
        self.assertEqual(list(key["packets"]), ["s01"])

    def test_the_command_packs_result_files_of_the_shipped_tasks(self):
        d = tmp()
        res = d / "res.jsonl"
        res.write_text("".join(json.dumps(r) + "\n" for r in [answer("m", "s01", 0, "Story: x"),
                                                              answer("m", "v01", 0, "ANSWER: y")]))
        with contextlib.redirect_stdout(io.StringIO()):
            bench.main(["judge-pack", str(res), "--set", "x2", "--out", str(d / "j"), "--seed", "3"])
        key = json.loads((d / "j" / "key.json").read_text())
        self.assertEqual((list(key["packets"]), key["seed"]), (["s01"], 3))
        self.assertIn("head of finance", (d / "j" / "packets" / "s01.md").read_text())


def keyed(labels, kind="stories", category="pm", lengths=None):
    """A packet key: labels maps a label to a model name, 'reference' or 'weak'."""
    who = {k: ({"calibration": v} if v in ("reference", "weak") else {"model": v, "effort": {}, "rep": 0})
           for k, v in labels.items()}
    names = sorted(labels)
    return {"set": "x2", "category": category, "kind": kind, "labels": who,
            "lengths": lengths or {k: 10 for k in names},
            "pairs": [f"{a}-{b}" for a in names for b in names if a != b]}


def verdicts(packet, prefer):
    """Verdicts where the earlier label in `prefer` wins every pair."""
    out = []
    for pair in packet["pairs"]:
        a, b = pair.split("-")
        out.append({"pair": pair, "winner": a if prefer.index(a) < prefer.index(b) else b, "reason": "r"})
    return out


def write(d, verdict_map):
    for pid, vs in verdict_map.items():
        (d / f"{pid}.jsonl").write_text("".join(json.dumps(v) + "\n" for v in vs))


class Agreement(unittest.TestCase):
    def test_a_win_needs_both_orders_to_agree(self):
        vs = [{"pair": "A-B", "winner": "A"}, {"pair": "B-A", "winner": "A"},
              {"pair": "A-C", "winner": "A"}, {"pair": "C-A", "winner": "C"},
              {"pair": "B-C", "winner": "tie"}, {"pair": "C-B", "winner": "B"}]
        self.assertEqual(J.outcomes(vs), {("A", "B"): "A", ("A", "C"): None, ("B", "C"): None})

    def test_verdicts_must_match_the_packet(self):
        p = keyed({"A": "m", "B": "n"})
        good = [{"pair": "A-B", "winner": "A"}, {"pair": "B-A", "winner": "tie"}]
        self.assertIsNone(J.check(p, good))
        self.assertIn("missing", J.check(p, good[:1]))
        self.assertIn("twice", J.check(p, good + good[:1]))
        self.assertIn("winner", J.check(p, [good[0], {"pair": "B-A", "winner": "C"}]))
        self.assertIn("pair", J.check(p, good + [{"pair": "A-C", "winner": "A"}]))


class Score(unittest.TestCase):
    def setUp(self):
        self.key = {"packets": {"s01": keyed({"A": "m", "B": "n", "C": "reference", "D": "weak"}),
                                "s02": keyed({"A": "n", "B": "m", "C": "reference", "D": "weak"})}}

    def score(self, verdict_map):
        d = tmp()
        write(d, verdict_map)
        return J.score(self.key, d)

    def rows(self, result, level="model", by="category"):
        return {r["model"]: r for r in result["rows"] if r["level"] == level and r["by"] == by}

    def test_unblinded_win_rates_per_model_and_category(self):
        p1, p2 = self.key["packets"]["s01"], self.key["packets"]["s02"]
        result = self.score({"s01": verdicts(p1, "CABD"), "s02": verdicts(p2, "CBAD")})
        rows = self.rows(result)
        self.assertEqual((rows["m"]["wins"], rows["m"]["comparisons"], rows["m"]["win_rate"]), (2, 2, 1.0))
        self.assertEqual((rows["n"]["win_rate"], rows["n"]["group"]), (0.0, "pm"))
        self.assertEqual(set(rows), {"m", "n"})
        self.assertEqual((result["judged"], result["dropped"]), (2, []))

    def test_a_tie_counts_half(self):
        p1 = self.key["packets"]["s01"]
        vs = [dict(v, winner="tie") if set(v["pair"].split("-")) == {"A", "B"} else v for v in verdicts(p1, "CABD")]
        rows = self.rows(self.score({"s01": vs}))
        self.assertEqual((rows["m"]["ties"], rows["m"]["win_rate"]), (1, 0.5))

    def test_a_packet_that_ranks_the_weak_answer_above_the_reference_is_dropped(self):
        p1, p2 = self.key["packets"]["s01"], self.key["packets"]["s02"]
        result = self.score({"s01": verdicts(p1, "DABC"), "s02": verdicts(p2, "CBAD")})
        self.assertEqual((result["judged"], result["dropped"]), (1, ["s01"]))
        self.assertEqual(self.rows(result)["m"]["comparisons"], 1)

    def test_invalid_and_missing_verdicts_are_reported_not_scored(self):
        p1 = self.key["packets"]["s01"]
        result = self.score({"s01": verdicts(p1, "CABD")[1:]})
        self.assertEqual(result["missing"], ["s02"])
        self.assertIn("s01", result["invalid"])
        self.assertEqual(result["judged"], 0)

    def test_a_pair_that_is_not_a_string_makes_the_packet_invalid(self):
        p1, p2 = self.key["packets"]["s01"], self.key["packets"]["s02"]
        bad = verdicts(p1, "CABD")
        bad[0] = dict(bad[0], pair=bad[0]["pair"].split("-"))
        result = self.score({"s01": bad, "s02": verdicts(p2, "CBAD")})
        self.assertIn("s01", result["invalid"])
        self.assertEqual(result["judged"], 1)

    def test_rows_per_run_and_per_kind(self):
        p1 = self.key["packets"]["s01"]
        result = self.score({"s01": verdicts(p1, "CABD")})
        self.assertEqual(self.rows(result, level="run")["m"]["rep"], 0)
        self.assertEqual(self.rows(result, by="kind")["m"]["group"], "stories")

    def test_length_bias_is_the_rank_correlation_of_win_rate_and_length(self):
        names = {k: f"m{k}" for k in "ABCDE"}
        p = keyed({**names, "F": "reference", "G": "weak"},
                  lengths={"A": 50, "B": 40, "C": 30, "D": 20, "E": 10, "F": 1, "G": 1000})
        self.key = {"packets": {"s01": p}}
        result = self.score({"s01": verdicts(p, "FABCDEG")})
        [bias] = [b for b in result["length_bias"] if b["group"] == "pm"]
        self.assertAlmostEqual(bias["spearman"], 1.0)
        self.assertEqual(bias["n"], 5)

    def test_the_command_writes_the_scores_and_a_table(self):
        d = tmp()
        (d / "key.json").write_text(json.dumps(self.key))
        (d / "v").mkdir()
        p1, p2 = self.key["packets"]["s01"], self.key["packets"]["s02"]
        write(d / "v", {"s01": verdicts(p1, "DABC"), "s02": verdicts(p2, "CBAD")})
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            bench.main(["judge-score", str(d), str(d / "v"), "--out", str(d / "judge.json")])
        result = json.loads((d / "judge.json").read_text())
        self.assertEqual(result["dropped"], ["s01"])
        self.assertIn("1 of 2 packets dropped by calibration", buf.getvalue())
        self.assertIn("| m | {} | x2 | pm | 100.0 |", buf.getvalue())


class Report(unittest.TestCase):
    def test_the_report_gets_a_judge_column_per_category(self):
        judge = {"rows": [{"level": "model", "by": "category", "set": "x2", "group": "pm", "model": "m",
                           "effort": {}, "rep": None, "win_rate": 0.625, "bt": 1.2, "comparisons": 8}]}
        rows = [{"model": "m", "id": "s01", "rep": 0, "score": 1.0, "set": "x2", "category": "pm", "kind": "stories"},
                {"model": "m", "id": "f01", "rep": 0, "score": 0.5, "set": "x2", "category": "coding",
                 "kind": "feature"}]
        text = bench.table(bench.summarize(rows), judge=judge)
        self.assertIn("| mean % | judge % |", text)
        self.assertIn("| m | x2 | pm | 100.0 | 62.5 |", text)
        self.assertIn("| m | x2 | coding | 50.0 | - |", text)
        self.assertNotIn("judge %", bench.table(bench.summarize(rows)))


class BradleyTerry(unittest.TestCase):
    def test_strengths_of_a_known_case(self):
        games = ([("x", "y", "x")] + [("x", "y", "y")] * 2 + [("x", "z", "x")] + [("x", "z", "z")] * 4
                 + [("y", "z", "y")] + [("y", "z", "z")] * 2)
        s = J.bradley_terry(games)
        self.assertAlmostEqual(s["y"] / s["x"], 2.0, places=6)
        self.assertAlmostEqual(s["z"] / s["x"], 4.0, places=6)
        self.assertAlmostEqual(sum(s.values()) / 3, 1.0)

    def test_a_tie_is_half_a_win_each(self):
        s = J.bradley_terry([("x", "y", None), ("x", "y", None)])
        self.assertAlmostEqual(s["x"], s["y"])

    def test_spearman(self):
        self.assertAlmostEqual(J.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(J.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        self.assertIsNone(J.spearman([1, 1, 1], [1, 2, 3]))


class Weak(unittest.TestCase):
    def test_a_code_task_with_a_source_gets_the_source_unchanged(self):
        t = task("f01", kind="feature", reference="```python\ndef f(): return 2\n```", source="\ndef f(): return 1\n")
        self.assertEqual(J.weak(t), "```python\ndef f(): return 1\n```")

    def test_stories_lose_their_acceptance_criteria(self):
        t = task(reference="Story: A\nAs a, I want b.\nGiven x When y Then z\nAnd w\n"
                           "Brukerhistorie: B\nSom a vil jeg b.\nGitt x Når y Så z\nOg w")
        self.assertEqual(J.weak(t), "Story: A\nAs a, I want b.\nBrukerhistorie: B\nSom a vil jeg b.")

    def test_other_kinds_keep_the_first_half_of_their_lines(self):
        t = task("q01", kind="spec", reference="CONFLICT: R1, R2\nCONFLICT: R3, R4\nMISSING: R5\nMISSING: R6\nMISSING: R7")
        self.assertEqual(J.weak(t), "CONFLICT: R1, R2\nCONFLICT: R3, R4")

    def test_one_line_is_cut_by_sentences(self):
        t = task("n01", kind="notes", reference="New: a. Fixed: b. Also c.")
        self.assertEqual(J.weak(t), "New: a.")

    def test_a_cut_code_block_is_closed(self):
        t = task("t01", kind="tests", reference="```python\ndef test_a():\n    assert 1\n    assert 2\n    assert 3\n```")
        self.assertEqual(J.weak(t), "```python\ndef test_a():\n    assert 1\n```")


if __name__ == "__main__":
    unittest.main()
