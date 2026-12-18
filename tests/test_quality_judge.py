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
        self.assertIn('"winner"', text)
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
