"""The blind pairwise judge of tools/quality-bench.py: packets, blinding,
the verdict rules and the scores. No model is called."""
import importlib.util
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


if __name__ == "__main__":
    unittest.main()
