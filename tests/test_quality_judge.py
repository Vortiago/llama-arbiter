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


if __name__ == "__main__":
    unittest.main()
