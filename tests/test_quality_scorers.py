"""The scoring rules of tools/quality-bench.py.

No server. Each method gets an oracle reply that must score 1.0, an empty or
wrong reply that must score 0, and its edge cases. Code runs in the sandbox,
so these tests also check the sandbox.
"""
import os
import socket
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
import quality_scorers as Q  # noqa: E402


def block(code):
    return "Here it is:\n\n```python\n" + code.strip() + "\n```\n"


class Sandbox(unittest.TestCase):
    def test_runs_python_and_returns_the_last_json_line(self):
        self.assertEqual(Q.run_sandboxed("import json\nprint('x')\nprint(json.dumps([1, 2]))", []), [1, 2])

    def test_files_are_arguments(self):
        runner = "import sys, json\nprint(json.dumps(open(sys.argv[1]).read()))"
        self.assertEqual(Q.run_sandboxed(runner, ["hello"]), "hello")

    def test_a_crash_is_none(self):
        self.assertIsNone(Q.run_sandboxed("raise SystemExit(3)", []))

    def test_a_hang_is_cut_at_the_timeout(self):
        t = time.monotonic()
        self.assertIsNone(Q.run_sandboxed("while True: pass", [], timeout=2))
        self.assertLess(time.monotonic() - t, 10)

    def test_a_child_left_running_is_killed(self):
        runner = ("import subprocess, sys, json\n"
                  "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)\n"
                  "while True: pass")
        t = time.monotonic()
        self.assertIsNone(Q.run_sandboxed(runner, [], timeout=2))
        self.assertLess(time.monotonic() - t, 10)

    def test_no_network_even_to_localhost(self):
        with socket.socket() as srv:
            srv.bind(("127.0.0.1", 0))
            srv.listen(1)
            port = srv.getsockname()[1]
            runner = ("import socket, json\ns = socket.socket()\ns.settimeout(2)\n"
                      f"print(json.dumps(s.connect_ex(('127.0.0.1', {port}))))")
            self.assertNotEqual(Q.run_sandboxed(runner, []), 0)

    def test_writes_only_in_its_own_directory(self):
        with tempfile.TemporaryDirectory() as outside:
            target = os.path.join(outside, "x")
            runner = ("import json\nopen('here', 'w').write('1')\n"
                      f"try:\n    open({target!r}, 'w').write('1')\n    print(json.dumps('wrote'))\n"
                      "except OSError:\n    print(json.dumps('blocked'))")
            self.assertEqual(Q.run_sandboxed(runner, []), "blocked")
            self.assertFalse(os.path.exists(target))

    def test_probe(self):
        self.assertTrue(Q.sandbox_works())


class Answer(unittest.TestCase):
    S = {"method": "answer", "want": ["400"]}

    def test_oracle(self):
        self.assertEqual(Q.score(self.S, "Work...\nANSWER: 400"), 1.0)

    def test_empty_and_wrong(self):
        self.assertEqual(Q.score(self.S, ""), 0.0)
        self.assertEqual(Q.score(self.S, "ANSWER: 401"), 0.0)
        self.assertEqual(Q.score(self.S, "The answer is 400."), 0.0)

    def test_the_last_answer_line_counts(self):
        self.assertEqual(Q.score(self.S, "ANSWER: 400\nno wait\nANSWER: 399"), 0.0)
        self.assertEqual(Q.score(self.S, "ANSWER: 399\nno wait\nANSWER: 400"), 1.0)

    def test_markup_case_spaces_and_commas_do_not_count(self):
        self.assertEqual(Q.score({"method": "answer", "want": ["133496"]}, "ANSWER: **133,496**."), 1.0)
        self.assertEqual(Q.score({"method": "answer", "want": ["Tuesday"]}, "ANSWER: `TUESDAY`"), 1.0)
        self.assertEqual(Q.score({"method": "answer", "want": ["Nils, Ola, Per"]}, "ANSWER: nils,ola,per"), 1.0)

    def test_a_number_may_carry_seconds_and_a_name_may_carry_a_call(self):
        self.assertEqual(Q.score({"method": "answer", "want": ["15"]}, "ANSWER: 15 seconds"), 1.0)
        self.assertEqual(Q.score({"method": "answer", "want": ["release"]}, "ANSWER: release()"), 1.0)
        self.assertEqual(Q.score({"method": "answer", "want": ["s"]}, "ANSWER: s"), 1.0)


class ReviewLine(unittest.TestCase):
    S = {"method": "review_line", "want": ["if not timeout:"]}

    def test_oracle(self):
        self.assertEqual(Q.score(self.S, "The zero case is lost.\nANSWER: if not timeout:"), 1.0)

    def test_empty_and_wrong(self):
        self.assertEqual(Q.score(self.S, ""), 0.0)
        self.assertEqual(Q.score(self.S, "ANSWER: deadline = None"), 0.0)
        self.assertEqual(Q.score(self.S, "if not timeout:"), 0.0)

    def test_plus_sign_backticks_and_spacing_do_not_count(self):
        self.assertEqual(Q.score(self.S, "ANSWER: `+    if  not timeout:`"), 1.0)


class Choice(unittest.TestCase):
    S = {"method": "choice", "want": "C"}

    def test_oracle(self):
        self.assertEqual(Q.score(self.S, "C wins by 25 000.\nANSWER: C"), 1.0)

    def test_empty_and_wrong(self):
        self.assertEqual(Q.score(self.S, ""), 0.0)
        self.assertEqual(Q.score(self.S, "ANSWER: B"), 0.0)
        self.assertEqual(Q.score(self.S, "I pick C."), 0.0)

    def test_norwegian_tag_markup_and_the_last_line(self):
        self.assertEqual(Q.score(self.S, "SVAR: c"), 1.0)
        self.assertEqual(Q.score(self.S, "**Answer:** C (both)"), 1.0)
        self.assertEqual(Q.score(self.S, "ANSWER: C\nANSWER: A"), 0.0)


if __name__ == "__main__":
    unittest.main()
