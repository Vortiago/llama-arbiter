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
    def test_runs_python_and_returns_the_last_result(self):
        self.assertEqual(Q.run_sandboxed("print('x')\n_result(0)\n_result([1, 2])", []), [1, 2])

    def test_a_line_the_code_prints_is_not_a_result(self):
        self.assertIsNone(Q.run_sandboxed("import json\nprint(json.dumps([1, 2]))", []))

    def test_files_are_arguments(self):
        runner = "import sys\n_result(open(sys.argv[1]).read())"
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
                      f"_result(s.connect_ex(('127.0.0.1', {port})))")
            self.assertNotEqual(Q.run_sandboxed(runner, []), 0)

    def test_writes_only_in_its_own_directory(self):
        with tempfile.TemporaryDirectory() as outside:
            target = os.path.join(outside, "x")
            runner = ("import json\nopen('here', 'w').write('1')\n"
                      f"try:\n    open({target!r}, 'w').write('1')\n    _result('wrote')\n"
                      "except OSError:\n    _result('blocked')")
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

    def test_markup_and_case_of_the_tag_do_not_count(self):
        for reply in ("**ANSWER**: 400", "**ANSWER:** 400", "Answer: 400", "`ANSWER`: 400"):
            with self.subTest(reply):
                self.assertEqual(Q.score(self.S, "Work...\n" + reply), 1.0)
        self.assertEqual(Q.score({"method": "choice", "want": "B"}, "**ANSWER**: B"), 1.0)

    def test_the_norwegian_tag_counts(self):
        self.assertEqual(Q.score(self.S, "Svaret er dette.\nSVAR: 400"), 1.0)

    def test_the_tag_starts_its_line_after_markup_only(self):
        self.assertEqual(Q.score(self.S, "Work...\n### ANSWER: 400"), 1.0)
        self.assertEqual(Q.score(self.S, "Work...\n> **Answer:** 400"), 1.0)
        self.assertEqual(Q.score(self.S, "Work...\nFinal answer: 400"), 0.0)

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

    def test_the_norwegian_tag_and_markup_around_the_line_do_not_count(self):
        self.assertEqual(Q.score(self.S, "SVAR: if not timeout:"), 1.0)
        self.assertEqual(Q.score(self.S, "**ANSWER: `if not timeout:`**"), 1.0)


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


CHUNKS = '''
def chunks(seq, n):
    """Consecutive lists of length n; the last may be shorter."""
    out = []
    for i in range(0, len(seq) - n + 1, n):
        out.append(list(seq[i:i + n]))
    return out
'''
CHUNKS_FIXED = '''
def chunks(seq, n):
    if n < 1:
        raise ValueError("n must be >= 1")
    return [list(seq[i:i + n]) for i in range(0, len(seq), n)]
'''


class Checks(unittest.TestCase):
    S = {"method": "checks", "source": CHUNKS,
         "checks": ["chunks([1, 2, 3, 4, 5], 2) == [[1, 2], [3, 4], [5]]",
                    "chunks([], 3) == []",
                    "_raises(lambda: chunks([1], -2), ValueError)",
                    "_eq(tuple(map(len, chunks('abcd', 2))), [2, 2])"]}

    def test_oracle(self):
        self.assertEqual(Q.score(self.S, block(CHUNKS_FIXED)), 1.0)

    def test_empty_and_no_code_block(self):
        self.assertEqual(Q.score(self.S, ""), 0.0)
        self.assertEqual(Q.score(self.S, CHUNKS_FIXED), 0.0)

    def test_the_fraction_of_checks_passed(self):
        self.assertEqual(Q.score(self.S, block(CHUNKS)), 0.5)

    def test_code_that_crashes_or_hangs_scores_0(self):
        self.assertEqual(Q.score(self.S, block("raise RuntimeError")), 0.0)
        self.assertEqual(Q.score(dict(self.S, timeout=2), block("while True: pass")), 0.0)

    def test_the_longest_block_is_the_reply(self):
        reply = block("x = 1") + block(CHUNKS_FIXED)
        self.assertEqual(Q.score(self.S, reply), 1.0)

    def test_setup_runs_before_the_reply_and_the_original_is_orig(self):
        sc = {"method": "checks", "source": "def f():\n    return 1\n", "setup": "K = 2",
              "checks": ["f() == K", "_orig.f() == 1", "_same(f, lambda: 2, [()])"]}
        self.assertEqual(Q.score(sc, block("def f():\n    return K")), 1.0)

    def test_ast_helpers_read_the_reply_source(self):
        sc = {"method": "checks",
              "checks": ["_count_ifs(_SRC) == 1", "_calls(_SRC, 'f', 'g')", "_func_lines(_SRC, 'f') == 2",
                         "_msg(lambda: g(-1)) == 'neg'"]}
        reply = block("def g(x):\n    if x < 0:\n        raise ValueError('neg')\n    return x\n\n"
                      "def f(x):\n    return g(x)")
        self.assertEqual(Q.score(sc, reply), 1.0)

    def test_a_main_block_in_the_reply_does_not_run(self):
        """A reply that ends with its own `if __name__ == "__main__":` is
        imported, not run as a script."""
        main = ('\n\nif __name__ == "__main__":\n    import unittest, sys\n'
                '    sys.argv = ["x"]\n    unittest.main()\n')
        self.assertEqual(Q.score(self.S, block(CHUNKS_FIXED + main)), 1.0)

    def test_what_the_reply_prints_is_not_the_score(self):
        """Only the runner's own result line counts, and only as a list of
        True and False, one per check."""
        for tail in ("print([5, 7, 9, 11])\nraise SystemExit(0)",
                     "print(3)\nraise SystemExit(0)",
                     "print([True, True, True, True])\nraise SystemExit(0)"):
            with self.subTest(tail):
                self.assertEqual(Q.score(self.S, block(CHUNKS_FIXED + "\n" + tail)), 0.0)


BACKOFF = '''
def backoff(attempts, base=1.0, cap=30.0):
    """base, 2*base, 4*base ... each capped at cap; attempts < 0 raises ValueError."""
    if attempts < 0:
        raise ValueError("bad")
    return [min(base * 2 ** i, cap) for i in range(attempts)]
'''
STRONG = '''
def test_values():
    assert backoff(3) == [1.0, 2.0, 4.0]

def test_cap():
    assert backoff(7, cap=30.0)[-1] == 30.0

def test_raises():
    try:
        backoff(-1)
    except ValueError:
        return
    assert False

def test_zero():
    assert backoff(0) == []
'''


class Mutants(unittest.TestCase):
    S = {"method": "mutants", "source": BACKOFF,
         "mutants": [["attempts < 0", "attempts < -1"],
                     ["min(base * 2 ** i, cap)", "base * 2 ** i"],
                     ["2 ** i", "2 ** (i + 1)"]]}

    def test_oracle_kills_every_mutant(self):
        self.assertEqual(Q.score(self.S, block(STRONG)), 1.0)

    def test_empty_no_tests_and_failing_tests_score_0(self):
        self.assertEqual(Q.score(self.S, ""), 0.0)
        self.assertEqual(Q.score(self.S, block("x = 1")), 0.0)
        self.assertEqual(Q.score(self.S, block(STRONG + "\ndef test_wrong():\n    assert backoff(1) == [2.0]\n")), 0.0)

    def test_the_share_of_mutants_killed(self):
        weak = "def test_values():\n    assert backoff(3) == [1.0, 2.0, 4.0]\n"
        self.assertAlmostEqual(Q.score(self.S, block(weak)), 1 / 3)

    def test_a_mutant_replaces_the_last_match_so_the_docstring_stays(self):
        sc = dict(self.S, mutants=[["attempts < 0", "attempts < -1"]])
        self.assertEqual(Q.mutate(BACKOFF, "attempts < 0", "attempts < -1").count("attempts < 0"), 1)
        self.assertEqual(Q.score(sc, block(STRONG)), 1.0)

    def test_a_mutant_that_does_not_apply_is_an_error(self):
        with self.assertRaises(ValueError):
            Q.mutate(BACKOFF, "no such text", "x")


def con(*checks, min_words=3):
    return {"method": "constraints", "min_words": min_words, "constraints": list(checks)}


class Constraints(unittest.TestCase):
    def test_oracle(self):
        sc = con({"check": "sentences", "n": 2}, {"check": "contains", "text": "regn"},
                 {"check": "norwegian"}, {"check": "absent", "text": ","})
        self.assertEqual(Q.score(sc, "Det er regn i dag og det er kaldt. Vi kan ikke gå ut nå."), 1.0)

    def test_too_few_words_scores_0(self):
        sc = con({"check": "absent", "text": "e"})
        self.assertEqual(Q.score(sc, ""), 0.0)
        self.assertEqual(Q.score(sc, "Hi you"), 0.0)

    def test_the_share_of_constraints_met(self):
        sc = con({"check": "max_words", "n": 5}, {"check": "min_words", "n": 2},
                 {"check": "contains", "text": "2027"}, {"check": "ends_with", "text": "?"})
        self.assertEqual(Q.score(sc, "The bridge waits until 2027, sadly, for steel."), 0.5)

    def test_a_code_fence_around_the_reply_does_not_count(self):
        sc = con({"check": "lines", "n": 2}, {"check": "starts_with", "text": "Hei"})
        self.assertEqual(Q.score(sc, "```\nHei der du\nHade bra alle sammen\n```"), 1.0)

    def test_acrostic(self):
        sc = con({"check": "acrostic", "letters": "ABC"})
        self.assertEqual(Q.score(sc, "Always here\n**Be** calm\nCome home"), 1.0)
        self.assertAlmostEqual(Q.score(sc, "Always here\nNot calm\nCome home"), 2 / 3)
        self.assertEqual(Q.score(sc, "Always here\nBe calm"), 0.0)

    def test_paragraphs_ignore_greeting_and_sign_off(self):
        sc = con({"check": "paragraphs", "n": 2, "ignore": ["Hei", "Vennlig hilsen"]})
        self.assertEqual(Q.score(sc, "Hei,\n\nEn to tre.\n\nFire fem.\n\nVennlig hilsen\nKari"), 1.0)

    def test_answer_list_and_answer_words(self):
        sc = con({"check": "answer_list", "want": ["bøkene", "barna"]})
        self.assertEqual(Q.score(sc, "Her er svaret mitt.\nANSWER: Bøkene, barn"), 0.5)
        sc = con({"check": "answer_words", "want": [["eg"], ["gjere", "gjera"]]})
        self.assertEqual(Q.score(sc, "Omsett slik:\nANSWER: Eg veit ikkje kva eg skal gjera."), 1.0)

    def test_sentence_shape(self):
        sc = con({"check": "sentence_words", "count": 2, "n": 3}, {"check": "sentence_max_words", "n": 3},
                 {"check": "sentence_starts", "index": 1, "text": "Ø"})
        self.assertEqual(Q.score(sc, "Æ er fin. «Øl er godt."), 1.0)
        self.assertEqual(Q.score(sc, "One two three. Four five six. Seven."), 1 / 3)

    def test_pangram_count_and_marker_words(self):
        sc = con({"check": "pangram"}, {"check": "count_min", "text": "fox", "n": 1},
                 {"check": "marker_words", "words": ["ikkje", "eg"], "min": 2},
                 {"check": "marker_words", "words": ["ikke"], "max": 0})
        self.assertEqual(Q.score(sc, "The quick brown fox jumps over the lazy dog, eg ikkje."), 1.0)
        self.assertEqual(Q.score(sc, "Eg ser ikke ein fox her i dag."), 0.25)

    def test_bullets(self):
        sc = con({"check": "bullets", "n": 2}, {"check": "bullet_max_words", "n": 5},
                 {"check": "first_line_contains", "text": "29 march"},
                 {"check": "no_regex", "pattern": "\\b[A-Z]{2,}-\\d+\\b"},
                 {"check": "no_regex", "pattern": "\\bapi\\b", "lower": True}, min_words=4)
        self.assertEqual(Q.score(sc, "- Moves to 29 March\n- costs NOK 48 000"), 1.0)
        self.assertAlmostEqual(Q.score(sc, "- Moves to 29 March, INV-204\n- the API is done now"), 0.4)


def story(title, extra=""):
    return (f"Story: {title}\nAs a customer, I want {title}, so that I save time.\n"
            f"Given I am signed in\nWhen I ask for {title}\nThen I get it{extra}\n\n")


class Stories(unittest.TestCase):
    S = {"method": "stories", "reqs": [["pdf"], ["resend", "send again"], ["audit"]], "banned": ["dark mode"]}

    def test_oracle(self):
        reply = story("a PDF download") + story("to resend an invoice") + story("an audit log")
        self.assertEqual(Q.score(self.S, reply), 1.0)

    def test_empty_and_short_score_0(self):
        self.assertEqual(Q.score(self.S, ""), 0.0)
        self.assertEqual(Q.score(self.S, "Story: PDF. As a user I want a PDF."), 0.0)

    def test_format_coverage_and_scope_weigh_20_60_20(self):
        two = story("a PDF download") + story("to resend an invoice")
        self.assertAlmostEqual(Q.score(self.S, two), 0.2 * 0 + 0.6 * 2 / 3 + 0.2 * 1)
        banned = two + story("an audit log", " in dark mode")
        self.assertAlmostEqual(Q.score(self.S, banned), 0.2 + 0.6)

    def test_norwegian_blocks(self):
        sc = {"method": "stories", "reqs": [["avlys"]], "banned": ["outlook"]}
        nb = "".join(f"Brukerhistorie: rom {i}\nSom ansatt vil jeg avlyse et rom slik at det blir ledig.\n"
                     "Gitt at jeg har booket\nNår jeg avlyser\nSå blir rommet ledig\n\n" for i in range(3))
        self.assertEqual(Q.score(sc, nb), 1.0)


class Backlog(unittest.TestCase):
    SET = {"method": "selected", "want": ["A", "D", "E", "G"]}
    ORDER = {"method": "order", "want": ["T1", "T5", "T4", "T2"]}

    def test_oracle(self):
        self.assertEqual(Q.score(self.SET, "Value 20.\nSELECTED: G, E, D, A"), 1.0)
        self.assertEqual(Q.score(self.SET, "VALGT: A, D, E, G"), 1.0)
        self.assertEqual(Q.score(self.ORDER, "ORDER: T1, T5, T4, T2"), 1.0)

    def test_empty_and_wrong(self):
        for sc in (self.SET, self.ORDER):
            self.assertEqual(Q.score(sc, ""), 0.0)
        self.assertEqual(Q.score(self.SET, "SELECTED: A, D, E"), 0.0)
        self.assertEqual(Q.score(self.ORDER, "ORDER: T2, T4, T5, T1"), 0.0)

    def test_an_order_gets_half_credit_for_each_place_right(self):
        self.assertEqual(Q.score(self.ORDER, "ORDER: T1, T5, T2, T4"), 0.25)

    def test_the_last_line_counts(self):
        self.assertEqual(Q.score(self.SET, "SELECTED: A, D, E, G\nSELECTED: C"), 0.0)

    def test_a_heading_or_quote_mark_before_the_tag_does_not_count(self):
        self.assertEqual(Q.score(self.SET, "### SELECTED: A, D, E, G"), 1.0)
        self.assertEqual(Q.score(self.ORDER, "> ORDER: T1, T5, T4, T2"), 1.0)


class SpecIssues(unittest.TestCase):
    S = {"method": "spec_f1", "conflicts": [["R2", "R8"], ["R3", "R4"]], "missing": ["R5", "R9"]}

    def test_oracle(self):
        reply = "CONFLICT: R8, R2\nCONFLICT: R3, R4\nMISSING: R5\n- MISSING: R9\nR2 says 30 min, R8 says 24 h."
        self.assertEqual(Q.score(self.S, reply), 1.0)

    def test_empty_and_wrong(self):
        self.assertEqual(Q.score(self.S, ""), 0.0)
        self.assertEqual(Q.score(self.S, "CONFLICT: R1, R6\nMISSING: R12"), 0.0)

    def test_f1_of_precision_and_recall(self):
        reply = "CONFLICT: R2, R8\nCONFLICT: R1, R6\nMISSING: R5"
        p, r = 2 / 3, 2 / 4
        self.assertAlmostEqual(Q.score(self.S, reply), 2 * p * r / (p + r))

    def test_norwegian_tags_and_a_conflict_needs_two_ids(self):
        self.assertAlmostEqual(Q.score(self.S, "KONFLIKT: R3, R4\nKONFLIKT: R2\nMANGLER: R9"), 2 * 1 * 0.5 / 1.5)


class Notes(unittest.TestCase):
    S = {"method": "notes", "must": [["apple pay"], ["receipt"]], "must_not": ["refactor", "openssl"], "max_words": 20}

    def test_oracle(self):
        self.assertEqual(Q.score(self.S, "You can now pay with Apple Pay, and download each receipt as a PDF."), 1.0)

    def test_empty_and_short_score_0(self):
        self.assertEqual(Q.score(self.S, ""), 0.0)
        self.assertEqual(Q.score(self.S, "Apple Pay and receipts."), 0.0)

    def test_half_coverage_half_rules(self):
        reply = "PAY-412: we refactored payments and you can now pay with Apple Pay at the checkout page."
        self.assertAlmostEqual(Q.score(self.S, reply), 0.5 * 0.5 + 0.5 * 1 / 3)

    def test_bokmal_rule(self):
        sc = dict(self.S, must=[["apple pay"]], bokmal=True)
        self.assertEqual(Q.score(sc, "Nå kan du betale med Apple Pay, og det er raskt for alle kunder."), 1.0)
        self.assertAlmostEqual(Q.score(sc, "Now you can pay with Apple Pay and it is quick for all."), 0.5 + 0.5 * 3 / 4)

    def test_bokmal_is_the_norwegian_check_of_constraints(self):
        """One English word, such as a name, does not make a note English."""
        sc = dict(self.S, must=[["apple pay"]], bokmal=True)
        reply = "Nå kan du betale med Apple Pay i appen The Shop, og det er raskt for alle kunder."
        self.assertTrue(Q.norwegian(reply))
        self.assertEqual(Q.score(sc, reply), 1.0)


if __name__ == "__main__":
    unittest.main()
