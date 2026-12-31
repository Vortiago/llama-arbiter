"""Each model's colour on the dashboard: the one its table entry sets, else
the one its name picks."""
import re
import unittest
from pathlib import Path

from router.colours import COLOURS, check_colours, colours_of, hash_of

MARKS = Path(__file__).resolve().parent.parent / "web" / "lib" / "model-mark.js"


def unpinned(*names):
    return {name: None for name in names}


class Colours(unittest.TestCase):
    def test_the_dashboard_has_a_mark_for_each_colour_in_this_order(self):
        marks = MARKS.read_text().split("export const MARKS", 1)[1].split("]", 1)[0]
        self.assertEqual(tuple(re.findall(r'name: "(\w+)"', marks)), COLOURS)

    def test_a_names_hash_is_32_bit_fnv_1a_over_utf_16(self):
        self.assertEqual(hash_of(""), 0x811C9DC5)
        self.assertEqual(hash_of("a"), 0xE40C292C)
        self.assertEqual(hash_of("\U0001F600"), 0xCB31C4B8)

    def test_the_models_keep_the_colours_they_had(self):
        names = ("qwen4-35b-a3b-mtp", "mistral5-nano-mtp",
                 "bonsai-2.5-27b-mtp", "mistral5-flash-mtp")
        self.assertEqual(colours_of(unpinned(*names)),
                         {"bonsai-2.5-27b-mtp": "orange",
                          "mistral5-flash-mtp": "yellow",
                          "mistral5-nano-mtp": "aqua",
                          "qwen4-35b-a3b-mtp": "magenta"})

    def test_a_colour_stays_when_other_models_come_or_go(self):
        self.assertEqual(colours_of(unpinned("alpha"))["alpha"], "yellow")
        self.assertEqual(colours_of(unpinned("kappa", "alpha", "gamma")),
                         {"alpha": "yellow", "gamma": "aqua", "kappa": "blue"})

    def test_on_one_colour_the_name_that_sorts_first_keeps_it(self):
        self.assertEqual({hash_of(n) % len(COLOURS) for n in ("beta", "eta", "zeta")}, {7})
        self.assertEqual(colours_of(unpinned("zeta", "eta", "beta")),
                         {"beta": "red", "eta": "blue", "zeta": "orange"})

    def test_names_sort_as_the_dashboard_lists_them(self):
        """Case aside, and numbers in their order."""
        self.assertEqual(list(colours_of(unpinned("m10", "M2", "m1"))), ["m1", "M2", "m10"])

    def test_a_colour_the_table_sets_goes_first(self):
        said = colours_of({"beta": None, "zeta": "red", "alpha": "aqua"})
        self.assertEqual(said, {"alpha": "aqua", "beta": "blue", "zeta": "red"})

    def test_past_the_eighth_model_the_last_by_name_has_none(self):
        said = colours_of(unpinned(*"abcdefghi"))
        self.assertEqual(sorted(c for c in said.values() if c), sorted(COLOURS))
        self.assertIsNone(said["i"])

    def test_two_models_that_set_one_colour_stop_the_start(self):
        check_colours({"alpha": None, "beta": None, "gamma": "red"})
        with self.assertRaises(SystemExit) as said:
            check_colours({"alpha": "red", "beta": "red"})
        for word in ("alpha", "beta", "red"):
            self.assertIn(word, str(said.exception))


if __name__ == "__main__":
    unittest.main()
