"""What a poll says about each slot."""
import unittest

from router.testing import SANDBOX, make_pool


class ASlotRateIsNullUntilOneIsMeasured(unittest.TestCase):
    """A rate needs a window, and there is no rate before the first one.

    Reported as 0.0 that is indistinguishable from a slot crawling at zero,
    which is exactly what STALL_RATE tests for - so every turn read as stalled
    for its first RATE_WINDOW, on the dashboard and in the history."""

    def setUp(self):
        self.pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0}],
                                watch=False)
        self.be = self.pool.backends[0]

    @staticmethod
    def slots(decoded, processed=0, task=1):
        return [{"id": 0, "is_processing": True, "id_task": task,
                 "next_token": {"n_decoded": decoded},
                 "n_prompt_tokens_processed": processed,
                 "n_prompt_tokens_total": 1000, "n_prompt_tokens": 1000,
                 "prompt_n": 0}]

    def test_the_first_reading_reports_no_rate_at_all(self):
        self.pool.watch._read_slots(self.be, self.slots(10))
        detail = self.be["slots_detail"][0]
        self.assertIsNone(detail["tg_rate"])
        self.assertIsNone(detail["pp_rate"])

    def test_a_rate_appears_once_the_window_has_resolved(self):
        self.pool.watch._read_slots(self.be, self.slots(10))
        self.be["slot_prev"][0]["since"] -= SANDBOX.tuning.rate_window + 1
        self.pool.watch._read_slots(self.be, self.slots(30))
        self.assertIsNotNone(self.be["slots_detail"][0]["tg_rate"])

    def test_a_backend_total_reads_an_unmeasured_slot_as_nothing(self):
        """tg_live sums the slots, and None does not add."""
        self.pool.watch._read_slots(self.be, self.slots(10))
        self.assertEqual(self.be["stats"]["tg_live"], 0.0)

    def test_a_backend_total_counts_only_the_slots_doing_that_work(self):
        """A slot keeps its last rate once it stops. The live total is what
        runs now: an idle backend reads 0, not the rate of its last turn."""
        self.pool.watch._read_slots(self.be, self.slots(10))
        self.be["slot_prev"][0]["since"] -= SANDBOX.tuning.rate_window + 1
        self.pool.watch._read_slots(self.be, self.slots(30))
        self.assertGreater(self.be["stats"]["tg_live"], 0.0)
        idle = self.slots(30)
        idle[0]["is_processing"] = False
        self.pool.watch._read_slots(self.be, idle)
        self.assertGreater(self.be["slots_detail"][0]["tg_rate"], 0.0)
        self.assertEqual(self.be["stats"]["tg_live"], 0.0)
        self.assertEqual(self.be["stats"]["pp_live"], 0.0)


class WhatIsLeftToRead(unittest.TestCase):
    """A slot says how much of its prompt is reused, read, and still to read.

    The three have to add up to the prompt. They did not: n_prompt_tokens
    counts what the slot holds, which grows as the prompt is consumed, so
    subtracting the counters from it gave what had already been read. A slot
    98% served from cache reported "512 / 89,848 read" and looked broken.
    patches/slots-report-the-prompt-size.patch adds the prompt's own size."""

    def pool(self):
        made = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0}],
                           watch=False)
        made.backends[0].update(up=True, slots=1, n_ctx=150000)
        return made

    @staticmethod
    def raw(**over):
        slot = {"id": 0, "id_task": 7, "is_processing": True, "n_ctx": 150000,
                "n_prompt_tokens_total": 89848, "n_prompt_tokens_cache": 88824,
                "n_prompt_tokens_processed": 512,
                "next_token": {"n_decoded": 0}}
        slot.update(over)
        # What the slot holds: the reused part plus what it has read so far.
        slot.setdefault("n_prompt_tokens",
                        slot["n_prompt_tokens_cache"]
                        + slot["n_prompt_tokens_processed"])
        return slot

    def detail(self, **over):
        pool = self.pool()
        pool.watch._read_slots(pool.backends[0], [self.raw(**over)])
        return pool.backends[0]["slots_detail"][0]

    def test_the_three_parts_add_up_to_the_prompt(self):
        row = self.detail()
        self.assertEqual((row["cached"], row["done"], row["prompt"]),
                         (88824, 512, 512))
        self.assertEqual(row["cached"] + row["done"] + row["prompt"], 89848)

    def test_a_prompt_read_to_the_end_has_nothing_left(self):
        row = self.detail(n_prompt_tokens_processed=1024)
        self.assertEqual(row["prompt"], 0)

    def test_generated_tokens_do_not_grow_the_prompt(self):
        """n_prompt_tokens grows with every token generated. The total does
        not, so a long answer no longer inflates what the slot says it read."""
        row = self.detail(n_prompt_tokens_processed=1024,
                          n_prompt_tokens=89848 + 3309,
                          next_token={"n_decoded": 3309})
        self.assertEqual(row["cached"] + row["done"] + row["prompt"], 89848)
        self.assertEqual(row["phase"], "generating")

    def test_a_backend_without_the_patch_still_answers(self):
        """It has no better number to offer, so the old arithmetic stands."""
        slot = self.raw()
        del slot["n_prompt_tokens_total"]
        pool = self.pool()
        pool.watch._read_slots(pool.backends[0], [slot])
        row = pool.backends[0]["slots_detail"][0]
        self.assertEqual(row["cached"], 88824)
        self.assertGreaterEqual(row["prompt"], 0)
