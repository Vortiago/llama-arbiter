"""What a backend prints once, when it starts."""
import pathlib
import tempfile
import unittest

import router
from router.testing import SANDBOX, make_pool


class TheVisionGeometryComesFromTheBackend(unittest.TestCase):
    """Hard-coding the mmproj's numbers means they drift the day it changes.
    A backend prints them when it loads one, so they are read from there."""

    HPARAMS = [
        "print_info: n_merges              = 247587\n",
        "--- vision hparams ---\n",
        "load_hparams: image_size:         768\n",
        "load_hparams: patch_size:         16\n",
        "load_hparams: n_merge:            2\n",
        "load_hparams: image_min_pixels:   8192\n",
        "load_hparams: image_max_pixels:   4194304\n",
    ]

    def test_it_reads_what_the_backend_printed(self):
        self.assertEqual(router.read_vision(self.HPARAMS),
                         {"patch_size": 16, "n_merge": 2,
                          "image_min_pixels": 8192,
                          "image_max_pixels": 4194304})

    def test_the_tokenizer_merges_are_not_the_encoder_merges(self):
        """n_merges is printed first and is in the hundreds of thousands. It
        once read as n_merge, which made every picture cost nothing."""
        self.assertIsNone(router.read_vision(self.HPARAMS[:1]))
        self.assertEqual(router.read_vision(self.HPARAMS)["n_merge"], 2)

    def test_a_backend_with_no_mmproj_says_nothing(self):
        self.assertIsNone(router.read_vision(["nothing to see here\n"]))

    def test_half_a_log_says_nothing_rather_than_something_wrong(self):
        self.assertIsNone(router.read_vision(self.HPARAMS[:4]))

    def test_a_mixed_fleet_names_every_geometry(self):
        """Sizing an image by only the first backend's mmproj underweights
        every picture the dearest of the rest would serve."""
        pool = make_pool(
            [{"name": "mix0", "url": "http://mix0", "pref": 0},
             {"name": "mix1", "url": "http://mix1", "pref": 1}], watch=False)
        coarse = dict(router.VISION, patch_size=32)
        pool.backends[0]["vision"] = dict(router.VISION)
        pool.backends[1]["vision"] = coarse
        self.assertEqual(pool.watch.vision(), [dict(router.VISION), coarse])

    def test_a_fleet_with_no_mmproj_falls_back_to_the_shipped_one(self):
        pool = make_pool([{"name": "mixnone", "url": "http://mixnone", "pref": 0}],
                         watch=False)
        self.assertEqual(pool.watch.vision(), [router.VISION])


class WhatEachBackendWasStartedWith(unittest.TestCase):
    """The settings a backend runs with belong on the page.

    Two instances running different settings is how one is compared against
    the other, and it cannot be read off /props: llama-server does not report
    n_batch there. It prints it once at startup instead."""

    HEAD = """
0.04.100.012 I llama_context: n_ctx                 = 150016
0.04.100.014 I llama_context: n_batch               = 2048
0.04.100.015 I llama_context: n_ubatch              = 512
0.04.100.016 I llama_context: kv_unified            = false
0.09.779.535 I srv    load_model: initializing, n_slots = 2, n_ctx_slot = 150000
"""

    def test_it_reads_the_settings_out_of_the_log(self):
        seen = router.read_config(self.HEAD.splitlines())
        self.assertEqual(seen["n_batch"], 2048)
        self.assertEqual(seen["n_ubatch"], 512)
        self.assertEqual(seen["n_ctx"], 150016)
        self.assertEqual(seen["kv_unified"], False)

    def test_it_reports_nothing_it_did_not_find(self):
        self.assertEqual(router.read_config(["nothing here"]), {})

    def test_it_finds_a_setting_printed_late(self):
        """Loading prints hundreds of lines before the server settings."""
        lines = ["filler"] * 900 + ["I srv load_model: initializing, n_slots = 2"]
        self.assertEqual(router.read_config(lines)["n_slots"], 2)

    def test_it_takes_the_first_of_each(self):
        """A restart appends to the same file, so later runs must not win."""
        lines = self.HEAD.splitlines() + ["I llama_context: n_batch = 512"]
        self.assertEqual(router.read_config(lines)["n_batch"], 2048)

    def test_it_reads_the_build_and_the_system_info(self):
        lines = ["I cmn common_param: build 11465 (971a0d3d1) with GNU 14",
                 "I cmn common_param: system_info: n_threads = 18 / 72"]
        seen = router.read_config(lines)
        self.assertEqual(seen["build"], "11465 (971a0d3d1)")
        self.assertEqual(seen["system_info"], "n_threads = 18 / 72")

    def test_it_reads_what_arbiter_says(self):
        """arbiter reads a prompt in parts, one or two of them at once."""
        for at_once, batch in ((", 2 at once", 1024), ("", 512)):
            seen = router.read_config([
                "arbiter 1.0.0-rc1 (commit c1a898a)",
                "2026-01-02T03:04:05Z vulkan: context 9000, 2 guesses per round, "
                f"prompts in parts of 512{at_once}; planned 700 MiB, buffers 600 MiB"])
            self.assertEqual(seen, {"build": "arbiter 1.0.0-rc1 (c1a898a)",
                                    "n_ctx": 9000, "n_batch": batch, "n_ubatch": 512})

    def test_it_reads_again_when_the_log_is_a_new_file(self):
        """restart-backend.sh moves the log aside; the backend makes its own.

        The size cannot say a restart happened. A new log that has already
        grown past the offset the last read recorded is both larger and
        entirely different, which is how three backends went on being
        reported with the batch size they no longer ran."""
        with tempfile.TemporaryDirectory() as where:
            run = pathlib.Path(where)
            was, SANDBOX.store = SANDBOX.store, router.Store(run)
            try:
                log = run / "cpu.log"
                log.write_text(self.HEAD)
                # watch=False. Pool's second parameter is `watch`, not a
                # poster, and FakeLink() is truthy: this started the real
                # _watch and _builder threads and never stopped them, so any
                # run that put another module after this one failed in
                # test_end_to_end's "pool threads outlived the test" check.
                pool = make_pool([{"name": "cpu", "url": "http://cpu",
                                     "pref": 0}], watch=False)
                be = pool.backends[0]
                self.assertEqual(pool.watch.read_settings(be)["n_batch"], 2048)

                log.rename(run / "cpu.log.prev")
                fresh = self.HEAD.replace("n_batch               = 2048",
                                          "n_batch               = 512")
                log.write_text(fresh + "filler\n" * 200)   # larger than before
                self.assertGreater(log.stat().st_size, len(self.HEAD))
                self.assertEqual(pool.watch.read_settings(be)["n_batch"], 512)
            finally:
                SANDBOX.store = was
