"""What a backend's log says about its prompt cache and its memory."""
import shutil
import tempfile
import unittest
from pathlib import Path

import router


class CacheEvents(unittest.TestCase):
    """Read what the backend says about its cache."""

    def test_the_host_prompt_cache_and_the_fit_are_not_read(self):
        """The launch turns both off: --cache-ram 0 and --fit off."""
        for line in ("W srv update:  - cache size limit reached, removing oldest "
                     "entry (size = 342.632 MiB)",
                     "I srv update:  - cache state: 3 prompts, 566.070 MiB "
                     "(limits: 16384.000 MiB, 450048 tokens, 450048 est)",
                     "I srv load_model: prompt cache is enabled, size limit: 8192 MiB",
                     "I common_params_fit_impl: projected to use 13361 MiB of "
                     "device memory vs. 15018 MiB of free device memory"):
            self.assertIsNone(router.cache_event(line), line)

    def test_reads_what_arbiter_says(self):
        """Its context goes back to marks, which are its checkpoints."""
        at = "2026-01-02T03:04:05Z "
        for line, event in (
                ("cache: back to the mark at 4096 tokens, 5000 are the same", ("checkpoint", 4096.0)),
                ("cache: no mark in the 5000 tokens that are the same: all is read again", ("reread", 0.0)),
                ("serve: 3 prompt 900 tok (reused 0 from Cold, read 900) in 1.20 s", None)):
            self.assertEqual(router.cache_event(at + line + "\n"), event)
        for line in ("serve: prompt failed: the GPU device is lost",
                     "serve: generation failed: the GPU device is lost",
                     "serve: the engine cannot go on, the server stops: the GPU device is lost"):
            self.assertEqual(router.cache_event(at + line + "\n"), ("error", at + line))
        self.assertEqual(router.cache_event("error: --ctx 900: this model takes 2 to 800\n"),
                         ("error", "error: --ctx 900: this model takes 2 to 800"))

    def test_ignores_an_unrelated_line(self):
        self.assertIsNone(router.cache_event("5.01.002.003 I srv  log_server_r: done"))

    def test_ignores_an_empty_line(self):
        self.assertIsNone(router.cache_event(""))


REREAD = ("I slot operator(): id  0 | task 1 | forcing full prompt "
          "re-processing due to lack of cache data\n")


class CacheWatching(unittest.TestCase):
    """Follow a backend log and total what it says about the cache."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.path = Path(self.dir) / "backend.log"
        self.path.write_text("")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def watch(self):
        return router.CacheWatch(self.path)

    def test_counts_what_is_already_in_the_file(self):
        self.path.write_text(REREAD + REREAD)
        watch = self.watch()
        watch.poll()
        self.assertEqual(watch.stats["rereads"], 2)

    def test_reads_only_the_new_lines_next_time(self):
        watch = self.watch()
        self.path.write_text(REREAD)
        watch.poll()
        with self.path.open("a") as handle:
            handle.write(REREAD)
        watch.poll()
        self.assertEqual(watch.stats["rereads"], 2)

    def test_starts_over_when_the_backend_restarts(self):
        """A restart truncates the log, so the old offset is past the end."""
        self.path.write_text(REREAD + REREAD)
        watch = self.watch()
        watch.poll()
        self.path.write_text(REREAD)          # shorter: the backend restarted
        watch.poll()
        self.assertEqual(watch.stats["rereads"], 1)

    def test_a_missing_file_is_not_an_error(self):
        watch = router.CacheWatch(Path(self.dir) / "gone.log")
        watch.poll()
        self.assertEqual(watch.stats["rereads"], 0)

    def test_the_totals_are_what_a_view_reads(self):
        self.assertEqual(set(self.watch().stats),
                         {"rereads", "checkpoints", "mapped_mib", "lazy_mib", "last_error"})


class CacheRereads(unittest.TestCase):
    """A slot restored from a file has no checkpoint, so the backend reads the
    whole prompt again and says so. Each one costs minutes."""

    REREAD = ("438.34.317.915 I slot   operator(): id  0 | task 35055 | forcing full "
              "prompt re-processing due to lack of cache data (likely due to SWA "
              "or hybrid/recurrent memory, see https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055)\n")

    def test_reads_the_reread_line(self):
        self.assertEqual(router.cache_event(self.REREAD), ("reread", 0.0))

    def test_the_watch_counts_them(self):
        d = tempfile.mkdtemp()
        try:
            path = Path(d) / "gpu.log"
            path.write_text(self.REREAD + self.REREAD)
            watch = router.CacheWatch(path)
            watch.poll()
            self.assertEqual(watch.stats["rereads"], 2)
        finally:
            shutil.rmtree(d, ignore_errors=True)


class WhatMustStayResident(unittest.TestCase):
    """The backend says what it mapped and what it reads lazily. The
    difference is what the page cache has to hold; the shard sizes on disk
    would say 175 GiB where 127 is the truth, and a mark drawn there would
    warn for ever."""

    MAPPED = "0.04.354.263 I load_tensors:   CPU_Mapped model buffer size = 47156.16 MiB\n"
    LAZY = ("0.04.307.094 I add: tensor per_layer_token_embd.weight (size = 51880 MiB) "
            "lazy read enabled\n")

    def test_reads_a_mapped_buffer_line(self):
        self.assertEqual(router.cache_event(self.MAPPED), ("mapped", 47156.16))

    def test_reads_the_lazy_tensor_line(self):
        self.assertEqual(router.cache_event(self.LAZY), ("lazy", 51880.0))

    def test_the_watch_sums_them_and_starts_over_on_restart(self):
        d = tempfile.mkdtemp()
        try:
            path = Path(d) / "cpu.log"
            path.write_text(self.LAZY + self.MAPPED + self.MAPPED)
            watch = router.CacheWatch(path)
            watch.poll()
            self.assertAlmostEqual(watch.stats["mapped_mib"], 94312.32, places=2)
            self.assertAlmostEqual(watch.stats["lazy_mib"], 51880.0)
            path.write_text(self.MAPPED)          # shorter: the backend restarted
            watch.poll()
            self.assertAlmostEqual(watch.stats["mapped_mib"], 47156.16, places=2)
            self.assertEqual(watch.stats["lazy_mib"], 0.0)
        finally:
            shutil.rmtree(d, ignore_errors=True)

    def test_resident_is_mapped_less_lazy(self):
        be = {"cache": {"mapped_mib": 182142.0, "lazy_mib": 51880.0}}
        self.assertEqual(router.resident_bytes(be), 130262 * 1024 ** 2)
        self.assertEqual(router.resident_bytes({"cache": {}}), 0, "nothing known yet")
        self.assertEqual(router.resident_bytes({}), 0)
