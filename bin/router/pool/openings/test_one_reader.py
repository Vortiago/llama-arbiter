"""Sessions that start together read an opening once."""
import pathlib
import shutil
import tempfile
import threading
import time
import unittest
from dataclasses import replace

import router
from router.testing import FakeLink, SANDBOX, make_pool


class OneSessionReadsTheOpeningForAll(unittest.TestCase):
    """Sessions that start together must not each read the same opening.

    Every new session of a client opens with the same system prompt. When
    several start at once none of them has it saved yet, so each reads its own
    copy of the same tokens. Five sessions this afternoon read 92,000 tokens
    between them where 24,000 would have done, and the last finished after
    seventeen minutes.

    So the first to arrive saves the opening and the rest wait for it."""

    def setUp(self):
        self.root = pathlib.Path(tempfile.mkdtemp(prefix="stampede-"))
        self.kept = {n: getattr(SANDBOX, n) for n in
                     ("store", "tuning")}
        SANDBOX.store = router.Store(self.root)
        SANDBOX.tuning = replace(SANDBOX.tuning, build_patience=5.0)
        self.addCleanup(lambda: [setattr(SANDBOX, n, v)
                                 for n, v in self.kept.items()])
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.pool = make_pool([{"name": "cpu", "url": "http://cpu",
                                  "pref": 0}],
                                store=SANDBOX.store, watch=False)
        self.be = self.pool.backends[0]
        self.be.update(slots=4, slots_detail=[{"id": i, "busy": False}
                                              for i in range(4)])

    def body(self, opening, first):
        return {"system": opening,
                "messages": [{"role": "user", "content": first}]}

    def warm(self, conv, opening, first, link, slot=0):
        self.pool.link = link
        cuts, messages, system, tools = router.prompt_cuts(
            self.body(opening, first))
        return self.pool.openings.warm_prefix(conv, cuts, messages, system, tools,
                                     self.be, slot, router.ANTHROPIC)

    def test_only_one_of_them_reads_it(self):
        opening, reads, started = "R" * 40000, [], threading.Event()

        class OneReader(FakeLink):
            def prefill(inner, be, block, slot, alive, timeout=None):
                reads.append(block)
                started.set()
                time.sleep(0.4)          # long enough for the others to queue
                return {}

            def save(inner, be, slot, name, timeout=None):
                return {"n_written": 10 ** 9}

            def render(inner, be, route, payload, alive, timeout=None):
                return {"prompt": "rendered"}

        post = OneReader()
        threads = [threading.Thread(target=self.warm,
                                    args=(f"c{n}", opening, f"task {n}", post))
                   for n in range(4)]
        for t in threads:
            t.start()
            started.wait(2.0)            # the first one claims the build
        for t in threads:
            t.join(20)
        self.assertEqual(len(reads), 1,
                         f"the opening was read {len(reads)} times")

    def test_the_others_load_what_it_saved(self):
        opening, loaded = "R" * 40000, []

        class Loading(FakeLink):
            def restore(inner, be, slot, name, timeout=None):
                loaded.append(name)
                return {}

            def save(inner, be, slot, name, timeout=None):
                return {"n_written": 10 ** 9}

            def render(inner, be, route, payload, alive, timeout=None):
                return {"prompt": "rendered"}

        post = Loading()
        self.warm("first", opening, "task one", post)      # builds it
        self.warm("second", opening, "task two", post)     # should load it
        self.assertEqual(len(loaded), 1, "the second one did not load it")

    def test_one_whose_client_left_does_not_wait(self):
        """The wait holds a slot that another turn could read in."""
        self.pool.openings.builder.building["k"] = time.time()
        began = time.time()
        self.assertFalse(self.pool.openings.builder.wait_for(
            "k", self.be, 0, alive=lambda: False))
        self.assertLess(time.time() - began, SANDBOX.tuning.build_patience)

    def test_a_build_that_fails_does_not_strand_the_others(self):
        opening = "R" * 40000

        class ReadFails(FakeLink):
            def prefill(inner, be, block, slot, alive, timeout=None):
                raise OSError("the read failed")

            def render(inner, be, route, payload, alive, timeout=None):
                return {"prompt": "rendered"}

        post = ReadFails()
        self.assertFalse(self.warm("first", opening, "one", post))
        began = time.time()
        self.assertFalse(self.warm("second", opening, "two", post))
        self.assertLess(time.time() - began, SANDBOX.tuning.build_patience,
                        "the second one waited for a build that had failed")
