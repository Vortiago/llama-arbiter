"""Which backend reads a prompt."""
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path

import router
from router.testing import SANDBOX, make_pool, pin


class PrefillStaysOffABackendThatDoesNotRead(unittest.TestCase):
    """`reads: False` means no prompt is ever prefilled there.

    A machine turns it off where an instance is better at generating than at
    prefilling, so giving that instance a prompt to read spends the one thing
    it is better at. The fixture calls it "gpu" because that is what this box
    runs there; nothing in the rule is about the hardware."""

    def setUp(self):
        # Builder.read links a file into the slot directory. setUp hands
        # this store to the pool, so the link cannot land in a running
        # router's own.
        root = Path(tempfile.mkdtemp())
        (root / "slots").mkdir()
        self.was = SANDBOX.store
        SANDBOX.store = router.Store(root)
        self.addCleanup(shutil.rmtree, root)
        self.pool = make_pool(
            [{"name": "gpu", "url": "http://gpu", "pref": 0, "prefill": False, "generate": True},
             {"name": "cpu", "url": "http://cpu", "pref": 1, "prefill": True, "generate": True},
             {"name": "cpu2", "url": "http://cpu2", "pref": 2, "prefill": True, "generate": True}],
            store=SANDBOX.store, watch=False)
        self.gpu, self.cpu, self.cpu2 = self.pool.backends
        for be in self.pool.backends:
            be.update(up=True, slots=1, n_ctx=150000)
        self.addCleanup(lambda: setattr(SANDBOX, "store", self.was))

    def test_a_new_conversation_is_not_read_on_the_gpu(self):
        self.assertNotEqual(self.pool.readers.acquire("a", 1000).backend["name"], "gpu")

    def test_it_fills_the_reading_backends_in_order(self):
        """Neither is measured yet, so the better generator reads first and
        the next prompt goes to the other."""
        self.assertEqual(self.pool.readers.acquire("a", 1000).backend["name"], "cpu")
        self.assertEqual(self.pool.readers.acquire("b", 1000).backend["name"], "cpu2")

    def test_a_conversation_living_on_the_gpu_still_reads_elsewhere(self):
        """A later turn is not a few tokens. It can carry a whole file, and
        22% of turns re-read everything. So the cache comes back to a cpu to
        be read, and returns to the gpu only to generate."""
        self.pool.pins["a"] = pin("gpu", slot=0)
        self.assertNotEqual(self.pool.readers.acquire("a", 1000).backend["name"], "gpu")

    def test_it_waits_rather_than_reading_on_the_gpu(self):
        reading = self.pool.slots.take(self.cpu, "x", tokens=10)
        self.pool.slots.take(self.cpu2, "y", tokens=10)
        got = {}

        def ask():
            got["be"] = self.pool.readers.acquire("new", 1000).backend

        threading.Thread(target=ask, daemon=True).start()
        time.sleep(0.4)
        self.assertNotIn("be", got)              # gpu is free and unused
        reading.release()
        for _ in range(30):
            if "be" in got:
                break
            time.sleep(0.1)
        self.assertEqual(got["be"]["name"], "cpu")

    def test_it_does_not_wait_for_the_gpu_even_when_its_cache_is_there(self):
        """The gpu cannot read, so waiting for it would never help. The copy
        on disk is what gets the conversation back, on whichever cpu is free."""
        self.pool.pins["a"] = pin("gpu", slot=0, parked="a.park")
        self.assertNotEqual(self.pool.readers.acquire("a", 1000).backend["name"], "gpu")

    def test_it_gives_up_when_nothing_can_ever_serve_it(self):
        self.cpu["up"] = self.cpu2["up"] = False
        self.assertIsNone(self.pool.readers.acquire("brand-new", 1000))
