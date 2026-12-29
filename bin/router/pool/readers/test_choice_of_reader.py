"""Which backend reads a prompt."""
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path

import router
from router.testing import SANDBOX, make_pool, pin, reads_at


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


class TheFastestReaderReadsFirst(unittest.TestCase):
    """A prompt goes to the free reader that reads fastest, as measured.

    pref says where to generate, not where to read. Read backwards through
    pref, the best generator was read on last, so a gpu that reads two to
    three times faster than a cpu socket read nothing while a cpu was free.
    The measure is the backend's own lifetime prompt rate. A reader not yet
    measured goes first, or it is never measured. Between equal rates the
    better generator reads: then the turn needs no move."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "gpu", "url": "http://gpu", "pref": 0, "prefill": True, "generate": True, "node": 0},
             {"name": "cpu", "url": "http://cpu", "pref": 1, "prefill": True, "generate": True, "node": 1}],
            watch=False)
        self.gpu, self.cpu = self.pool.backends
        for be in self.pool.backends:
            be.update(up=True, slots=1, n_ctx=150000)

    def first(self):
        return self.pool.readers.acquire("a", 1000).backend["name"]

    def test_the_faster_reader(self):
        reads_at(self.gpu, 100)
        reads_at(self.cpu, 45)
        self.assertEqual(self.first(), "gpu")

    def test_whatever_pref_says(self):
        reads_at(self.gpu, 30)
        reads_at(self.cpu, 45)
        self.assertEqual(self.first(), "cpu")

    def test_one_not_yet_measured_reads_first(self):
        reads_at(self.cpu, 45)
        self.assertEqual(self.first(), "gpu")

    def test_one_not_yet_measured_reads_first_whatever_its_pref(self):
        reads_at(self.gpu, 100)
        self.assertEqual(self.first(), "cpu")

    def test_between_equal_rates_the_better_generator(self):
        reads_at(self.gpu, 45)
        reads_at(self.cpu, 45)
        self.assertEqual(self.first(), "gpu")

    def test_a_busy_node_still_counts_before_speed(self):
        """Two reads on one socket halve each other, and the gpu reads with
        its socket's cores: its experts are in RAM."""
        pool = make_pool(
            [{"name": "gpu", "url": "http://gpu", "pref": 0, "node": 0},
             {"name": "cpu0", "url": "http://cpu0", "pref": 1, "node": 0},
             {"name": "cpu", "url": "http://cpu", "pref": 1, "node": 1}],
            watch=False)
        gpu, cpu0, cpu = pool.backends
        for be in pool.backends:
            be.update(up=True, slots=1, n_ctx=150000)
        pool.ledger.claim_read(cpu0, 0)
        cpu0.update(slots_detail=[{"id": 0, "busy": True, "phase": "reading"}])
        reads_at(gpu, 100)
        reads_at(cpu, 45)
        self.assertEqual(pool.readers.acquire("a", 1000).backend["name"], "cpu")


class SpreadReadsAcrossNodes(unittest.TestCase):
    """Two reads on one socket share its cores. On two sockets they do not.

    Reading is compute bound and its memory is local to the socket, so a second
    read on a busy node roughly halves both. The same read on the other node
    runs at full speed."""

    def setUp(self):
        self.pool = make_pool(
            [{"name": "gpu", "url": "http://gpu", "pref": 0, "prefill": False, "generate": True, "node": 0},
             {"name": "cpu", "url": "http://cpu", "pref": 1, "prefill": True, "generate": True, "node": 1},
             {"name": "cpu0", "url": "http://cpu0", "pref": 2, "prefill": True, "generate": True, "node": 0},
             {"name": "cpu2", "url": "http://cpu2", "pref": 3, "prefill": True, "generate": True, "node": 1}],
            watch=False)
        self.gpu, self.cpu, self.cpu0, self.cpu2 = self.pool.backends
        self.gpu.update(up=True, slots=1, n_ctx=150000)
        self.cpu.update(up=True, slots=2, n_ctx=150000)
        self.cpu0.update(up=True, slots=2, n_ctx=150000)
        self.cpu2.update(up=True, slots=1, n_ctx=150000)

    def reading(self, be, how_many):
        be["slots_detail"] = [{"id": n, "busy": n < how_many,
                               "phase": "reading" if n < how_many else "idle"}
                              for n in range(be["slots"])]

    def test_the_second_read_crosses_to_the_other_node(self):
        """Not the other slot on node 1, which would share its cores."""
        self.reading(self.cpu2, 1)
        self.assertEqual(self.pool.readers.acquire("b", 1000).backend["name"], "cpu0")

    def test_a_quiet_instance_beats_a_second_slot_on_a_node_as_busy(self):
        self.reading(self.cpu2, 1)
        self.reading(self.cpu0, 1)
        self.assertEqual(self.pool.readers.acquire("c", 1000).backend["name"], "cpu")

    def test_a_node_reading_twice_loses_to_a_node_reading_once(self):
        self.reading(self.cpu, 2)          # node 1, two reads
        self.reading(self.cpu0, 1)         # node 0, one read
        self.assertEqual(self.pool.readers.acquire("d", 1000).backend["name"], "cpu0")

    def test_it_prefers_a_quiet_instance_over_a_second_slot_on_a_busy_one(self):
        """llama.cpp lets the first reading slot take the whole batch, so a
        second read on the same instance barely moves until the first ends."""
        self.reading(self.cpu, 1)          # node 1, on cpu
        self.reading(self.cpu0, 1)         # node 0, on cpu0
        self.assertEqual(self.pool.readers.acquire("c", 1000).backend["name"], "cpu2")

    def test_a_generating_slot_does_not_count_against_its_node(self):
        """Only reading contends for the cores a read needs. Node 1 keeps its
        turn while cpu generates, and loses it the moment cpu reads."""
        self.cpu["slots_detail"] = [{"id": 0, "busy": True, "phase": "generating"},
                                    {"id": 1, "busy": False, "phase": "idle"}]
        self.assertEqual(self.pool.readers.acquire("e", 1000).backend["node"], 1)
        self.reading(self.cpu, 1)
        self.assertEqual(self.pool.readers.acquire("f", 1000).backend["name"], "cpu0")
