"""A slot file does not stay in the page cache."""
import pathlib
import shutil
import tempfile
import unittest
from dataclasses import replace

import router
from router.pool.handoff import ReaderLease
from router.pool.openings.plan import Plan, Prompt, Start
from router.testing import FakeLink, make_pool, pin
from router.pool.copies import PARTIAL


class SettleWatch(router.Store):
    """A store that records each file it is asked to settle, and the link
    calls made by then."""

    def __init__(self, root):
        super().__init__(root)
        self.link = FakeLink(written=1 << 30)
        self.settled = []

    def settle(self, name):
        self.settled.append((name, self.link.ops()))


class ASlotFileLeavesThePageCache(unittest.TestCase):
    """A backend holds a saved or restored cache in its own memory, so the
    file's pages in the page cache are a second copy nobody reads. On
    8 October the parked copies held 40 GiB of the page cache (3.7 TB passed
    through it the day before), and model pages went out in their place: a
    gpu backend restarted that morning took 1.39 million major faults and its
    first turns ran 3x slower. So each file is settled once the router is
    done with it."""

    def setUp(self):
        self.root = pathlib.Path(tempfile.mkdtemp(prefix="settle-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.store = SettleWatch(self.root)
        self.post = self.store.link
        self.pool = make_pool(
            [{"name": "gpu", "url": "http://gpu", "pref": 0},
             {"name": "cpu", "url": "http://cpu", "pref": 1}],
            store=self.store, link=self.post, watch=False)
        self.gpu, self.cpu = self.pool.backends
        for be in self.pool.backends:
            be.update(up=True, slots=2, n_ctx=150000,
                      slots_detail=[{"id": 0, "busy": False},
                                    {"id": 1, "busy": False}])

    def test_a_park_settles_its_copy_after_the_save(self):
        self.pool.pins["c"] = pin("cpu", slot=0)
        self.assertTrue(
            self.pool.copies.reserve_and_park("c", self.cpu, PARTIAL, 0))
        self.assertEqual(self.store.settled, [("c.park", ["save"])])

    def test_a_recall_settles_the_copy_it_read(self):
        self.pool.pins["c"] = pin("gpu", slot=0, parked="c.park")
        self.assertTrue(self.pool.copies.recall("c", self.cpu, 1))
        self.assertEqual(self.store.settled, [("c.park", ["restore"])])

    def test_an_opening_load_settles_its_file(self):
        self.assertTrue(self.pool.openings.shelf.load("k" * 16, "base-k.park",
                                               self.cpu, 0))
        self.assertEqual(self.store.settled, [("base-k.park", ["restore"])])

    def test_an_opening_build_settles_its_file(self):
        self.assertTrue(self.pool.openings.builder.read(
            Plan("read", "k" * 16, upto=1),
            Prompt([{"role": "user", "content": "hi"}], "rules", [],
                   self.cpu, 0, router.ANTHROPIC, lambda: True)))
        self.assertEqual([name for name, _ in self.store.settled],
                         ["base-" + "k" * 16 + ".park"])
        self.assertEqual(self.store.settled[0][1][-1], "save")

    def test_a_deep_opening_build_settles_its_file(self):
        self.assertTrue(self.pool.openings.builder.read(
            Plan("start", "d" * 16,
                 start=Start("the shared start", "k" * 16, None)),
            Prompt([{"role": "user", "content": "the shared start, then"}],
                   "rules", [], self.cpu, 0, router.ANTHROPIC, lambda: True)))
        self.assertEqual([name for name, _ in self.store.settled],
                         ["deep-" + "d" * 16 + ".park"])
        self.assertEqual(self.store.settled[0][1][-1], "save")

    def test_a_hand_off_settles_its_copy_once_the_target_has_read_it(self):
        """Settled after the save, the restore right behind it would read the
        whole copy back from the disk."""
        self.pool.tuning = replace(self.pool.tuning, handoff=True)
        self.cpu.update(prefill=True, generate=False)
        self.gpu.update(prefill=False, generate=True)
        self.pool.pins["c"] = pin("cpu", slot=0)
        self.pool.ledger.claim_read(self.cpu, 0, self.pool.pins["c"])
        lease = ReaderLease(self.pool, self.cpu, "c")
        self.assertIs(self.pool.generate_queue.hand_off("c", lease, 1000), self.gpu)
        self.assertEqual(self.store.settled, [("c.park", ["save", "restore"])])

    def test_every_restore_holds_the_write_downs_back(self):
        """A recall, an opening and a hand-off each read the disk that the
        write down of the last save would use."""
        held = []
        restore = self.post.restore

        def watched(*args, **kwargs):
            held.append(self.store.loads)
            return restore(*args, **kwargs)

        self.post.restore = watched
        self.pool.pins["c"] = pin("gpu", slot=0, parked="c.park")
        self.assertTrue(self.pool.copies.recall("c", self.cpu, 1))
        self.assertTrue(self.pool.openings.shelf.load("k" * 16, "base-k.park",
                                                      self.cpu, 0))
        self.pool.tuning = replace(self.pool.tuning, handoff=True)
        self.cpu.update(prefill=True, generate=False)
        self.gpu.update(prefill=False, generate=True)
        self.pool.pins["d"] = pin("cpu", slot=0)
        self.pool.ledger.claim_read(self.cpu, 0, self.pool.pins["d"])
        lease = ReaderLease(self.pool, self.cpu, "d")
        self.assertIs(self.pool.generate_queue.hand_off("d", lease, 1000),
                      self.gpu)
        self.assertEqual(held, [1, 1, 1])
        self.assertEqual(self.store.loads, 0)

    def test_a_failed_save_settles_nothing(self):
        self.post.fail_on = "save"
        self.pool.pins["c"] = pin("cpu", slot=0)
        self.assertFalse(
            self.pool.copies.reserve_and_park("c", self.cpu, PARTIAL, 0))
        self.assertEqual(self.store.settled, [])
