"""The slot files on disk: what a start keeps, where a file lands and what the
page cache holds.
"""
import os
import pathlib
import shutil
import tempfile
import threading
import time
import unittest
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

import router
from router.testing import SANDBOX, make_pool


DONTNEED = getattr(os, "POSIX_FADV_DONTNEED", 4)    # Linux's value; macOS has none


class SettlingAFile(unittest.TestCase):
    """What settle does on the disk. A backend wrote the file, so the router
    can only drop its pages after the write: forced down first, because
    POSIX_FADV_DONTNEED skips a dirty page."""

    def setUp(self):
        from unittest import mock
        self.root = pathlib.Path(tempfile.mkdtemp(prefix="settle-disk-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.store = router.Store(self.root, self.root / "blocks")
        self.store.slots.mkdir(parents=True)
        self.calls = []
        self.done = threading.Event()
        self.hold = threading.Event()
        self.hold.set()
        # macOS has neither call: the fakes stand in, and they call the real
        # ones only where there are any. The file a call got is named by its
        # inode, which is the same on every system.
        real_fdatasync = getattr(os, "fdatasync", lambda fd: None)
        real_fadvise = getattr(os, "posix_fadvise", lambda *args: None)

        def fdatasync(fd):
            self.hold.wait(10.0)
            self.calls.append(("fdatasync", os.fstat(fd).st_ino))
            real_fdatasync(fd)

        def fadvise(fd, offset, length, advice):
            self.calls.append(("fadvise", os.fstat(fd).st_ino,
                               offset, length, advice))
            real_fadvise(fd, offset, length, advice)
            self.done.set()

        for target, name, value in ((os, "fdatasync", fdatasync),
                                    (os, "posix_fadvise", fadvise),
                                    (os, "POSIX_FADV_DONTNEED", DONTNEED),
                                    (router.store.files, "SETTLE_AFTER", 0.05),
                                    (router.store.files, "CAN_DROP_PAGES", True)):
            patcher = mock.patch.object(target, name, value, create=True)
            patcher.start()
            self.addCleanup(patcher.stop)

    def inode(self, path):
        return os.stat(path).st_ino

    def test_it_writes_the_file_down_then_drops_all_of_it(self):
        path = self.store.slots / "c.park"
        path.write_bytes(b"x" * 65536)
        self.store.settle("c.park")
        self.assertTrue(self.done.wait(10.0))
        self.assertEqual(self.calls, [
            ("fdatasync", self.inode(path)),
            ("fadvise", self.inode(path), 0, 0, DONTNEED)])

    def test_it_settles_the_block_a_link_points_at(self):
        self.store.link_block("base-k.park")
        (self.store.blocks / "base-k.park").write_bytes(b"x" * 4096)
        self.store.settle("base-k.park")
        self.assertTrue(self.done.wait(10.0))
        self.assertEqual(self.calls[-1][1],
                         self.inode(self.store.blocks / "base-k.park"))

    def test_the_caller_does_not_wait_for_the_disk(self):
        """A hand-off and an opening build settle inside a turn. The write
        down takes seconds for a gigabyte."""
        (self.store.slots / "c.park").write_bytes(b"x" * 4096)
        self.hold.clear()
        began = time.monotonic()
        self.store.settle("c.park")
        self.assertLess(time.monotonic() - began, 0.5)
        self.assertFalse(self.done.is_set())
        self.hold.set()
        self.assertTrue(self.done.wait(10.0))

    def test_a_file_already_deleted_is_skipped(self):
        self.store.settle("gone.park")
        (self.store.slots / "c.park").write_bytes(b"x" * 4096)
        self.store.settle("c.park")
        self.assertTrue(self.done.wait(10.0))
        self.assertEqual([call[0] for call in self.calls],
                         ["fdatasync", "fadvise"])

    def test_a_write_down_waits_for_a_load(self):
        """Both use one disk. A 2 GiB load took 4.0 s, and 6.6 s beside the
        write down of the copy saved just before it."""
        (self.store.slots / "c.park").write_bytes(b"x" * 4096)
        with self.store.loading():
            self.store.settle("c.park")
            self.assertFalse(self.done.wait(0.3))
            self.assertEqual(self.calls, [])
        self.assertTrue(self.done.wait(10.0))

    def test_a_write_down_waits_for_the_load_that_follows_the_save(self):
        """The load starts just after the save has returned."""
        (self.store.slots / "c.park").write_bytes(b"x" * 4096)
        self.store.settle("c.park")
        with self.store.loading():
            self.assertFalse(self.done.wait(0.3))
            self.assertEqual(self.calls, [])
        self.assertTrue(self.done.wait(10.0))

    def test_a_load_that_fails_lets_the_write_down_go(self):
        (self.store.slots / "c.park").write_bytes(b"x" * 4096)
        with self.assertRaises(OSError), self.store.loading():
            raise OSError("backend said no")
        self.store.settle("c.park")
        self.assertTrue(self.done.wait(10.0))

    def test_where_the_os_cannot_drop_pages_it_does_nothing(self):
        """macOS has no posix_fadvise. A settle that tried printed an error
        for every park."""
        from unittest import mock
        (self.store.slots / "c.park").write_bytes(b"x" * 4096)
        with mock.patch.object(router.store.files, "CAN_DROP_PAGES", False):
            self.store.settle("c.park")
        self.assertFalse(self.done.wait(0.3))
        self.assertEqual(self.calls, [])
        self.assertIsNone(self.store._settler)


class AdoptFiles(unittest.TestCase):
    """Sort out what the last run left in the slot directory."""

    def sized(self, names, each=700_000_000):
        return router.adopt_files(names, size=lambda name: each,
                                  tuning=SANDBOX.tuning)

    def test_keeps_an_opening_for_a_system_prompt(self):
        openings, _, _, spent = self.sized(["base-k1.park"])
        self.assertEqual(openings, OrderedDict(k1="base-k1.park"))
        self.assertEqual(spent, [])

    def test_a_deeper_opening_is_given_back_to_the_disk(self):
        """Unless the last run said how much of a message it holds. Without
        that nothing can match one, so keeping them is 8 GB of a 92% full
        nvme held by four files that have never been loaded once."""
        openings, _, _, spent = self.sized(["base-k1.park", "deep-k2.park"])
        self.assertEqual(openings, OrderedDict(k1="base-k1.park"))
        self.assertEqual(spent, ["deep-k2.park"])

    def test_drops_a_copy_the_pin_file_does_not_vouch_for(self):
        openings, _, _, spent = self.sized(["abc123.park"])
        self.assertEqual(openings, OrderedDict())
        self.assertEqual(spent, ["abc123.park"])

    def test_it_measures_each_file_it_keeps(self):
        _, sizes, _, _ = self.sized(["base-k1.park", "base-k2.park"])
        self.assertEqual(sizes, {"k1": 700_000_000, "k2": 700_000_000})

    def test_what_will_not_fit_the_budget_does_not_come_back(self):
        """The budget outlives the run that wrote the files, so a restart
        under a smaller one drops what no longer fits - deeper cuts first."""
        names = ["base-b0.park", "deep-d0.park", "base-b1.park"]
        was = SANDBOX.tuning
        # room for two of the three
        SANDBOX.tuning = replace(was, block_budget=1_500_000_000)
        self.addCleanup(setattr, SANDBOX, "tuning", was)
        openings, sizes, _, spent = self.sized(names)
        self.assertEqual(spent, ["deep-d0.park"])
        self.assertEqual(list(openings), ["b0", "b1"])
        self.assertEqual(set(sizes), {"b0", "b1"})

    def test_the_pool_takes_them_over(self):
        pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0}],
                           watch=False)
        removed = []
        pool.adopt(["base-k1.park", "base-k2.park", "old.park"],
                   remove=removed.append)
        self.assertEqual(pool.openings.shelf.files,
                         OrderedDict(k1="base-k1.park", k2="base-k2.park"))
        self.assertEqual(removed, ["old.park"])


class BlockOnTheFasterDisk(unittest.TestCase):
    """A backend takes a bare filename under its own slot directory, so a link
    is the only way to keep one file on another disk."""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp()).resolve()    # macOS: /var is /private/var
        self.slots, self.blocks = self.root / "slots", self.root / "blocks"
        self.slots.mkdir()
        self.was = SANDBOX.store
        SANDBOX.store = router.Store(self.root)
        self.addCleanup(shutil.rmtree, self.root)
        self.addCleanup(self.put_back)

    def put_back(self):
        SANDBOX.store = self.was

    def test_the_slot_directory_points_at_the_other_disk(self):
        SANDBOX.store.link_block("base-k1.park")
        link = self.slots / "base-k1.park"
        self.assertTrue(link.is_symlink())
        self.assertEqual(link.readlink(), self.blocks / "base-k1.park")

    def test_a_write_through_the_link_lands_on_the_other_disk(self):
        SANDBOX.store.link_block("base-k1.park")
        (self.slots / "base-k1.park").write_bytes(b"state")
        self.assertEqual((self.blocks / "base-k1.park").read_bytes(), b"state")

    def test_linking_twice_is_harmless(self):
        SANDBOX.store.link_block("base-k1.park")
        SANDBOX.store.link_block("base-k1.park")
        self.assertTrue((self.slots / "base-k1.park").is_symlink())

    def test_dropping_a_block_removes_both_ends(self):
        SANDBOX.store.link_block("base-k1.park")
        (self.slots / "base-k1.park").write_bytes(b"state")
        SANDBOX.store.drop("base-k1.park")
        self.assertFalse((self.slots / "base-k1.park").is_symlink())
        self.assertFalse((self.blocks / "base-k1.park").exists())

    def test_dropping_a_conversation_copy_removes_only_it(self):
        (self.slots / "abc.park").write_bytes(b"state")
        SANDBOX.store.drop("abc.park")
        self.assertFalse((self.slots / "abc.park").exists())

    def test_a_link_with_nothing_behind_it_is_dropped(self):
        SANDBOX.store.link_block("base-k1.park")
        pool = make_pool([{"name": "cpu", "url": "http://cpu", "pref": 0}],
                           watch=False)
        pool.adopt()
        self.assertEqual(pool.openings.shelf.files, OrderedDict())
        self.assertFalse((self.slots / "base-k1.park").is_symlink())
