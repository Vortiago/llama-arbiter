"""How fast the disks read and write."""
import os
import tempfile
import unittest
from pathlib import Path

from router.pool.disks import Disks, disk_bytes, mount_of
from router.pool.machine import Machine

LINE = "{} {} sda1 5 0 {} 9 7 0 {} 9 0 1 1 0 0 0 0 0 0\n"


class DiskSpeed(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.stats = self.folder / "diskstats"
        self.mount = str(mount_of(self.folder))

    def count(self, read, written):
        """The kernel's counters, in sectors, of the disk the folder is on."""
        device = os.stat(self.folder).st_dev
        self.stats.write_text(LINE.format(os.major(device), os.minor(device), read, written))

    def test_the_counters_are_in_sectors_of_512_bytes(self):
        text = LINE.format(8, 1, 100, 3) + "259 1 nvme0n1p1 0 0 2 0 0 0 4 0 0 0 0\nshort line\n"
        self.assertEqual(disk_bytes(text), {(8, 1): (51200, 1536), (259, 1): (1024, 2048)})

    def test_the_speed_is_what_was_moved_between_two_samples(self):
        disks = Disks([self.folder], self.stats)
        self.count(1000, 500)
        disks.sample(10.0)
        self.assertEqual(disks.report(), [{"path": self.mount, "read": None, "write": None}])
        self.count(5000, 500)
        disks.sample(12.0)
        self.assertEqual(disks.report(), [{"path": self.mount, "read": 1024000, "write": 0}])
        self.assertEqual(disks.gauges(), {f"disk.{self.mount}.read": 1024000,
                                          f"disk.{self.mount}.write": 0})

    def test_two_folders_on_one_disk_are_one_disk(self):
        inner = self.folder / "inner"
        inner.mkdir()
        self.count(0, 0)
        disks = Disks([self.folder, inner], self.stats)
        disks.sample(0.0)
        self.assertEqual(len(disks.report()), 1)

    def test_a_folder_that_is_made_later_is_on_the_disk_already(self):
        self.count(0, 0)
        disks = Disks([self.folder / "blocks" / "model"], self.stats)
        disks.sample(0.0)
        self.assertEqual([row["path"] for row in disks.report()], [self.mount])

    def test_a_folder_the_kernel_does_not_count_has_no_speed(self):
        """A tmpfs is on no disk, and a mac has no /proc."""
        self.stats.write_text("1 1 other 0 0 0 0 0 0 0 0\n")
        disks = Disks([self.folder], self.stats)
        disks.sample(0.0)
        self.assertEqual((disks.report(), disks.gauges()), ([], {}))
        absent = Disks([self.folder], self.folder / "nothing")
        absent.sample(0.0)
        self.assertEqual(absent.report(), [])

    def test_counters_that_start_again_are_not_a_speed(self):
        disks = Disks([self.folder], self.stats)
        for now, read in ((0.0, 900), (1.0, 100)):
            self.count(read, 0)
            disks.sample(now)
        self.assertEqual(disks.report()[0]["read"], 0)

    def test_the_machine_reports_them_beside_the_rest(self):
        machine = Machine(nodes=[], gpu_cmd=("/nonexistent/nvidia-smi",),
                          disks=Disks([self.folder], self.stats))
        self.count(0, 0)
        machine.sample(0.0)
        self.count(2, 2)
        machine.sample(1.0)
        self.assertEqual(machine.report([])["disks"], [{"path": self.mount, "read": 1024, "write": 1024}])
        self.assertEqual(machine.gauges()[f"disk.{self.mount}.read"], 1024)
