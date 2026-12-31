"""The day files: packed when the day changes, and the oldest deleted when
the folder is over its limit."""

import contextlib
import gzip
import io
import shutil
import tempfile
import unittest
from pathlib import Path

from router.textlog.files import DayFiles


class DayFilesCase(unittest.TestCase):

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="textlog-files-"))
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.said = io.StringIO()

    def names(self):
        return sorted(p.name for p in self.dir.iterdir())

    def test_the_folder_is_made_when_missing(self):
        files = DayFiles(self.dir / "a" / "b", limit=1 << 30)
        files.open("20261230")
        files.write(b"{}\n")
        files.close()
        self.assertEqual((self.dir / "a" / "b" / "texts-20261230.jsonl")
                         .read_bytes(), b"{}\n")

    def test_a_new_day_packs_the_days_before(self):
        files = DayFiles(self.dir, limit=1 << 30)
        files.open("20261229")
        files.write(b'{"a":1}\n')
        files.open("20261230")
        files.write(b'{"b":2}\n')
        files.close()
        self.assertEqual(self.names(), ["texts-20261229.jsonl.gz",
                                        "texts-20261230.jsonl"])
        with gzip.open(self.dir / "texts-20261229.jsonl.gz") as f:
            self.assertEqual(f.read(), b'{"a":1}\n')

    def test_a_day_that_comes_again_adds_to_its_pack(self):
        files = DayFiles(self.dir, limit=1 << 30)
        for day, data in (("20261229", b"1\n"), ("20261230", b"2\n"),
                          ("20261229", b"3\n"), ("20261230", b"4\n")):
            files.open(day)
            files.write(data)
        files.close()
        with gzip.open(self.dir / "texts-20261229.jsonl.gz") as f:
            self.assertEqual(f.read(), b"1\n3\n")

    def test_over_the_limit_the_oldest_go_first(self):
        for day in ("20261226", "20261227", "20261228"):
            (self.dir / f"texts-{day}.jsonl.gz").write_bytes(b"x" * 400)
        (self.dir / "notes.txt").write_bytes(b"y" * 5000)
        files = DayFiles(self.dir, limit=1000)
        with contextlib.redirect_stdout(self.said):
            files.open("20261229")
            files.write(b"z" * 300)
        files.close()
        self.assertEqual(self.names(), ["notes.txt", "texts-20261228.jsonl.gz",
                                        "texts-20261229.jsonl"])
        self.assertIn("deleted texts-20261226.jsonl.gz", self.said.getvalue())

    def test_the_file_being_written_stays(self):
        files = DayFiles(self.dir, limit=100)
        files.open("20261229")
        files.write(b"z" * 300)
        files.close()
        self.assertEqual(self.names(), ["texts-20261229.jsonl"])

    def test_a_line_that_broke_off_is_ended_before_the_next(self):
        (self.dir / "texts-20261229.jsonl").write_bytes(b'{"a":1}\n{"b"')
        files = DayFiles(self.dir, limit=1 << 30)
        files.open("20261229")
        files.write(b'{"c":3}\n')
        files.close()
        self.assertEqual((self.dir / "texts-20261229.jsonl").read_bytes(),
                         b'{"a":1}\n{"b"\n{"c":3}\n')


if __name__ == "__main__":
    unittest.main()
