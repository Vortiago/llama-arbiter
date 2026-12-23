"""Which patch sets tools/get-llama.sh applies.

Each test runs the script on a small upstream repository with one server
patch, one core patch and two optional sets. BUILD=0, so nothing compiles.
"""
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PATCHES = {"server": "server.patch", "core": "cpu/core/0001-core.patch",
           "A1": "cpu/optional/A1/0001-a.patch", "B1": "cpu/optional/B1/0001-b.patch"}


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                          check=True, capture_output=True, text=True).stdout


class PatchSets(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "root"
        self.upstream = Path(tmp.name) / "upstream"
        self.upstream.mkdir()
        git(self.upstream, "init", "-q")
        for name in PATCHES:
            (self.upstream / name).write_text("before\n")
        git(self.upstream, "add", ".")
        git(self.upstream, "commit", "-q", "-m", "base")
        for name, path in PATCHES.items():
            (self.upstream / name).write_text("after\n")
            patch = self.root / "patches" / path
            patch.parent.mkdir(parents=True, exist_ok=True)
            patch.write_text(git(self.upstream, "diff"))
            git(self.upstream, "checkout", "-q", "--", ".")
        (self.root / "patches" / "llama-ref").write_text(git(self.upstream, "rev-parse", "HEAD"))
        (self.root / "bin").mkdir()
        shutil.copy(ROOT / "bin" / "bash4.sh", self.root / "bin")

    def applied(self, **env):
        """Run the script, and return the patches that the checkout then holds."""
        done = subprocess.run(["bash", str(ROOT / "tools" / "get-llama.sh")], capture_output=True, text=True, timeout=60,
                              env={"PATH": os.environ["PATH"], "HOME": str(self.root), "ROOT": str(self.root),
                                   "UPSTREAM": str(self.upstream), "BUILD": "0", **env})
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        return [name for name in PATCHES if (self.root / "llama.cpp-mtp" / name).read_text() == "after\n"]

    def test_every_set_applies_by_default(self):
        self.assertEqual(self.applied(), ["server", "core", "A1", "B1"])

    def test_an_empty_list_leaves_core_alone(self):
        self.assertEqual(self.applied(CPU_OPTIONAL=""), ["server", "core"])

    def test_a_list_names_the_sets(self):
        self.assertEqual(self.applied(CPU_OPTIONAL="B1"), ["server", "core", "B1"])

    def test_a_core_checkout_gets_the_sets_on_the_next_run(self):
        self.applied(CPU_OPTIONAL="")
        self.assertEqual(self.applied(), ["server", "core", "A1", "B1"])


if __name__ == "__main__":
    unittest.main()
