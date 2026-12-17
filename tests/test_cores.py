"""bin/cores.sh: how many threads a backend gets by default.

Each test runs cores_on_node on a PATH of its own, with lscpu, uname, sysctl
and nproc as stubs, so a Linux machine takes the macOS branches and the other
way round.
"""
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_card_scripts import tools_only

BIN = Path(__file__).resolve().parent.parent / "bin"

# lscpu -p=Core,Node: two cores on node 0 (one of them with a sibling thread)
# and two on node 1.
LSCPU = ("printf '# comment\\n0,0\\n1,0\\n1,0\\n2,1\\n3,1\\n'")


class CoresOnNode(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="cores-")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        self.asked = Path(self.tmp) / "asked"

    def cores(self, node="0", **stubs):
        """What cores_on_node answers with `stubs` (name -> script) on the PATH."""
        # Every stub logs its name, so a test can say which ones were asked.
        stubs = {name: f'echo {name} >> "{self.asked}"; {body}' for name, body in stubs.items()}
        path = tools_only(self.tmp, **stubs)
        done = subprocess.run([shutil.which("bash"), "-c", f'source "{BIN}/cores.sh"; cores_on_node {node}'],
                              env={"PATH": path}, capture_output=True, text=True, timeout=30)
        return done.stdout.strip(), (self.asked.read_text().split() if self.asked.exists() else [])

    def test_lscpu_counts_the_physical_cores_of_the_node(self):
        out, asked = self.cores("0", lscpu=LSCPU, uname="echo Linux", nproc="echo 99",
                                sysctl="echo 77")
        self.assertEqual(out, "2")
        self.assertEqual(asked, ["lscpu"])

    def test_lscpu_counts_a_list_of_nodes(self):
        out, _ = self.cores("0,1", lscpu=LSCPU, uname="echo Linux", nproc="echo 99")
        self.assertEqual(out, "4")

    def test_a_machine_with_lscpu_never_asks_sysctl(self):
        out, asked = self.cores("0", lscpu=LSCPU, uname="echo Darwin", sysctl="echo 77")
        self.assertEqual(out, "2")
        self.assertNotIn("sysctl", asked)

    def test_linux_without_lscpu_asks_nproc_and_never_sysctl(self):
        out, asked = self.cores(uname="echo Linux", nproc="echo 12", sysctl="echo 77")
        self.assertEqual(out, "12")
        self.assertNotIn("sysctl", asked)

    def test_a_mac_counts_its_performance_cores(self):
        out, asked = self.cores(uname="echo Darwin", nproc="exit 127", sysctl=(
            'case $2 in hw.perflevel0.physicalcpu) echo 4;; hw.physicalcpu) echo 8;; *) exit 1;; esac'))
        self.assertEqual(out, "4")
        self.assertNotIn("nproc", asked)

    def test_a_mac_without_performance_levels_counts_its_physical_cores(self):
        out, _ = self.cores(uname="echo Darwin", nproc="exit 127", sysctl=(
            'case $2 in hw.physicalcpu) echo 8;; *) exit 1;; esac'))
        self.assertEqual(out, "8")

    def test_a_mac_that_sysctl_cannot_count_falls_back_to_nproc(self):
        out, _ = self.cores(uname="echo Darwin", nproc="echo 10", sysctl="exit 1")
        self.assertEqual(out, "10")


if __name__ == "__main__":
    unittest.main()
