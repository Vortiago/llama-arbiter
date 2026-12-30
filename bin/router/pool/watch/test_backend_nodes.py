"""The NUMA nodes a backend runs on, read from its process. The launch binds
it to its NODE and writes its pid, so the table needs no node."""
import shutil
import tempfile
import unittest
from pathlib import Path

from router.pool.watch.backend_nodes import backend_nodes

NODES = [{"id": 0, "cpus": {0, 1, 4, 5}}, {"id": 1, "cpus": {2, 3, 6, 7}}]


class TheNodesOfABackend(unittest.TestCase):

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="backend-nodes-"))
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.pid_file = self.root / "a0.pid"

    def process(self, allowed, pid=4242):
        self.pid_file.write_text(f"{pid}\n")
        (self.root / str(pid)).mkdir()
        (self.root / str(pid) / "status").write_text(
            f"Name:\tllama-server\nCpus_allowed:\tff\n"
            f"Cpus_allowed_list:\t{allowed}\nMems_allowed_list:\t0-1\n")

    def nodes(self):
        return backend_nodes(self.pid_file, NODES, proc=self.root)

    def test_a_backend_bound_to_one_node(self):
        self.process("2-3,6-7")
        self.assertEqual(self.nodes(), [1])

    def test_a_backend_on_both_nodes(self):
        self.process("0-7")
        self.assertEqual(self.nodes(), [0, 1])

    def test_a_backend_with_no_pid_file_runs_somewhere_else(self):
        self.assertIsNone(self.nodes())

    def test_a_process_that_is_gone_says_nothing(self):
        self.pid_file.write_text("4242\n")
        self.assertIsNone(self.nodes())

    def test_a_pid_file_that_is_not_a_number_says_nothing(self):
        self.pid_file.write_text("soon\n")
        self.assertIsNone(self.nodes())

    def test_a_machine_without_numa_nodes_says_nothing(self):
        self.process("0-7")
        self.assertIsNone(backend_nodes(self.pid_file, [], proc=self.root))


if __name__ == "__main__":
    unittest.main()
