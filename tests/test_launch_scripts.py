"""The command lines bin/cpu-generate.sh and bin/cpu-prefill.sh build from a row.

Each test runs a script with a fake llama-server that prints its niceness and
its arguments, so no model loads and no server starts.
"""
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

BIN = Path(__file__).resolve().parent.parent / "bin"

FAKE_SERVER = '#!/bin/sh\necho "nice=$(nice) $*"\n'


def niceness_after(increment):
    """What `nice -n increment` gives under this test's own niceness: the suite may run under nice."""
    return f"nice={min(os.nice(0) + increment, 19)} "


def launch(script, **row):
    """Run a launch script with a row's variables. Return the exit code, stdout and stderr."""
    with tempfile.TemporaryDirectory() as tmp:
        server = Path(tmp) / "llama-server"
        server.write_text(FAKE_SERVER)
        server.chmod(0o755)
        # An empty config, so the machine's config.local.sh cannot override the row.
        config = Path(tmp) / "config.local.sh"
        config.write_text("")
        env = {"PATH": os.environ["PATH"], "HOME": tmp, "RUN": tmp, "CONFIG_LOCAL": str(config),
               "SERVER_MTP": str(server),
               "MODEL_Q8": str(server), "DRAFT": "draft.gguf", "NUMA_MODE": "off", "PRIME": "0",
               "VISION": "0", "PORT": "8282", "THREADS": "12", **row}
        done = subprocess.run(["bash", str(BIN / script)], env=env, capture_output=True,
                              text=True, timeout=30)
        return done.returncode, done.stdout, done.stderr


def flags_of(stdout):
    return stdout.split()


class Generator(unittest.TestCase):
    def test_a_row_without_the_new_variables_pins_nothing_new(self):
        code, out, _ = launch("cpu-generate.sh", CPUSET="0-31", SLOTS="2")
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith(niceness_after(0)))
        self.assertIn("--cpu-range 0-31 --cpu-strict 0 --batch-size", out)
        self.assertNotIn("--cpu-range-batch", out)
        self.assertNotIn("--prio", out)

    def test_strict_nice_and_pin_batch_pin_both_pools(self):
        code, out, _ = launch("cpu-generate.sh", CPUSET="0-11", STRICT="1", NICE="10",
                              PIN_BATCH="1", SLOTS="1")
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith(niceness_after(10)))
        self.assertIn("--cpu-range 0-11 --cpu-strict 1 --cpu-range-batch 0-11"
                      " --cpu-strict-batch 1", out)

    def test_strict_without_a_cpuset_is_refused(self):
        code, _, err = launch("cpu-generate.sh", STRICT="1", SLOTS="1")
        self.assertNotEqual(code, 0)
        self.assertIn("STRICT=1 needs CPUSET", err)

    def test_a_nice_that_is_not_a_number_is_refused(self):
        code, _, err = launch("cpu-generate.sh", CPUSET="0-31", NICE="ten")
        self.assertNotEqual(code, 0)
        self.assertIn("NICE must be a whole number, got 'ten'", err)


class Reader(unittest.TestCase):
    def test_a_row_without_the_new_variables_pins_nothing_new(self):
        code, out, _ = launch("cpu-prefill.sh", CPUSET="0-31", THREADS="32")
        self.assertEqual(code, 0)
        self.assertIn("--cpu-range 0-31 --cpu-strict 1 --batch-size", out)
        self.assertNotIn("--cpu-range-batch", out)

    def test_a_reader_on_its_cores_and_every_sibling_takes_one_range(self):
        code, out, _ = launch("cpu-prefill.sh", CPUSET="24-63", THREADS="32", NICE="10",
                              PIN_BATCH="1")
        self.assertEqual(code, 0)
        self.assertIn("--threads 32 ", out)
        self.assertIn("--cpu-range 24-63 --cpu-strict 1 --cpu-range-batch 24-63"
                      " --cpu-strict-batch 1", out)

    def test_pin_batch_pins_the_batch_pool_strictly(self):
        code, out, _ = launch("cpu-prefill.sh", CPUSET="24-31", THREADS="8", NICE="10",
                              PIN_BATCH="1")
        self.assertEqual(code, 0)
        self.assertTrue(out.startswith(niceness_after(10)))
        self.assertIn("--cpu-range 24-31 --cpu-strict 1 --cpu-range-batch 24-31"
                      " --cpu-strict-batch 1", out)


if __name__ == "__main__":
    unittest.main()
