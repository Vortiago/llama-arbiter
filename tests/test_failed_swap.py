"""A failed swap ends with the old model serving (bin/swap-model.sh).

The router runs `swap-model.sh old new`, and on a failure `swap-model.sh new
old`. Each runs here as a process of its own, under its own set -euo
pipefail: a function called in a test condition runs with set -e off, and
passes where the script ends. The real common.sh reads a table of fake
backends. No model loads.
"""
import json
import os
import subprocess
import tempfile
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ports import free_ports  # noqa: E402
import test_card_scripts  # noqa: E402
from test_card_scripts import alive, fake_backend, fake_root, root_env  # noqa: E402
from test_end_to_end import wait_for  # noqa: E402
from test_keep_on_swap import FAKE_CURL  # noqa: E402
from test_one_table import row  # noqa: E402

BIN = Path(__file__).resolve().parent.parent / "bin"

# /health on DOWN_PORT never answers: a backend there dies before it is up.
CURL = FAKE_CURL.replace("#!/bin/bash\n", "#!/bin/bash\n"
                         'for a; do [[ $a == *:${DOWN_PORT:-none}/health ]] && exit 7; done\n', 1)


class FailedSwap(unittest.TestCase):

    def setUp(self):
        self.root = fake_root(self)
        self.run_dir = self.root / "run"
        (self.root / "fake" / "curl").write_text(CURL)
        for name in ("common.sh", "run-lib.sh", "bash4.sh", "cores.sh"):
            (self.root / "bin" / name).symlink_to(BIN / name)

    def table(self, *rows):
        path = self.root / "backends.json"
        path.write_text(json.dumps(list(rows)))
        return str(path)

    def swap(self, old, new, table, **env):
        return subprocess.run(
            ["bash", str(BIN / "swap-model.sh"), old, new],
            env=root_env(self.root, ROUTER_BACKENDS=table, DEFAULT_MODEL="alpha",
                         PYTHONPATH=str(BIN), CONFIG_LOCAL=str(self.root / "no-config.sh"),
                         **env),
            capture_output=True, text=True, timeout=120)

    def pid(self, name):
        return int((self.run_dir / f"{name}.pid").read_text())

    def test_the_old_model_serves_again_after_the_new_one_dies_at_its_start(self):
        """The new model's launch refused to start at its memory check. The
        swap back stopped at the dead backend's free port, and started
        nothing: no model served."""
        pid, port = test_card_scripts.StopBackend.listener(self, "llama-server")
        (self.run_dir / "a0.pid").write_text(f"{pid}\n")
        (self.run_dir / "a0.port").write_text(f"{port}\n")
        down = free_ports(1)
        table = self.table(row("a0", port, "alpha", "lives.sh"),
                           row("b0", down, "beta", "dies.sh"))
        there = self.swap("alpha", "beta", table, DOWN_PORT=str(down))
        self.assertNotEqual(there.returncode, 0, there.stdout)
        self.assertTrue(wait_for(lambda: not alive(pid)))
        back = self.swap("beta", "alpha", table, DOWN_PORT=str(down))
        self.assertEqual(back.returncode, 0, back.stdout + back.stderr)
        self.assertTrue(alive(self.pid("a0")))
        self.assertFalse((self.run_dir / "b0.pid").exists())
        self.assertFalse((self.run_dir / "b0.port").exists())

    def test_a_kept_row_whose_take_fails_starts_again(self):
        """The take fails, the backend stops, and a full start follows, with
        nothing on the stopped backend's port."""
        port = free_ports(2)
        a0 = fake_backend(self)
        (self.run_dir / "a0.pid").write_text(f"{a0}\n")
        b0 = fake_backend(self)
        (self.run_dir / "b0.pid").write_text(f"{b0}\n")
        (self.run_dir / "b0.port").write_text(f"{port + 1}\n")
        (self.run_dir / "b0.released").write_text("100 beta\n")
        table = self.table(row("a0", port, "alpha", "lives.sh"),
                           row("b0", port + 1, "beta", "lives.sh KEEP=1"))
        done = self.swap("alpha", "beta", table, TAKE_CODE="500")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertTrue(wait_for(lambda: not alive(b0)))
        self.assertNotEqual(self.pid("b0"), b0)
        self.assertTrue(alive(self.pid("b0")))

    def test_a_kept_row_whose_release_fails_stops(self):
        """The release fails and the backend stops, with nothing on its port.
        The new model then starts."""
        port = free_ports(2)
        a0 = fake_backend(self)
        (self.run_dir / "a0.pid").write_text(f"{a0}\n")
        (self.run_dir / "a0.port").write_text(f"{port}\n")
        table = self.table(row("a0", port, "alpha", "lives.sh KEEP=1"),
                           row("b0", port + 1, "beta", "lives.sh"))
        done = self.swap("alpha", "beta", table, RELEASE_CODE="500")
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertTrue(wait_for(lambda: not alive(a0)))
        self.assertTrue(alive(self.pid("b0")))

    @unittest.skipUnless(os.path.isdir("/dev/shm") and os.geteuid() != 0,
                         "needs a tmpfs at /dev/shm, and a user rm can be refused")
    def test_a_ram_copy_that_will_not_go_does_not_stop_the_swap(self):
        ram = Path(tempfile.mkdtemp(prefix="ram-copies-", dir="/dev/shm"))
        locked = ram / "locked"
        locked.mkdir()
        (locked / "shard.gguf").write_text("w")
        locked.chmod(0o500)
        self.addCleanup(subprocess.run, ["rm", "-rf", str(ram)])
        self.addCleanup(locked.chmod, 0o700)
        port = free_ports(2)
        a0 = fake_backend(self)
        (self.run_dir / "a0.pid").write_text(f"{a0}\n")
        (self.run_dir / "a0.ram").write_text(f"{ram}\n")
        table = self.table(row("a0", port, "alpha", "lives.sh"),
                           row("b0", port + 1, "beta", "lives.sh"))
        done = self.swap("alpha", "beta", table)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertTrue(alive(self.pid("b0")))


if __name__ == "__main__":
    unittest.main()
