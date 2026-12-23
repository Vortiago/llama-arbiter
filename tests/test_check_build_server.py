"""tools/check_build/server.py: a test server from a row of the table.

The root is a temporary folder with a fake launch script, and the server is a
small HTTP server on a free port. One class runs the real launch script.
"""
import json
import os
import shutil
import sys
import tempfile
import time
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_build_fakes import FAKE_SERVER, ROOT, alive, env_of, fake_root, free_ports, script, server  # noqa: E402


def server_that_dies_in_the_warm_up():
    return FAKE_SERVER.replace('if how == "cold":', 'if "completion" in self.path:\n            '
                               'print("failed to allocate", flush=True); os._exit(1)\n        if how == "cold":')


@unittest.skipUnless(sys.platform == "linux", "reads /proc")
class Server(unittest.TestCase):
    def setUp(self):
        self.root = fake_root(self)
        self.port = free_ports(1)
        self.slots = self.root / "out" / "slots"

    def server(self, launch="launch.sh SERVER_MTP=/live/llama-server CTX=1 TEMP=0.5", limit=20,
               look=lambda: None, **extra):
        row = {"name": "a", "model": "alpha", "url": "http://127.0.0.1:1", "launch": launch}
        return server.TestServer(row, self.root / "new" / "llama-server", self.port, self.slots,
                                 extra, self.root, limit=limit, look=look)

    def test_it_runs_the_rows_script_with_its_own_server_port_and_slot_folder(self):
        with self.server(CTX="2") as s:
            self.assertEqual(s.url, f"http://127.0.0.1:{self.port}")
            self.assertEqual(urllib.request.urlopen(s.url + "/health").status, 200)
            env, pid = env_of(s.pid), s.pid
        want = {"SERVER_MTP": str(self.root / "new" / "llama-server"), "PORT": str(self.port),
                "SLOT_DIR": str(self.slots), "ALIAS": "alpha", "TEMP": "0.5", "CTX": "2"}
        self.assertEqual({k: env.get(k) for k in want}, want)
        last = dict(w.split("=", 1) for w in env["BACKEND_ROW"].split())
        self.assertEqual(last, want)
        self.assertFalse(alive(pid))

    def test_a_variable_of_the_shell_does_not_reach_the_server(self):
        os.environ["PRIME"] = "0"
        self.addCleanup(os.environ.pop, "PRIME")
        with self.server() as s:
            self.assertNotIn("PRIME", env_of(s.pid))

    def test_a_server_that_dies_is_reported_with_the_first_error_of_its_log(self):
        with self.assertRaises(server.ServerFailed) as caught:
            with self.server(FAKE="dies"):
                self.fail("the block ran")
        self.assertIn("failed to allocate 9000 MiB", str(caught.exception))

    def test_a_script_that_stops_without_an_error_line_is_reported_with_its_last_line(self):
        script(self.root / "bin" / "launch.sh", "#!/bin/bash\necho one\necho 'no model at /x'\nexit 1\n")
        with self.assertRaisesRegex(server.ServerFailed, "no model at /x"):
            self.server().__enter__()

    def test_a_server_that_never_comes_up_is_stopped(self):
        s = self.server(FAKE="hangs", limit=1)
        with self.assertRaisesRegex(server.ServerFailed, "within 1 s"):
            s.__enter__()
        self.assertFalse(alive(s.pid))

    def test_a_client_ends_a_start_that_hangs_and_a_warm_up_that_hangs(self):
        class Client(Exception):
            pass

        for launch, begun in (("launch.sh FAKE=hangs", "pin_pending"),
                              ("launch.sh FAKE=cold LLAMA_MOE_SPLIT=32", "POST /completion")):
            def look():
                if s.log.exists() and begun in s.log.read_text():
                    raise Client
            began, s = time.monotonic(), self.server(launch, look=look)
            with self.subTest(launch), mock.patch.object(server, "LOOK_EVERY", 0.05):
                with self.assertRaises(Client):
                    s.__enter__()
                self.assertFalse(alive(s.pid))
                self.assertLess(time.monotonic() - began, 10)
            s.log.unlink()

    def test_a_server_does_not_start_when_a_client_waits(self):
        s = self.server(look=mock.Mock(side_effect=InterruptedError))
        with self.assertRaises(InterruptedError):
            s.__enter__()
        self.assertIsNone(s.pid)

    def test_a_server_that_dies_in_the_warm_up_is_reported(self):
        with self.assertRaisesRegex(server.ServerFailed, "failed to allocate"):
            script(self.root / "new" / "llama-server", server_that_dies_in_the_warm_up())
            self.server("launch.sh LLAMA_MOE_SPLIT=32").__enter__()

    def test_a_server_that_dies_in_the_block_is_the_reason_that_is_reported(self):
        with self.assertRaisesRegex(server.ServerFailed, "ended by itself") as caught:
            with self.server() as s:
                os.kill(s.pid, 9)
                s.proc.wait()
                raise ConnectionRefusedError("no answer")
        self.assertIsInstance(caught.exception.__cause__, ConnectionRefusedError)

    def test_an_exception_of_the_block_stops_the_server_and_goes_on(self):
        with self.assertRaisesRegex(ValueError, "mine"):
            with self.server() as s:
                raise ValueError("mine")
        self.assertFalse(alive(s.pid))

    def test_another_server_on_the_port_is_not_tested_in_its_place(self):
        with self.server():
            with self.assertRaisesRegex(server.ServerFailed, f"port {self.port}"):
                self.server().__enter__()

    def test_the_port_can_be_used_again_at_once(self):
        for _ in range(2):
            with self.server() as s:
                urllib.request.urlopen(s.url + "/health").read()

    def test_the_slot_folder_goes_only_when_the_server_made_it(self):
        with self.server():
            self.assertTrue(self.slots.is_dir())
        self.assertFalse(self.slots.exists())
        self.slots.mkdir()
        with self.server():
            pass
        self.assertTrue(self.slots.is_dir())

    def test_a_value_with_a_space_is_refused(self):
        with self.assertRaises(ValueError):
            self.server(X="a b")

    def test_the_experts_are_warmed_as_at_a_start_of_the_live_server(self):
        for row, posts in (("launch.sh LLAMA_MOE_SPLIT=32", 2), ("launch.sh LLAMA_MOE_SPLIT=0", 0),
                           ("launch.sh", 0)):
            with self.server(row) as s:
                self.assertEqual(s.log.read_text().count("POST"), posts, row)

    @unittest.skipUnless(os.path.isdir("/dev/shm"), "needs a tmpfs")
    def test_a_mirror_copy_that_only_this_server_uses_goes_with_it(self):
        shm = Path(tempfile.mkdtemp(prefix="check-build-", dir="/dev/shm"))
        self.addCleanup(shutil.rmtree, shm, ignore_errors=True)
        (shm / "live").mkdir()
        with self.server(f"launch.sh LLAMA_NUMA_MIRROR=1:/m/={shm}/live/,1:/n/={shm}/mine/"):
            (shm / "mine").mkdir()
        self.assertEqual([p.name for p in shm.iterdir()], ["live"])

    def test_a_server_that_does_not_end_is_killed(self):
        with self.server(FAKE="deaf") as s:
            pid = s.pid
            server.stop_process(pid, 0.3)
            self.assertFalse(alive(pid))
            s.proc.wait()
            s.proc = None


@unittest.skipUnless(sys.platform == "linux", "reads /proc")
class TheRealLaunchScript(unittest.TestCase):
    def test_the_row_and_the_test_win_over_the_config_of_the_machine(self):
        root = fake_root(self)
        shutil.rmtree(root / "bin")
        (root / "bin").symlink_to(ROOT / "bin")
        fake = root / "new" / "llama-server"
        (root / "table.json").write_text(json.dumps([
            {"name": "a", "url": "http://127.0.0.1:1", "pref": 0, "node": 0, "prefill": True, "generate": True}]))
        (root / "config.local.sh").write_text(
            f"export ROUTER_BACKENDS={root}/table.json SERVER_MTP=/live/llama-server CTX=9 PORT=1 "
            f"PRIME=0 NUMA_MODE=off SLOT_DIR=/live/slots\n")
        port = free_ports(1)
        row = {"name": "a", "model": "alpha", "url": "http://127.0.0.1:1",
               "launch": f"qwen-mtp.sh MODEL={fake} DRAFT_TYPE=none CTX=4096 VISION=0"}
        with server.TestServer(row, fake, port, root / "slots", {}, root, limit=30) as s:
            args = Path(f"/proc/{s.pid}/cmdline").read_text().split("\0")
        value = {flag: args[args.index(flag) + 1] for flag in ("--port", "--ctx-size", "--alias", "--slot-save-path")}
        self.assertEqual(value, {"--port": str(port), "--ctx-size": "4096", "--alias": "alpha",
                                 "--slot-save-path": f"{root}/slots/"})


if __name__ == "__main__":
    unittest.main()
