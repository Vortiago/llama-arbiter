"""The backend table, and the names it gives."""
import json
import shutil
import tempfile
import unittest
from pathlib import Path

import router


class TheBackendTableIsCheckedAtStartup(unittest.TestCase):
    """A table that cannot serve is refused before the port opens.

    read_backend_table is where the check lives, and build() calls it before
    anything listens. So a misconfiguration is a message at startup rather
    than a turn that fails much later on a machine nobody is watching.

    This used to run in a subprocess, because the check was work done at
    import and there was no other way to reach it. It is a function now."""

    def loading(self, table, **env):
        """Read this table the way the router does. Returns (code, output)."""
        room = Path(tempfile.mkdtemp(prefix="router-table-"))
        self.addCleanup(shutil.rmtree, room, ignore_errors=True)
        path = room / "backends.json"
        path.write_text(json.dumps(table))
        try:
            router.read_backend_table(
                {"ROUTER_BACKENDS": str(path), **env})
        except SystemExit as stop:
            return 1, str(stop)
        return 0, ""

    def test_a_row_is_a_name_and_a_url(self):
        """Every backend reads and answers its own turns. The launch
        script knows the NUMA nodes it runs on."""
        code, said = self.loading([{"name": "solo", "url": "http://solo"}])
        self.assertEqual(code, 0, said)

    def test_the_old_keys_are_ignored(self):
        """A table written for turns that moved, or with a node, still
        loads."""
        code, said = self.loading([
            {"name": "a", "url": "http://a", "node": 0, "pref": 1,
             "prefill": False, "generate": [router.SYSTEMONE]},
            {"name": "b", "url": "http://b", "node": 1, "reads": False}])
        self.assertEqual(code, 0, said)

    def test_a_row_without_a_url_is_refused(self):
        code, said = self.loading([{"name": "solo"}])
        self.assertNotEqual(code, 0)
        self.assertIn("has no url", said)


class NamedByPlace(unittest.TestCase):
    """A name says the type, the socket, and which instance on that socket.

    Sorting on the socket and the instance puts everything on one socket
    together, whatever type it is."""

    def key(self, name):
        return router.by_place(name)

    def test_one_socket_comes_before_the_other(self):
        self.assertLess(self.key("cpu0_0"), self.key("cpu1_0"))

    def test_the_gpu_sits_with_the_cpus_on_its_own_socket(self):
        order = sorted(["cpu1_0", "gpu0_0", "cpu1_1", "cpu0_0"], key=self.key)
        self.assertEqual(order, ["cpu0_0", "gpu0_0", "cpu1_0", "cpu1_1"])

    def test_instances_on_a_socket_keep_their_order(self):
        self.assertLess(self.key("cpu1_0"), self.key("cpu1_1"))

    def test_a_name_without_a_place_sorts_last(self):
        self.assertGreater(self.key("something"), self.key("cpu1_1"))


class TheEngineIsNamedByTheLaunchScript(unittest.TestCase):
    """A launch script whose name starts with `arbiter` starts arbiter-engine.
    Every other script, and a row with no launch, runs llama.cpp."""

    def test_an_arbiter_script_runs_arbiter_engine(self):
        be = {"launch": "arbiter-nano.sh SERVER_ARBITER=arbiter CTX=1000"}
        self.assertEqual(router.engine(be), "arbiter-engine")

    def test_a_llama_server_script_runs_llama_cpp(self):
        self.assertEqual(router.engine({"launch": "qwen-mtp.sh DRAFT_N_MAX=3"}),
                         "llama.cpp")

    def test_a_row_with_no_launch_runs_llama_cpp(self):
        self.assertEqual(router.engine({}), "llama.cpp")
        self.assertEqual(router.engine({"launch": None}), "llama.cpp")
        self.assertEqual(router.engine({"launch": ""}), "llama.cpp")
