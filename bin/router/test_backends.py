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

    @staticmethod
    def row(name, prefill=True, generate=True, pref=0):
        return {"name": name, "url": f"http://{name}", "pref": pref,
                "prefill": prefill, "generate": generate, "node": 0}

    def test_a_good_table_loads(self):
        code, said = self.loading([self.row("solo")])
        self.assertEqual(code, 0, said)

    def test_a_row_needs_no_role(self):
        """Every backend reads and answers its own turns."""
        code, said = self.loading([{"name": "solo", "url": "http://solo",
                                    "node": 0}])
        self.assertEqual(code, 0, said)

    def test_the_old_role_keys_are_ignored(self):
        """A table written for turns that moved still loads."""
        code, said = self.loading([
            {"name": "a", "url": "http://a", "node": 0, "pref": 1,
             "prefill": False, "generate": [router.SYSTEMONE]},
            {"name": "b", "url": "http://b", "node": 0, "reads": False}])
        self.assertEqual(code, 0, said)

    def test_an_instance_that_can_do_neither_is_refused(self):
        code, said = self.loading([self.row("solo", prefill=False,
                                            generate=False)])
        self.assertNotEqual(code, 0)
        self.assertIn("neither prefills nor generates", said)

    def test_a_table_with_nothing_to_prefill_on_is_refused(self):
        """Every request starts with a prompt to read."""
        code, said = self.loading([self.row("gen", prefill=False)])
        self.assertNotEqual(code, 0)
        self.assertIn("can prefill", said)

    def test_a_table_where_every_reader_names_its_paths_is_refused(self):
        """A chat turn would find no backend to read it."""
        code, said = self.loading([self.row("gpu", prefill=["/v1/systemone"])])
        self.assertNotEqual(code, 0)
        self.assertIn("reads every path", said)

    def test_a_reader_for_some_paths_beside_one_for_all_loads(self):
        code, said = self.loading([self.row("gpu", prefill=["/v1/systemone"]),
                                   self.row("cpu", pref=1)])
        self.assertEqual(code, 0, said)

    def test_a_table_with_nothing_to_generate_on_is_refused(self):
        code, said = self.loading([self.row("pre", generate=False)])
        self.assertNotEqual(code, 0)
        self.assertIn("can generate", said)

    def test_an_empty_generate_list_is_refused(self):
        code, said = self.loading([self.row("solo", generate=[])])
        self.assertNotEqual(code, 0)
        self.assertIn("can generate", said)

    def test_a_path_some_backend_reads_and_none_generates_is_refused(self):
        """A `generate` list passes only when some backend answers every path
        some backend reads. Here both read every path; /v1/messages is
        answered by neither."""
        code, said = self.loading(
            [self.row("gpu", generate=[router.SYSTEMONE]),
             self.row("cpu", pref=1, generate=["/v1/chat/completions"])])
        self.assertNotEqual(code, 0)
        self.assertIn("generates every path", said)

    def test_the_handoff_off_refuses_a_generate_list(self):
        """With no handoff a turn answers where it read, so every backend
        must generate every path, not just name a few."""
        code, said = self.loading(
            [self.row("gpu", prefill=False),
             self.row("cpu", pref=1, generate=[router.SYSTEMONE])],
            HANDOFF="0")
        self.assertNotEqual(code, 0)
        self.assertIn("handoff is off", said)

    def test_a_generate_list_passes_with_the_handoff_on(self):
        """The same table loads when a turn may move to the one generator
        that answers every path."""
        code, said = self.loading(
            [self.row("gpu", prefill=False),
             self.row("cpu", pref=1, generate=[router.SYSTEMONE])])
        self.assertEqual(code, 0, said)

    def test_an_old_table_is_told_what_the_fields_became(self):
        """`reads` was one flag where there are now two, and a plain missing
        field message would not say which way round they go."""
        code, said = self.loading([{"name": "gpu", "url": "http://gpu",
                                    "pref": 0, "reads": False, "node": 0}])
        self.assertNotEqual(code, 0)
        self.assertIn("prefill: false, generate: true", said)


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
