"""One backend table. The router reads ROUTER_BACKENDS. The launch scripts
read the same file through `python3 -m router.rows`: a row with a `launch`
line is a backend this machine starts. Name, port and model are written
once, in the table.
"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

BIN = Path(__file__).resolve().parent.parent / "bin"


def row(name, port, model=None, launch="qwen-mtp.sh CTX=1"):
    said = {"name": name, "url": f"http://127.0.0.1:{port}", "pref": 0,
            "prefill": True, "generate": True, "node": 0}
    if model is not None:
        said["model"] = model
    if launch is not None:
        said["launch"] = launch
    return said


class TableCase(unittest.TestCase):

    def setUp(self):
        self.room = Path(tempfile.mkdtemp(prefix="one-table-"))
        self.addCleanup(shutil.rmtree, self.room, ignore_errors=True)
        self.run_dir = self.room / "run"

    def rows(self, table=None, *args, **env):
        """What the launch scripts read. Returns (exit code, lines, stderr)."""
        said = {"PATH": os.environ["PATH"], "PYTHONPATH": str(BIN),
                "RUN": str(self.run_dir), **env}
        if table is not None:
            path = self.room / "backends.json"
            path.write_text(json.dumps(table))
            said["ROUTER_BACKENDS"] = str(path)
        done = subprocess.run([sys.executable, "-m", "router.rows", *args], env=said,
                              capture_output=True, text=True, timeout=30)
        return done.returncode, done.stdout.splitlines(), done.stderr


class TheLaunchScriptsReadTheRoutersTable(TableCase):

    def test_a_row_gives_its_name_port_launch_and_model(self):
        code, out, err = self.rows([row("a0", 8080, "alpha"), row("b0", 8081, "beta")],
                                   DEFAULT_MODEL="alpha")
        self.assertEqual(code, 0, err)
        self.assertEqual(out, [
            f"a0 8080 qwen-mtp.sh CTX=1 ALIAS=alpha SLOT_DIR={self.run_dir}/slots",
            f"b0 8081 qwen-mtp.sh CTX=1 ALIAS=beta SLOT_DIR={self.run_dir}/slots/beta"])

    def test_a_table_that_names_no_model_gives_no_alias(self):
        _, out, _ = self.rows([row("solo", 8080)])
        self.assertEqual(out, [f"solo 8080 qwen-mtp.sh CTX=1 SLOT_DIR={self.run_dir}/slots"])

    def test_a_row_with_no_launch_is_not_started_here(self):
        _, out, _ = self.rows([row("a0", 8080), row("far", 9000, launch=None)])
        self.assertEqual([line.split()[0] for line in out], ["a0"])

    def test_no_table_is_the_built_in_one(self):
        _, out, _ = self.rows()
        self.assertEqual(out, [f"solo 8080 qwen-mtp.sh SLOT_DIR={self.run_dir}/slots"])

    def test_a_launched_row_on_another_host_is_refused(self):
        far = dict(row("a0", 8080), url="http://10.0.0.2:8080")
        code, _, err = self.rows([far])
        self.assertNotEqual(code, 0)
        self.assertIn("a0", err)

    def test_a_launched_row_with_no_port_is_refused(self):
        code, _, err = self.rows([dict(row("a0", 8080), url="http://127.0.0.1")])
        self.assertNotEqual(code, 0)
        self.assertIn("port", err)

    def test_a_launch_that_says_what_the_table_says_is_refused(self):
        for word in ("ALIAS=beta", "PORT=9", "SLOT_DIR=/x"):
            code, _, err = self.rows([row("a0", 8080, "alpha", launch=f"qwen-mtp.sh {word}")])
            self.assertNotEqual(code, 0, word)
            self.assertIn(word.split("=")[0], err)

    def test_a_run_folder_with_a_space_is_refused(self):
        # A launch line is words: SLOT_DIR=/a b/slots split in two, and
        # every backend start failed on a word that is no VAR=value.
        self.run_dir = self.room / "my run"
        code, out, err = self.rows([row("a0", 8080)])
        self.assertNotEqual(code, 0)
        self.assertEqual(out, [])
        self.assertIn("RUN", err)

    def test_a_table_the_router_refuses_is_refused_here(self):
        code, out, err = self.rows([row("a0", 8080), row("a0", 8081)])
        self.assertNotEqual(code, 0)
        self.assertEqual(out, [])
        self.assertIn("twice", err)


class TheCardModel(TableCase):
    """With CARD_TURNS=1 only one model's backends start: the one the router
    loaded last, else the default."""

    TABLE = [row("a0", 8080, "alpha"), row("b0", 8081, "beta")]

    def card_model(self):
        code, out, err = self.rows(self.TABLE, "card-model", DEFAULT_MODEL="alpha")
        self.assertEqual(code, 0, err)
        return out

    def test_the_model_loaded_last(self):
        self.run_dir.mkdir()
        (self.run_dir / "card-loaded").write_text("beta\n")
        self.assertEqual(self.card_model(), ["beta"])

    def test_the_default_when_none_was_loaded(self):
        self.assertEqual(self.card_model(), ["alpha"])

    def test_the_default_when_no_row_serves_the_loaded_one(self):
        self.run_dir.mkdir()
        (self.run_dir / "card-loaded").write_text("gone\n")
        self.assertEqual(self.card_model(), ["alpha"])


class BackendRows(TableCase):
    """bin/common.sh gives the scripts the table's rows."""

    def common(self, script, **env):
        done = subprocess.run(
            ["bash", "-c", f'source "{BIN}/common.sh" && {script}'],
            env={"PATH": os.environ["PATH"], "HOME": str(self.room), "CONFIG_LOCAL": "/dev/null",
                 "RUN": str(self.run_dir), **env},
            capture_output=True, text=True, timeout=30)
        return done.returncode, done.stdout.splitlines(), done.stderr

    def test_backend_rows_are_the_tables(self):
        path = self.room / "backends.json"
        path.write_text(json.dumps([row("a0", 8080, "alpha")]))
        code, out, err = self.common("backend_rows", ROUTER_BACKENDS=str(path))
        self.assertEqual(code, 0, err)
        self.assertEqual(out, [f"a0 8080 qwen-mtp.sh CTX=1 ALIAS=alpha SLOT_DIR={self.run_dir}/slots"])

    def test_a_table_the_router_refuses_stops_the_script(self):
        path = self.room / "backends.json"
        path.write_text(json.dumps([row("a0", 8080), row("a0", 8081)]))
        code, out, err = self.common("echo went on", ROUTER_BACKENDS=str(path))
        self.assertNotEqual(code, 0)
        self.assertNotIn("went on", out)
        self.assertIn("twice", err)

    def test_a_config_that_still_sets_backends_stops_the_script(self):
        # The scripts read no BACKENDS now. A config that kept it started
        # none of its rows, and a swap waited for backends nobody started.
        config = self.room / "config.local.sh"
        config.write_text('BACKENDS="a0 8080 qwen-mtp.sh"\n')
        code, out, err = self.common("echo went on", CONFIG_LOCAL=str(config))
        self.assertNotEqual(code, 0)
        self.assertNotIn("went on", out)
        self.assertIn("BACKENDS", err)


if __name__ == "__main__":
    unittest.main()
