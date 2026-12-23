"""tools/check-build.py: what it refuses before it takes the card, and where the
results go."""
import json
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_build_fakes import ROOT, script  # noqa: E402
from test_check_build_cli import CliCase, cli  # noqa: E402

# Like the real one, it lets LD_LIBRARY_PATH win over the folder that the program names.
LDD = """#!/bin/bash
folder=${LD_LIBRARY_PATH:-$(cat "$(dirname "$1")/runpath")}
[[ $1 == *perplexity && -e $(dirname "$1")/runpath-perplexity ]] && folder=$(cat "$(dirname "$1")/runpath-perplexity")
printf '\\tlibc.so.6 => /lib/libc.so.6 (0x00007f)\\n\\tlibllama.so.1 => %s/libllama.so.1 (0x00007f)\\n' "$folder"
"""


class BeforeTheHold(CliCase):
    def refused(self, why, *more, **options):
        code, said = self.check(*more, **options)
        self.assertEqual((code, self.events()), (2, []), said)
        self.assertRegex(said, why)

    def test_what_cannot_work_is_refused(self):
        self.refused("no row nobody", models="nobody")
        self.refused("no space", out=self.root / "an out")
        self.refused("no row c", "--score-model", "c=/m.gguf")
        self.refused("/no.gguf", "--score-model", "a=/no.gguf")
        self.name_a_score_model("/gone.gguf")
        self.refused("/gone.gguf")
        self.rows("live-rows.json")
        (self.root / "new" / "llama-perplexity").unlink()
        self.refused("new/llama-perplexity")

    def name_a_score_model(self, path):
        table = self.root / "live-rows.json"
        rows = json.loads(table.read_text())
        rows["backends"][0]["score_model"] = path
        table.write_text(json.dumps(rows))

    def test_a_copied_build_that_loads_the_libraries_of_another_folder_is_refused(self):
        script(self.root / "path" / "ldd", LDD)
        path = mock.patch.dict(os.environ, {"PATH": f"{self.root}/path:{os.environ['PATH']}"})
        path.start()
        self.addCleanup(path.stop)
        first = self.root / "first"
        first.mkdir()
        (self.root / "new" / "runpath").write_text(str(first))
        self.refused(f"llama-server loads libllama.so.1 => {first}/.*--new-lib")
        self.assertEqual(self.check("--new-lib", self.root / "new")[0], 0)
        self.events_file.write_text("")
        (self.root / "new" / "runpath").write_text(f"{self.root}/new")
        (self.root / "new" / "runpath-perplexity").write_text(str(first))
        self.refused(f"llama-perplexity loads libllama.so.1 => {first}/")
        (self.root / "new" / "runpath-perplexity").unlink()
        self.assertEqual(self.check()[0], 0)

    def test_a_root_that_cannot_bring_the_live_server_back_is_refused(self):
        script(self.root / "bin" / "restart-backend.sh", "#!/bin/bash\necho 'usage: x c|d' >&2; exit 2\n")
        self.refused("restart-backend.sh.* a")

    def test_results_of_another_build_are_not_mixed(self):
        self.check()
        self.events_file.write_text("")
        with open(self.root / "new" / "llama-server", "a") as out:
            out.write("# built again\n")
        self.refused("another build")

    def test_a_path_can_be_relative(self):
        # The scripts run in ROOT, and a wrong path to them leaves the live server down.
        args = cli.options(["run", "--new", "b", "--root", ".", "--new-lib", "l", "--out", "o", "--rows", "r"])[1]
        self.assertEqual([args.new, args.root, args.new_lib, args.out, args.rows],
                         [Path.cwd() / name for name in ("b", ".", "l", "o", "r")])

    def test_the_real_restart_script_names_the_rows_that_it_can_start(self):
        for path in (self.root / "bin").iterdir():
            path.unlink()
        (self.root / "bin").rmdir()
        (self.root / "bin").symlink_to(ROOT / "bin")
        table = [{"name": name, "url": "http://127.0.0.1:1", "pref": 0, "node": 0, "prefill": True, "generate": True,
                  "launch": "qwen-mtp.sh"} for name in ("a", "b")]
        (self.root / "table.json").write_text(json.dumps(table))
        (self.root / "config.local.sh").write_text(f"export ROUTER_BACKENDS={self.root}/table.json\n")
        cli.check_way_back(self.root, ["a", "b"])
        with self.assertRaisesRegex(cli.Refused, "cannot start the row c"):
            cli.check_way_back(self.root, ["a", "c"])

    def test_the_default_folder_goes_with_the_build(self):
        folders = [cli.default_out(self.root, {"files": files}) for files in ([1], [1], [2])]
        self.assertEqual(folders[0], folders[1])
        self.assertNotEqual(folders[0], folders[2])
        self.assertEqual(folders[0].parent, self.root / "run" / "check-build")

    def test_the_live_checkout_is_the_main_one_also_from_a_worktree(self):
        root = cli.main_checkout()
        self.assertTrue((root / ".git").is_dir(), root)


if __name__ == "__main__":
    unittest.main()
