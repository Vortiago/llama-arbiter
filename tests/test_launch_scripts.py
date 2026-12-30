"""The command lines bin/cpu-generate.sh and bin/cpu-prefill.sh build from a row.

Each test runs a script with a fake llama-server that prints its niceness and
its arguments, so no model loads and no server starts.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

BIN = Path(__file__).resolve().parent.parent / "bin"
sys.path.insert(0, str(BIN))
from router.store.backendlog import read_config  # noqa: E402

# `nice` with no argument prints the niceness on Linux and nothing on macOS: ask ps then.
FAKE_SERVER = ('#!/bin/sh\nn=$(nice 2>/dev/null); [ -n "$n" ] || n=$(ps -o ni= -p $$ | tr -d " ")\n'
               'echo "nice=$n $* kv_rows_disable=${LLAMA_KV_ROWS_DISABLE-unset}"'
               ' "moe_ahead=${GGML_MOE_AHEAD-unset}"\n')


def niceness_after(increment):
    """What `nice -n increment` gives under this test's own niceness: the suite may run under nice."""
    return f"nice={min(os.nice(0) + increment, 19)} "


def launch(script, config="", shell=None, **row):
    """Run a launch script with a row's variables, as start_backend hands them
    over, `config` as the machine's config.local.sh, and `shell` as what the
    caller's shell exports. A `shell` value of None leaves that name out of
    the environment. Return the exit code, stdout and stderr."""
    row.setdefault("BACKEND_ROW", " ".join(f"{name}={value}"
                                           for name, value in row.items()))
    with tempfile.TemporaryDirectory() as tmp:
        server = Path(tmp) / "llama-server"
        server.write_text(FAKE_SERVER)
        server.chmod(0o755)
        # Not the machine's config.local.sh, so nothing there can override the row.
        config_file = Path(tmp) / "config.local.sh"
        config_file.write_text(config)
        env = {"PATH": os.environ["PATH"], "HOME": tmp, "RUN": tmp,
               "CONFIG_LOCAL": str(config_file),
               "SERVER_MTP": str(server), "SERVER_ARBITER": str(server),
               "MODEL_Q8": str(server), "MODEL2_Q8": str(server), "DRAFT": "draft.gguf", "NUMA_MODE": "off", "PRIME": "0",
               "VISION": "0", "PORT": "8282", "THREADS": "12", **(shell or {}),
               **row}
        env = {name: value for name, value in env.items() if value is not None}
        done = subprocess.run(["bash", str(BIN / script)], env=env, capture_output=True,
                              text=True, timeout=30)
        return done.returncode, done.stdout, done.stderr


def flags_of(stdout):
    return stdout.split()


def old_bash():
    """A bash older than 4 that this machine has: macOS's own /bin/bash is 3.2."""
    for path in ("/bin/bash", "/usr/bin/bash"):
        if Path(path).exists():
            major = subprocess.run([path, "-c", "echo ${BASH_VERSINFO[0]}"],
                                   capture_output=True, text=True).stdout.strip()
            if major.isdigit() and int(major) < 4:
                return path
    return None


class NeedsBash4(unittest.TestCase):
    """The scripts use declare -A and mapfile. Under bash 3.2, which macOS
    ships, they failed a few lines in with `declare: -A: invalid option`."""

    def test_bash_4_goes_on_without_a_word(self):
        done = subprocess.run([shutil.which("bash"), "-c", f'source "{BIN}/bash4.sh"; echo went on'],
                              capture_output=True, text=True, timeout=30)
        self.assertEqual((done.returncode, done.stdout.strip(), done.stderr), (0, "went on", ""))

    @unittest.skipUnless(old_bash(), "needs a bash older than 4, such as macOS's /bin/bash")
    def test_an_older_bash_is_told_why_it_stops(self):
        root = BIN.parent
        # A RUN of its own: a guard that failed would start a router and write in run/.
        with tempfile.TemporaryDirectory() as tmp:
            for script in ("stop-all.sh", "start-all.sh", "restart-all.sh", "bin/qwen-mtp.sh",
                           "tools/get-llama.sh"):
                with self.subTest(script=script):
                    done = subprocess.run([old_bash(), str(root / script)], capture_output=True,
                                          text=True, timeout=30,
                                          env={"PATH": os.environ["PATH"], "HOME": tmp, "RUN": tmp,
                                               "CONFIG_LOCAL": "/dev/null"})
                    self.assertEqual(done.returncode, 1)
                    self.assertIn("needs bash 4 or newer", done.stderr)
                    self.assertNotIn("invalid option", done.stderr)


def system_named(tmp, name):
    """A PATH in front of this machine's own, where `uname` answers `name`."""
    stubs = Path(tmp) / "uname-stub"
    stubs.mkdir()
    (stubs / "uname").write_text(f"#!/bin/sh\necho {name}\n")
    # A numactl that says when it is asked, so a test can tell it was not.
    (stubs / "numactl").write_text('#!/bin/sh\necho "$@" >> "$0.log"\n')
    for stub in ("uname", "numactl"):
        (stubs / stub).chmod(0o755)
    return f"{stubs}:{os.environ['PATH']}"


class OnMacOS(unittest.TestCase):
    """A Mac has one memory and no numactl. There the NUMA work starts off:
    NUMA_MODE=off, no PRIME. Elsewhere nothing is set, and
    every default is the one it was."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="on-mac-")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def settings(self, system, config=""):
        """NUMA_MODE and PRIME after common.sh has run."""
        config_file = Path(self.tmp) / "config.local.sh"
        config_file.write_text(config)
        done = subprocess.run(
            [shutil.which("bash"), "-c", f'source "{BIN}/common.sh"; '
             'echo "$NUMA_MODE ${PRIME-unset}"'],
            env={"PATH": system_named(self.tmp, system), "HOME": self.tmp, "RUN": self.tmp,
                 "CONFIG_LOCAL": str(config_file)},
            capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 0, done.stderr)
        return done.stdout.split()

    def test_a_mac_starts_with_no_numa_work(self):
        self.assertEqual(self.settings("Darwin"), ["off", "0"])

    def test_linux_keeps_every_default(self):
        self.assertEqual(self.settings("Linux"), ["numactl", "unset"])

    def test_the_config_sets_them_back_on_a_mac(self):
        self.assertEqual(self.settings("Darwin", "NUMA_MODE=distribute\nPRIME=1\n"),
                         ["distribute", "1"])

    def test_a_mac_starts_a_backend_without_numactl(self):
        # A numactl is on the PATH, on any system, and nothing asks it.
        with tempfile.TemporaryDirectory() as tmp:
            code, out, err = launch("qwen-mtp.sh", shell={"PATH": system_named(tmp, "Darwin"),
                                                          "NUMA_MODE": None, "PRIME": None})
            self.assertFalse((Path(tmp) / "uname-stub" / "numactl.log").exists())
        self.assertEqual(code, 0, err)
        self.assertNotIn("--numa", out)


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


class Draft(unittest.TestCase):
    """DRAFT_TYPE is one setting for each model: a slot file carries the draft's state, and a
    backend with another draft type drops it, so a moved conversation would draft from nothing."""

    def test_the_default_is_the_mtp_draft(self):
        for script in ("qwen-mtp.sh", "qwen-mtp-cpu.sh"):
            code, out, _ = launch(script, DRAFT="", DRAFT2="", MODELS="/m", MODELS2="/m2")
            self.assertEqual(code, 0, script)
            self.assertIn("--spec-type draft-mtp --spec-draft-n-max 3", out, script)
            self.assertIn("/MTP/mtp-Qwen3.8-Flash-Next-Q8_0.gguf", out, script)

    def test_dflash2_sets_the_draft_on_the_gpu_and_on_both_readers(self):
        for script, node, models in (("qwen-mtp.sh", "0", "/m"), ("qwen-mtp-cpu.sh", "0", "/m"),
                                     ("qwen-mtp-cpu.sh", "1", "/m2")):
            code, out, _ = launch(script, DRAFT_TYPE="dflash2", DRAFT="", DRAFT2="", NODE=node,
                                  MODELS="/m", MODELS2="/m2")
            self.assertEqual(code, 0, script)
            self.assertIn(f"--model-draft {models}/DFlash2/Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf"
                          " --spec-type draft-dflash2 --spec-draft-n-max 3", out, script)
            self.assertNotIn("draft-mtp", out, script)

    def test_draft_none_drafts_with_the_mtp_head_inside_the_model(self):
        # Qwen4's own GGUF holds the MTP head. A separate MTP file loaded the
        # same 32 tensors onto the card a second time: 1388 MiB.
        code, out, _ = launch("qwen-mtp.sh", DRAFT="none")
        self.assertEqual(code, 0)
        self.assertIn("--spec-type draft-mtp --spec-draft-n-max 3", out)
        self.assertNotIn("--model-draft", out)

    def test_a_row_sets_its_own_draft_count(self):
        # Bonsai's verify step is cheap at 3 tokens and dear at 4: n-max 2
        # was 2-10% faster there (17 Dec), the other models keep 3.
        code, out, _ = launch("qwen-mtp.sh", DRAFT="none", DRAFT_N_MAX="2")
        self.assertEqual(code, 0)
        self.assertIn("--spec-type draft-mtp --spec-draft-n-max 2", out)

    def test_ngram_drafts_first_from_the_context_then_the_model_draft(self):
        # ngram-mod drafts when the last 24 tokens repeat earlier context
        # (an edit that copies code); else the model draft runs. Upstream's
        # n-min 48 / n-max 64 drafted 57-64 tokens with ~5 right on Nano.
        code, out, _ = launch("qwen-mtp.sh", DRAFT="none", NGRAM_N_MIN="4", NGRAM_N_MAX="16")
        self.assertEqual(code, 0)
        self.assertIn("--spec-type ngram-mod,draft-mtp --spec-draft-n-max 3"
                      " --spec-ngram-mod-n-min 4 --spec-ngram-mod-n-max 16", out)

    def test_without_ngram_n_max_there_is_no_ngram_draft(self):
        code, out, _ = launch("qwen-mtp.sh", DRAFT="none")
        self.assertEqual(code, 0)
        self.assertNotIn("ngram", out)

    def test_every_backend_starts_without_the_fit_pass(self):
        # The scripts set the layers and the context. On 17 Dec the fit
        # pass changed nothing on any row and took 1.5-2.5 s of each swap.
        for script in ("qwen-mtp.sh", "qwen-mtp-cpu.sh"):
            code, out, _ = launch(script)
            self.assertEqual(code, 0, script)
            self.assertIn("--fit off", out, script)

    def test_an_unknown_draft_type_is_refused(self):
        code, _, err = launch("qwen-mtp.sh", DRAFT_TYPE="eagle")
        self.assertNotEqual(code, 0)
        self.assertIn("DRAFT_TYPE must be mtp, dflash2 or none, got 'eagle'", err)



class KvRows(unittest.TestCase):
    """#33007 reads the QSA selection through K/V row lists on any 1-slot backend. That saves
    VRAM on the card, but a CPU reader reads 5.1% slower with it, so every CPU reader turns it off."""

    def test_both_cpu_readers_turn_the_row_lists_off(self):
        for node in ("0", "1"):
            code, out, _ = launch("qwen-mtp-cpu.sh", NODE=node)
            self.assertEqual(code, 0, node)
            self.assertIn("kv_rows_disable=1", out, node)

    def test_the_gpu_backend_keeps_them(self):
        code, out, _ = launch("qwen-mtp.sh")
        self.assertEqual(code, 0)
        self.assertIn("kv_rows_disable=unset", out)


class ReadAhead(unittest.TestCase):
    """The CPU reads the likely experts of the next layer while the card computes."""

    def test_the_gpu_backend_reads_8_experts_ahead(self):
        code, out, _ = launch("qwen-mtp.sh")
        self.assertEqual(code, 0)
        self.assertIn("moe_ahead=8", out)

    def test_a_row_turns_it_off(self):
        _, out, _ = launch("qwen-mtp.sh", GGML_MOE_AHEAD="0")
        self.assertIn("moe_ahead=0", out)

    def test_a_cpu_reader_has_no_card_to_wait_for(self):
        _, out, _ = launch("qwen-mtp-cpu.sh", NODE="0")
        self.assertIn("moe_ahead=unset", out)


# A file that exists: launch() refuses a model that is not there.
STAND_IN_MODEL = str(BIN / "common.sh")


def flag(out, name):
    """The value that follows one flag on the command line."""
    words = flags_of(out)
    return words[words.index(name) + 1]


class ARowNamesItsModel(unittest.TestCase):
    """A row sets the model, its alias, its draft, its context and its
    sampling, so two models run side by side from one checkout."""

    def test_the_model_settings_of_a_row_reach_the_command_line(self):
        code, out, err = launch("qwen-mtp.sh", MODEL=STAND_IN_MODEL, ALIAS="beta",
                                CTX="32768", TEMP="0.7", TOP_P="0.8", TOP_K="40",
                                MIN_P="0.05")
        self.assertEqual(code, 0, err)
        self.assertEqual(flag(out, "--model"), STAND_IN_MODEL)
        self.assertEqual(flag(out, "--alias"), "beta")
        self.assertEqual(flag(out, "--ctx-size"), "32768")
        self.assertIn("--temp 0.7 --top-p 0.8 --top-k 40 --min-p 0.05", out)

    def test_a_row_without_them_runs_as_before(self):
        code, out, err = launch("qwen-mtp.sh")
        self.assertEqual(code, 0, err)
        self.assertIn("--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0", out)
        self.assertNotIn("--cache-type-k", out)
        self.assertNotIn("--cache-type-v", out)

    def test_a_row_sets_the_kv_cache_type(self):
        code, out, err = launch("qwen-mtp.sh", KV_TYPE="q8_0")
        self.assertEqual(code, 0, err)
        self.assertEqual(flag(out, "--cache-type-k"), "q8_0")
        self.assertEqual(flag(out, "--cache-type-v"), "q8_0")

    def test_no_draft_leaves_the_draft_flags_out(self):
        code, out, err = launch("qwen-mtp.sh", DRAFT_TYPE="none")
        self.assertEqual(code, 0, err)
        self.assertNotIn("--model-draft", out)
        self.assertNotIn("--spec-type", out)

    def test_every_script_takes_the_model_and_the_alias(self):
        for script in ("qwen-mtp.sh", "qwen-mtp-cpu.sh", "cpu-generate.sh",
                       "cpu-prefill.sh"):
            code, out, err = launch(script, MODEL=STAND_IN_MODEL, ALIAS="beta")
            self.assertEqual(code, 0, f"{script}: {err}")
            self.assertEqual(flag(out, "--model"), STAND_IN_MODEL, script)
            self.assertEqual(flag(out, "--alias"), "beta", script)


    def test_a_row_that_sets_its_model_keeps_its_draft_on_any_node(self):
        code, out, err = launch("qwen-mtp-cpu.sh", NODE="1", MODEL=STAND_IN_MODEL,
                                DRAFT="/w/beta-draft.gguf", DRAFT2="/w/other.gguf")
        self.assertEqual(code, 0, err)
        self.assertEqual(flag(out, "--model"), STAND_IN_MODEL)
        self.assertEqual(flag(out, "--model-draft"), "/w/beta-draft.gguf")

    def test_the_shell_and_the_config_set_no_row_setting(self):
        """Before rows named a model, every script set these itself. A TEMP
        the shell exports for its temporary files must not reach --temp."""
        shell = {"MODEL": "/elsewhere.gguf", "ALIAS": "mine", "TEMP": "/tmp",
                 "TOP_P": "x", "TOP_K": "x", "MIN_P": "x"}
        config = "".join(f"{name}={value}\n" for name, value in shell.items())
        for source in ({"shell": shell}, {"config": config}):
            with self.subTest(source=list(source)):
                code, out, err = launch("qwen-mtp.sh", **source)
                self.assertEqual(code, 0, err)
                self.assertNotEqual(flag(out, "--model"), "/elsewhere.gguf")
                self.assertEqual(flag(out, "--alias"), "qwen3.8-flash-next-mtp")
                self.assertIn("--temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0",
                              out)

    def test_a_row_that_sets_its_model_and_no_draft_is_refused(self):
        code, _, err = launch("qwen-mtp.sh", MODEL=STAND_IN_MODEL, DRAFT="")
        self.assertNotEqual(code, 0)
        self.assertIn("sets DRAFT too, or DRAFT_TYPE=none", err)


class Arbiter(unittest.TestCase):
    """bin/arbiter-nano.sh starts `arbiter serve` from a row like the others."""

    ROW = {"MODEL": STAND_IN_MODEL, "ALIAS": "beta", "DRAFT": "/w/block.gguf",
           "ARBITER_VK_ALLOW": "1"}

    def test_the_row_reaches_the_command_line(self):
        code, out, err = launch("arbiter-nano.sh", **self.ROW, CTX="32768",
                                DRAFT_N_MAX="3", TEMP="0.7", TOP_P="0.8",
                                TOP_K="40", MIN_P="0.05")
        self.assertEqual(code, 0, err)
        self.assertIn(f" serve {STAND_IN_MODEL} ", out)
        self.assertIn("--temp 0.7 --top-p 0.8 --top-k 40 --min-p 0.05", out)
        said = {"--port": "8282", "--host": "127.0.0.1", "--alias": "beta",
                "--ctx": "32768", "--draft": "/w/block.gguf", "--spec-k": "3"}
        for name, value in said.items():
            self.assertEqual(flag(out, name), value, name)

    def test_the_draft_head_goes_with_the_draft(self):
        _, out, _ = launch("arbiter-nano.sh", **self.ROW,
                           DRAFT_HEAD="/w/head.gguf")
        self.assertEqual(flag(out, "--draft"), "/w/block.gguf,/w/head.gguf")

    def test_a_row_without_a_draft_drafts_nothing(self):
        for words in ({"DRAFT": "none"}, {"DRAFT": "", "DRAFT_TYPE": "none"},
                      {"DRAFT_TYPE": "none"}):
            code, out, err = launch("arbiter-nano.sh", **{**self.ROW, **words})
            self.assertEqual(code, 0, err)
            self.assertNotIn("--draft", out)
            self.assertNotIn("--spec-k", out)

    def test_a_row_with_a_ubatch_sets_the_part_of_a_prompt(self):
        code, out, err = launch("arbiter-nano.sh", **self.ROW, UBATCH="1024")
        self.assertEqual(code, 0, err)
        self.assertEqual(flag(out, "--vk-chunk"), "1024")
        self.assertEqual(read_config(err.splitlines()), {"n_ubatch": 1024})

    def test_a_row_without_a_ubatch_leaves_the_part_to_arbiter(self):
        code, out, err = launch("arbiter-nano.sh", **self.ROW)
        self.assertEqual(code, 0, err)
        self.assertNotIn("--vk-chunk", out)
        self.assertEqual(read_config(err.splitlines()), {})

    def test_a_row_can_state_the_effort(self):
        _, out, _ = launch("arbiter-nano.sh", **self.ROW, EFFORT="high")
        self.assertEqual(flag(out, "--effort"), "high")
        _, out, _ = launch("arbiter-nano.sh", **self.ROW)
        self.assertNotIn("--effort", out)

    def test_it_writes_in_the_folder_its_row_names(self):
        with tempfile.TemporaryDirectory() as run:
            slots = Path(run) / "slots" / "beta"
            code, out, err = launch("arbiter-nano.sh", **self.ROW, RUN=run,
                                    SLOT_DIR=str(slots))
            self.assertEqual(code, 0, err)
            self.assertEqual(flag(out, "--slot-save-path"), str(slots))
            self.assertTrue(slots.is_dir())

    def test_only_a_row_that_allows_the_card_starts_it(self):
        code, out, err = launch("arbiter-nano.sh",
                                **{**self.ROW, "ARBITER_VK_ALLOW": ""})
        self.assertNotEqual(code, 0)
        self.assertEqual(out, "")
        self.assertIn("ARBITER_VK_ALLOW", err)


class TheSlotFolderIsTheRouters(unittest.TestCase):
    """A backend writes its slot files in the folder its row names. The row's
    SLOT_DIR comes from the router's table (`python3 -m router.rows`), so the
    router reads the same folder (tests/test_one_table.py)."""

    def slot_path(self, run, **row):
        code, out, err = launch("qwen-mtp.sh", RUN=run, **row)
        self.assertEqual(code, 0, err)
        return Path(flag(out, "--slot-save-path"))

    def test_a_backend_writes_in_the_folder_its_row_names(self):
        with tempfile.TemporaryDirectory() as run:
            self.assertEqual(self.slot_path(run, SLOT_DIR=f"{run}/slots/beta"),
                             Path(run) / "slots" / "beta")

    def test_a_backend_started_by_hand_writes_in_run_slots(self):
        with tempfile.TemporaryDirectory() as run:
            self.assertEqual(self.slot_path(run, ALIAS="beta"),
                             Path(run) / "slots")


class TheRowWinsOverTheConfigFile(unittest.TestCase):
    """The row is the more specific source: a value it sets beats the same
    name in config.local.sh. start_backend hands the row over in
    BACKEND_ROW, and common.sh sets it again after it reads the config."""

    def test_a_row_value_beats_the_config_file(self):
        code, out, err = launch("qwen-mtp.sh", config="export CTX=150000\n",
                                CTX="32768", BACKEND_ROW="CTX=32768")
        self.assertEqual(code, 0, err)
        self.assertEqual(flag(out, "--ctx-size"), "32768")

    def test_the_config_file_still_sets_what_the_row_does_not(self):
        code, out, err = launch("qwen-mtp.sh", config="export CTX=150000\n",
                                BACKEND_ROW="ALIAS=beta")
        self.assertEqual(code, 0, err)
        self.assertEqual(flag(out, "--ctx-size"), "150000")
        self.assertEqual(flag(out, "--alias"), "beta")

    def test_start_backend_hands_the_row_over(self):
        """start-all.sh starts every row through start_backend."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bin").mkdir()
            probe = root / "bin" / "probe.sh"
            probe.write_text('#!/bin/sh\necho "$BACKEND_ROW" > "$RUN/row"\n')
            probe.chmod(0o755)
            env = {"PATH": os.environ["PATH"], "HOME": tmp, "RUN": tmp,
                   "ROOT": tmp}
            subprocess.run(["bash", "-c", f'source "{BIN}/run-lib.sh"; '
                            'start_backend b0 1 probe.sh CTX=32768 ALIAS=beta'],
                           env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual((root / "row").read_text().strip(),
                             "CTX=32768 ALIAS=beta")

    @unittest.skipUnless(os.path.isdir("/dev/shm"), "needs a tmpfs at /dev/shm")
    def test_start_backend_records_the_rows_ram_copies(self):
        """stop_backend drops what is recorded. A copy on disk is not."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bin").mkdir()
            probe = root / "bin" / "probe.sh"
            probe.write_text("#!/bin/sh\n")
            probe.chmod(0o755)
            env = {"PATH": os.environ["PATH"], "HOME": tmp, "RUN": tmp, "ROOT": tmp}
            subprocess.run(["bash", "-c", f'source "{BIN}/run-lib.sh"; start_backend b0 1 probe.sh '
                            'LLAMA_NUMA_MIRROR=1:/m/=/dev/shm/not-yet/x/,2:/m/=/var/tmp/disk/'],
                           env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual((root / "b0.ram").read_text().split(), ["/dev/shm/not-yet/x"])
            self.assertEqual((root / "b0.port").read_text().split(), ["1"],
                             "stop_backend asks this port who serves")

    def test_a_row_value_over_the_config_file_is_said(self):
        """Before rows named a model, the config file won."""
        code, _, err = launch("qwen-mtp.sh", config="CTX=150000\n", CTX="32768")
        self.assertEqual(code, 0, err)
        self.assertIn("row value CTX=32768 wins over CTX=150000", err)

    def test_a_row_value_the_config_file_does_not_change_is_not_said(self):
        for config in ("", "CTX=${CTX:-150000}\n", "CTX=32768\n"):
            with self.subTest(config=config):
                code, _, err = launch("qwen-mtp.sh", config=config,
                                      CTX="32768", THREADS="12")
                self.assertEqual(code, 0, err)
                self.assertNotIn("wins over", err)

    def test_start_backend_shows_what_the_row_won(self):
        """A launch script's own output goes to the backend's log."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "bin").mkdir()
            probe = root / "bin" / "probe.sh"
            probe.write_text('#!/bin/sh\n'
                             'echo "probe.sh: row value CTX=1 wins over CTX=2'
                             ' from the config" >&2\n')
            probe.chmod(0o755)
            env = {"PATH": os.environ["PATH"], "HOME": tmp, "RUN": tmp,
                   "ROOT": tmp}
            done = subprocess.run(["bash", "-c", f'source "{BIN}/run-lib.sh"; '
                                   'start_backend b0 1 probe.sh CTX=1'],
                                  env=env, capture_output=True, text=True,
                                  timeout=30)
            self.assertIn("row value CTX=1 wins over CTX=2", done.stderr)

    def test_a_row_word_that_is_no_assignment_is_refused(self):
        code, _, err = launch("qwen-mtp.sh", BACKEND_ROW="CTX=1 not-a-name=2")
        self.assertNotEqual(code, 0)
        self.assertIn("not-a-name=2", err)


def numactl_stub(tmp):
    """The shell env of a numactl that logs its arguments to tmp/numactl.log,
    then runs the command after `--` unbound."""
    stubs = tmp / "stubs"
    stubs.mkdir()
    numactl = stubs / "numactl"
    numactl.write_text('#!/bin/sh\necho "$@" >> "%s/numactl.log"\n'
                       'while [ "$1" != "--" ]; do shift; done; shift; exec "$@"\n' % tmp)
    numactl.chmod(0o755)
    return {"PATH": f"{stubs}:{os.environ['PATH']}"}


class Prime(unittest.TestCase):
    """prime reads the weights before the server maps them. A model that
    LLAMA_NUMA_MIRROR mirrors has a copy per node, and each node maps its
    own. Unread, the copy came from disk a page at a time while the model
    generated: Qwen3.8 at 3 tok/s after a swap (the test machine, 11 Dec 2026)."""

    def test_the_mirror_copy_is_read_on_its_own_node(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            for top in ("models", "models-node1"):
                (tmp / top / "Q8_0").mkdir(parents=True)
                for n in (1, 2):
                    (tmp / top / "Q8_0" / f"m-0000{n}-of-00002.gguf").write_text("w")
            code, _, err = launch(
                "qwen-mtp.sh", shell=numactl_stub(tmp),
                PRIME="1", MODEL=str(tmp / "models/Q8_0/m-00001-of-00002.gguf"),
                NODE="0,1", NUMA_MODE="distribute",
                LLAMA_NUMA_MIRROR=f"1:{tmp}/models/={tmp}/models-node1/")
            self.assertEqual(code, 0, err)
            log = (tmp / "numactl.log").read_text()
            place = f"python3 {BIN}/place-pages.py"
            self.assertIn(f"--cpunodebind=1 --membind=1 -- {place} 1 {tmp}/models-node1/Q8_0/m-00001-of-00002.gguf "
                          f"{tmp}/models-node1/Q8_0/m-00002-of-00002.gguf", log)
            # Not --preferred: with node 0 full, Qwen4's node 0 copy went to
            # node 1, and it generated 12% slower (11 Dec 2026).
            self.assertIn(f"--cpunodebind=0 --membind=0 -- {place} 0 {tmp}/models/Q8_0/m-00001-of-00002.gguf "
                          f"{tmp}/models/Q8_0/m-00002-of-00002.gguf", log)

    def test_the_shards_a_row_appends_are_read_too(self):
        # Nano loads as `-m mtp-noheads.gguf --shard main1,main2`: the 58 GB
        # of weights are in the shards, not in MODEL's own file set.
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "nano").mkdir()
            head = tmp / "nano" / "mtp-noheads.gguf"
            main = [tmp / "nano" / f"main-0000{n}-of-00002.gguf" for n in (1, 2)]
            for path in (head, *main):
                path.write_text("w")
            code, _, err = launch(
                "qwen-mtp.sh", shell=numactl_stub(tmp),
                PRIME="1", MODEL=str(head), DRAFT_TYPE="mtp", DRAFT="none",
                LLAMA_ARG_SHARD=f"{main[0]},{main[1]}",
                NODE="0,1", NUMA_MODE="distribute")
            self.assertEqual(code, 0, err)
            log = (tmp / "numactl.log").read_text()
            self.assertIn(f"place-pages.py 0 {head} {main[0]} {main[1]}\n", log)


class PlacePages(unittest.TestCase):
    """bin/place-pages.py puts a file's pages on one node: it reads what is
    not cached, and moves what is cached on another node. A read alone
    leaves a page where it was first read."""

    def place(self, node, path):
        return subprocess.run(["python3", str(BIN / "place-pages.py"), str(node), str(path)],
                              capture_output=True, text=True, timeout=60)

    @unittest.skipUnless(sys.platform.startswith("linux"), "move_pages is a Linux call")
    def test_it_reads_a_file_in(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "w.gguf"
            f.write_bytes(os.urandom(1 << 22))
            done = self.place(0, f)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("1024/1024 pages on node 0", done.stdout)

    @unittest.skipUnless(Path("/sys/devices/system/node/node1").exists()
                         and subprocess.run(["sh", "-c", "command -v numactl"]).returncode == 0,
                         "needs a second node and numactl")
    def test_it_moves_cached_pages_to_the_node(self):
        with tempfile.TemporaryDirectory(dir="/var/tmp") as tmp:
            f = Path(tmp) / "w.gguf"
            f.write_bytes(os.urandom(1 << 22))
            fd = os.open(f, os.O_RDONLY)
            os.fsync(fd)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
            subprocess.run(["numactl", "--membind=1", "--", "cat", str(f)],
                           stdout=subprocess.DEVNULL, check=True)
            done = self.place(0, f)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn("1024/1024 pages on node 0", done.stdout)


class CopyPages(unittest.TestCase):
    """bin/copy-pages.py makes a RAM copy of a model file: the copy for a
    node that LLAMA_NUMA_MIRROR names, in /dev/shm, so no second copy sits
    on disk. Under --membind its pages land on that node."""

    def test_it_copies_the_file_exactly(self):
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "w.gguf", Path(tmp) / "copy" / "w.gguf"
            data = os.urandom((5 << 20) + 123)
            src.write_bytes(data)
            done = subprocess.run(["python3", str(BIN / "copy-pages.py"), "0", str(src), str(dst)],
                                  capture_output=True, text=True, timeout=60)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(dst.read_bytes(), data)
            self.assertEqual(sorted(p.name for p in dst.parent.iterdir()), ["w.gguf"])

    def test_a_failed_copy_leaves_no_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "w.gguf"
            done = subprocess.run(["python3", str(BIN / "copy-pages.py"), "0",
                                   str(Path(tmp) / "missing.gguf"), str(dst)],
                                  capture_output=True, text=True, timeout=60)
            self.assertNotEqual(done.returncode, 0)
            self.assertEqual(list(Path(tmp).iterdir()), [])


class PrimeMakesMissingCopies(unittest.TestCase):

    def test_a_missing_mirror_copy_is_made_from_the_placed_first_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "models" / "Q8_0").mkdir(parents=True)
            for n in (1, 2):
                (tmp / "models" / "Q8_0" / f"m-0000{n}-of-00002.gguf").write_text("w")
            code, _, err = launch(
                "qwen-mtp.sh", shell=numactl_stub(tmp),
                PRIME="1", MODEL=str(tmp / "models/Q8_0/m-00001-of-00002.gguf"),
                NODE="0,1", NUMA_MODE="distribute",
                LLAMA_NUMA_MIRROR=f"1:{tmp}/models/={tmp}/ram/")
            self.assertEqual(code, 0, err)
            log = (tmp / "numactl.log").read_text().splitlines()
            place = next(i for i, l in enumerate(log) if "place-pages.py 0 " in l)
            copies = [i for i, l in enumerate(log) if "copy-pages.py 1 " in l]
            self.assertEqual(len(copies), 2, log)
            self.assertIn(f"--cpunodebind=1 --membind=1 -- python3 {BIN}/copy-pages.py 1 "
                          f"{tmp}/models/Q8_0/m-00001-of-00002.gguf {tmp}/ram/Q8_0/m-00001-of-00002.gguf",
                          log)
            # After the first copy is placed: a copy read the source's
            # missing pages onto its own node (11 Dec 2026).
            self.assertLess(place, min(copies))


if __name__ == "__main__":
    unittest.main()
