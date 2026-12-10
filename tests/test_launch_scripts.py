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

FAKE_SERVER = '#!/bin/sh\necho "nice=$(nice) $* kv_rows_disable=${LLAMA_KV_ROWS_DISABLE-unset}"\n'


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
               "MODEL_Q8": str(server), "MODEL2_Q8": str(server), "DRAFT": "draft.gguf", "NUMA_MODE": "off", "PRIME": "0",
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


class Draft(unittest.TestCase):
    """DRAFT_TYPE is one setting for the machine: a slot file carries the draft's state, and a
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

    def test_an_unknown_draft_type_is_refused(self):
        code, _, err = launch("qwen-mtp.sh", DRAFT_TYPE="eagle")
        self.assertNotEqual(code, 0)
        self.assertIn("DRAFT_TYPE must be mtp or dflash2, got 'eagle'", err)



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


class ModelName(unittest.TestCase):
    """MODEL_NAME is the model's name for the machine. Every backend reports it as its alias with
    the role after it, and the router hands that alias to the clients. A second model must not
    report the first one's name, or its results look like the other model's."""

    SCRIPTS = (("qwen-mtp.sh", "-mtp"), ("qwen-mtp-cpu.sh", "-mtp-cpu"),
               ("cpu-generate.sh", "-mtp-generate"), ("cpu-prefill.sh", "-mtp-prefill"))

    def test_the_default_name_is_qwen38(self):
        for script, role in self.SCRIPTS:
            code, out, err = launch(script)
            self.assertEqual(code, 0, (script, err))
            self.assertIn(f"--alias qwen3.8-flash-next{role} ", out, script)

    def test_model_name_names_every_backend(self):
        for script, role in self.SCRIPTS:
            code, out, err = launch(script, MODEL_NAME="qwen4-35b-a3b")
            self.assertEqual(code, 0, (script, err))
            self.assertIn(f"--alias qwen4-35b-a3b{role} ", out, script)


if __name__ == "__main__":
    unittest.main()


class SwapModel(unittest.TestCase):
    """bin/swap-model.sh, the router's swap, against stub stop-all.sh and start-all.sh."""

    def run_swap(self, stop_rc=0, start_rc=0):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "calls"
            for name, rc in (("stop-all.sh", stop_rc), ("start-all.sh", start_rc)):
                stub = Path(tmp) / name
                stub.write_text(f'#!/bin/sh\necho "{name} RUN=${{RUN-}} MODEL_SET=$MODEL_SET WITH_ROUTER=${{WITH_ROUTER-}}'
                                f' PLACE_COPIES=${{PLACE_COPIES-}} PRIME=${{PRIME-}}" >> {log}\nexit {rc}\n')
                stub.chmod(0o755)
            # RUN from the router's environment must not reach the scripts.
            env = {"PATH": os.environ["PATH"], "HOME": tmp, "ROOT": tmp, "RUN": "/old/run"}
            done = subprocess.run(["bash", str(BIN / "swap-model.sh"), "qwen4", "qwen38"],
                                  env=env, capture_output=True, text=True, timeout=30)
            calls = log.read_text().splitlines() if log.exists() else []
            return done.returncode, calls

    def test_restarts_the_backends_only_on_the_new_model_in_place(self):
        code, calls = self.run_swap()
        self.assertEqual(code, 0)
        self.assertEqual(calls, ["stop-all.sh RUN= MODEL_SET=qwen4 WITH_ROUTER=0 PLACE_COPIES= PRIME=",
                                 "start-all.sh RUN= MODEL_SET=qwen38 WITH_ROUTER=0 PLACE_COPIES=0 PRIME=0"])

    def test_a_failed_start_fails_the_swap(self):
        code, calls = self.run_swap(start_rc=1)
        self.assertNotEqual(code, 0)
        self.assertEqual(len(calls), 2)
