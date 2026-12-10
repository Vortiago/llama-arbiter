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


def fake_backend(test):
    """A process that looks like a backend to the scripts' /proc check. Not a
    child of the test: a killed child stays a zombie that kill -0 still sees."""
    out = subprocess.run(["bash", "-c", "(exec -a llama-server sleep 60) >/dev/null 2>&1 & echo $!"],
                         capture_output=True, text=True, check=True)
    pid = int(out.stdout)
    test.addCleanup(lambda: subprocess.run(["kill", "-9", str(pid)], capture_output=True))
    return pid


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False

# cuda-checkpoint, recording each action. The state of a pid is a file;
# a file fail-<action> makes that action fail.
FAKE_CHECKPOINT = """#!/bin/bash
dir=$(dirname "$0")
case $1 in
  --get-state) cat "$dir/state-$3" 2>/dev/null || echo running ;;
  --action)
    echo "cuda-checkpoint $2 $4" >> "$dir/../../calls"
    [[ -e $dir/fail-$2 ]] && exit 1
    case $2 in checkpoint) echo checkpointed > "$dir/state-$4" ;;
               restore) echo running > "$dir/state-$4" ;; esac ;;
esac
"""


class SwapModel(unittest.TestCase):
    """bin/swap-model.sh, the router's swap: it checkpoints the old model's
    backends and restores the new model's (cuda-checkpoint), or restarts them.
    Against stub stop-all.sh, start-all.sh and cuda-checkpoint, and a config
    that gives each model its own RUN."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="swap-"))
        self.addCleanup(subprocess.run, ["rm", "-rf", str(self.tmp)])
        self.log = self.tmp / "calls"
        self.pids = {}
        for name in ("stop-all.sh", "start-all.sh"):
            stub = self.tmp / name
            # stop-all.sh removes the pid files, as the real one does.
            stop = 'rm -f "$ROOT/run-$MODEL_SET"/*.pid\n' if name == "stop-all.sh" else ""
            stub.write_text(f'#!/bin/bash\necho "{name} RUN=${{RUN-}} MODEL_SET=$MODEL_SET MODEL_SETS=${{MODEL_SETS-}}'
                            f' WITH_ROUTER=${{WITH_ROUTER-}} PLACE_COPIES=${{PLACE_COPIES-}} PRIME=${{PRIME-}}" >> {self.log}\n'
                            f'{stop}[[ -e "$ROOT/{name}.fail" ]] && exit 1\nexit 0\n')
            stub.chmod(0o755)
        (self.tmp / "config.local.sh").write_text(f'RUN={self.tmp}/run-$MODEL_SET\n')
        for model in ("qwen4", "qwen38"):
            (self.tmp / f"run-{model}").mkdir()

    def backend(self, model):
        pid = fake_backend(self)
        (self.tmp / f"run-{model}" / "gpu0_0.pid").write_text(f"{pid}\n")
        self.pids[str(pid)] = model
        return pid

    def checkpointer(self, fail=()):
        tools = self.tmp / "tools" / "bin"
        tools.mkdir(parents=True)
        tool = tools / "cuda-checkpoint"
        tool.write_text(FAKE_CHECKPOINT)
        tool.chmod(0o755)
        for action in fail:
            (tools / f"fail-{action}").touch()

    def checkpointed(self, pid):
        (self.tmp / "tools" / "bin" / f"state-{pid}").write_text("checkpointed\n")

    def swap(self):
        # RUN from the router's environment must not reach the scripts.
        env = {"PATH": os.environ["PATH"], "HOME": str(self.tmp), "ROOT": str(self.tmp), "RUN": "/old/run"}
        done = subprocess.run(["bash", str(BIN / "swap-model.sh"), "qwen4", "qwen38"],
                              env=env, capture_output=True, text=True, timeout=30)
        calls = self.log.read_text().splitlines() if self.log.exists() else []
        # A pid names its model, so the expected calls read the same every run.
        for pid, model in self.pids.items():
            calls = [c.replace(f" {pid}", f" {model}") for c in calls]
        return done.returncode, calls, done.stdout + done.stderr

    STOP_OLD = "stop-all.sh RUN= MODEL_SET=qwen4 MODEL_SETS=qwen4 WITH_ROUTER=0 PLACE_COPIES= PRIME="
    STOP_NEW = "stop-all.sh RUN= MODEL_SET=qwen38 MODEL_SETS=qwen38 WITH_ROUTER=0 PLACE_COPIES= PRIME="
    START_NEW = "start-all.sh RUN= MODEL_SET=qwen38 MODEL_SETS= WITH_ROUTER=0 PLACE_COPIES=0 PRIME=0"

    def test_without_cuda_checkpoint_it_restarts_the_backends_on_the_new_model(self):
        self.backend("qwen4")
        code, calls, out = self.swap()
        self.assertEqual(code, 0, out)
        self.assertEqual(calls, [self.STOP_OLD, self.START_NEW])

    def test_a_failed_start_fails_the_swap(self):
        self.backend("qwen4")
        (self.tmp / "start-all.sh.fail").touch()
        code, calls, _ = self.swap()
        self.assertNotEqual(code, 0)
        self.assertEqual(calls, [self.STOP_OLD, self.START_NEW])

    def test_checkpoints_the_old_model_and_restores_the_new_one(self):
        self.checkpointer()
        self.backend("qwen4")
        self.checkpointed(self.backend("qwen38"))
        code, calls, out = self.swap()
        self.assertEqual(code, 0, out)
        self.assertEqual(calls, ["cuda-checkpoint lock qwen4", "cuda-checkpoint checkpoint qwen4",
                                 "cuda-checkpoint restore qwen38", "cuda-checkpoint unlock qwen38"])

    def test_starts_the_new_model_when_it_has_no_process(self):
        self.checkpointer()
        self.backend("qwen4")
        code, calls, out = self.swap()
        self.assertEqual(code, 0, out)
        self.assertEqual(calls, ["cuda-checkpoint lock qwen4", "cuda-checkpoint checkpoint qwen4",
                                 self.START_NEW])

    def test_a_failed_checkpoint_unlocks_and_stops_the_old_model(self):
        self.checkpointer(fail=["checkpoint"])
        self.backend("qwen4")
        code, calls, out = self.swap()
        self.assertEqual(code, 0, out)
        self.assertEqual(calls, ["cuda-checkpoint lock qwen4", "cuda-checkpoint checkpoint qwen4",
                                 "cuda-checkpoint unlock qwen4", self.STOP_OLD, self.START_NEW])

    def test_a_failed_restore_restarts_the_new_model(self):
        self.checkpointer(fail=["restore"])
        self.backend("qwen4")
        self.checkpointed(self.backend("qwen38"))
        code, calls, out = self.swap()
        self.assertEqual(code, 0, out)
        self.assertEqual(calls, ["cuda-checkpoint lock qwen4", "cuda-checkpoint checkpoint qwen4",
                                 "cuda-checkpoint restore qwen38", self.STOP_NEW, self.START_NEW])

    def test_a_new_model_that_holds_the_card_already_is_restarted(self):
        # Not checkpointed: it may hold the card's memory, so it starts fresh.
        self.checkpointer()
        self.backend("qwen4")
        self.backend("qwen38")
        code, calls, out = self.swap()
        self.assertEqual(code, 0, out)
        self.assertEqual(calls, ["cuda-checkpoint lock qwen4", "cuda-checkpoint checkpoint qwen4",
                                 self.STOP_NEW, self.START_NEW])


class StopAll(unittest.TestCase):
    """stop-all.sh with several models stops every model's backends: a
    checkpointed one is still a process."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="stop-"))
        self.addCleanup(subprocess.run, ["rm", "-rf", str(self.tmp)])
        (self.tmp / "config.local.sh").write_text(
            f'MODEL_SETS="qwen4 qwen38"\nRUN={self.tmp}/run-${{MODEL_SET:-qwen4}}\n')
        self.procs = {}
        for model in ("qwen4", "qwen38"):
            (self.tmp / f"run-{model}").mkdir()
            pid = fake_backend(self)
            (self.tmp / f"run-{model}" / "gpu0_0.pid").write_text(f"{pid}\n")
            self.procs[model] = pid

    def stop(self, **env):
        done = subprocess.run(["bash", str(BIN.parent / "stop-all.sh")],
                              env={"PATH": os.environ["PATH"], "HOME": str(self.tmp),
                                   "CONFIG_LOCAL": str(self.tmp / "config.local.sh"), **env},
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        return sorted(m for m, pid in self.procs.items() if not alive(pid))

    def test_stops_the_backends_of_every_model(self):
        self.assertEqual(self.stop(), ["qwen38", "qwen4"])

    def test_model_sets_names_the_models_to_stop(self):
        self.assertEqual(self.stop(MODEL_SETS="qwen38"), ["qwen38"])

    def test_a_model_whose_config_sets_no_run_uses_the_default_run(self):
        # The config's RUN for the loaded model must not leak into the other's.
        (self.tmp / "config.local.sh").write_text(
            f'MODEL_SETS="qwen4 qwen38"\nMODEL_SET=${{MODEL_SET:-qwen4}}\n'
            f'[[ $MODEL_SET == qwen4 ]] && RUN={self.tmp}/run-qwen4\n')
        (self.tmp / "run").mkdir()
        (self.tmp / "run-qwen38" / "gpu0_0.pid").rename(self.tmp / "run" / "gpu0_0.pid")
        self.assertEqual(self.stop(MODEL_SETS="qwen38", ROOT=str(self.tmp)), ["qwen38"])


class RouterModels(unittest.TestCase):
    """bin/run-lib.sh router_models: what the router learns of each model."""

    def test_lists_each_models_id_run_block_dir_and_backend_table(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.local.sh"
            config.write_text('MODEL_SETS="a b"\nexport RUN=/r/$MODEL_SET MODEL_NAME=m-$MODEL_SET '
                              'BLOCK_DIR=/blk/$MODEL_SET\nexport ROUTER_BACKENDS=/t/$MODEL_SET.json\n')
            done = subprocess.run(["bash", "-c", 'source "$1/bin/run-lib.sh"; MODEL_SETS="a b"; router_models',
                                   "_", str(BIN.parent)],
                                  env={"PATH": os.environ["PATH"], "HOME": tmp, "ROOT": str(BIN.parent),
                                       "CONFIG_LOCAL": str(config)},
                                  capture_output=True, text=True, timeout=30)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertEqual(json.loads(done.stdout), {
                m: {"id": f"m-{m}-mtp", "run": f"/r/{m}", "block_dir": f"/blk/{m}",
                    "backends": f"/t/{m}.json"} for m in ("a", "b")})


if __name__ == "__main__":
    unittest.main()
