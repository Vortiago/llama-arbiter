"""The launch side of card turns (bin/run-lib.sh): which rows a model owns,
which rows start-all.sh and bin/swap-model.sh start and stop, and how one
backend stops.

start_backend and stop_backend are replaced by stubs that print their call,
so no backend starts. stop_backend itself runs against a process that looks
like a backend.
"""
import json
import os
import shutil
import subprocess
import tempfile
import time
import unittest
from pathlib import Path

sys_path_test = str(Path(__file__).resolve().parent)
import sys
sys.path.insert(0, sys_path_test)
from test_end_to_end import wait_for
from test_one_table import row

BIN = Path(__file__).resolve().parent.parent / "bin"

# The RAM copies of a model live in a tmpfs, and run-lib.sh finds one with
# GNU stat. macOS has no /dev/shm.
needs_tmpfs = unittest.skipUnless(os.path.isdir("/dev/shm"), "needs a tmpfs at /dev/shm")

TABLE = """
a0 8080 qwen-mtp.sh ALIAS=alpha CTX=1
b0 8081 qwen-mtp.sh CTX=2 ALIAS=beta
b1 8082 qwen-mtp-cpu.sh ALIAS=beta
"""

STUBS = ('start_backend() { echo "start $1 $2 $3 ${*:4}"; }; '
         'stop_backend() { echo "stop $1"; }; ')


def run_lib(script, run, **env):
    """Source run-lib.sh with the rows above, the stubs, then `script`.
    Returns (exit code, stdout lines, stderr)."""
    done = subprocess.run(
        ["bash", "-c", f'source "{BIN}/run-lib.sh"; '
         'backend_rows() { printf "%s\\n" "$ROWS" | sed "/^$/d"; }; '
         + STUBS + script],
        env={"PATH": os.environ["PATH"], "HOME": str(run), "RUN": str(run),
             "ROOT": str(BIN.parent), "ROWS": TABLE, **env},
        capture_output=True, text=True, timeout=30)
    return done.returncode, done.stdout.splitlines(), done.stderr


class Rows(unittest.TestCase):

    def setUp(self):
        self.run_dir = Path(tempfile.mkdtemp(prefix="card-scripts-"))
        self.addCleanup(subprocess.run, ["rm", "-rf", str(self.run_dir)])

    def test_a_rows_model_is_its_alias(self):
        _, out, _ = run_lib('row_model CTX=1 ALIAS=beta; row_model CTX=1', self.run_dir)
        self.assertEqual(out, ["beta", ""])

    def test_start_backends_starts_the_rows_of_one_model(self):
        code, out, err = run_lib("start_backends beta", self.run_dir)
        self.assertEqual(code, 0, err)
        self.assertEqual(out, ["start b0 8081 qwen-mtp.sh CTX=2 ALIAS=beta",
                               "start b1 8082 qwen-mtp-cpu.sh ALIAS=beta"])

    def test_start_backends_with_no_model_starts_every_row(self):
        _, out, _ = run_lib("start_backends", self.run_dir)
        self.assertEqual([line.split()[1] for line in out], ["a0", "b0", "b1"])

    def test_a_failed_start_stops_start_backends(self):
        code, out, _ = run_lib('start_backend() { echo "start $1"; return 1; }; start_backends beta',
                               self.run_dir)
        self.assertNotEqual(code, 0)
        self.assertEqual(out, ["start b0"])

    def test_a_model_no_row_launches_fails_its_start(self):
        # A row with no launch runs elsewhere. A swap to a model with no
        # launched row started nothing, and waited for it for 10 minutes.
        code, out, err = run_lib("start_backends gamma", self.run_dir)
        self.assertNotEqual(code, 0)
        self.assertEqual(out, [])
        self.assertIn("gamma", err)

    def test_stop_backends_stops_the_rows_of_one_model(self):
        _, out, _ = run_lib("stop_backends beta", self.run_dir)
        self.assertEqual(out, ["stop b0", "stop b1"])

    def test_only_the_card_models_rows_are_on_the_card(self):
        script = ('card_model() { echo beta; }; '
                  'for a in alpha beta; do row_on_card CTX=1 ALIAS=$a; echo $?; done')
        _, out, _ = run_lib(script, self.run_dir)
        self.assertEqual(out, ["1", "0"])

    def test_the_row_of_one_unnamed_model_is_on_the_card(self):
        _, out, _ = run_lib('card_model() { echo; }; row_on_card CTX=1; echo $?',
                            self.run_dir)
        self.assertEqual(out, ["0"])

    def test_no_card_model_is_status_2(self):
        _, out, _ = run_lib('card_model() { return 1; }; row_on_card ALIAS=beta; echo $?',
                            self.run_dir)
        self.assertEqual(out, ["2"])


def fake_backend(test):
    """A process that looks like a backend to `ours`. Not a child of the
    test: a killed child stays a zombie that kill -0 still sees."""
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


class StopBackend(unittest.TestCase):

    def setUp(self):
        self.run_dir = Path(tempfile.mkdtemp(prefix="card-stop-"))
        self.addCleanup(subprocess.run, ["rm", "-rf", str(self.run_dir)])

    def stop(self, name):
        return subprocess.run(["bash", "-c", f'source "{BIN}/run-lib.sh"; stop_backend {name}'],
                              env={"PATH": os.environ["PATH"], "RUN": str(self.run_dir),
                                   "ROOT": str(BIN.parent)},
                              capture_output=True, text=True, timeout=60)

    def test_stops_the_backend_and_removes_its_pid_file(self):
        pid = fake_backend(self)
        (self.run_dir / "b0.pid").write_text(f"{pid}\n")
        self.stop("b0")
        self.assertFalse(alive(pid))
        self.assertFalse((self.run_dir / "b0.pid").exists())

    @needs_tmpfs
    def test_stopping_drops_the_ram_copies_its_start_recorded(self):
        # stop-all.sh reads no config, and a box with one model never
        # swaps: the record in RUN is what frees the RAM there.
        ram = Path(tempfile.mkdtemp(prefix="ram-copies-", dir="/dev/shm"))
        self.addCleanup(subprocess.run, ["rm", "-rf", str(ram)])
        pid = fake_backend(self)
        (self.run_dir / "b0.pid").write_text(f"{pid}\n")
        (self.run_dir / "b0.ram").write_text(f"{ram}\n")
        self.stop("b0")
        self.assertFalse(ram.exists())
        self.assertFalse((self.run_dir / "b0.ram").exists())

    def listener(self, name):
        """A process with `name` in its command line that listens on a free
        port. Returns (pid, port). The name is an argument, not argv[0]: on
        macOS python3 starts again under another name."""
        out = subprocess.run(["bash", "-c",
            "(python3 -c 'import os,socket,time; s=socket.socket(); "
            "s.bind((\"127.0.0.1\",0)); s.listen(); print(os.getpid(), s.getsockname()[1], flush=True); "
            f"time.sleep(60)' {name} > \"$0\" 2>&1 &) ; sleep 0.5; echo", str(self.run_dir / "port.out")],
            capture_output=True, text=True, check=True)
        for _ in range(50):
            text = (self.run_dir / "port.out").read_text().strip()
            if text:
                break
            time.sleep(0.1)
        pid, port = map(int, text.split())
        self.addCleanup(lambda: subprocess.run(["kill", "-9", str(pid)], capture_output=True))
        return pid, port

    def test_stops_the_server_on_its_port_when_the_pid_file_is_stale(self):
        """11 Dec 2026: an interrupted swap left the pid of a launch that had
        died. The stop missed the server still on the port, and the next
        model ran out of card memory."""
        pid, port = self.listener("llama-server")
        (self.run_dir / "b0.pid").write_text("999999\n")
        (self.run_dir / "b0.port").write_text(f"{port}\n")
        self.stop("b0")
        self.assertTrue(wait_for(lambda: not alive(pid)))
        self.assertFalse((self.run_dir / "b0.port").exists())

    def test_leaves_something_else_on_its_port(self):
        pid, port = self.listener("not-a-backend")
        (self.run_dir / "b0.port").write_text(f"{port}\n")
        done = self.stop("b0")
        self.assertTrue(alive(pid))
        self.assertIn("something else", done.stderr)

    def test_leaves_a_pid_that_is_something_else_now(self):
        other = subprocess.Popen(["sleep", "60"])
        self.addCleanup(other.kill)
        (self.run_dir / "b0.pid").write_text(f"{other.pid}\n")
        done = self.stop("b0")
        self.assertIsNone(other.poll())
        self.assertIn("something else", done.stderr)



def tools_only(tmp, **stubs):
    """A PATH of its own: `stubs` (name -> script body) and the real tools the
    run-lib.sh functions under test use, and nothing else. A machine that has
    ss or /proc still runs the macOS branches this way."""
    tools = Path(tmp) / "tools"
    tools.mkdir()
    for name in ("grep", "cut", "head", "tr", "awk", "sed"):
        (tools / name).symlink_to(shutil.which(name))
    for name, body in stubs.items():
        (tools / name).write_text(f"#!/bin/sh\n{body}\n")
        (tools / name).chmod(0o755)
    return str(tools)


class WithoutProcAndSs(unittest.TestCase):
    """macOS has no /proc and no ss. `ours` asks ps then, and `pid_on_port`
    asks lsof. Where /proc and ss exist, nothing changes: they answer."""

    SS_LINE = 'LISTEN 0 4096 127.0.0.1:8080 0.0.0.0:* users:(("llama-server",pid=4242,fd=3))'

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="no-proc-")
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)

    def lib(self, script, path, **env):
        return subprocess.run([shutil.which("bash"), "-c", f'source "{BIN}/run-lib.sh"; {script}'],
                              env={"PATH": path, "RUN": self.tmp, "ROOT": str(BIN.parent), **env},
                              capture_output=True, text=True, timeout=30)

    def test_ours_asks_ps_when_there_is_no_proc(self):
        path = tools_only(self.tmp, ps='echo "/opt/llama.cpp/build/bin/llama-server --port 8080"')
        done = self.lib("ours 42", path, PROCFS="/no/such/proc")
        self.assertEqual(done.returncode, 0, done.stderr)

    def test_ours_knows_arbiter_and_its_script_before_the_exec(self):
        path = tools_only(self.tmp, ps='echo "$FAKE_PS"')
        for said, code in (("/opt/arbiter serve /w/model.gguf", 0),
                           ("bash /srv/bin/arbiter-nano.sh", 0),
                           ("/opt/arbiter run /w/model.gguf", 1)):
            done = self.lib("ours 42", path, PROCFS="/no/such/proc",
                            FAKE_PS=said)
            self.assertEqual(done.returncode, code, said)

    def test_ours_leaves_another_program_when_there_is_no_proc(self):
        path = tools_only(self.tmp, ps='echo "sleep 60"')
        done = self.lib("ours 42", path, PROCFS="/no/such/proc")
        self.assertNotEqual(done.returncode, 0)

    def test_ours_is_not_a_pid_ps_does_not_know(self):
        path = tools_only(self.tmp, ps="exit 1")
        done = self.lib("ours 42", path, PROCFS="/no/such/proc")
        self.assertNotEqual(done.returncode, 0)

    def test_ours_with_the_real_ps_finds_a_backend_and_not_a_sleep(self):
        backend = fake_backend(self)
        other = subprocess.Popen(["sleep", "60"])
        self.addCleanup(other.kill)
        path = os.environ["PATH"]
        self.assertEqual(self.lib(f"ours {backend}", path, PROCFS="/no/such/proc").returncode, 0)
        self.assertNotEqual(self.lib(f"ours {other.pid}", path, PROCFS="/no/such/proc").returncode, 0)

    def test_ours_reads_proc_where_there_is_one(self):
        # ps would say a backend. /proc says it is a sleep, and /proc answers.
        fake_proc = Path(self.tmp) / "proc"
        for pid in ("self", "42"):
            (fake_proc / pid).mkdir(parents=True)
            (fake_proc / pid / "cmdline").write_bytes(b"sleep\x0060\x00")
        path = tools_only(self.tmp, ps='echo "llama-server"')
        done = self.lib("ours 42", path, PROCFS=str(fake_proc))
        self.assertNotEqual(done.returncode, 0)

    def test_pid_on_port_asks_ss_where_there_is_one(self):
        path = tools_only(self.tmp, ss=f"echo '{self.SS_LINE}'", lsof="exit 1")
        done = self.lib("pid_on_port 8080", path)
        self.assertEqual(done.stdout.strip(), "4242", done.stderr)

    def test_pid_on_port_asks_lsof_when_there_is_no_ss(self):
        log = Path(self.tmp) / "lsof.log"
        path = tools_only(self.tmp, lsof=f'echo "$@" > "{log}"; echo 4242; echo 4243')
        done = self.lib("pid_on_port 8080", path)
        self.assertEqual(done.stdout.strip(), "4242", done.stderr)
        self.assertIn("-iTCP:8080", log.read_text())
        self.assertIn("-sTCP:LISTEN", log.read_text())

    def test_pid_on_port_names_nobody_for_a_free_port(self):
        path = tools_only(self.tmp, lsof="exit 1")
        done = self.lib("pid_on_port 8080", path)
        self.assertEqual(done.stdout.strip(), "")


class StartAll(unittest.TestCase):
    """start-all.sh in a root of its own: common.sh and run-lib.sh are stubs,
    so nothing starts."""

    def start_all(self, lib="", code=0, **env):
        root = Path(tempfile.mkdtemp(prefix="start-all-"))
        self.addCleanup(subprocess.run, ["rm", "-rf", str(root)])
        (root / "bin").mkdir()
        (root / "start-all.sh").write_text((BIN.parent / "start-all.sh").read_text())
        (root / "bin" / "common.sh").write_text(
            f'RUN={root}/run; ROUTER_PORT=1\n')
        (root / "bin" / "run-lib.sh").write_text(
            'backend_names() { :; }; alive() { return 1; }; '
            'start_backends() { echo "started ${1-}"; }; start_router() { echo router; }; '
            'start_released_backends() { echo "in ram but ${1-}"; }; '
            'card_model() { echo alpha; }; drop_ram_copies() { echo dropped ram; }\n' + lib)
        done = subprocess.run(["bash", str(root / "start-all.sh")],
                              env={"PATH": os.environ["PATH"], "HOME": str(root), **env},
                              capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode != 0, code != 0, done.stderr)
        return done.stdout

    def test_a_card_model_that_fails_starts_no_backend(self):
        # An empty model starts every row: every model on the one card.
        out = self.start_all("card_model() { return 1; }\n", code=1)
        self.assertNotIn("started", out)

    def test_start_all_drops_ram_copies_a_crash_left_before_it_starts(self):
        out = self.start_all()
        self.assertLess(out.index("dropped ram"), out.index("started alpha"))

    def test_the_other_models_start_in_ram_after_the_card_model_and_before_the_router(self):
        # Started after the router, a swap could come while one still loads.
        out = self.start_all()
        self.assertLess(out.index("started alpha"), out.index("in ram but alpha"))
        self.assertLess(out.index("in ram but alpha"), out.index("router"))


class RestartAll(unittest.TestCase):
    """restart-all.sh in a root of its own: common.sh, run-lib.sh and
    restart-backend.sh are stubs that say what they were asked."""

    def restart_all(self, card_model="echo alpha", code=0, **env):
        root = Path(tempfile.mkdtemp(prefix="restart-all-"))
        self.addCleanup(subprocess.run, ["rm", "-rf", str(root)])
        (root / "bin").mkdir()
        (root / "restart-all.sh").write_text((BIN.parent / "restart-all.sh").read_text())
        (root / "bin" / "common.sh").write_text(f"RUN={root}/run\n")
        lib = (BIN / "run-lib.sh").read_text()
        (root / "bin" / "keep-lib.sh").write_text((BIN / "keep-lib.sh").read_text())
        (root / "bin" / "run-lib.sh").write_text(
            lib + '\nbackend_rows() { printf "%s\\n" "$ROWS" | sed "/^$/d"; }\n'
            'alive() { [[ $1 == router || $1 == a0 ]]; }\n'
            f'card_model() {{ {card_model}; }}\n'
            'start_backend() { echo "start $1"; }\n')
        (root / "bin" / "restart-backend.sh").write_text('#!/bin/sh\necho "restart $1"\n')
        (root / "bin" / "restart-router.sh").write_text('#!/bin/sh\necho "restart router"\n')
        for script in ("restart-backend.sh", "restart-router.sh"):
            (root / "bin" / script).chmod(0o755)
        (root / "run").mkdir()
        (root / "run" / "card-loaded").write_text("alpha\n")
        done = subprocess.run(["bash", str(root / "restart-all.sh")],
                              env={"PATH": os.environ["PATH"], "HOME": str(root),
                                   "ROWS": TABLE, "DEFAULT_MODEL": "alpha", **env},
                              capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode != 0, code != 0, done.stderr)
        return [line for line in done.stdout.splitlines()
                if line.startswith(("start ", "restart "))]

    def test_a_card_model_that_fails_starts_no_backend(self):
        self.assertEqual(self.restart_all("return 1", code=1), [])

    def test_no_backend_of_a_swapped_out_model_starts(self):
        # beta is off the card: starting its rows put both models on it.
        self.assertEqual(self.restart_all(),
                         ["restart a0", "restart router"])

    def test_a_stopped_backend_of_the_card_model_starts(self):
        self.assertEqual(self.restart_all("echo beta"),
                         ["restart a0", "start b0", "start b1", "restart router"])


def fake_root(test):
    """A root of its own with run/, a fake curl that logs what it is asked of
    the router and answers /health with HEALTH (7: not up), and two backend
    scripts: lives.sh looks like a backend to `ours`, dies.sh exits at load."""
    root = Path(tempfile.mkdtemp(prefix="lifecycle-"))
    test.addCleanup(subprocess.run, ["rm", "-rf", str(root)])
    (root / "bin").mkdir()
    (root / "run").mkdir()
    (root / "bin" / "lives.sh").write_text("#!/bin/bash\nexec -a llama-server sleep 60\n")
    (root / "bin" / "dies.sh").write_text("#!/bin/sh\nexit 1\n")
    fake = root / "fake"
    fake.mkdir()
    (fake / "curl").write_text(
        '#!/bin/bash\nfor a; do case $a in http*) echo "$a" >> "$CURL_LOG";; esac; done\n'
        'for a; do [[ $a == */health ]] && exit ${HEALTH:-7}; done\n'
        'for a; do [[ $a == -w ]] && printf 200; done\nexit 0\n')
    for f in (root / "bin" / "lives.sh", root / "bin" / "dies.sh", fake / "curl"):
        f.chmod(0o755)
    test.addCleanup(lambda: [subprocess.run(["kill", "-9", f.read_text().strip()], capture_output=True)
                             for f in (root / "run").glob("*.pid")])
    return root


def root_env(root, **env):
    return {"PATH": f"{root / 'fake'}:{os.environ['PATH']}", "HOME": str(root),
            "ROOT": str(root), "RUN": str(root / "run"), "CURL_LOG": str(root / "curl.log"),
            **env}


class Lifecycle(unittest.TestCase):
    """One backend's start, stop and restart, through run-lib.sh itself."""

    def setUp(self):
        self.root = fake_root(self)
        self.run_dir = self.root / "run"
        if os.path.isdir("/dev/shm"):        # only the tests of RAM copies use it
            self.ram = Path(tempfile.mkdtemp(prefix="ram-copies-", dir="/dev/shm"))
            self.addCleanup(subprocess.run, ["rm", "-rf", str(self.ram)])

    def lib(self, script, **env):
        return subprocess.run(["bash", "-c", f'source "{BIN}/run-lib.sh"; {script}'],
                              env=root_env(self.root, **{"HEALTH": "0", **env}),
                              capture_output=True, text=True, timeout=60)

    def pid(self, name):
        return int((self.run_dir / f"{name}.pid").read_text())

    @needs_tmpfs
    def test_a_restart_records_what_a_stop_needs(self):
        """restart-backend.sh started its own copy and recorded no port and
        no RAM copies: the next stop could not find them."""
        done = self.lib(f"restart_backend a0 1 lives.sh LLAMA_NUMA_MIRROR=1:/m/={self.ram}/")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual((self.run_dir / "a0.port").read_text().strip(), "1")
        self.assertEqual((self.run_dir / "a0.ram").read_text().strip(), str(self.ram))

    @needs_tmpfs
    def test_a_restart_stops_the_old_server_and_keeps_the_ram_copies(self):
        # prime reuses a copy that is there: a restart that dropped them
        # copied the model into RAM again.
        old = fake_backend(self)
        (self.run_dir / "a0.pid").write_text(f"{old}\n")
        (self.run_dir / "a0.ram").write_text(f"{self.ram}\n")
        done = self.lib(f"restart_backend a0 1 lives.sh LLAMA_NUMA_MIRROR=1:/m/={self.ram}/")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertFalse(alive(old))
        self.assertTrue(alive(self.pid("a0")))
        self.assertTrue(self.ram.exists())

    def warmups(self):
        log = self.root / "curl.log"
        return [line for line in log.read_text().splitlines()
                if line.endswith("/completion")] if log.exists() else []

    def test_a_restart_warms_the_expert_split(self):
        """Unwarmed, the first real prefill paid the expert pin (about a
        minute). The router marked the backend down: 503s (18 Dec 2026)."""
        done = self.lib("restart_backend a0 1 lives.sh LLAMA_MOE_SPLIT=4096")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.warmups(), ["http://127.0.0.1:1/completion"])

    def test_a_swap_warms_each_backend_once(self):
        done = self.lib('backend_rows() { echo "a0 1 lives.sh ALIAS=alpha LLAMA_MOE_SPLIT=4096"; }; '
                        "start_backends alpha")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.warmups(), ["http://127.0.0.1:1/completion"])

    def test_a_backend_that_dies_at_load_fails_its_restart(self):
        done = self.lib("restart_backend a0 1 dies.sh", HEALTH="7")
        self.assertNotEqual(done.returncode, 0)

    @needs_tmpfs
    def test_a_restart_drops_the_ram_copies_its_launch_no_longer_names(self):
        # No record names the old folder after the restart: it stayed in RAM.
        old = Path(tempfile.mkdtemp(prefix="ram-old-", dir="/dev/shm"))
        self.addCleanup(subprocess.run, ["rm", "-rf", str(old)])
        (self.run_dir / "a0.ram").write_text(f"{old}\n")
        done = self.lib(f"restart_backend a0 1 lives.sh LLAMA_NUMA_MIRROR=1:/m/={self.ram}/")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertFalse(old.exists())
        self.assertTrue(self.ram.exists())

    def test_a_restart_reads_no_other_models_files(self):
        # place_copies read every file under MODELS, Qwen3.8's, for any row
        # with a NODE: a restart of Bonsai read Qwen3.8's weights. The row's
        # own prime places its own files.
        other = self.root / "models" / "Q8_0" / "other.gguf"
        other.parent.mkdir(parents=True)
        other.write_text("weights")
        log = self.root / "numactl.log"
        numactl = self.root / "fake" / "numactl"
        numactl.write_text(f'#!/bin/bash\necho "$*" >> "{log}"\n')
        numactl.chmod(0o755)
        done = self.lib("restart_backend a0 1 lives.sh NODE=0",
                        MODELS=str(self.root / "models"))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertNotIn("other.gguf", log.read_text() if log.exists() else "")

    def test_a_restart_on_a_port_something_else_holds_starts_nothing(self):
        pid, port = StopBackend.listener(self, "not-a-backend")
        done = self.lib(f"restart_backend a0 {port} lives.sh NODE=0")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("held", done.stderr)
        self.assertFalse((self.run_dir / "a0.pid").exists())
        self.assertTrue(alive(pid))

    def test_a_health_check_that_hangs_is_given_up(self):
        # A backend that takes the connection and never answers hung the
        # restart, with the backend drained.
        (self.root / "fake" / "curl").write_text(
            '#!/bin/bash\nfor a; do [[ $a == -m ]] && exit 28; done\nsleep 100\n')
        (self.run_dir / "a0.pid").write_text(f"{fake_backend(self)}\n")
        began = time.monotonic()
        done = self.lib("wait_for 1 a0 3")
        self.assertNotEqual(done.returncode, 0)
        self.assertLess(time.monotonic() - began, 30)

    def test_no_backend_starts_on_a_port_something_else_holds(self):
        pid, port = StopBackend.listener(self, "not-a-backend")
        done = self.lib(f"start_backend a0 {port} lives.sh")
        self.assertNotEqual(done.returncode, 0)
        self.assertIn("held", done.stderr)
        self.assertFalse((self.run_dir / "a0.pid").exists())
        self.assertTrue(alive(pid))


class RestartBackend(unittest.TestCase):
    """bin/restart-backend.sh with the real run-lib.sh. The row comes from a
    stub common.sh, and curl logs what the script asks the router."""

    def restart(self, script="dies.sh", root=None, **env):
        root = root or fake_root(self)
        for name in ("restart-backend.sh", "run-lib.sh", "keep-lib.sh"):
            (root / "bin" / name).write_text((BIN / name).read_text())
        (root / "bin" / "common.sh").write_text(
            f'RUN={root}/run\n'
            f'backend_row() {{ echo "a0 1 {script} ALIAS=alpha"; }}\n'
            'die() { echo "$*" >&2; exit 1; }\n')
        (root / "run" / "card-loaded").write_text(env.pop("CARD_LOADED", "alpha") + "\n")
        table = root / "backends.json"
        table.write_text(json.dumps([row("a0", 1, "alpha", script), row("b0", 2, "beta", script)]))
        env.update(ROUTER_BACKENDS=str(table), DEFAULT_MODEL="alpha",
                   PYTHONPATH=str(BIN))
        done = subprocess.run(["bash", str(root / "bin" / "restart-backend.sh"), "a0"],
                              env=root_env(root, **env),
                              capture_output=True, text=True, timeout=60)
        self.out = done.stdout
        self.started = (root / "run" / "a0.pid").exists()
        log = root / "curl.log"
        return done.returncode, [line.rsplit("/router/", 1)[1]
                                 for line in log.read_text().splitlines()
                                 if "/router/" in line] if log.exists() else []

    def test_a_backend_that_does_not_come_up_is_put_back_in_service(self):
        """Drained means "coming back": turns wait for it without a limit.
        Left drained and down, every turn only it can read hung until its
        client gave up. In service and down, they get a 503 at once."""
        code, said = self.restart()
        self.assertEqual(code, 1)
        self.assertEqual(said, ["drain/a0", "resume/a0"])

    def test_keep_drained_leaves_a_backend_that_came_up_drained(self):
        code, said = self.restart("lives.sh", HEALTH="0", KEEP_DRAINED="1")
        self.assertEqual(code, 0)
        self.assertEqual(said, ["drain/a0"])

    def test_keep_drained_leaves_a_backend_that_stays_down_drained(self):
        """The caller tries the start again. In service and down between two
        tries, the turns that wait got a 503."""
        code, said = self.restart(KEEP_DRAINED="1")
        self.assertEqual(code, 1)
        self.assertEqual(said, ["drain/a0"])

    def test_a_backend_that_came_up_is_put_back_in_service(self):
        code, said = self.restart("lives.sh", HEALTH="0")
        self.assertEqual(code, 0)
        self.assertEqual(said, ["drain/a0", "resume/a0"])

    def test_a_row_off_the_card_is_left_to_the_next_swap(self):
        """A row of a model the card does not hold is swapped out. Started,
        it put two models on the card: CUDA out of memory, and a false "its
        turns get a 503" (18 Dec 2026)."""
        code, said = self.restart("lives.sh", HEALTH="0", CARD_LOADED="beta")
        self.assertEqual(code, 0)
        self.assertEqual(said, [])
        self.assertFalse(self.started)
        self.assertIn("not on the card", self.out)

    def test_a_row_on_the_card_restarts(self):
        code, said = self.restart("lives.sh", HEALTH="0", CARD_LOADED="alpha")
        self.assertEqual(code, 0)
        self.assertEqual(said, ["drain/a0", "resume/a0"])


class Swap(unittest.TestCase):

    def test_a_swap_primes_the_new_model(self):
        # PRIME=0 left the weights the page cache lost on disk, and the
        # model read them a page at a time while it generated: 3 tok/s on
        # the test machine after a swap (11 Dec 2026).
        root = Path(tempfile.mkdtemp(prefix="swap-"))
        self.addCleanup(subprocess.run, ["rm", "-rf", str(root)])
        (root / "bin").mkdir()
        (root / "bin" / "swap-model.sh").write_text((BIN / "swap-model.sh").read_text())
        (root / "bin" / "common.sh").write_text(":\n")
        (root / "bin" / "run-lib.sh").write_text(
            'stop_backends() { :; }; start_backends() { echo "PRIME=${PRIME-unset}"; }\n')
        done = subprocess.run(["bash", str(root / "bin" / "swap-model.sh"), "alpha", "beta"],
                              # The router's own start skipped the prime: a swap
                              # inherited it, and never primed (11 Dec 2026).
                              env={"PATH": os.environ["PATH"], "HOME": str(root), "PRIME": "0"},
                              capture_output=True, text=True, timeout=30)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("PRIME=unset", done.stdout)


@needs_tmpfs
class RamCopies(unittest.TestCase):
    """A mirror copy in tmpfs is RAM the kernel cannot evict. start-all drops
    what a crash left, before it starts anything."""

    def setUp(self):
        self.run_dir = Path(tempfile.mkdtemp(prefix="card-ram-"))
        self.addCleanup(subprocess.run, ["rm", "-rf", str(self.run_dir)])
        self.ram = Path(tempfile.mkdtemp(prefix="ram-copies-", dir="/dev/shm"))
        self.addCleanup(subprocess.run, ["rm", "-rf", str(self.ram)])
        self.disk = Path(tempfile.mkdtemp(prefix="disk-copies-", dir="/var/tmp"))
        self.addCleanup(subprocess.run, ["rm", "-rf", str(self.disk)])
        for top in (self.ram, self.disk):
            (top / "Q8_0").mkdir()
            (top / "Q8_0" / "m.gguf").write_text("w")

    def rows(self):
        return (f"a0 8080 qwen-mtp.sh ALIAS=alpha LLAMA_NUMA_MIRROR=1:/m/={self.ram}/\n"
                f"b0 8081 qwen-mtp.sh ALIAS=beta LLAMA_NUMA_MIRROR=1:/m/={self.disk}/\n")

    def test_the_tmpfs_itself_is_never_removed(self):
        rows = "a0 8080 qwen-mtp.sh ALIAS=alpha LLAMA_NUMA_MIRROR=1:/m/=/dev/shm/\n"
        code, _, err = run_lib("drop_ram_copies", self.run_dir, ROWS=rows)
        self.assertEqual(code, 0, err)
        self.assertTrue(Path("/dev/shm").is_dir())
        self.assertTrue(self.ram.exists())

    def test_drop_ram_copies_drops_every_rows(self):
        code, _, err = run_lib("drop_ram_copies", self.run_dir, ROWS=self.rows())
        self.assertEqual(code, 0, err)
        self.assertFalse(self.ram.exists())
        self.assertTrue(self.disk.exists())


if __name__ == "__main__":
    unittest.main()
