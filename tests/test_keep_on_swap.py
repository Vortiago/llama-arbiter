"""A row with KEEP=1 stays in RAM across a swap (bin/keep-lib.sh): the swap
releases the card and takes it again, in the same process, and falls back
to a stop and a full start when either fails.

The backends are processes that look like backends to `ours`, and a fake
curl answers the card routes and /health as each case says. No model
loads.
"""
import os
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ports import free_ports  # noqa: E402
from test_card_scripts import RestartBackend, alive, fake_backend, fake_root, root_env  # noqa: E402
from test_end_to_end import wait_for  # noqa: E402
from test_launch_scripts import write_meminfo  # noqa: E402

BIN = Path(__file__).resolve().parent.parent / "bin"

# Answers by path. RELEASE_CODE and TAKE_CODE are the status of the card
# routes, 000 for no answer. HEALTH is the state /health says: ok is 200,
# any other state is 503 with that state in the body. arbiter answers 411
# to a POST without a Content-Length, and curl sends one only with data:
# `-X POST` alone made the first live release and take fail (31 Dec 2026).
FAKE_CURL = r"""#!/bin/bash
url=; fail=0; said=0; data=0
for a; do
  case $a in http*) url=$a ;; -w) said=1 ;; -d|--data*) data=1 ;; -*f*) [[ $a == -* && $a != --* ]] && fail=1 ;; esac
done
echo "$url" >> "$CURL_LOG"
case $url in
  */card/release) code=${RELEASE_CODE:-200}; (( data )) || code=411 ;;
  */card/take) code=${TAKE_CODE:-200}; (( data )) || code=411 ;;
  */health)
    state=${HEALTH:-ok}
    echo "{\"status\":\"$state\"}"
    [[ $state == ok ]] || (( ! fail )) || exit 22
    exit 0 ;;
  *) code=200 ;;
esac
(( said )) && printf %s "$code"
[[ $code == 000 ]] && exit 28
exit 0
"""

# Stops on TERM, and then says MemAvailable is FREE_AFTER kB: the memory a
# stopped backend gives back.
HOLDER = """#!/bin/bash
trap '[[ -n ${FREE_AFTER:-} ]] && printf "MemAvailable: %s kB\\n" "$FREE_AFTER" > "$MEMINFO"; exit 0' TERM
while :; do sleep 0.05; done
"""

GIB = 2 ** 20                       # kB


class Keep(unittest.TestCase):

    def setUp(self):
        self.root = fake_root(self)
        self.run_dir = self.root / "run"
        (self.root / "fake" / "curl").write_text(FAKE_CURL)
        (self.root / "holder.sh").write_text(HOLDER)
        self.meminfo = self.root / "meminfo"
        self.free(500)
        self.port = free_ports(4)

    def free(self, gib):
        write_meminfo(self.meminfo, gib)

    def lib(self, script, rows="", **env):
        """Source run-lib.sh with `rows` as the table, then run `script`."""
        return subprocess.run(
            ["bash", "-c", f'source "{BIN}/run-lib.sh"; '
             'backend_rows() { printf "%s\\n" "$ROWS" | sed "/^$/d"; }; ' + script],
            env=root_env(self.root, ROWS=rows, MEMINFO=str(self.meminfo), **env),
            capture_output=True, text=True, timeout=60)

    def asked(self):
        log = self.root / "curl.log"
        return [line.split("/", 3)[-1] for line in log.read_text().splitlines()] \
            if log.exists() else []

    def running(self, name, pid=None, released_at=None, model=None):
        """A backend `name` that runs, with its pid file. With released_at, it
        gave the card back at that unix time."""
        pid = pid or fake_backend(self)
        (self.run_dir / f"{name}.pid").write_text(f"{pid}\n")
        if released_at is not None:
            (self.run_dir / f"{name}.released").write_text(f"{released_at} {model}\n")
        return pid

    def holder(self, free_after_gib=None):
        """A backend process that says how much memory is free once it stops.
        Not a child of the test, as fake_backend."""
        env = {"MEMINFO": str(self.meminfo)}
        if free_after_gib is not None:
            env["FREE_AFTER"] = str(free_after_gib * GIB)
        out = subprocess.run(
            ["bash", "-c", f'(exec -a llama-server bash "{self.root / "holder.sh"}") '
             '>/dev/null 2>&1 & echo $!'],
            env={**os.environ, **env}, capture_output=True, text=True, check=True)
        pid = int(out.stdout)
        self.addCleanup(lambda: subprocess.run(["kill", "-9", str(pid)], capture_output=True))
        return pid

    def pid(self, name):
        return int((self.run_dir / f"{name}.pid").read_text())

    def row(self, name, port, model, *words):
        return f"{name} {port} lives.sh ALIAS={model} " + " ".join(words) + "\n"


class Release(Keep):
    """The old model of a swap: bin/swap-model.sh runs stop_backends."""

    def test_a_kept_row_gives_the_card_back_and_stays_in_ram(self):
        pid = self.running("a0")
        done = self.lib("stop_backends alpha", self.row("a0", self.port, "alpha", "KEEP=1"))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(alive(pid))
        self.assertEqual(self.pid("a0"), pid, "the process keeps its pid file")
        self.assertEqual(self.asked(), ["card/release"])
        since, model = (self.run_dir / "a0.released").read_text().split()
        self.assertEqual(model, "alpha")
        self.assertTrue(since.isdigit())

    def test_a_refused_release_stops_the_backend(self):
        # 404: the model has no card adapter. 409: a take still runs. 500:
        # the card memory did not come back. 000: no answer in time.
        for code in ("404", "409", "500", "000"):
            with self.subTest(code=code):
                pid = self.running("a0")
                done = self.lib("stop_backends alpha", self.row("a0", self.port, "alpha", "KEEP=1"),
                                RELEASE_CODE=code)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertTrue(wait_for(lambda: not alive(pid)))
                self.assertFalse((self.run_dir / "a0.released").exists())

    def test_a_row_without_keep_stops_as_before(self):
        pid = self.running("a0")
        done = self.lib("stop_backends alpha", self.row("a0", self.port, "alpha"))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(wait_for(lambda: not alive(pid)))
        self.assertEqual(self.asked(), [])

    def test_keep_0_stops_as_before(self):
        pid = self.running("a0")
        done = self.lib("stop_backends alpha",
                        self.row("a0", self.port, "alpha", "KEEP=1", "KEEP=0"))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(wait_for(lambda: not alive(pid)))
        self.assertEqual(self.asked(), [])


class Take(Keep):
    """The new model of a swap: bin/swap-model.sh runs start_backends."""

    def test_a_released_row_takes_the_card_in_the_same_process(self):
        pid = self.running("b0", released_at=100, model="beta")
        done = self.lib("start_backends beta", self.row("b0", self.port, "beta", "KEEP=1"))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(self.pid("b0"), pid)
        self.assertTrue(alive(pid))
        self.assertEqual(self.asked(), ["card/take", "health"],
                         "the take, then /health once it answered")
        self.assertFalse((self.run_dir / "b0.released").exists())
        self.assertNotIn("starting b0", done.stdout)

    def test_a_failed_take_stops_the_process_and_starts_it_again(self):
        # 500: the take failed and the card is given back. 409: a release
        # still runs. 404: no card adapter. 000: no answer in time.
        for code in ("500", "409", "404", "000"):
            with self.subTest(code=code):
                old = self.running("b0", released_at=100, model="beta")
                done = self.lib("start_backends beta", self.row("b0", self.port, "beta", "KEEP=1"),
                                TAKE_CODE=code)
                self.assertEqual(done.returncode, 0, done.stderr)
                self.assertTrue(wait_for(lambda: not alive(old)))
                self.assertNotEqual(self.pid("b0"), old)
                self.assertTrue(alive(self.pid("b0")))
                self.assertIn("starting b0", done.stdout)
                self.assertFalse((self.run_dir / "b0.released").exists())
                subprocess.run(["kill", "-9", str(self.pid("b0"))], capture_output=True)

    def test_a_kept_row_that_does_not_run_starts(self):
        done = self.lib("start_backends beta", self.row("b0", self.port, "beta", "KEEP=1"))
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("starting b0", done.stdout)
        self.assertNotIn("card/take", self.asked())

    def test_a_row_without_keep_is_never_taken(self):
        # Only start_backend's own port check stops a second start here.
        self.running("b0")
        done = self.lib("start_backends beta", self.row("b0", self.port, "beta"))
        self.assertNotIn("card/take", self.asked())
        self.assertIn("starting b0", done.stdout)


class Room(Keep):
    """A full start of a row with NEED_GIB stops released backends, the one
    released longest ago first, until MemAvailable covers NEED_GIB."""

    def start(self, need=200, model="beta"):
        return self.lib(f"start_backend b0 {self.port} lives.sh ALIAS={model} NEED_GIB={need}")

    def test_the_backend_released_longest_ago_stops_first(self):
        self.free(10)
        old = self.running("a0", self.holder(free_after_gib=300), released_at=100, model="alpha")
        new = self.running("c0", self.holder(), released_at=200, model="gamma")
        done = self.start()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(wait_for(lambda: not alive(old)))
        self.assertTrue(alive(new), "the memory was there after the first stop")
        self.assertFalse((self.run_dir / "a0.released").exists())
        self.assertTrue((self.run_dir / "c0.released").exists())

    def test_without_enough_memory_every_released_backend_stops_oldest_first(self):
        self.free(10)
        new = self.running("c0", self.holder(), released_at=200, model="gamma")
        old = self.running("a0", self.holder(), released_at=100, model="alpha")
        done = self.start()
        self.assertTrue(wait_for(lambda: not alive(old) and not alive(new)))
        said = done.stdout
        self.assertLess(said.index("stopping a0"), said.index("stopping c0"))
        self.assertIn("starting b0", said, "the launch says what memory is short")

    def test_enough_memory_stops_nothing(self):
        self.free(300)
        pid = self.running("a0", self.holder(), released_at=100, model="alpha")
        done = self.start()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(alive(pid))

    def test_a_row_without_need_gib_stops_nothing(self):
        self.free(1)
        pid = self.running("a0", self.holder(), released_at=100, model="alpha")
        done = self.lib(f"start_backend b0 {self.port} lives.sh ALIAS=beta")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(alive(pid))

    def test_a_released_backend_of_the_model_that_starts_stays(self):
        # Its row is the next one the swap takes.
        self.free(10)
        pid = self.running("b1", self.holder(), released_at=100, model="beta")
        done = self.start()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(alive(pid))

    def test_a_backend_on_the_card_is_never_stopped_for_room(self):
        self.free(10)
        pid = self.running("a0", self.holder())
        self.start()
        self.assertTrue(alive(pid))

    def test_a_released_mark_of_a_process_that_ended_is_dropped(self):
        self.free(10)
        (self.run_dir / "a0.pid").write_text("999999\n")
        (self.run_dir / "a0.released").write_text("100 alpha\n")
        done = self.start()
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertFalse((self.run_dir / "a0.released").exists())


class StartReleased(Keep):
    """A row with KEEP=1 and START_RELEASED=1 of a model off the card starts
    in RAM, without the card, when the machine starts."""

    def test_the_rows_of_the_other_models_start_released(self):
        rows = (self.row("a0", self.port, "alpha", "KEEP=1", "START_RELEASED=1")
                + self.row("b0", self.port + 1, "beta", "KEEP=1", "START_RELEASED=1")
                + self.row("c0", self.port + 2, "gamma", "KEEP=1")
                + self.row("d0", self.port + 3, "delta", "START_RELEASED=1"))
        done = self.lib("start_released_backends alpha", rows, HEALTH="released")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual(sorted(p.stem for p in self.run_dir.glob("*.pid")), ["b0"])
        self.assertEqual((self.run_dir / "b0.released").read_text().split()[1], "beta")

    def test_the_launch_is_told_to_start_released(self):
        probe = self.root / "bin" / "probe.sh"
        probe.write_text('#!/bin/bash\necho "$START_RELEASED|$BACKEND_ROW" > "$RUN/said"\n'
                         "exec -a llama-server sleep 60\n")
        probe.chmod(0o755)
        rows = f"b0 {self.port} probe.sh ALIAS=beta KEEP=1 START_RELEASED=1\n"
        done = self.lib("start_released_backends alpha", rows, HEALTH="released")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual((self.run_dir / "said").read_text().split("|")[0], "1")

    def test_a_start_for_the_card_turns_start_released_off(self):
        """Started released on the card, the backend would never say /health
        200, and the start would wait for it."""
        probe = self.root / "bin" / "probe.sh"
        probe.write_text('#!/bin/bash\necho "${START_RELEASED-unset}|$BACKEND_ROW" > "$RUN/said"\n'
                         "exec -a llama-server sleep 60\n")
        probe.chmod(0o755)
        done = self.lib(f"start_backend b0 {self.port} probe.sh ALIAS=beta KEEP=1 START_RELEASED=1")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual((self.run_dir / "said").read_text().strip(),
                         "0|ALIAS=beta KEEP=1 START_RELEASED=1 START_RELEASED=0")

    def test_a_start_released_that_never_says_released_fails(self):
        done = self.lib("launch_backend ram b0 {0} lives.sh ALIAS=beta KEEP=1 "
                        "START_RELEASED=1".format(self.port), HEALTH="loading",
                        RELEASED_START_LIMIT="1")
        self.assertNotEqual(done.returncode, 0)
        self.assertFalse((self.run_dir / "b0.released").exists())


class Restart(Keep):
    """A released backend takes the card in the same process at its next
    swap. Left running, it never ran a new build or row."""

    def probe(self):
        probe = self.root / "bin" / "probe.sh"
        probe.write_text('#!/bin/bash\necho "$START_RELEASED" > "$RUN/said"\n'
                         "exec -a llama-server sleep 60\n")
        probe.chmod(0o755)

    def test_a_released_backend_starts_again_in_ram(self):
        self.probe()
        old = self.running("a0", released_at=100, model="alpha")
        done = self.lib(f"restart_backend a0 {self.port} probe.sh ALIAS=alpha KEEP=1",
                        HEALTH="released")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(wait_for(lambda: not alive(old)))
        self.assertTrue(alive(self.pid("a0")))
        self.assertEqual((self.run_dir / "said").read_text().strip(), "1")
        since, model = (self.run_dir / "a0.released").read_text().split()
        self.assertEqual(model, "alpha")
        self.assertGreater(int(since), 100)
        self.assertNotIn("card/take", self.asked())

    def test_a_backend_on_the_card_starts_again_for_the_card(self):
        self.probe()
        self.running("a0")
        done = self.lib(f"restart_backend a0 {self.port} probe.sh ALIAS=alpha KEEP=1")
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertEqual((self.run_dir / "said").read_text().strip(), "0")
        self.assertFalse((self.run_dir / "a0.released").exists())

    def test_restart_backend_sh_restarts_a_released_row_off_the_card(self):
        old = self.running("a0", released_at=100, model="alpha")
        code, said = RestartBackend.restart(self, "lives.sh", root=self.root,
                                            CARD_LOADED="beta", HEALTH="released")
        self.assertEqual(code, 0)
        self.assertEqual(said, [], "a released backend serves no turns: no drain")
        self.assertTrue(wait_for(lambda: not alive(old)))
        self.assertTrue(alive(self.pid("a0")))
        self.assertTrue((self.run_dir / "a0.released").exists())


class StopAll(Keep):

    def test_stop_all_stops_a_released_backend(self):
        pid = self.running("a0", released_at=100, model="alpha")
        done = subprocess.run(["bash", str(BIN.parent / "stop-all.sh")],
                              env={"PATH": os.environ["PATH"], "HOME": str(self.root),
                                   "RUN": str(self.run_dir),
                                   "CONFIG_LOCAL": str(self.root / "no-config.sh")},
                              capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertTrue(wait_for(lambda: not alive(pid)))
        self.assertFalse((self.run_dir / "a0.released").exists())
        self.assertFalse((self.run_dir / "a0.pid").exists())


if __name__ == "__main__":
    unittest.main()
