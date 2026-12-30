"""tools/check_build/card.py: every way out of a hold brings the live server back."""
import os
import signal
import subprocess
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_build_fakes import ROOT, CardCase, alive, card, server  # noqa: E402

CHILD = f"""
import signal, sys, time
# A test run in the background of a script ignores both, and its children would too.
signal.signal(signal.SIGINT, signal.default_int_handler)
signal.signal(signal.SIGQUIT, signal.SIG_DFL)
sys.path.insert(0, {str(ROOT / "tools")!r})
from pathlib import Path
from check_build import gap_lock
from check_build.card import Card
from check_build.server import TestServer
url, root, port = sys.argv[1:4]
gap_lock.CHECKOUT = Path(root)
row = {{"name": "a", "model": "alpha", "launch": "launch.sh"}}
with Card(url, root + "/gap.lock", root, poll=0.05, quiet=0).hold("a", 3600):
    with TestServer(row, root + "/new/llama-server", port, root + "/out/slots", {{}}, root) as s:
        print(s.pid, flush=True)
        time.sleep(60)
"""


class TheWayOut(CardCase):
    def test_an_exception_in_the_block(self):
        before = self.live_pid()
        with self.assertRaises(card.ClientWaits):
            with self.the_card().hold("a", 3600):
                raise card.ClientWaits()
        self.assert_live_again(before)

    def test_a_process_that_the_block_left_ends_before_the_live_server_starts(self):
        with self.the_card().hold("a", 3600):
            left = subprocess.Popen(["bash", "-c", "sleep 60; true"])
            self.wait(lambda: len(card.started_by(left.pid)) == 1)
            tree = [left.pid, *card.started_by(left.pid)]
        self.assertEqual([alive(pid) for pid in tree], [False, False])
        left.wait()

    def test_a_test_server_that_never_comes_up(self):
        before = self.live_pid()
        row = {"name": "a", "model": "alpha", "launch": "launch.sh FAKE=hangs"}
        with self.assertRaises(server.ServerFailed):
            with self.the_card().hold("a", 3600):
                with server.TestServer(row, self.root / "new" / "llama-server", self.test_port,
                                       self.root / "slots", {}, self.root, limit=0.5):
                    self.fail("the block ran")
        self.assert_live_again(before)

    def test_a_card_that_moved_to_another_model_gets_no_second_server(self):
        for moved in ({"loaded": "beta"}, {"swap_to": "beta"}):
            with self.subTest(moved):
                with self.the_card().hold("a", 3600):
                    self.router.card.release()
                    for name, value in moved.items():
                        setattr(self.router.card, name, value)
                self.assertEqual(self.events(), ["hold alpha", "drain a", "resume a"])
                self.assertEqual(self.router.draining, set())
                self.assertTrue(self.lock_is_free())
            self.router.card.loaded, self.router.card.swap_to = "alpha", None
            subprocess.run([self.root / "bin" / "restart-backend.sh", "a"], check=True, capture_output=True,
                           env={"PATH": os.environ["PATH"], "ROUTER": self.router.url})
            self.events_file.write_text("")

    def test_a_router_that_does_not_answer_for_a_moment(self):
        before = self.live_pid()
        with self.the_card().hold("a", 3600):
            self.router.silent = 3
        self.assert_live_again(before)

    def test_a_restart_that_fails_is_tried_again(self):
        before = self.live_pid()
        (self.root / "failures").write_text("1\n")
        with self.the_card().hold("a", 3600):
            pass
        self.assertEqual(self.events().count("restart a"), 2)
        self.assert_live_again(before)

    def test_a_row_stays_drained_between_two_tries(self):
        """In service and down, the router answers its chats with a 503."""
        (self.root / "failures").write_text("1\n")
        with self.the_card().hold("a", 3600):
            pass
        events = self.events()
        self.assertGreater(events.index("resume a"), len(events) - 1 - events[::-1].index("restart a"))

    def test_a_restart_that_raises_is_tried_again(self):
        before, tries = self.live_pid(), []
        real = card.Hold._restart

        def restart(hold):
            tries.append(hold)
            if len(tries) == 1:
                raise OSError("no memory for a process")
            return real(hold)
        with mock.patch.object(card.Hold, "_restart", restart):
            with self.the_card().hold("a", 3600):
                pass
        self.assertEqual(len(tries), 2)
        self.assert_live_again(before)

    def test_a_live_server_that_stays_down_is_said_and_nothing_stays_held_or_drained(self):
        self.assert_down_and_free(lambda: (self.root / "failures").write_text("1\n2\n3\n"))

    def test_a_restart_script_that_is_gone_leaves_nothing_held_or_drained(self):
        self.assert_down_and_free((self.root / "bin" / "restart-backend.sh").unlink)

    def assert_down_and_free(self, breaks):
        with self.assertRaisesRegex(card.CardError, "restart-backend.sh a"):
            with self.the_card().hold("a", 3600):
                breaks()
        self.assertIsNone(self.router.card.held)
        self.assertEqual(self.router.draining, set())
        self.assertTrue(self.lock_is_free())

    def test_the_hold_of_another_is_not_released(self):
        with self.the_card().hold("a", 3600):
            self.router.card.release()
            self.router.card.hold("alpha", 60)
        self.assertEqual(self.router.card.held, "alpha")
        self.assertNotIn("release", self.events())
        self.assertTrue(self.lock_is_free())

    def test_output_that_fails_does_not_stop_the_way_back(self):
        before = self.live_pid()
        for error in (BrokenPipeError, ValueError):
            def say(text):
                raise error("nobody reads this")
            with self.the_card(say=say).hold("a", 3600):
                pass
            self.assert_live_again(before)

    def test_the_block_ends_before_the_hold_does(self):
        # The test gives the signal of the timer, so that it comes in the block and not on the way to it.
        before = self.live_pid()
        with mock.patch.object(signal, "setitimer") as timer:
            with self.assertRaises(card.HoldEnds):
                with self.the_card(margin=20, again=5).hold("a", 60):
                    timer.assert_called_once_with(signal.ITIMER_REAL, 40, 5)
                    signal.raise_signal(signal.SIGALRM)
                    self.fail("the block went on")
        self.assert_live_again(before)

    def test_a_block_that_hides_the_end_of_the_hold_hears_it_again(self):
        with self.assertRaises(card.HoldEnds):
            with self.the_card(margin=59.7, again=0.2).hold("a", 60):
                for _ in range(2):
                    try:
                        time.sleep(20)
                    except card.HoldEnds:
                        pass
                time.sleep(20)

    def test_a_hold_shorter_than_its_margin_is_refused(self):
        with self.assertRaises(ValueError):
            self.the_card().hold("a", 400)

    def test_the_signals_are_the_callers_again_and_an_ignored_one_stays_ignored(self):
        own = signal.signal(signal.SIGHUP, signal.SIG_IGN)
        self.addCleanup(signal.signal, signal.SIGHUP, own)
        before = signal.getsignal(signal.SIGTERM)
        with self.the_card().hold("a", 3600):
            self.assertIs(signal.getsignal(signal.SIGHUP), signal.SIG_IGN)
            self.assertIsNot(signal.getsignal(signal.SIGTERM), before)
        self.assertIs(signal.getsignal(signal.SIGTERM), before)


class ASignal(CardCase):
    def child(self):
        child = subprocess.Popen([sys.executable, "-c", CHILD, self.router.url, str(self.root), str(self.test_port)],
                                 stdout=subprocess.PIPE, text=True)
        self.addCleanup(child.stdout.close)
        self.addCleanup(self.end, child)
        return child

    def end(self, child):
        """A test that failed leaves the child and its test server."""
        if child.poll() is None:
            for pid in (child.pid, *card.started_by(child.pid)):
                os.kill(pid, signal.SIGKILL)
            child.wait()

    def pid_of_the_test_server(self, child):
        line = child.stdout.readline()
        while not line.strip().isdigit():
            self.assertTrue(line, "the child ended before its test server was up")
            line = child.stdout.readline()
        return int(line)

    def test_a_signal_stops_the_test_server_and_brings_the_live_one_back(self):
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGQUIT):
            with self.subTest(sig):
                before, child = self.live_pid(), self.child()
                pid = self.pid_of_the_test_server(child)
                child.send_signal(sig)
                self.assertEqual(self.code_of(child), 128 + sig)
                self.assertFalse(alive(pid))
                self.assertEqual(self.events()[-3:], ["restart a", "resume a", "release"])
                self.assert_live_again(before)

    def test_a_reader_of_the_output_that_ended_does_not_stop_the_way_back(self):
        # Ctrl-C ends `check-build.py run | tee log` on both sides, and tee is faster.
        before, child = self.live_pid(), self.child()
        pid = self.pid_of_the_test_server(child)
        child.stdout.close()
        child.send_signal(signal.SIGINT)
        self.code_of(child)
        self.assertFalse(alive(pid))
        self.assertEqual(self.events()[-3:], ["restart a", "resume a", "release"])
        self.assert_live_again(before)

    def test_a_second_signal_does_not_stop_the_way_back(self):
        (self.root / "slow").touch()
        before, child = self.live_pid(), self.child()
        self.wait(lambda: server.healthy(self.test_port))
        child.send_signal(signal.SIGTERM)
        self.wait(lambda: "restart a" in self.events())
        child.send_signal(signal.SIGINT)
        child.send_signal(signal.SIGTERM)
        self.assertGreater(self.code_of(child), 128)
        self.assert_live_again(before)

    def test_a_signal_while_the_hold_waits_withdraws_the_hold(self):
        self.router.card.loaded = "beta"
        self.router.swap_ends.clear()
        child = self.child()
        self.wait(lambda: "swap alpha" in self.events())
        child.send_signal(signal.SIGTERM)
        self.assertEqual(self.code_of(child), 143)
        self.router.swap_ends.set()
        self.wait(lambda: self.router.card.running == 0 and self.router.card.held is None)
        self.assertEqual(self.events(), ["hold alpha", "swap alpha", "release"])


if __name__ == "__main__":
    unittest.main()
