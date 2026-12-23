"""tools/check_build/card.py: how a hold begins, and when a client waits."""
import fcntl
import os
import signal
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_build_fakes import CardCase, alive, card, script, server  # noqa: E402


class Hold(CardCase):
    def test_the_block_has_an_empty_card_and_the_live_server_comes_back_after_it(self):
        before = self.live_pid()
        with self.the_card().hold("a", 3600) as live:
            self.assertFalse(alive(before))
            self.assertEqual(self.router.card.held, "alpha")
            self.assertFalse(self.lock_is_free())
            self.assertEqual(self.events(), ["hold alpha", "drain a"])
        self.assertEqual(self.events(), ["hold alpha", "drain a", "restart a", "resume a", "release"])
        self.assert_live_again(before)
        self.assertEqual((live.name, live.model, live.port), ("a", "alpha", self.live_port))
        self.assertEqual(live.args[1:], [f"{self.root}/live/llama-server", "--port", str(self.live_port)])
        self.assertEqual(live.env["ROUTER"], self.router.url)

    def test_no_server_that_starts_in_the_hold_keeps_the_lock_or_ignores_sigterm(self):
        row = {"name": "a", "model": "alpha", "launch": "launch.sh"}
        with self.the_card().hold("a", 3600):
            with server.TestServer(row, self.root / "new" / "llama-server", self.test_port, self.root / "slots",
                                   {}, self.root) as s:
                self.assert_clean(s.pid)
        self.assert_clean(self.live_pid())

    def assert_clean(self, pid):
        files = [os.readlink(f) for f in Path(f"/proc/{pid}/fd").iterdir()]
        self.assertNotIn(str(self.root / "gap.lock"), files)
        ignored = int(Path(f"/proc/{pid}/status").read_text().split("SigIgn:")[1].split()[0], 16)
        self.assertFalse(ignored >> (signal.SIGTERM - 1) & 1)

    def test_it_waits_until_no_request_runs(self):
        self.router.card.enter("alpha")
        threading.Timer(0.4, lambda: (self.router.note("reply"), self.router.card.leave())).start()
        with self.the_card().hold("a", 3600):
            pass
        self.assertEqual(self.events()[:2], ["reply", "hold alpha"])

    def test_a_router_that_is_never_quiet_gives_the_hold_all_the_same(self):
        self.router.card.enter("alpha")
        self.router.on_drain = self.router.card.leave       # a drain waits for the running turn
        with self.the_card(quiet_limit=0.2).hold("a", 3600):
            pass
        self.assertIn("hold alpha", self.events())

    def test_the_gap_files_and_the_lock_go_before_the_hold(self):
        # The router's checkout, and the one that the tool itself is in.
        for name in ("run/router-restart-wanted", "run/cpu-gap-wanted", "worktree/run/cpu-gap-wanted"):
            wanted = script(self.root / name, "")
            threading.Timer(0.4, lambda: (self.router.note("gap"), wanted.unlink())).start()
            with self.the_card().hold("a", 3600):
                pass
            self.assertEqual(self.events()[:2], ["gap", "hold alpha"])
            self.events_file.write_text("")
        lock = open(self.root / "gap.lock", "a")
        fcntl.flock(lock, fcntl.LOCK_EX)
        threading.Timer(0.4, lambda: (self.router.note("unlock"), lock.close())).start()
        with self.the_card().hold("a", 3600):
            pass
        self.assertEqual(self.events()[:2], ["unlock", "hold alpha"])

    def test_a_gap_file_that_nobody_serves_stops_counting_for_the_whole_run(self):
        script(self.root / "run" / "cpu-gap-wanted", "")
        the_card = self.the_card(gap_limit=0.3)
        for limit in (10, 0.2):
            began = time.monotonic()
            the_card.lock.take().close()
            self.assertLess(time.monotonic() - began, limit)

    def test_a_hold_of_another_is_waited_for_and_not_released(self):
        self.router.card.hold("alpha", 60)
        threading.Timer(0.4, lambda: (self.router.note("other ends"), self.router.card.release())).start()
        with self.the_card(quiet_limit=0).hold("a", 3600):
            pass
        self.assertEqual(self.events()[:3], ["other ends", "hold alpha", "drain a"])

    def test_a_drain_that_the_router_refuses_leaves_the_live_server_alone(self):
        self.router.drain_code, before = 409, self.live_pid()
        with self.assertRaisesRegex(card.CardError, "drain"):
            self.the_card().hold("a", 3600).__enter__()
        self.assertEqual(self.events(), ["hold alpha", "drain a", "resume a", "release"])
        self.assertEqual(self.live_pid(), before)
        self.assertTrue(alive(before))

    def test_a_live_server_that_is_refused_is_not_drained(self):
        before = self.live_pid()

        def accept(live):
            raise card.CardError(f"not {live.port}")
        with self.assertRaisesRegex(card.CardError, f"not {self.live_port}"):
            self.the_card().hold("a", 3600, accept).__enter__()
        self.assertEqual(self.events(), ["hold alpha", "release"])
        self.assertEqual(self.live_pid(), before)
        self.assertTrue(alive(before))

    def test_a_row_that_the_router_does_not_have_is_an_error(self):
        with self.assertRaisesRegex(card.CardError, "nobody"):
            self.the_card().hold("nobody", 3600).__enter__()
        self.assertEqual(self.events(), [])


class ClientWaits(CardCase):
    def request(self, model):
        def run():
            self.router.card.enter(model)
            self.router.card.leave()
        threading.Thread(target=run, daemon=True).start()

    def test_only_the_hold_itself_is_no_client(self):
        the_card = self.the_card()
        with the_card.hold("a", 3600):
            self.assertFalse(the_card.client_waits())

    def test_a_request_for_another_model(self):
        the_card = self.the_card()
        with the_card.hold("a", 3600):
            self.request("beta")
            self.wait(the_card.client_waits)

    def test_a_client_that_comes_during_the_drain_keeps_the_live_server(self):
        before = self.live_pid()

        def client():
            self.request("beta")
            self.wait(lambda: self.router.card.waiting["beta"])
        self.router.on_drain = client
        with self.assertRaises(card.ClientWaits):
            self.the_card().hold("a", 3600).__enter__()
        self.assertEqual(self.events()[:4], ["hold alpha", "drain a", "resume a", "release"])
        self.assertEqual(self.live_pid(), before)
        self.assertTrue(alive(before))

    def test_a_request_for_this_model(self):
        the_card = self.the_card()
        with the_card.hold("a", 3600):
            self.router.card.enter("alpha")
            self.assertTrue(the_card.client_waits())
            self.router.card.leave()

    def test_a_hold_that_the_router_lost_must_be_left_too(self):
        the_card = self.the_card()
        with the_card.hold("a", 3600):
            self.router.card.release()
            self.assertTrue(the_card.client_waits())
            self.router.card.hold("alpha", 60)      # another's, for the same model
            self.assertTrue(the_card.client_waits())

    def test_a_router_that_does_not_answer_must_be_left_too(self):
        the_card = self.the_card()
        with the_card.hold("a", 3600):
            self.router.silent = 1
            self.assertFalse(the_card.client_waits())
            self.router.silent = 10 ** 6
            self.assertTrue(the_card.client_waits())
            self.router.silent = 0


if __name__ == "__main__":
    unittest.main()
