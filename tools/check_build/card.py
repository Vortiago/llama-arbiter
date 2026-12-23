"""The card hold, and the way back to the live server.

    card = Card(router_url, lock_path, root)
    with card.hold("gpu_a", 3600) as live:
        ...                         # the live server is down, the card is empty

A hold takes the lock file, holds the card in the router, drains the row and
stops its server. Every way out of the block stops what the block started,
starts the live row again and releases the card. While the row is drained, its
chats wait in the router. A token count or a health call does not wait: it
gets a 503.
"""
import atexit
import contextlib
import dataclasses
import os
import re
import signal
import subprocess
import time
import urllib.parse
from pathlib import Path

from .gap_lock import GapLock
from .router_api import CardError, Router
from .server import clean_env, healthy, stop_process


class ClientWaits(Exception):
    """A client waits for the card. Leave the block, and take the hold again later."""


class HoldEnds(Exception):
    """The hold is nearly over. Past its end the router may load another model."""


@dataclasses.dataclass
class Live:
    name: str
    model: str
    port: int
    args: list
    env: dict


def pid_on_port(port):
    out = subprocess.run(["ss", "-ltnpH", f"sport = :{port}"], capture_output=True, text=True).stdout
    found = re.search(r"pid=(\d+)", out)
    return int(found[1]) if found else None


def started_by(pid):
    """Every process below this one."""
    parent = {}
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            parent[int(stat.parent.name)] = int(stat.read_text().rsplit(")", 1)[1].split()[1])
        except OSError:
            pass
    below, last = set(), {pid}
    while last:
        last = {child for child, up in parent.items() if up in last} - below
        below |= last
    return below


def hold_of(state):
    """What tells one hold from another: its model and its end."""
    return state["card"]["held"], state["card"]["hold_until"]


class Card:
    def __init__(self, router_url, lock_path, root, margin=400, again=30, poll=5, quiet=20, quiet_limit=900,
                 gap_limit=2400, say=None):
        """`margin`: seconds that the way back needs before the hold ends.
        `quiet`: a hold starts once the router had no request for so long, and
        after `quiet_limit` seconds in any case. `gap_limit`: see GapLock."""
        self.root = Path(root)
        self.lock = GapLock(lock_path, self.root, poll, gap_limit)
        self.router = Router(router_url, poll)
        self.margin, self.again, self.poll = margin, again, poll
        self.quiet, self.quiet_limit = quiet, quiet_limit
        self.write = say or (lambda text: print(time.strftime("[%H:%M:%S] ") + text, flush=True))
        self.held = None        # hold_of() our hold, once the router gave it

    def say(self, text):
        """The way back also says what it does. A reader that is gone must not stop it."""
        with contextlib.suppress(OSError, ValueError):
            self.write(text)

    def hold(self, row_name, seconds, accept=lambda live: None):
        """`accept(live)` raises when the live server is not the right one.
        Nothing was drained or stopped then."""
        return Hold(self, row_name, seconds, accept)

    def client_waits(self):
        """Must the block end soon? A client waits for another model or for
        this one, or the router does not have this hold any more."""
        try:
            state = self.router.state(tries=3)
        except CardError:
            return True
        if self.held and hold_of(state) != self.held:
            return True
        card = state["card"]
        # A hold counts as one running request.
        return sum(card["waiting"].values()) > 0 or card["running"] > (1 if card["held"] else 0)

    def check_clients(self):
        if self.client_waits():
            raise ClientWaits("a client waits")


class Hold:
    """One hold. Use it from the main thread: it takes the signals."""

    def __init__(self, card, name, seconds, accept):
        if seconds <= card.margin:
            raise ValueError(f"a hold needs more than {card.margin} s, its margin for the way back")
        self.card, self.router, self.say = card, card.router, card.say
        self.name, self.seconds, self.accept = name, seconds, accept
        self.model = self.port = self.lock = self.noted = None
        self.asked = self.drained = self.stopped = self.leaving = self.left = False

    def __enter__(self):
        self.before = started_by(os.getpid())
        atexit.register(self._leave)        # for a signal between two lines of a `with`
        self.signals = {}
        for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP, signal.SIGQUIT, signal.SIGALRM):
            # nohup ignores SIGHUP, and an ignored signal stays ignored.
            if sig == signal.SIGALRM or signal.getsignal(sig) is not signal.SIG_IGN:
                self.signals[sig] = signal.signal(sig, self._on_signal)
        try:
            return self._take()
        except BaseException:
            self._leave()
            raise

    def __exit__(self, *error):
        self._leave()

    def _on_signal(self, sig, frame):
        if sig == signal.SIGALRM:
            if not self.leaving:
                raise HoldEnds(f"the hold of {self.seconds:g} s for {self.name} is nearly over")
        elif self.leaving:
            self.noted = sig
        else:
            self.leaving = True
            raise SystemExit(128 + sig)

    def _take(self):
        row = next((r for r in self.router.state()["backends"] if r["name"] == self.name), None)
        if row is None:
            raise CardError(f"the router has no backend {self.name}")
        self.model, self.port = row["model"], urllib.parse.urlsplit(row["url"]).port
        self.lock = self.card.lock.take()
        self._wait_quiet()
        self._ask()
        pid = self._wait_ready()
        live = Live(self.name, self.model, self.port,
                    [os.fsdecode(a) for a in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")[:-1]],
                    dict(os.fsdecode(e).split("=", 1)
                         for e in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0") if b"=" in e))
        self.accept(live)
        self.say(f"{self.name}: drain and stop the live server ({pid})")
        self.drained = True
        code, reply = self.router.call(f"/router/drain/{self.name}", post=True, timeout=1900)
        if code != 200:
            raise CardError(f"the router did not drain {self.name}: {reply}")
        self.card.check_clients()       # a live server that still runs serves them at once
        self.stopped = True
        stop_process(pid, 90)
        return live

    def _wait_quiet(self):
        end, since = time.monotonic() + self.card.quiet_limit, None
        while (now := time.monotonic()) < end:
            card = self.router.state()["card"]
            busy = card["running"] or card["swap_to"] or sum(card["waiting"].values())
            since = None if busy else since or now
            if since and now - since >= self.card.quiet:
                return
            time.sleep(self.card.poll)

    def _ask(self):
        """Take the card. The router has one hold at a time: another's hold ends first."""
        self.say(f"{self.name}: hold the card for {self.model}")
        end = time.monotonic() + 3600
        while time.monotonic() < end:
            if self.router.state()["card"]["held"] is None:
                self.asked = True
                code, reply = self.router.call(f"/router/hold/{urllib.parse.quote(self.model)}?seconds={self.seconds}",
                                               post=True, timeout=3600)
                if code == 200:
                    signal.setitimer(signal.ITIMER_REAL, self.seconds - self.card.margin, self.card.again)
                    self.card.held = self.model, self.router.state()["card"]["hold_until"]
                    return
                self.asked = False
                if code != 409:
                    raise CardError(f"the router gave no hold for {self.model}: {reply}")
            time.sleep(self.card.poll)
        raise CardError("another hold keeps the card")

    def _wait_ready(self):
        end = time.monotonic() + 900
        while time.monotonic() < end:
            card = self.router.state()["card"]
            if card["loaded"] == card["held"] == self.model and not card["swap_to"] and healthy(self.port):
                pid = pid_on_port(self.port)
                if pid:
                    return pid
            time.sleep(self.card.poll)
        raise CardError(f"{self.name} is not ready: the card has {card['loaded']}, held for {card['held']}")

    def _leave(self):
        """The way out. It runs once, and a signal does not stop it."""
        self.leaving = True
        if self.left:
            return
        self.left = True
        signal.setitimer(signal.ITIMER_REAL, 0)
        try:
            for pid in sorted(started_by(os.getpid()) - self.before):
                stop_process(pid, 120)
        finally:
            try:
                self._bring_back()
            finally:
                self._let_go()
        if self.noted:
            raise SystemExit(128 + self.noted)

    def _bring_back(self):
        up = False
        try:
            up = self.stopped and self._start_live()
        finally:
            # The start script resumes the row too. A row that stays drained keeps its clients waiting for ever.
            if self.drained and not up:
                self.router.post_until(f"/router/resume/{self.name}", lambda state: not any(
                    row["draining"] for row in state["backends"] if row["name"] == self.name))

    def _start_live(self):
        """Is the live server up again? No, when the card has another model now."""
        for _ in range(3):
            if self._moved():
                self.say(f"the card has another model now, {self.name} is not started")
                return False
            try:
                if self._restart():
                    return True
            except Exception as why:    # noqa: BLE001 - the next try can still work
                self.say(f"{self.name}: {type(why).__name__}: {why}")
        raise CardError(f"the live server is down. Start it: bin/restart-backend.sh {self.name}")

    def _moved(self):
        try:
            card = self.router.state()["card"]
        except CardError:
            return False
        return card["loaded"] != self.model or card["swap_to"] is not None

    def _restart(self):
        self.say(f"{self.name}: start the live server")
        key = {k: os.environ[k] for k in ("ROUTER_CONTROL_KEY",) if k in os.environ}
        # Its own session: Ctrl-C goes to every process of the terminal's group.
        done = subprocess.run([self.card.root / "bin" / "restart-backend.sh", self.name], start_new_session=True,
                              env=clean_env(ROUTER=self.router.url, **key), cwd=self.card.root, text=True,
                              stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.say(" / ".join(done.stdout.strip().splitlines()[-2:]))
        return done.returncode == 0 and any(healthy(self.port) for _ in range(3))

    def _let_go(self):
        try:
            # A hold that the router did not give yet can still arrive, so its release does not look first.
            if self.asked and (self.card.held is None or self._ours(self.router.state())):
                self.router.post_until("/router/release", lambda state: not self._ours(state))
        finally:
            self.card.held = None
            if self.lock:
                self.lock.close()
            for sig, old in self.signals.items():
                signal.signal(sig, old or signal.SIG_DFL)
            atexit.unregister(self._leave)

    def _ours(self, state):
        return hold_of(state) == self.card.held if self.card.held else state["card"]["held"] == self.model
