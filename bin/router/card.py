"""Models that take turns on one card.

With CARD_TURNS=1 only one model's backends run at a time: the card holds
one model. Each model keeps its own pool (router/models.py). A request for
the loaded model goes on. A request for another model waits:

- The swap runs when the loaded model has no request running.
- When a request has waited max_wait seconds, the loaded model takes no new
  request, so its running ones end and the swap comes.
- One swap serves every waiting request of that model.
- A failed swap answers its waiters with an error and loads the old model
  again.
- A hold (a benchmark) waits as if it had waited max_wait already, so the
  loaded model closes at once. Once in, it keeps the card for its model, open
  to that model's requests, until release().

The swap itself is the caller's (__main__): park the old model's caches,
stop its backends and start the new model's.
"""
import bisect
import threading
import time

from .store.events import EventLog


class SwapFailed(Exception):
    """The swap to the model a request waits for did not come up."""


class Card:
    def __init__(self, models, loaded, swap, max_wait=300.0, events=None):
        """`models` in the router's order. swap(old, new) loads the new model
        and raises if it did not come up."""
        if loaded not in models:
            raise ValueError(f"loaded model {loaded!r} is not one of {list(models)}")
        self.models = list(models)
        self.loaded = loaded
        self.swap = swap
        self.max_wait = float(max_wait)
        self.events = events or EventLog(on=False)
        self.cv = threading.Condition()
        self.running = 0
        self.waiting = {m: [] for m in self.models}   # arrival times, oldest first
        self.swap_to = None                           # the model a swap is loading
        self.failed = {}                              # model -> (when, message)
        self.held = None                              # the model a hold keeps
        self.hold_count = 0                           # holds so far, to time each out

    def _deadline(self):
        """When the loaded model closes: the oldest other request reaches
        max_wait. None when no other model waits."""
        heads = [times[0] for m, times in self.waiting.items()
                 if times and m != self.loaded]
        return min(heads) + self.max_wait if heads else None

    def _next(self):
        """The model to load next: the one whose request waited longest."""
        heads = [(times[0], m) for m, times in self.waiting.items()
                 if times and m != self.loaded]
        return min(heads)[1] if heads else None

    def enter(self, want=None, first=False):
        """Wait until `want` (None: any) is loaded and open. Returns the model
        to run on; call leave() after the turn. Raises SwapFailed when the
        swap this request waited for failed. `first`: wait as if max_wait
        had passed already."""
        if want is not None and want not in self.waiting:
            raise ValueError(f"no model {want!r}")
        with self.cv:
            key = want or self.loaded
            arrived = time.monotonic() - (self.max_wait if first else 0.0)
            bisect.insort(self.waiting[key], arrived)
            try:
                while True:
                    fail = self.failed.get(want)
                    if fail and arrived <= fail[0]:
                        raise SwapFailed(fail[1])
                    now = time.monotonic()
                    deadline = self._deadline()
                    open_ = (self.held == self.loaded or deadline is None
                             or now < deadline)
                    if self.swap_to is None and open_ and want in (None, self.loaded):
                        self.running += 1
                        return self.loaded
                    if self.swap_to is None and self.running == 0 and want == self._next():
                        self._swap_to(want)
                        continue
                    # A notify comes with every change but one: the clock
                    # reaching the deadline.
                    self.cv.wait(deadline - now if open_ and deadline else None)
            finally:
                self.waiting[key].remove(arrived)
                self.cv.notify_all()

    def leave(self):
        with self.cv:
            self.running -= 1
            self.cv.notify_all()

    def hold(self, model, seconds=1800.0):
        """Take the card for `model` and keep it until release(), or until
        `seconds` pass: a benchmark that dies must not keep the others
        waiting. Returns once the model is loaded. One hold at a time."""
        with self.cv:
            if self.held is not None:
                raise ValueError(f"the card is held for {self.held} already")
            self.held = model
            self.hold_count += 1
            mine = self.hold_count
        try:
            self.enter(model, first=True)
        except BaseException:
            with self.cv:
                self.held = None
                self.cv.notify_all()
            raise
        timer = threading.Timer(seconds, self.release, kwargs={"which": mine})
        timer.daemon = True
        timer.start()
        return model

    def release(self, which=None):
        """End the hold: any, or only hold number `which`. False when there
        was none to end."""
        with self.cv:
            if self.held is None or which not in (None, self.hold_count):
                return False
            self.held = None
        self.leave()
        return True

    def _swap_to(self, new):
        """Called with the lock held; drops it while the swap runs."""
        old, started = self.loaded, time.monotonic()
        waiters = len(self.waiting[new])
        oldest = round(started - self.waiting[new][0], 1)
        self.swap_to = new
        self.cv.release()
        error = None
        try:
            self.swap(old, new)
        except Exception as e:   # noqa: BLE001 - any failure goes to the waiters
            error = f"loading {new} failed: {e}"
            try:
                self.swap(new, old)
            except Exception as e2:   # noqa: BLE001
                error += f"; loading {old} again failed too: {e2}"
        finally:
            self.cv.acquire()
        self.swap_to = None
        if error is None:
            self.loaded = new
            self.failed.pop(new, None)
        else:
            self.failed[new] = (time.monotonic(), error)
        seconds = round(time.monotonic() - started, 2)
        self.events.write("swap", **{"from": old}, to=new, ok=error is None,
                          seconds=seconds, waiters=waiters, oldest_wait=oldest,
                          error=error)
        print(f"[router] swap {old} -> {new}: "
              + ("done" if error is None else error) + f" in {seconds} s", flush=True)
        self.cv.notify_all()

    def status(self):
        with self.cv:
            now = time.monotonic()
            deadline = self._deadline()
            return {"models": list(self.models), "loaded": self.loaded,
                    "swap_to": self.swap_to, "held": self.held,
                    "running": self.running, "max_wait": self.max_wait,
                    "next": self._next(),
                    "closes_in": (None if self.held == self.loaded or deadline is None
                                  else round(max(0.0, deadline - now), 1)),
                    "waiting": {m: len(t) for m, t in self.waiting.items()},
                    "oldest_wait": {m: round(now - t[0], 1) if t else 0
                                    for m, t in self.waiting.items()}}
