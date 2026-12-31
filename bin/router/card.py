"""Models that take turns on one card.

Only one model's backends run at a time: the card holds one model. Each
model keeps its own pool (router/models.py). A request for the loaded model
goes on. A request for another model waits:

- The swap runs when the loaded model has no request running: at once once
  its card time is over, and during its card time after `idle` seconds with
  nothing running, since an agent's next request follows its last reply
  within seconds.
- Each model has a card time of `card_time` seconds from the moment it came
  onto the card. Once its card time is over and another model waits, it
  takes no new request, so its running ones end and the swap comes. A model
  swapped in gets its whole card time, however long the others have
  waited.
- The next model is the one whose request has waited longest.
- One swap serves every waiting request of that model.
- A request waits with no deadline, as it does for a slot, until its client
  leaves. Then it leaves the queue, and is no reason to swap.
- A failed swap answers its waiters with an error and loads the old model
  again, with a second try when the first fails.
- A card hold (a benchmark) goes first and closes the loaded model at once.
  Once in, it keeps the card for its model, open to that model's requests,
  until release().

The swap itself is the caller's (__main__): park the old model's caches,
stop its backends and start the new model's.
"""
import bisect
import threading
import time

from .store.events import EventLog


class SwapFailed(Exception):
    """The swap to the model a request waits for did not come up."""


class ClientGone(Exception):
    """The client left while its request waited for its model."""


# How often a waiting request looks whether its client is still there.
ALIVE_EVERY = 1.0

# Tries to load the old model again after a failed swap. The second try
# only follows a quick failure, as a script that ends at once: a try that took
# longer, as a start that hangs to its limit, would fail as slowly again while
# every waiter waits.
SWAP_BACK_TRIES = 2
SWAP_BACK_RETRY_WITHIN = 60.0


class Card:
    def __init__(self, models, loaded, swap, card_time=900.0, idle=60.0, events=None,
                 hold_seconds=1800.0, usual=None):
        """`models` in the router's order. swap(old, new) loads the new model
        and raises if it did not come up. It returns the seconds it parked,
        or None. usual() returns the usual swap time of each model
        (learn_usual_swap)."""
        if loaded not in models:
            raise ValueError(f"loaded model {loaded!r} is not one of {list(models)}")
        self.models = list(models)
        self.loaded = loaded
        self.swap = swap
        self.card_time = float(card_time)
        self.card_time_began = time.monotonic()       # when the loaded model came on
        self.idle = float(idle)
        self.idle_since = self.card_time_began        # when its last request ended
        self.events = events or EventLog(on=False)
        self.cv = threading.Condition()
        self.running = 0
        self.waiting = {m: [] for m in self.models}   # arrival times, oldest first
        self.swap_to = None                           # the model a swap is loading
        self.swap_began = None                        # when that swap began
        self.swap_since = None                        # the same, in unix time
        self.swapped = 0.0                            # seconds every ended swap took
        self.failed = {}                              # model -> (when, message)
        self.held = None                              # the model a hold keeps
        self.hold_count = 0                           # holds so far, to time each out
        self.hold_entered = 0                         # the hold number that is in
        self.hold_since = None                        # when that hold took the card
        self.hold_until = None                        # when that hold ends by itself
        self.hold_seconds = float(hold_seconds)       # how long a hold lasts by default
        self.left = {}                                # key -> (arrival, when its client left)
        self.usual = usual
        self.usual_swap = {}                          # model -> its usual swap seconds

    def _deadline(self):
        """When the loaded model closes: at the end of its card time, or at
        once for a card hold that waits. None when no other model waits."""
        if self.held not in (None, self.loaded):
            return self.card_time_began
        if self._next() is None:
            return None
        return self.card_time_began + self.card_time

    def _next(self):
        """The model to load next: a hold's, else the one whose request
        waited longest."""
        if self.held not in (None, self.loaded):
            return self.held
        heads = [(times[0], m) for m, times in self.waiting.items()
                 if times and m != self.loaded]
        return min(heads)[1] if heads else None

    def enter(self, want=None, alive=None, wait=True, key=None):
        """Wait until `want` (None: any) is loaded and open. Returns the model
        to run on; call leave() after the turn. Raises SwapFailed when the
        swap this request waited for failed, and ClientGone when alive()
        turns False while it waits. With wait=False, None when it would
        wait or swap."""
        if want is not None and want not in self.waiting:
            raise ValueError(f"no model {want!r}")
        with self.cv:
            queue = want or self.loaded
            came = arrived = time.monotonic()
            # A retry of a request whose client left within a card time keeps
            # the first try's place. A swap that failed before it came is
            # still no answer to it.
            self.left = {k: v for k, v in self.left.items() if came - v[1] < self.card_time}
            if key is not None and key in self.left:
                arrived = self.left.pop(key)[0]
            bisect.insort(self.waiting[queue], arrived)
            try:
                while True:
                    if alive is not None and not alive():
                        if key is not None:
                            self.left[key] = (arrived, time.monotonic())
                        raise ClientGone()
                    fail = self.failed.get(want)
                    if fail and came <= fail[0]:
                        raise SwapFailed(fail[1])
                    now = time.monotonic()
                    deadline = self._deadline()
                    open_ = (self.held == self.loaded or deadline is None
                             or now < deadline)
                    if self.swap_to is None and open_ and want in (None, self.loaded):
                        self.running += 1
                        return self.loaded
                    if not wait:
                        return None
                    handover = (deadline if deadline is None or now >= deadline
                                else min(deadline, self.idle_since + self.idle))
                    if (self.swap_to is None and self.running == 0 and want == self._next()
                            and handover is not None and now >= handover):
                        self._swap_to(want)
                        continue
                    # A notify comes with every change but two: the clock
                    # reaching the deadline, and the client leaving. A hold
                    # keeps the card open past its deadline: a wait for that
                    # deadline then returns at once, and the loop spins.
                    waits = [w for w in (deadline - now if open_ and deadline
                                         and deadline > now else None,
                                         handover - now if self.running == 0 and handover
                                         and handover > now else None,
                                         ALIVE_EVERY if alive is not None else None)
                             if w is not None]
                    self.cv.wait(min(waits) if waits else None)
            finally:
                self.waiting[queue].remove(arrived)
                self.cv.notify_all()

    def leave(self):
        with self.cv:
            self.running -= 1
            if self.running == 0:
                self.idle_since = time.monotonic()
            self.cv.notify_all()

    def hold(self, model, seconds=None):
        """Take the card for `model` and keep it until release(), or until
        `seconds` (default hold_seconds) pass: a benchmark that dies must not
        keep the others waiting. Returns once the model is loaded. One card
        hold at a time."""
        seconds = self.hold_seconds if seconds is None else seconds
        with self.cv:
            if self.held is not None:
                raise ValueError(f"the card is held for {self.held} already")
            self.held = model
            self.hold_count += 1
            mine = self.hold_count
        try:
            # A release before the hold is in withdraws it from the queue.
            self.enter(model, alive=lambda: self.held == model and self.hold_count == mine)
        except BaseException as err:
            with self.cv:
                if self.hold_count == mine:           # not a newer hold's
                    self.held = None
                self.cv.notify_all()
            if isinstance(err, ClientGone):
                raise ValueError(f"the hold for {model} was released before it "
                                 "took the card") from None
            raise
        with self.cv:
            # release() leaves only for a hold that is in. One that came in
            # after its release gives its place back here.
            withdrawn = self.held != model or self.hold_count != mine
            if not withdrawn:
                self.hold_entered = mine
                self.hold_since = time.time()
                self.hold_until = self.hold_since + seconds
        if withdrawn:
            self.leave()
            raise ValueError(f"the hold for {model} was released before it took the card")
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
            self.held = self.hold_since = self.hold_until = None
            entered = self.hold_entered == self.hold_count
            self.cv.notify_all()
        if entered:
            self.leave()
        return True

    def _swap_to(self, new):
        """Called with the lock held; drops it while the swap runs."""
        old, started = self.loaded, time.monotonic()
        waiters = len(self.waiting[new])
        oldest = round(started - self.waiting[new][0], 1)
        self.swap_to = new
        self.swap_began, self.swap_since = started, time.time()
        self.cv.release()
        error = parked = None
        try:
            parked = self.swap(old, new)
        except Exception as e:   # noqa: BLE001 - any failure goes to the waiters
            error = f"loading {new} failed: {e}"
            for _ in range(SWAP_BACK_TRIES):
                began = time.monotonic()
                try:
                    self.swap(new, old)
                    break
                except Exception as e2:   # noqa: BLE001
                    error += f"; loading {old} again failed too: {e2}"
                if time.monotonic() - began > SWAP_BACK_RETRY_WITHIN:
                    break
        finally:
            self.cv.acquire()
        ended = time.monotonic()
        took = ended - started
        self.swap_to = self.swap_began = self.swap_since = None
        self.swapped += took
        self.card_time_began = self.idle_since = ended
        if error is None:
            self.loaded = new
            self.failed.pop(new, None)
        else:
            self.failed[new] = (ended, error)
        # The park is normal operation: the swap seconds count only what
        # the swap adds. The swap clock above counts both.
        seconds = round(took - (parked or 0.0), 2)
        self.events.write("swap", **{"from": old}, to=new, ok=error is None,
                          seconds=seconds, waiters=waiters, oldest_wait=oldest,
                          park_seconds=None if parked is None else round(parked, 2),
                          error=error)
        print(f"[router] swap {old} -> {new}: "
              + ("done" if error is None else error) + f" in {seconds} s", flush=True)
        self.learn_usual_swap()
        self.cv.notify_all()

    def learn_usual_swap(self):
        """Read the usual swap times again, on a thread: a first read of the
        event log takes seconds. Returns the thread, or None with no
        usual()."""
        if self.usual is None:
            return None

        def run():
            try:
                usual = dict(self.usual())
            except Exception as e:   # noqa: BLE001 - keep the last ones
                print(f"[router] reading the usual swap times failed: {e}", flush=True)
                return
            with self.cv:
                self.usual_swap = usual
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread

    def swap_seconds(self):
        """Seconds spent swapping since the start, the running swap
        included. A request's swap wait is its growth while it waited."""
        with self.cv:
            running = (time.monotonic() - self.swap_began
                       if self.swap_began is not None else 0.0)
            return self.swapped + running

    def status(self):
        with self.cv:
            now = time.monotonic()
            deadline = self._deadline()
            return {"models": list(self.models), "loaded": self.loaded,
                    "swap_to": self.swap_to, "held": self.held,
                    # Times, not counts of seconds: a count changes on every
                    # read, and the streams send what changed.
                    "swap_since": self.swap_since, "hold_since": self.hold_since,
                    "hold_until": self.hold_until, "hold_seconds": self.hold_seconds,
                    "running": self.running, "card_time": self.card_time, "idle": self.idle,
                    "next": self._next(), "usual_swap": dict(self.usual_swap),
                    "closes_in": (None if self.held == self.loaded or deadline is None
                                  else round(max(0.0, deadline - now), 1)),
                    "waiting": {m: len(t) for m, t in self.waiting.items()},
                    "oldest_wait": {m: round(now - t[0], 1) if t else 0
                                    for m, t in self.waiting.items()}}
