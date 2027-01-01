"""Models that take turns on one card.

Only one model's backends run at a time: the card holds one model. Each
model keeps its own pool (router/models.py). A request for the loaded model
goes on. A request for another model waits:

- The card lets a request in (admit) once its model is loaded and open.
  The request then looks for a slot in its model's pool. It counts as
  running only once it has a slot (Place.seat). Until then it is queued
  for its model.
- A request that names no served model runs on the loaded model. It
  counts as running from the moment it is let in: it never goes back to
  the queue, so it never causes a swap.
- The swap runs as soon as the loaded model has no request running or
  queued (user, 31 Dec 2026): several sessions each getting progress beats
  one session finishing while the others wait.
- Each model has a card time of `card_time` seconds from the moment it came
  onto the card. Once its card time is over and another model waits, the
  card is closed to it:
  - Its requests on a slot finish. Then the swap comes.
  - Its requests with no slot yet take none. They go back to the card's
    queue with their first arrival (user, 1 Jan 2027), and wait there in
    arrival order with the other models' requests.
  A model swapped in gets its whole card time, however long the others
  have waited.
- The next model is the one whose request has waited longest.
- One swap serves every waiting request of that model.
- A request waits with no deadline, as it does for a slot, until its client
  leaves. Then it leaves the queue, and is no reason to swap.
- A failed swap answers its waiters with an error and loads the old model
  again, with a second try when the first fails. The failed model waits a
  card time before it is tried again.
- A card hold (a benchmark) goes first and closes the loaded model at once.
  Once in, it keeps the card for its model, open to that model's requests,
  until release(). A hold needs no slot: it runs from the moment it is in.

The swap itself is the caller's (__main__): park the old model's caches,
stop its backends and start the new model's.
"""
import bisect
import threading
import time
from collections import deque

from .store.events import EventLog


class SwapFailed(Exception):
    """The swap to the model a request waits for did not come up."""


class ClientGone(Exception):
    """The client left while its request waited for its model."""


# The ended swaps the status gives, so the dashboard can tell a swap in a wait.
LAST_SWAPS = 8

# How often a waiting request looks whether its client is still there.
ALIVE_EVERY = 1.0

# Tries to load the old model again after a failed swap. The second try
# only follows a quick failure, as a script that ends at once: a try that took
# longer, as a start that hangs to its limit, would fail as slowly again while
# every waiter waits.
SWAP_BACK_TRIES = 2
SWAP_BACK_RETRY_WITHIN = 60.0


class Card:
    def __init__(self, models, loaded, swap, card_time=900.0, events=None,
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
        self.events = events or EventLog(on=False)
        self.cv = threading.Condition()
        self.running = 0                              # requests on a slot, and a hold
        # Arrival times, oldest first: the requests that wait for the card to
        # let them in, and those let in that have no slot yet.
        self.waiting = {m: [] for m in self.models}
        self.inside = {m: [] for m in self.models}
        self.swap_to = None                           # the model a swap is loading
        self.swap_began = None                        # when that swap began
        self.swap_since = None                        # the same, in unix time
        self.swapped = 0.0                            # seconds every ended swap took
        self.swaps = deque(maxlen=LAST_SWAPS)         # the last ones that ended, oldest first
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
        waited longest. A model whose swap failed waits a card time first:
        each try of a broken model costs a swap and a swap back."""
        if self.held not in (None, self.loaded):
            return self.held
        now = time.monotonic()
        heads = [(self._oldest(m), m) for m in self.models
                 if self._oldest(m) is not None and m != self.loaded
                 and self._retry_at(m) <= now]
        return min(heads)[1] if heads else None

    def _oldest(self, model):
        """When the oldest request of `model` with no slot came, or None."""
        return min([q[model][0] for q in (self.waiting, self.inside) if q[model]],
                   default=None)

    def _open(self, deadline, now):
        """True while the loaded model takes new work: before its deadline,
        or past it with a hold of its own."""
        return self.held == self.loaded or deadline is None or now < deadline

    def _retry_at(self, model):
        """When a model whose swap failed may be tried again."""
        fail = self.failed.get(model)
        return fail[0] + self.card_time if fail else 0.0

    def admit(self, want=None, alive=None, wait=True, key=None):
        """Wait until `want` (None: any) is loaded and open. Returns the
        request's Place in the queue of the model it runs on. Raises
        SwapFailed when the swap this request waited for failed, and
        ClientGone when alive() turns False while it waits. With wait=False,
        None when it would wait or swap."""
        with self.cv:
            return self._admit(want, alive, wait, key)

    def enter(self, want=None, alive=None, wait=True, key=None):
        """admit, and run at once: for work that needs no slot, as a card
        hold. Returns the model to run on; call leave() after."""
        with self.cv:
            place = self._admit(want, alive, wait, key)
            if place is None:
                return None
            if not place.seated:
                self._seat(place)      # in the same hold of the lock as admit
            return place.model

    def _admit(self, want, alive, wait, key):
        """admit, called with the lock held once: a swap drops it."""
        if want is not None and want not in self.waiting:
            raise ValueError(f"no model {want!r}")
        queue = want or self.loaded
        came = arrived = time.monotonic()
        # A retry of a request whose client left within a card time keeps
        # the first try's place. A swap that failed before it came is still
        # no answer to it.
        self.left = {k: v for k, v in self.left.items() if came - v[1] < self.card_time}
        if key is not None and key in self.left:
            arrived = self.left.pop(key)[0]
        bisect.insort(self.waiting[queue], arrived)
        try:
            model = self._wait_for(want, arrived, came, alive, wait, key)
        finally:
            self.waiting[queue].remove(arrived)
            self.cv.notify_all()
        if model is None:
            return None
        bisect.insort(self.inside[model], arrived)
        place = Place(self, model, arrived, key)
        if want is None:
            # It runs on whatever model is loaded. Back in the queue it would
            # wait for this one by name, and swap it in again.
            self._seat(place)
        return place

    def leave(self):
        """The end of work that enter() let in."""
        with self.cv:
            self.running -= 1
            self.cv.notify_all()

    def _wait_for(self, want, arrived, came, alive, wait, key):
        """Called with the lock held. Wait until `want` (None: any) is loaded
        and open, and return that model. None with wait=False when it would
        wait. `arrived` is the request's place in the queue, `came` when this
        wait began."""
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
            open_ = self._open(deadline, now)
            if self.swap_to is None and open_ and want in (None, self.loaded):
                return self.loaded
            if not wait:
                return None
            # Open, the loaded model keeps the card while it has a request
            # queued. Closed, only its requests on a slot keep it.
            busy = self.running or (open_ and self._oldest(self.loaded) is not None)
            if (self.swap_to is None and not busy and want == self._next()
                    and deadline is not None):
                self._swap_to(want)
                continue
            # A notify comes with every change but two: the clock reaching
            # the deadline, and the client leaving. A hold keeps the card
            # open past its deadline: a wait for that deadline then returns
            # at once, and the loop spins.
            waits = [w for w in (deadline - now if open_ and deadline
                                 and deadline > now else None,
                                 self._retry_at(want) - now
                                 if self._retry_at(want) > now else None,
                                 ALIVE_EVERY if alive is not None else None)
                     if w is not None]
            self.cv.wait(min(waits) if waits else None)

    def _seat(self, place):
        """Called with the lock held. The place's request has a slot now."""
        self.inside[place.model].remove(place.arrived)
        self.running += 1
        place.seated = True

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
        """Called with the lock held once; drops it while the swap runs."""
        old, started = self.loaded, time.monotonic()
        waiters = len(self.waiting[new]) + len(self.inside[new])
        oldest = round(started - self._oldest(new), 1)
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
        self.swaps.append({"from": old, "to": new, "since": self.swap_since,
                           "until": time.time(), "ok": error is None})
        self.swap_to = self.swap_began = self.swap_since = None
        self.swapped += took
        self.card_time_began = ended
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
                    "swaps": list(self.swaps),
                    "hold_until": self.hold_until, "hold_seconds": self.hold_seconds,
                    "running": self.running, "card_time": self.card_time,
                    "next": self._next(), "usual_swap": dict(self.usual_swap),
                    "closes_in": (None if self.held == self.loaded or deadline is None
                                  else round(max(0.0, deadline - now), 1)),
                    "waiting": {m: len(t) for m, t in self.waiting.items()},
                    "oldest_wait": {m: round(now - t[0], 1) if t else 0
                                    for m, t in self.waiting.items()}}


class Place:
    """A request's place in its model's queue, from the moment the card lets
    it in until it has a slot. The pool calls open() while the request waits
    for a slot, and seat() as it takes one. Once the card is closed to the
    model, the request calls wait() and is back in the card's queue, with its
    first arrival. leave() at the end, once."""

    def __init__(self, card, model, arrived, key=None):
        self.card = card
        self.model = model
        self.arrived = arrived
        self.key = key
        self.seated = False
        self.gone = False

    def open(self):
        """True while the card is open to this model, and always once the
        request runs."""
        card = self.card
        with card.cv:
            return self.seated or (
                card.swap_to is None and card.loaded == self.model
                and card._open(card._deadline(), time.monotonic()))

    def seat(self):
        """The request takes a slot: it runs from now on. False, and no
        slot, when the card is closed to its model. Call it with the pool's
        lock held, right before the take: the card then cannot swap between
        the two."""
        with self.card.cv:
            if self.seated:
                return True
            if not self.open():
                return False
            self.card._seat(self)
            return True

    def wait(self, alive=None):
        """Wait in the card's queue until this model is loaded and open
        again. False when alive() turned False first. Raises SwapFailed when
        the swap it waited for failed."""
        card = self.card
        with card.cv:
            try:
                card._wait_for(self.model, self.arrived, time.monotonic(), alive,
                               True, self.key)
            except ClientGone:
                return False
            return True

    def swap_seconds(self):
        """The card's swap clock. See Card.swap_seconds."""
        return self.card.swap_seconds()

    def leave(self):
        """The request has ended, on a slot or not. Twice is safe."""
        card = self.card
        with card.cv:
            if self.gone:
                return
            self.gone = True
            if self.seated:
                card.running -= 1
            else:
                card.inside[self.model].remove(self.arrived)
            card.cv.notify_all()
