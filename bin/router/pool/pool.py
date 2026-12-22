"""The Pool: the backends of one model, and the front of the parts that share
them."""

import threading, time
from collections import Counter, OrderedDict
from ..settings import Tuning
from ..store.events import EventLog
from ..store.files import adopt_files, shelf_of
from ..backend.link import Link
from .turn import Turn
from .copies import Copies
from .dashboard import Dashboard
from .handoff import GenerateQueue
from .openings import Openings
from .readers import Readers
from .slots import Holds, Slots
from .waiting import Waiting
from .watch import Watch


class Pool:
    """Track free slots. Keep each conversation on one backend.

    The Pool holds what its parts share: the backends, and `pins`, one record
    for each conversation. A job with state of its own is a part, in its own
    folder.

    A part is handed this Pool and has no lock: `cv` is the one lock, and one
    hold of it may cross from one part to another and back. A part looks up
    `cv`, `tuning`, `link`, `events` and `store` here at each use, because
    any of them can be replaced on a live Pool."""

    def __init__(self, backends, *, store, tuning=None, events=None,
                 link=None, capture_dir=None, watch=True, model=None):
        """`store` is where this run keeps its copies, `tuning` the numbers it
        was tuned to, `events` the log of what the cache decided. There is no
        default store on purpose: a Pool that made its own would make the one
        the checkout uses, and a test that forgot to pass one would write
        where a live router keeps its caches.

        `model` is the model every backend here serves, or None when the
        table names none. A backend that reports another model is kept out
        of service."""
        self.cv = threading.Condition()
        self.store = store
        self.model = model
        # Where a turn writes down what the client sent, or None.
        # build() sets it from CAPTURE.
        self.capture_dir = capture_dir
        self.tuning = tuning or Tuning()
        # Off unless a caller hands in a live one, so that building a Pool
        # starts no writer thread.
        self.events = events or EventLog(on=False)
        # Every call to a backend goes through here. A test hands in a Link
        # that answers without a socket.
        self.link = link or Link(post_timeout=self.tuning.post_timeout)
        self.backends = [dict(b, slots=1, n_ctx=0, busy=0, up=False, served=0, model="",
                              stats={}, slots_detail=[], slot_prev={}, misses=0,
                              cache={}, draining=False, down_reason=None,
                              # slot id -> how many saves are reading it.
                              saving=Counter(),
                              # Slots a carried turn was handed before its
                              # restore lands and it is recorded as `using`.
                              handed=set(),
                              # Bumped on every restart. A save queued before
                              # one cannot write a slot the fresh backend now
                              # holds, even though its record kept the claim.
                              generation=0,
                              # When it last refused a restore that a peer
                              # then took, or None. See
                              # GenerateQueue._refused_lately.
                              refused_at=None)
                         for b in backends]
        self.pins = OrderedDict()     # conversation -> its record, oldest use first
        self.openings = Openings(self)
        self.copies = Copies(self)
        self.generate_queue = GenerateQueue(self)
        self.slots = Slots(self)
        self.holds = Holds(self)
        self.waiting = Waiting(self)
        self.readers = Readers(self)
        self.dashboard = Dashboard(self)
        self.watch = Watch(self)
        if watch:
            self.watch.start()
        else:
            self.watch.first_poll.set()

    def turn(self, ask, client):
        """Run one turn of one conversation. See pool/turn.py."""
        return Turn(self).run(ask, client)

    def adopt(self, names=None, remove=None):
        """Take over what the last run left in the slot directory."""
        remove = remove or self.store.drop
        if names is None:
            names = self.store.parked_names()
        starts = self.openings.shelf.read_last_run(names)
        by_file = self.copies.kept.read_last_run()
        openings, sizes, parked, spent = adopt_files(names, set(by_file),
                                                    store=self.store,
                                                    tuning=self.tuning,
                                                    deep=set(starts))
        with self.cv:
            self.openings.shelf.adopt(openings, sizes, starts)
            spent += self.copies.kept.adopt({name: by_file[name] for name in parked})
            # After the trim, not `parked`, which counts what the last run
            # left rather than what this one is keeping: the line read
            # "131 conversation(s)" on a start that kept 19.
            keeping = sum(1 for p in self.pins.values() if p.get("parked"))
        for name in spent:
            remove(name)
        self.openings.shelf.save()      # trimmed, so write it
        if spent:
            # Or the map still vouches for files this start has deleted,
            # until whenever the next turn happens to park.
            self.copies.kept.save_pins()
        if openings or keeping or spent:
            kinds = [shelf_of(name) for name in openings.values()]
            print(f"[router] kept {kinds.count('base')} system prompt(s), "
                  f"{kinds.count('deep')} deeper opening(s) and {keeping} "
                  f"conversation(s), dropped {len(spent)} stale file(s)",
                  flush=True)

    def drain(self, name, deadline=None):
        """Take a backend out of service so it can be restarted. Requests wait
        in acquire rather than fail. The caches in its slots are copied out."""
        deadline = self.tuning.drain_deadline if deadline is None else deadline
        be = next((b for b in self.backends if b["name"] == name), None)
        if be is None:
            return None
        with self.cv:
            be["draining"] = True
            self.cv.notify_all()      # waiters can pick the other backend now

        # Killing running work throws away a read of up to twenty minutes.
        stop = time.time() + deadline
        while True:
            with self.cv:
                quiet = be["busy"] <= 0
                if quiet or time.time() > stop:
                    break
                self.cv.wait(0.2)

        parked = self.copies.parks.park_all(only=name) if quiet else 0
        # A save that timed out or was refused leaves a cache only in a slot.
        # The caller must know, or restart-backend.sh kills it anyway. One
        # park_all skips as not worth a copy is not left: nobody kept it.
        with self.cv:
            left = len(self.copies.parks.unparked(be))
        print(f"[router] {name} is drained: "
              f"{'quiet' if quiet else 'still busy'}, {parked} cache(s) parked"
              + (f", {left} still only in a slot" if left else ""), flush=True)
        return {"backend": name, "quiet": quiet, "parked": parked, "left": left}

    def resume(self, name):
        """Put a backend back in service. It is polled first: a restart
        resumes once the backend answers, and the last poll may still say
        down. Down and not draining, every turn waiting for it fails."""
        be = next((b for b in self.backends if b["name"] == name), None)
        if be is None:
            return False
        self.watch.poll(be)
        with self.cv:
            be["draining"] = False
            self.cv.notify_all()
        print(f"[router] {name} is back in service", flush=True)
        return True

    def lost_every_slot(self):
        """Every backend of this pool restarted or stopped, so no slot holds
        a cache. See Slots.forget_slots."""
        with self.cv:
            for be in self.backends:
                self.slots.forget_slots(be["name"])

    def wait_up(self, timeout):
        """Wait until every backend of this pool is up. False when the
        timeout comes first. A backend that is down is polled first: a swap
        waits here once the new backend answers, and the next poll can be
        seconds away."""
        for be in self.backends:
            if not be["up"]:
                self.watch.poll(be)
        with self.cv:
            return self.cv.wait_for(
                lambda: all(be["up"] for be in self.backends), timeout=timeout)

    def status(self):
        """Report the whole Pool. See pool/dashboard."""
        return self.dashboard.status()
