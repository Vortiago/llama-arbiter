"""The slots and the pins, and where each prompt is read."""

import math, threading, time
from collections import Counter, OrderedDict, deque
from ..backends import by_place, generates, prefills
from ..identity import short_key
from ..protocol.body import deepest_shared
from ..settings import Tuning
from ..store.events import EventLog
from ..store.files import adopt_files, shelf_of
from ..backend.link import Link
from ..backend.poll import read_rate
from .turn import Turn
from .machine import Flow
from .copies import Copies
from .handoff import GenerateQueue
from .openings import Openings
from .watch import Watch

def disk_summary(pins, openings, opening_bytes, tuning):
    """What the two slot directories hold against their budgets.

    `tuning` has no default. Both budgets below are the operator's to
    set, so a caller that dropped it drew one number while the sweeps
    enforced another."""
    copies = [(conv, p) for conv, p in pins.items() if p.get("parked")]
    kinds = [shelf_of(name) for name in openings.values()]
    return {"copies": {"count": len(copies),
                       "bytes": sum(p.get("bytes") or 0 for _, p in copies),
                       "budget": tuning.park_budget},
            # One budget over both shelves.
            "openings": {"count": len(openings),
                         "bytes": sum(opening_bytes.values()),
                         "budget": tuning.block_budget},
            "bases": {"count": kinds.count("base")},
            "deeps": {"count": kinds.count("deep")}}


class Pool:
    """Track free slots. Keep each conversation on one backend.

    A job with state of its own is a part of the Pool, in its own module. A
    part is handed this Pool and has no lock: `cv` is the one lock, and one
    hold of it may cross from a part to the Pool and back. A part looks up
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
        self.pins = OrderedDict()
        # conversation -> the wait ticket of the turn serving it now. A
        # conversation is one pin, one slot and one copy on disk. Two turns at
        # once corrupt all three: seen once as one conversation recalled onto
        # two backends ninety seconds apart.
        self.turns = {}
        self.openings = Openings(self)
        self.copies = Copies(self)
        self.generate_queue = GenerateQueue(self)
        # (backend, slot) -> the cuts that slot holds.
        self.holds = {}
        # (backend, slot) -> deepest message index held. -1: system prompt.
        self.holds_depth = {}
        # conversation -> what warm_prefix found and did, for the dashboard.
        self.choices = OrderedDict()
        # conversation -> (parent, depth), so a fork is logged once a depth.
        self.forked = OrderedDict()
        self.waiting = 0          # requests with no free slot yet
        self.waiters = {}         # ticket -> the waiting request
        self.wait_seq = 0
        self.flow = Flow(self.tuning.flow_log)
        # The last few slot files written or read.
        self.recent = deque(maxlen=self.tuning.recent_files)
        # The last few requests, with what each one started from.
        self.recent_requests = deque(maxlen=self.tuning.recent_requests)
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
        starts = self.openings.read_last_run(names)
        by_file = self.copies.kept.read_last_run()
        openings, sizes, parked, spent = adopt_files(names, set(by_file),
                                                    store=self.store,
                                                    tuning=self.tuning,
                                                    deep=set(starts))
        with self.cv:
            self.openings.adopt(openings, sizes, starts)
            spent += self.copies.kept.adopt({name: by_file[name] for name in parked})
            # After the trim, not `parked`, which counts what the last run
            # left rather than what this one is keeping: the line read
            # "131 conversation(s)" on a start that kept 19.
            keeping = sum(1 for p in self.pins.values() if p.get("parked"))
        for name in spent:
            remove(name)
        self.openings.save_openings()      # trimmed, so write it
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

    def note_file(self, did, name, be, slot, size=0):
        """Record one slot file written or read. Held under the lock."""
        self.recent.appendleft({"did": did, "name": name[:8], "at": time.time(),
                                "backend": be["name"], "slot": slot,
                                "bytes": size})

    def note_stage(self, conv, stage, backend=None, slot=None, kind=None,
                   stays=None):
        """Move a turn along its stages, for the flow dashboard. `stays` says
        the turn answers where it is read and never moves to a generator."""
        with self.cv:
            self.flow.note(conv, stage, backend, slot, kind)
            record = self.pins.get(conv) if conv else None
            if record is not None and stays is not None:
                record["stays"] = stays

    def begin_wait(self, conv, tokens, images=0, image_tokens_=0):
        """Count a request as waiting until end_wait. Returns its ticket."""
        with self.cv:
            self.wait_seq += 1
            self.waiters[self.wait_seq] = {"conv": conv, "tokens": tokens,
                                           "images": images,
                                           "image_tokens": image_tokens_,
                                           # Set by _note_wait while this
                                           # request is still waiting.
                                           "reason": None,
                                           "since": time.time()}
            self.waiting = len(self.waiters)
            return self.wait_seq

    def end_wait(self, ticket):
        """Stop counting a request as waiting. Returns why it waited, for the
        request record: the reason snapshotted while it was still in the
        queue, or None when it never had to wait."""
        with self.cv:
            waiter = self.waiters.pop(ticket, None)
            self.waiting = len(self.waiters)
            return (waiter or {}).get("reason")

    def _note_wait(self, ticket):
        """Snapshot why a waiter is about to wait, onto the waiter. Held under
        the lock: `_wait_reason` has to run while the waiter is still in the
        queue and before `_take` re-points the record at the backend that
        takes it. Classified any later, every served request reads `pinned`
        and `turn`/`big` are unreachable."""
        waiter = self.waiters.get(ticket) if ticket is not None else None
        if waiter is not None:
            waiter["reason"] = self._wait_reason(ticket, waiter)

    def claim_turn(self, conv, ticket, alive=None, kind=None):
        """Hold this conversation until finish_turn. One turn of it at a time.

        Returns True when the turn holds it. False means the client left and
        nothing is held. No deadline: a re-read costs more than any wait."""
        if not conv:
            return True
        began = None
        with self.cv:
            while conv in self.turns and self.turns[conv] != ticket:
                if alive is not None and not alive():
                    return False
                began = began or time.time()
                # Snapshot before the wait: this is a wait for the turn ahead.
                self._note_wait(ticket)
                self.cv.wait(1.0)
            self.turns[conv] = ticket
            # Noted here, not in begin_wait: a waiting turn must not move the
            # row of the turn ahead, which is keyed by conversation too.
            # `kind` rides along, or a queue of typed questions shows as
            # a queue of unlabelled rows until each one starts reading.
            self.flow.note(conv, "queued", kind=kind)
        if began is not None:
            print(f"[router] {short_key(conv)} waited "
                  f"{time.time() - began:.0f}s for the turn ahead of it",
                  flush=True)
        return True

    def finish_turn(self, conv, ticket):
        """Let the next turn of this conversation start. The ticket must
        match: a turn that gave up waiting never held it."""
        if not conv:
            return
        with self.cv:
            if self.turns.get(conv) == ticket:
                del self.turns[conv]
                self.cv.notify_all()

    def _wait_reason(self, ticket, w):
        """Why one waiter is waiting: `turn`, `pinned`, `big` or `prefill`, or
        None when there is no such waiter. Held under the lock."""
        if w is None:
            return None
        takers = [be for be in self.backends
                  if be["up"] and not be.get("draining") and prefills(be)]
        largest = max([be["n_ctx"] for be in takers], default=0)
        record = self.pins.get(w["conv"]) if w["conv"] else None
        pinned = record["backend"] if record else None
        held = self.turns.get(w["conv"]) if w["conv"] else None
        if held is not None and held != ticket:
            return "turn"
        if pinned and any(be["name"] == pinned and be["up"]
                          and prefills(be) for be in self.backends):
            return "pinned"
        if w["tokens"] > largest:
            return "big"
        return "prefill"

    def _waiting_detail(self, now):
        """Each waiter, and what it waits for. Held under the lock. A pin is
        named only when acquire would wait for it: a pin to a generator is
        dropped at once."""
        rows = []
        for ticket, w in self.waiters.items():
            waiting_on = self._wait_reason(ticket, w)
            record = self.pins.get(w["conv"]) if w["conv"] else None
            pinned = record["backend"] if record else None
            rows.append({"conv": short_key(w["conv"]), "since": w["since"],
                         "waited": round(now - w["since"], 1),
                         "tokens": w["tokens"], "waiting_on": waiting_on,
                         "images": w.get("images", 0),
                         "image_tokens": w.get("image_tokens", 0),
                         "backend": pinned if waiting_on == "pinned" else None})
        rows.sort(key=lambda r: r["since"])
        return rows

    def note_request(self, conv, be, path, took, waited, started, tokens,
                     read_prompt_n=None, read_cache_n=None,
                     images=0, image_tokens_=0, **extra):
        """Record one finished request for the dashboard. `tokens` has the
        reply room taken off. The two read counts come from the reply's
        `timings`, None for a turn that never read. `extra` is the decomposed
        request event's own fields, carried through so the dashboard and the
        log say the same thing.

        The names differ by reader: the dashboard row shows them as `read`
        and `reused`, the event keeps the reply's own `read_prompt_n` and
        `read_cache_n` (see turn.run)."""
        with self.cv:
            row = {"conv": short_key(conv), "backend": be["name"], "path": path,
                   "took": round(took, 1), "waited": round(waited, 1),
                   "started": started, "tokens": tokens,
                   "read": read_prompt_n, "reused": read_cache_n,
                   "images": images, "image_tokens": image_tokens_,
                   "at": time.time()}
            row.update({k: v for k, v in extra.items() if v is not None})
            self.recent_requests.appendleft(row)

    def pick_slot(self, be, conv):
        """The slot this read should use on this backend. The router chooses:
        a reply names its slot only on some paths. A conversation holding a
        slot here keeps it. Otherwise one no other request was handed: the
        poll is two seconds old, so requests arriving together would all be
        told the same slot."""
        with self.cv:
            record = self.pins.get(conv) if conv else None
            if (record and record["backend"] == be["name"]
                    and record["slot"] is not None
                    # Not while a save is reading it, even though the cache in
                    # it is this conversation's own: the read would write into
                    # the slot the copy is being taken from. ensure_parked can
                    # have started one between this turn's release and now.
                    # Nor while a carried turn is about to restore over it.
                    and record["slot"] not in be["saving"]
                    and record["slot"] not in be["handed"]):
                return record["slot"]
            taken = self._turn_slots(be, skip=conv)
            detail = be.get("slots_detail") or []
            ids = [s["id"] for s in detail] or list(
                range(max(1, be.get("slots", 1))))
            working = {s["id"] for s in detail if s.get("busy")}
            taken.update(be["saving"])
            taken.update(be["handed"])
            # Free by both accounts first. Then merely not handed out: the
            # poll is the older of the two.
            # None rather than ids[0]: a slot a save is still reading must
            # not be handed out, or the copy lands under the wrong
            # conversation's name. acquire treats the backend as full.
            return next((i for i in ids if i not in taken and i not in working),
                        next((i for i in ids if i not in taken), None))

    def _reading_rank(self, be):
        """Order backends for a prompt that must be read somewhere. A socket
        already reading comes last: two reads on one socket roughly halve
        each other. A generating slot competes for nothing a read needs."""
        def reads(backend):
            return sum(1 for slot in (backend.get("slots_detail") or [])
                       if slot.get("phase") == "reading")

        node = be.get("node")
        on_node = sum(reads(other) for other in self.backends
                      if other.get("node") == node)
        # Within a node a quiet instance beats a second slot on a busy one:
        # llama.cpp lets the first reading slot take the whole batch. Then
        # the faster reader, as measured. One not measured yet goes first,
        # or it never is. Between equals the better generator, so the turn
        # needs no move.
        rate = self._read_rate(be)
        return (on_node, reads(be), -(math.inf if rate is None else rate),
                be["pref"], be["busy"])

    @staticmethod
    def _read_rate(be):
        """Prompt tokens a second over the backend's life, or None."""
        return read_rate(be.get("counters") or {})

    def _turn_slots(self, be, skip=None):
        """The slots on this backend a turn owns. Held under the lock. `skip`
        leaves out one conversation's own, for a caller asking what is left
        for it."""
        held = {p.get("using") for name, p in self.pins.items()
                if name != skip and p.get("inflight")
                and p.get("backend") == be["name"]}
        held.discard(None)
        return held

    def _usable(self, be, tokens):
        """True if this backend is up, has a free slot, and is big enough.

        A slot a copy is being read out of counts as busy, because `busy` does
        not: the turn that filled it has its reply and has been released. Only
        the copies no turn is already counted for, or a turn saving over its
        own slot would fill two places at once."""
        copying = 0
        if be["saving"]:           # no copy, so nothing to count: no walk
            owned = self._turn_slots(be)
            copying = sum(1 for slot in be["saving"] if slot not in owned)
        return (be["up"] and not be.get("draining")
                and be["busy"] + copying < be["slots"]
                and tokens <= be["n_ctx"])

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

    def largest(self, path=None):
        """The largest prompt of this path that can be served: one an up
        prefiller reads and a generator of the path holds. A generator that
        is down counts at its last ctx, because a turn waits for it. So does
        a draining prefiller: a drain is a restart, and it comes back."""
        read = max([be["n_ctx"] for be in self.backends
                    if (be["up"] or be.get("draining")) and prefills(be, path)],
                   default=0)
        made = max([be["n_ctx"] for be in self.backends
                    if generates(be, path)], default=0)
        return min(read, made)

    def acquire(self, conv, tokens, alive=None, path=None, ticket=None):
        """Take a slot on the backend holding this conversation. Answers
        (backend, slot), or None.

        A busy box is a queue, not a refusal, so the wait has no deadline. It
        ends when a slot frees, when no backend can serve the request, or when
        `alive` says the client left. A pin holds for pin_patience.

        `ticket` is this request's wait ticket: the reason it waited is
        snapshotted before each wait, while `_wait_reason` still reads the
        queue and the un-re-pointed record (see `_note_wait`)."""
        patience = time.time() + self.tuning.pin_patience
        spill = False              # set once the pin is given up on
        kept = set()               # free backends held back for generating
        got, lines = None, ()

        while True:
            with self.cv:
                # Read the pin under the lock. Another thread may evict it.
                record = None if spill else self.pins.get(conv)
                pinned = record["backend"] if record else None
                target = next((b for b in self.backends if b["name"] == pinned), None)

                if target:
                    if prefills(target, path) and self._usable(target, tokens):
                        if self._owed(target, conv, tokens, path):
                            kept.add(target["name"])
                        else:
                            got = self._take(target, conv, tokens)
                            if got:
                                lines = self._said_kept(conv, kept, got)
                                break
                    # A fifth of turns re-read everything: prefillers only.
                    if (not target["up"] or tokens > target["n_ctx"]
                            or not prefills(target, path)):
                        spill = True          # it can never take this request
                        target = None
                else:
                    spill = spill or pinned is not None   # gone backend

                if not target:
                    free = [b for b in self.backends
                            if self._reads_for(b, conv, path)
                            and self._usable(b, tokens)]
                    owed = {b["name"] for b in free
                            if self._owed(b, conv, tokens, path)}
                    kept |= owed
                    for be in sorted(free, key=self._reading_rank):
                        if be["name"] in owed:
                            continue
                        got = self._take(be, conv, tokens)
                        if got:
                            lines = self._said_kept(conv, kept, got)
                            break
                    if got:
                        break

                # Nothing that could serve this is up, or draining to come
                # back after a restart. Waiting cannot help.
                served_by = target is not None or any(
                    (b["up"] or b.get("draining")) and self._reads_for(b, conv, path)
                    for b in self.backends)
                if not served_by:
                    return None
                if alive is not None and not alive():
                    return None

                # A pin is worth a short wait, not an idle backend.
                if target and time.time() > patience:
                    spill = True

                # Snapshot the reason before the wait. Once a slot is taken,
                # the record points at the taker and every reason reads pinned.
                self._note_wait(ticket)
                self.cv.wait(1.0)

        # Printed with the lock let go: the condition is the one every turn's
        # claim, acquire and release waits on.
        for line in lines:
            print(line, flush=True)
        return got

    @staticmethod
    def _reads_for(be, conv, path=None):
        """May this turn be read on `be`. A turn with no conversation has no
        pin, so no slot to carry: it is read only where it may generate."""
        return prefills(be, path) and (bool(conv) or generates(be, path))

    def needs_carry_key(self, path=None):
        """True when no backend may both read and answer this path. A turn
        with no conversation then needs a key of its own to be carried, or
        it has nowhere to be read."""
        return not any(self._reads_for(be, None, path) for be in self.backends)

    def forget(self, conv):
        """Drop what the router holds for a conversation it keeps nothing of:
        its record, and the copy that carried it."""
        with self.cv:
            record = self.pins.pop(conv, None)
        if record and record.get("parked"):
            self.store.drop(record["parked"])
            self.copies.kept.save_pins()

    def _owed(self, be, conv, tokens, path=None):
        """True when reading this turn here would keep another turn from
        generating here. Held under the lock.

        A read cannot be stopped once it starts, and while it runs the
        backend generates for nobody. So a backend that turns move to takes
        a read only when the read should end before the first of them needs
        it: no turn waits to generate here, no turn whose cache is in a slot
        here waits to come back, and the read ends before every read in
        flight whose turn moves here, at the rates each reader has shown. A
        read onto the conversation's own cache in a slot here is held only
        for a turn in the generate queue, which a read must never pass: read
        anywhere else, it costs a copy out and a carry back."""
        if not generates(be, path):
            return False
        if self.generate_queue.waits_for(be):
            return True
        record = self.pins.get(conv) if conv else None
        if self._holds_here(record, be):
            return False
        for w in self.waiters.values():
            other = self.pins.get(w["conv"]) if w["conv"] != conv else None
            # A waiter that cannot fit on `be` must spill elsewhere, so it
            # holds nothing here. Left in, it kept the generator idle for a
            # turn that would never run on it.
            if (self._holds_here(other, be) and not other.get("inflight")
                    and w["tokens"] <= be["n_ctx"]):
                return True
        # Only what is measured holds a read back. A guess either way could
        # hold it for as long as the other read runs, and one read measures.
        rate = self._read_rate(be)
        if not rate:
            return False
        soonest = None
        names = {b["name"]: b for b in self.backends}
        for name, other in self.pins.items():
            reader = names.get(other.get("backend"))
            if (name == conv or not other.get("inflight") or other.get("stays")
                    or reader is None
                    or reader is be or not self._read_rate(reader)
                    or all(peer is not be
                           for peer in self.generate_queue.generators(
                               0, reader, path))):
                continue
            left = self._read_left(reader, other)
            if left is None:
                continue                  # it generates where it was read
            ends = left / self._read_rate(reader)
            soonest = ends if soonest is None else min(soonest, ends)
        if soonest is None:
            return False
        return self._left_to_read(record, be, tokens) / rate > soonest

    @staticmethod
    def _holds_here(record, be):
        """True when this conversation's cache is in a slot on `be`."""
        return (bool(record) and record.get("backend") == be["name"]
                and record.get("slot") is not None)

    def _left_to_read(self, record, be, tokens):
        """About how many tokens a turn of this size reads on `be`: what came
        after its cache, when its cache is here or on disk, else all of it."""
        if record and (record.get("parked") or self._holds_here(record, be)):
            return max(0, tokens - (record.get("tokens") or 0))
        return tokens

    @staticmethod
    def _read_left(reader, record):
        """What a turn in flight on `reader` still has to read, or None when
        it is generating there. The slot's own count once a poll shows it
        reading, the turn's estimate before that."""
        slot = next((s for s in reader.get("slots_detail") or []
                     if s.get("id") == record.get("using")), None)
        phase = slot.get("phase") if slot else None
        if phase == "generating":
            return None
        if phase == "reading":
            return slot.get("prompt") or 0
        return record.get("to_read", record.get("tokens") or 0)

    def _said_kept(self, conv, kept, got):
        """Note which free backends this turn was kept off, once it has a
        reader. Returns the lines to print once the lock is let go, so a
        print cannot stall a turn on the condition every turn waits on."""
        kept.discard(got[0]["name"])
        said = []
        for name in sorted(kept):
            self.events.write("keep", conv=short_key(conv) if conv else None,
                              backend=name, reader=got[0]["name"])
            said.append(
                f"[router] {short_key(conv) if conv else 'a turn'} reads on "
                f"{got[0]['name']}: {name} is kept free to generate")
        return said

    def _take(self, be, conv, tokens=0):
        """Claim a backend and a slot on it. Answers (backend, slot), or
        None when every slot here is held: one another turn was handed, or one
        a copy is being read out of. Both are claimed under one hold of the
        lock, because asked as two questions a copy could start on the last
        free slot between them, and the turn was refused where a busy box
        should queue."""
        slot = self.pick_slot(be, conv)
        if slot is None:
            return None
        be["busy"] += 1
        be["served"] += 1
        if conv:
            # Updated in place. A fresh record dropped `opening` and
            # `parked_at`, which other paths write.
            record = self.pins.get(conv)
            if record is None:
                # Named here because several readers index them directly.
                record = self.pins[conv] = {"parked": None, "bytes": 0,
                                            "parking": False}
            # Before the record moves: what it holds says how much is new.
            record["to_read"] = self._left_to_read(record, be, tokens)
            record.update(
                backend=be["name"],
                # A slot id only means something on its own backend.
                slot=record.get("slot") if record.get("backend") == be["name"] else None,
                tokens=tokens,
                last=time.time(),
                inflight=True,
                # `_turn_slots` is built from `using`. Set here and not in
                # pick_slot, where a first turn has no record yet, so the
                # next turn was handed the slot this one reads in.
                using=slot,
                turns=record.get("turns", 0) + 1)
            self.pins.move_to_end(conv)
            while len(self.pins) > self.tuning.max_pins:
                # Least recently used first, but never a record a save is
                # reading or a turn is still on: evicting one drops its copy
                # from the map and its `using` from _turn_slots, and its slot
                # can be handed out mid-read. A turn waiting for a generator
                # holds no slot and no `inflight`, but keeps its claim until
                # it finishes; its parked copy is the reply it will carry, so
                # evicting the record would delete it and fail the carry.
                victim = next((name for name, p in self.pins.items()
                               if not p.get("inflight") and not p.get("parking")
                               and name not in self.turns),
                              None)
                if victim is None:
                    break
                dropped = self.pins.pop(victim)
                if dropped.get("parked"):
                    self.store.drop(dropped["parked"])   # its copy is orphaned
        return be, slot

    def release(self, be, conv=None):
        """Give the backend back. The copy on disk stays: it is behind the
        slot but still a prefix, and the next save overwrites it under the
        same name."""
        with self.cv:
            be["busy"] -= 1
            record = self.pins.get(conv) if conv else None
            if record:
                record["inflight"] = False
                record["last"] = time.time()
            self.cv.notify_all()

    def lost_every_slot(self):
        """Every backend of this pool restarted or stopped, so no slot holds
        a cache. See forget_slots."""
        with self.cv:
            for be in self.backends:
                self.forget_slots(be["name"])

    def wait_up(self, timeout):
        """Wait until every backend of this pool is up. False when the
        timeout comes first."""
        with self.cv:
            return self.cv.wait_for(
                lambda: all(be["up"] for be in self.backends), timeout=timeout)

    def forget_slots(self, name):
        """Forget which slot on this backend held what. Held under the lock.
        A restarted backend loses every slot. The pins stay: the copies on
        disk are still good. A conversation mid-turn is left alone, because
        its own thread owns that slot.

        The generation moves with the restart. A queued save's record keeps
        its claim across the restart (it is `parking`, skipped below), so the
        claim alone would let it write whatever the fresh backend now holds in
        that slot. `save_park` compares the generation the job captured."""
        for be in self.backends:
            if be["name"] == name:
                be["generation"] += 1
                be["refused_at"] = None
        for record in self.pins.values():
            if (record.get("backend") == name
                    and not record.get("inflight")
                    and not record.get("parking")):
                record["slot"] = None
                record.pop("using", None)
        for key in [k for k in self.holds if k[0] == name]:
            del self.holds[key]
            self.holds_depth.pop(key, None)

    def take_slot(self, be, slot, conv):
        """This conversation's cache goes into this slot, so no other is in
        it any more. ensure_parked has copied whatever was worth a copy. A
        claim left standing was saved again before every later turn on the
        backend, with this conversation's cache under the other's name."""
        with self.cv:
            self.end_claims(be, slot, conv)

    def end_claims(self, be, slot, conv):
        """take_slot, held under the lock."""
        for name, record in self.pins.items():
            if (name != conv and record.get("backend") == be["name"]
                    and record.get("slot") == slot):
                record["slot"] = None

    def holds_slot(self, conv):
        """True when the router knows which slot holds this conversation."""
        with self.cv:
            record = self.pins.get(conv)
            return bool(record) and record["slot"] is not None

    def has_cache(self, conv):
        """True when this conversation has a cache of its own, in a slot or
        on disk. Held under the lock."""
        record = self.pins.get(conv)
        return bool(record) and (bool(record.get("parked"))
                                 or record["slot"] is not None)

    def pin_slot(self, conv):
        """The slot this conversation's cache is in now, or None. Held under
        the lock: hand_off moves it between a read and the reply."""
        with self.cv:
            record = self.pins.get(conv) if conv else None
            return record.get("slot") if record else None

    def readers_on_node(self, node):
        """Slots reading a prompt on this node now, for the request record:
        a read is what makes a generator crawl, and it is already too late
        once the reply is out."""
        with self.cv:
            return sum(1 for be in self.backends if be.get("node") == node
                       for slot in (be.get("slots_detail") or [])
                       if slot.get("phase") == "reading")

    def note_slot(self, conv, slot):
        """Record which slot served this conversation, for the save."""
        with self.cv:
            record = self.pins.get(conv) if conv else None
            if record:
                record["slot"] = slot

    def free_generator_slots(self, be):
        """The slots on this generator a carried turn can take now, lowest
        first, no more than `busy` leaves room for. Held under the lock.

        The same three accounts pick_slot reads, for the generate side: a slot
        another turn was handed, a slot a copy is being read out of, and the
        poll. The poll alone is two seconds old, so two turns carried inside
        one window were told the same slot and the second restore landed on
        the first turn's cache. `handed` is the fourth: a slot this router
        gave a carry whose restore has not landed yet."""
        room = be["slots"] - be["busy"]
        if room <= 0:
            return []
        taken = self._turn_slots(be) | set(be["saving"]) | be["handed"]
        detail = be.get("slots_detail") or []
        ids = ([slot["id"] for slot in detail if not slot["busy"]] if detail
               else range(be["slots"]))      # nothing reported yet
        return [slot for slot in ids if slot not in taken][:room]

    def note_holds(self, conv, be, cuts):
        """Record what a slot holds now, for a later request to start from."""
        with self.cv:
            record = self.pins.get(conv) if conv else None
            if not record or not cuts:
                return
            # The opening this turn left on, for forget_stale_park.
            record["opening"] = cuts[0][1]
            # Every cut, kept past the slot, for the fork measurement.
            record["holds"] = {key for _, key in cuts}
            if record["slot"] is None:
                return
            self.holds[(be["name"], record["slot"])] = {key for _, key in cuts}
            self.holds_depth[(be["name"], record["slot"])] = max(i for i, _ in cuts)

    def note_choice(self, conv, cuts, stored, shelf, plan):
        """Record what a new conversation could have started from, beside
        what it starts from: `stored`, the deepest opening kept for it, on
        `shelf`, and the `plan` warm_prefix made. Held under the lock."""
        base = cuts[0]
        # Measurement only, both of these: how deep a fork could have
        # started. `shared` needs the parent to hold a slot, so the rate
        # it shows is a floor. A parked copy restores as an opening does.
        seen = set().union(*self.holds.values()) if self.holds else set()
        shared = deepest_shared(cuts, seen)
        copied, copied_from = None, None
        for other, other_pin in self.pins.items():
            if other == conv or not other_pin.get("parked"):
                continue
            hit = deepest_shared(cuts, other_pin.get("holds") or ())
            if hit and hit[1] != base[1] and (copied is None
                                              or hit[0] > copied[0]):
                copied, copied_from = hit, other

        self.choices[conv] = {"cuts": len(cuts),
                              "stored": stored[0] if stored else None,
                              "shared": shared[0] if shared else None,
                              "copied": copied[0] if copied else None,
                              "held": len(seen)}
        self.choices.move_to_end(conv)
        while len(self.choices) > self.tuning.recent_requests:
            self.choices.popitem(last=False)

        # A request sharing more than the base opening has branched off
        # somebody's session. The pins say whose slot holds the deep cut.
        if shared and shared[1] != base[1]:
            holder = next((c for c, p in self.pins.items()
                           if shared[1] in self.holds.get(
                               (p["backend"], p["slot"]), ())), None)
            if holder and holder != conv \
                    and self.forked.get(conv) != (holder, shared[0]):
                self.forked[conv] = (holder, shared[0])
                # Assigning an existing key does not move it. Without
                # this the dedupe above wrote the same fork twice.
                self.forked.move_to_end(conv)
                while len(self.forked) > self.tuning.recent_requests:
                    self.forked.popitem(last=False)
                self.events.write("fork", conv=short_key(conv),
                             parent=short_key(holder), depth=shared[0],
                             cuts=len(cuts))
        # The cut keys, so an offline report can match them to copies.
        self.events.write("choice", conv=short_key(conv),
                     base=short_key(base[1]),
                     stored=stored[0] if stored else None,
                     stored_key=short_key(stored[1]) if stored else None,
                     shelf=shelf,
                     shared=shared[0] if shared else None,
                     shared_key=short_key(shared[1]) if shared else None,
                     copied=copied[0] if copied else None,
                     copied_key=short_key(copied[1]) if copied else None,
                     copied_from=short_key(copied_from) if copied else None,
                     cuts_deep=cuts[-1][0] if cuts else None,
                     plan=plan)

    def status(self):
        """Report what the backends are doing. `busy` is what this router
        admitted. `active` is what the backend says: they differ when
        something else talks to the backends, or after a router restart."""
        now = time.time()
        mounts = self.watch.read_mounts(now)
        # Before the lock: read_settings stats a backend's log, and reads it
        # when it has changed. This runs on every /router/json and once a
        # second for each open dashboard, and the condition below is the one
        # every turn's claim, acquire and release waits on.
        configs = {be["name"]: self.watch.read_settings(be) for be in self.backends}
        with self.cv:
            keys = ("name", "url", "model", "slots", "n_ctx", "busy", "up", "served",
                    "stats", "slots_detail", "cache", "draining", "down_reason")
            rows = []
            for be in sorted(self.backends, key=lambda b: by_place(b["name"])):
                row = {k: be[k] for k in keys}
                # The raw setting, not a yes/no: a list names the paths this
                # backend may serve, and "generates anything" hid it.
                row["prefill"] = be.get("prefill", True)
                row["generate"] = be.get("generate", True)
                row["node"] = be.get("node")
                row["config"] = configs.get(be["name"]) or {}
                detail = be.get("slots_detail") or []
                row["active"] = (sum(1 for s in detail if s["busy"]) if detail
                                 else be["busy"])
                rows.append(row)

            openings = self.openings.report()
            disk = disk_summary(self.pins, self.openings.files,
                                self.openings.sizes, self.tuning)
            disk["files"] = (openings["bases"] + openings["deeps"]
                             + self.copies.kept.report())
            disk["mounts"] = mounts
            machine = self.watch.machine.report(self.backends)
            held = [{"backend": name, "slot": slot, "cuts": len(keys),
                     "through": self.holds_depth.get((name, slot))}
                    for (name, slot), keys in sorted(self.holds.items()) if keys]
            return {"backends": rows,
                    "slots_hold": held,
                    "flow": self.flow.report(),
                    "rates_since": self.watch.rates.since,
                    "cache_choices": [dict(self.choices[c], conv=short_key(c))
                                      for c in reversed(self.choices)],
                    "machine": machine,
                    "waiting": len(self.waiters),
                    "waiting_to_generate": self.generate_queue.waiting(),
                    "waiting_detail": self._waiting_detail(now),
                    "pinned_conversations": len(self.pins),
                    "saved_prompts": len(self.openings.files),
                    "recent_files": list(self.recent),
                    "recent_requests": list(self.recent_requests),
                    "history": self.watch.history.snapshot(),
                    "openings": openings,
                    "disk": disk}
