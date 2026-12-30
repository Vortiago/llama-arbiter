"""Which backend reads a prompt."""

import math, time
from ...backend.poll import read_rate
from ...backends import generates, prefills
from ...identity import copy_tokens, short_key


class Readers:
    """Choose a backend to read each prompt, and wait for one.

    A turn calls largest and needs_carry_key to see if it can be read at all,
    and then acquire. There is no lock here: see Pool."""

    def __init__(self, pool):
        self.pool = pool

    def largest(self, path=None):
        """The largest prompt of this path that can be served: one an up
        prefiller reads and a generator of the path holds. A generator that
        is down counts at its last ctx, because a turn waits for it. So does
        a draining prefiller: a drain is a restart, and it comes back."""
        pool = self.pool
        read = max([be["n_ctx"] for be in pool.backends
                    if (be["up"] or be.get("draining")) and prefills(be, path)],
                   default=0)
        made = max([be["n_ctx"] for be in pool.backends
                    if generates(be, path)], default=0)
        return min(read, made)

    def needs_carry_key(self, path=None):
        """True when no backend may both read and answer this path. A turn
        with no conversation then needs a key of its own to be carried, or
        it has nowhere to be read."""
        return not any(self._reads_for(be, None, path) for be in self.pool.backends)

    def acquire(self, conv, tokens, alive=None, path=None, ticket=None):
        """Take a slot on the backend holding this conversation. Answers
        the turn's ReaderLease, or None.

        A busy box is a queue, not a refusal, so the wait has no deadline. It
        ends when a slot frees, when no backend can serve the request, or when
        `alive` says the client left. A pin holds for pin_patience: it is
        worth a short wait, not an idle backend.

        `ticket` is this request's wait ticket: a request does not pass an
        older one (see _passes), and the reason it waited is snapshotted
        before each wait, while the queue and the pin still say it (see
        Waiting.note_reason)."""
        pool = self.pool
        patience = time.time() + pool.tuning.pin_patience
        spill = False              # set once the pin is given up on
        kept = set()               # free backends held back for generating
        while True:
            with pool.cv:
                target, spill, choices = self._choices(conv, tokens, path, spill)
                waiter = pool.waiting.waiters.get(ticket)
                if waiter:
                    waiter["asks"] = (path, spill)
                got = self._take_one([b for b in choices
                                      if not self._passes(b, ticket)],
                                     conv, tokens, path, kept)
                if got:
                    lines = self._said_kept(conv, kept, got)
                    break
                # Nothing that could serve this is up, or draining to come
                # back after a restart. Waiting cannot help.
                if not target and not any(b["up"] or b.get("draining")
                                          for b in choices):
                    return None
                if alive is not None and not alive():
                    return None
                if target and time.time() > patience:
                    spill = True
                pool.waiting.note_reason(ticket)
                pool.cv.wait(1.0)
        # Printed with the lock let go: the condition is the one every turn's
        # claim, acquire and release waits on.
        for line in lines:
            print(line, flush=True)
        return got

    def _choices(self, conv, tokens, path, spill):
        """The backends this turn may be read on now: the one that holds its
        cache, or all that read for it once `spill` says that pin is given up.
        Returns (that one or None, spill, the backends). Held under the lock."""
        target = None
        if not spill:
            target, spill = self._pinned_to(conv, tokens, path)
        return target, spill, [target] if target else [
            b for b in self.pool.backends if self._reads_for(b, conv, path)]

    def _passes(self, be, ticket):
        """True when an older request waits that could take a slot on `be`
        now: first come, first served. One that could not, because it is too
        big, pinned elsewhere or held off by _owed, holds nobody back. Held
        under the lock."""
        if ticket is None:
            return False
        for older, w in self.pool.waiting.waiters.items():
            if older >= ticket:
                return False              # they are in order of arrival
            if not w["asks"]:
                continue                  # it waits for its own earlier turn
            conv, tokens, (path, spill) = w["conv"], w["tokens"], w["asks"]
            if (self.pool.ledger.usable(be, tokens)
                    and any(b is be for b in
                            self._choices(conv, tokens, path, spill)[2])
                    and not self._owed(be, conv, tokens, path)):
                return True
        return False

    def _pinned_to(self, conv, tokens, path):
        """The backend that holds this conversation, or None, and True when
        its pin is to be given up: the backend is gone, down, too small, or
        may not read this path. A fifth of turns re-read everything, so a pin
        to one that only generates is no use. Read under the lock: another
        thread may evict the pin."""
        pool = self.pool
        record = pool.pins.get(conv)
        if not record:
            return None, False
        target = next((b for b in pool.backends
                       if b["name"] == record["backend"]), None)
        if (target is None or not target["up"] or tokens > target["n_ctx"]
                or not prefills(target, path)):
            return None, True
        return target, False

    def _take_one(self, choices, conv, tokens, path, kept):
        """Take a slot on the best of these backends that has one, or None.
        Those owed to a turn that generates there go into `kept`. Held under
        the lock."""
        slots = self.pool.slots
        free = [b for b in choices if self.pool.ledger.usable(b, tokens)]
        owed = {b["name"] for b in free if self._owed(b, conv, tokens, path)}
        kept |= owed
        for be in sorted(free, key=self._rank):
            got = None if be["name"] in owed else slots.take(be, conv, tokens)
            if got:
                return got
        return None

    def _rank(self, be):
        """Order backends for a prompt that must be read somewhere. A socket
        already reading comes last: two reads on one socket roughly halve
        each other. A generating slot competes for nothing a read needs."""
        def reads(backend):
            return sum(1 for slot in (backend.get("slots_detail") or [])
                       if slot.get("phase") == "reading")

        node = be.get("node")
        on_node = sum(reads(other) for other in self.pool.backends
                      if other.get("node") == node)
        # Within a node a quiet instance beats a second slot on a busy one:
        # llama.cpp lets the first reading slot take the whole batch. Then
        # the faster reader, as measured. One not measured yet goes first,
        # or it never is. Between equals the better generator, so the turn
        # needs no move.
        rate = self._read_rate(be)
        return (on_node, reads(be), -(math.inf if rate is None else rate),
                be["pref"], self.pool.ledger.busy(be))

    @staticmethod
    def _read_rate(be):
        """Prompt tokens a second over the backend's life, or None."""
        return read_rate(be.get("counters") or {})

    @staticmethod
    def _reads_for(be, conv, path=None):
        """May this turn be read on `be`. A turn with no conversation has no
        pin, so no slot to carry: it is read only where it may generate."""
        return prefills(be, path) and (bool(conv) or generates(be, path))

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
        pool = self.pool
        if not generates(be, path):
            return False
        if pool.generate_queue.waits_for(be):
            return True
        record = pool.pins.get(conv) if conv else None
        if self.holds_here(record, be):
            return False
        if self._awaited(be, conv):
            return True
        # Only what is measured holds a read back. A guess either way could
        # hold it for as long as the other read runs, and one read measures.
        rate = self._read_rate(be)
        if not rate:
            return False
        soonest = self._next_to_move(be, conv, path)
        return (soonest is not None
                and self.left_to_read(record, be, tokens) / rate > soonest)

    def _awaited(self, be, conv):
        """True when another turn whose cache is in a slot here waits to come
        back. One that cannot fit on `be` must spill elsewhere, so it holds
        nothing here. Left in, it kept the generator idle for a turn that
        would never run on it. Held under the lock."""
        pool = self.pool
        for w in pool.waiting.waiters.values():
            other = pool.pins.get(w["conv"]) if w["conv"] != conv else None
            if (self.holds_here(other, be)
                    and not pool.ledger.in_flight(w["conv"])
                    and w["tokens"] <= be["n_ctx"]):
                return True
        return False

    def _next_to_move(self, be, conv, path):
        """Seconds until the first read in flight elsewhere ends whose turn
        moves here, at the rate its reader has shown, or None. Held under the
        lock."""
        pool = self.pool
        ends = []
        for reader, name, slot in pool.ledger.turns_in_flight():
            other = pool.pins.get(name)
            if (name == conv or other is None or other.get("stays")
                    or reader is be
                    or not self._read_rate(reader)
                    or all(peer is not be for peer in
                           pool.generate_queue.generators(0, reader, path))):
                continue
            left = self._read_left(reader, slot, other)
            if left is not None:          # else it generates where it was read
                ends.append(left / self._read_rate(reader))
        return min(ends, default=None)

    @staticmethod
    def holds_here(record, be):
        """True when this conversation's cache is in a slot on `be`."""
        return (bool(record) and record.get("backend") == be["name"]
                and record.get("slot") is not None)

    def left_to_read(self, record, be, tokens):
        """About how many tokens a turn of this size reads on `be`: what came
        after its cache, when its cache is here or on disk, else all of it."""
        if record and self.holds_here(record, be):
            return max(0, tokens - (record.get("tokens") or 0))
        if record and record.get("parked"):
            return max(0, tokens - copy_tokens(record))
        return tokens

    @staticmethod
    def _read_left(reader, slot_id, record):
        """What a turn in flight on `reader` still has to read, or None when
        it is generating there. The slot's own count once a poll shows it
        reading, the turn's estimate before that."""
        slot = next((s for s in reader.get("slots_detail") or []
                     if s.get("id") == slot_id), None)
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
        reader = got.backend["name"]
        kept.discard(reader)
        said = []
        for name in sorted(kept):
            self.pool.events.write("keep",
                                   conv=short_key(conv) if conv else None,
                                   backend=name, reader=reader)
            said.append(
                f"[router] {short_key(conv) if conv else 'a turn'} reads on "
                f"{reader}: {name} is kept free to generate")
        return said

    def on_node(self, node):
        """Slots reading a prompt on this node now, for the request record:
        a read is what makes a generator crawl, and it is already too late
        once the reply is out."""
        pool = self.pool
        with pool.cv:
            return sum(1 for be in pool.backends if be.get("node") == node
                       for slot in (be.get("slots_detail") or [])
                       if slot.get("phase") == "reading")
