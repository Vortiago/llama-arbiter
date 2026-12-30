"""Which backend reads a prompt."""

from ...backends import generates, prefills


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
        """Take a slot for this turn. Answers the turn's ReaderLease, or None.

        A busy box is a queue, not a refusal, so the wait has no deadline. It
        ends when a slot frees, when no backend can serve the request, or when
        `alive` says the client left. A turn waits for a free slot, never for
        one backend: every backend recalls from the same copies.

        `ticket` is this request's wait ticket: a request does not pass an
        older one (see _passes), and the reason it waited is snapshotted
        before each wait, while the queue still says it (see
        Waiting.note_reason)."""
        pool = self.pool
        while True:
            with pool.cv:
                choices = self._choices(conv, path)
                waiter = pool.waiting.waiters.get(ticket)
                if waiter:
                    waiter["asks"] = {"path": path}
                got = self._take_one([b for b in choices
                                      if not self._passes(b, ticket)],
                                     conv, tokens)
                if got:
                    return got
                # Nothing that could serve this is up, or draining to come
                # back after a restart. Waiting cannot help.
                if not any(b["up"] or b.get("draining") for b in choices):
                    return None
                if alive is not None and not alive():
                    return None
                pool.waiting.note_reason(ticket)
                pool.cv.wait(1.0)

    def _choices(self, conv, path):
        """The backends this turn may be read on. Held under the lock."""
        return [b for b in self.pool.backends if self._reads_for(b, conv, path)]

    def _passes(self, be, ticket):
        """True when an older request waits that could take a slot on `be`
        now: first come, first served. One that could not, because it is too
        big or held off by _owed, holds nobody back. Held under the lock."""
        if ticket is None:
            return False
        for older, w in self.pool.waiting.waiters.items():
            if older >= ticket:
                return False              # they are in order of arrival
            if not w["asks"]:
                continue                  # it waits for its own earlier turn
            conv, tokens, path = w["conv"], w["tokens"], w["asks"]["path"]
            if (self.pool.ledger.usable(be, tokens)
                    and any(b is be for b in self._choices(conv, path))
                    and not self._owed(be, conv)):
                return True
        return False

    def _take_one(self, choices, conv, tokens):
        """Take a slot on the first of these backends that has one, or None.
        The backend with the conversation's slot comes first: its cache is
        there, so it needs no recall. Then the one with the fewest turns, in
        table order. One owed to another turn is passed over. Held under the
        lock."""
        record = self.pool.pins.get(conv) if conv else None
        free = [b for b in choices if self.pool.ledger.usable(b, tokens)
                and not self._owed(b, conv)]
        for be in sorted(free, key=lambda b: (not self.holds_here(record, b),
                                              self.pool.ledger.busy(b))):
            got = self.pool.slots.take(be, conv, tokens)
            if got:
                return got
        return None

    @staticmethod
    def _reads_for(be, conv, path=None):
        """May this turn be read on `be`. A turn with no conversation has no
        pin, so no slot to carry: it is read only where it may generate."""
        return prefills(be, path) and (bool(conv) or generates(be, path))

    def _owed(self, be, conv):
        """True when another turn whose cache is in a slot on `be` waits to
        come back, and this turn's cache is not there. Taken, the slot would
        cost that turn a park and a recall. Held under the lock."""
        record = self.pool.pins.get(conv) if conv else None
        return not self.holds_here(record, be) and self._awaited(be, conv)

    def _awaited(self, be, conv):
        """True when another turn whose cache is in a slot here waits to come
        back. One that cannot fit on `be` is read elsewhere, so it holds
        nothing here. Held under the lock."""
        pool = self.pool
        for w in pool.waiting.waiters.values():
            other = pool.pins.get(w["conv"]) if w["conv"] != conv else None
            if (self.holds_here(other, be)
                    and not pool.ledger.in_flight(w["conv"])
                    and w["tokens"] <= be["n_ctx"]):
                return True
        return False

    @staticmethod
    def holds_here(record, be):
        """True when this conversation's cache is in a slot on `be`."""
        return (bool(record) and record.get("backend") == be["name"]
                and record.get("slot") is not None)
