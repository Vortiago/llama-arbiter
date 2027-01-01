"""Which backend takes a turn."""


class Readers:
    """Choose a backend for each turn, and wait for a free slot on one.

    Every backend reads and answers its own turns. A turn calls largest to
    see if it can be served at all, and then acquire. There is no lock
    here: see Pool."""

    def __init__(self, pool):
        self.pool = pool

    def largest(self):
        """The largest prompt that can be served: the largest context of a
        backend that is up, or draining: a drain is a restart, and it comes
        back."""
        return max([be["n_ctx"] for be in self.pool.backends
                    if be["up"] or be.get("draining")], default=0)

    def acquire(self, conv, tokens, alive=None, ticket=None, place=None):
        """Take a slot for this turn. Answers the turn's ReaderLease, or None.

        A busy box is a queue, not a refusal, so the wait has no deadline. It
        ends when a slot frees, when no backend can serve the request, or when
        `alive` says the client left. A turn waits for a free slot, never for
        one backend: every backend recalls from the same copies.

        `ticket` is this request's wait ticket: a request does not pass an
        older one (see _passes), and the reason it waited is snapshotted
        before each wait, while the queue still says it (see
        Waiting.note_reason).

        `place` is the turn's place on the card (router/card.py), or None
        with no card. The turn takes a slot only while the card is open to
        its model. Once it is closed, the turn waits in the card's queue, and
        keeps its ticket here."""
        pool = self.pool
        while True:
            with pool.cv:
                waiter = pool.waiting.waiters.get(ticket)
                if waiter:
                    waiter["asks"] = True
                if place is None or place.open():
                    got = self._take_one([b for b in pool.backends
                                          if not self._passes(b, ticket)],
                                         conv, tokens, ticket, place)
                    if got:
                        return got
                    # Nothing is up, or draining to come back after a
                    # restart. Waiting cannot help.
                    if not any(b["up"] or b.get("draining") for b in pool.backends):
                        return None
                    if alive is not None and not alive():
                        return None
                    pool.waiting.note_reason(ticket)
                    pool.cv.wait(1.0)
                    continue
                if waiter:
                    waiter["card"] = True
                pool.waiting.note_reason(ticket)
            try:
                back = place.wait(alive)
            finally:
                with pool.cv:
                    if waiter:
                        waiter["card"] = False
            if not back:
                return None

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
            if (self.pool.ledger.usable(be, w["tokens"])
                    and not self._owed(be, w["conv"])):
                return True
        return False

    def _take_one(self, choices, conv, tokens, ticket=None, place=None):
        """Take the slot of the first of these backends whose slot is free,
        or None. The backend with the conversation's slot comes first: its
        cache is there, so it needs no recall. Then table order. One owed to
        another turn is passed over. With a `place` on the card, None when
        the card is closed to its model. Held under the lock."""
        record = self.pool.conversations.get(conv)
        free = [b for b in choices if self.pool.ledger.usable(b, tokens)
                and not self._owed(b, conv)]
        if not free or (place is not None and not place.seat()):
            return None
        # usable() holds free(): under this hold of the lock the take gets
        # the slot.
        be = min(free, key=lambda b: not self.holds_here(record, b))
        return self.pool.slots.take(be, conv, tokens, ticket)

    def _owed(self, be, conv):
        """True when another turn whose cache is in a slot on `be` waits to
        come back, and this turn's cache is not there. Taken, the slot would
        cost that turn a park and a recall. Held under the lock."""
        record = self.pool.conversations.get(conv)
        return not self.holds_here(record, be) and self._awaited(be, conv)

    def _awaited(self, be, conv):
        """True when another turn whose cache is in a slot here waits to come
        back. One that cannot fit on `be` is read elsewhere, so it holds
        nothing here. Held under the lock."""
        pool = self.pool
        for w in pool.waiting.waiters.values():
            other = pool.conversations.get(w["conv"]) if w["conv"] != conv else None
            if (self.holds_here(other, be)
                    and not pool.ledger.in_flight(w["conv"])
                    and w["tokens"] <= be["n_ctx"]):
                return True
        return False

    @staticmethod
    def holds_here(record, be):
        """True when this conversation's cache is in the slot of `be`."""
        return bool(record) and record.slot == be["name"]
