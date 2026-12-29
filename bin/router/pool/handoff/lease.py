"""The claim a turn holds on a slot, from its read to its end."""


class ReaderLease:
    """A turn's claim on the slot its prompt was read in.

    Turn takes one with its reader and passes it to hand_off. The handoff
    lends it, gives it back or moves it to a generator. Turn calls release
    at its end, whatever happened, and the claim goes back once. There is no
    lock here: see Pool."""

    def __init__(self, pool, be, conv):
        self.pool = pool
        self.conv = conv
        self.backend = be      # where the claim is, or None once given back
        self.lent = False      # the backend does not count the turn meanwhile

    @property
    def given_back(self):
        return self.backend is None

    def _record(self):
        return self.pool.pins.get(self.conv) if self.conv else None

    def _uncount(self):
        """The backend stops counting the turn, if it still does. True when
        it did."""
        if self.backend is None or self.lent:
            return False
        self.pool.ledger.release(self.backend)
        return True

    def lend(self):
        """The turn waits for a generator and keeps its slot. The backend
        reads its next prompt in another one. Held under the lock."""
        if self._uncount():
            self.lent = True

    def take_back(self):
        """End a lend. Held under the lock."""
        if self.lent:
            self.pool.ledger.claim_read(self.backend, None)
            self.lent = False

    def give_back(self, keep_slot=False):
        """Let go of the slot before the turn ends. `keep_slot` leaves the pin
        naming the slot its cache is still in. Held under the lock."""
        if self.backend is None:
            return
        self._uncount()
        self.pool.ledger.end_read(self._record(), keep_slot)
        self.backend, self.lent = None, False

    def move(self, target, slot):
        """The carried turn's restore landed in `slot` on `target`. The claim
        the generate queue made there is this lease's now. Held under the
        lock."""
        self._uncount()
        self.pool.ledger.land(target, slot, self._record())
        self.backend, self.lent = target, False

    def release(self):
        """The turn has ended. Nothing happens after a give_back."""
        pool = self.pool
        with pool.cv:
            if self.backend is None:
                return
            self.take_back()
            pool.ledger.release(self.backend, self._record())
            self.backend = None
            pool.cv.notify_all()
