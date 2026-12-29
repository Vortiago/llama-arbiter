"""The claim a turn holds on a slot, from its read to its end."""


class ReaderLease:
    """A turn's claim on the slot its prompt was read in.

    Slots.take makes one with the claim, and the turn passes it to hand_off.
    The handoff lends it, gives it back or moves it to a generator. Turn
    calls release at its end, whatever happened, and the claim goes back
    once. There is no lock here: see Pool."""

    def __init__(self, pool, be, conv, slot=None):
        self.pool = pool
        self.conv = conv
        self.backend = be      # where the claim is, or None once given back
        self.slot = slot       # the slot it holds there
        self.lent = False      # the backend does not count the turn meanwhile
        self.generator = None  # (backend, slot) a carry holds until it lands

    @property
    def given_back(self):
        return self.backend is None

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
        self.pool.ledger.end_read(self.conv, keep_slot)
        self.backend, self.lent = None, False

    def hold_generator(self, be, slot):
        """Claim `slot` on the generator `be` for the carry, before its
        restore lands. Held under the lock."""
        self.pool.ledger.claim_generate(be, slot)
        self.generator = (be, slot)

    def drop_generator(self):
        """Give back the generator slot of a restore that has not landed.
        Held under the lock."""
        if self.generator is None:
            return
        self.pool.ledger.end_generate(*self.generator)
        self.generator = None

    def move(self):
        """The carried turn's restore landed in the generator slot it holds.
        The lease holds the turn there now. Held under the lock."""
        target, slot = self.generator
        self._uncount()
        self.pool.ledger.land(target, slot, self.conv)
        self.backend, self.slot, self.lent = target, slot, False
        self.generator = None

    def release(self):
        """The turn has ended. Nothing more happens after a give_back, but a
        generator slot still held goes back."""
        pool = self.pool
        with pool.cv:
            if self.backend is None and self.generator is None:
                return
            self.drop_generator()
            if self.backend is not None:
                self.take_back()
                pool.ledger.release(self.backend, self.conv)
                self.backend = None
            pool.cv.notify_all()
