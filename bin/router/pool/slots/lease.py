"""The claim a turn holds on a slot, from its read to its end."""


class ReaderLease:
    """A turn's claim on the slot it reads and answers in.

    Slots.take makes one with the claim. Turn calls release at its end,
    whatever happened, and the claim goes back once. There is no lock
    here: see Pool."""

    def __init__(self, pool, be, conv, slot=None):
        self.pool = pool
        self.conv = conv
        self.backend = be      # where the claim is, or None once released
        self.slot = slot       # the slot it holds there

    def release(self):
        """The turn has ended. Twice is safe."""
        pool = self.pool
        with pool.cv:
            if self.backend is None:
                return
            pool.ledger.release(self.backend, self.conv)
            self.backend = None
            pool.cv.notify_all()
