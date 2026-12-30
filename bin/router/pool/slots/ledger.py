"""Every claim on the slot of a backend, and whether it is free."""

import time
from dataclasses import dataclass, field

# A backend runs one slot, so every call to it names this one.
ONE_SLOT = 0


@dataclass
class Claims:
    """What holds the slot of one backend. Only the Ledger reads it."""

    # Turns counted against the backend's slot.
    busy: int = 0
    # The conversations whose turn in flight reads here.
    reading: set = field(default_factory=set)
    # The number of the turn that reads here, or None.
    turn: int | None = None
    # How many saves read the slot.
    saving: int = 0


class Ledger:
    """Claim a backend's slot for a turn or a save, and release it.

    A backend is one slot. Two accounts hold it: a turn in flight and a save
    that reads it. Every free-slot answer reads both. There is no lock here:
    see Pool."""

    def __init__(self, pool):
        self.pool = pool

    # What is claimed.

    @staticmethod
    def busy(be):
        """How many turns count against this backend's slot."""
        return be["claims"].busy

    @staticmethod
    def copying(be):
        """True while a save reads this backend's slot."""
        return be["claims"].saving > 0

    @staticmethod
    def turn_in(be):
        """The number of the turn that reads in this backend's slot, or
        None."""
        return be["claims"].turn

    def in_flight(self, conv):
        """True while a turn of this conversation holds a read claim."""
        return any(conv in be["claims"].reading for be in self.pool.backends)

    # Read claims.

    def claim_read(self, be, conv=None, turn=None):
        """Turn number `turn` of `conv` reads in this backend's slot. A turn
        with no conversation is only counted."""
        be["claims"].busy += 1
        be["claims"].turn = turn
        if conv:
            be["claims"].reading.add(conv)

    def release(self, be, conv=None):
        """The turn on this backend has ended. A turn with no conversation
        is only counted."""
        be["claims"].busy -= 1
        be["claims"].turn = None
        if conv:
            self._drop_read(conv)
            record = self.pool.conversations.get(conv)
            if record:
                record.ran(time.time())

    def forget(self, conv):
        """The router keeps nothing of `conv`, so its turn holds no slot."""
        self._drop_read(conv)

    def _drop_read(self, conv):
        for be in self.pool.backends:
            be["claims"].reading.discard(conv)

    # Save claims.

    @staticmethod
    def claim_save(be):
        be["claims"].saving += 1

    @staticmethod
    def release_save(be):
        be["claims"].saving -= 1

    # Whether the slot is free.

    @staticmethod
    def free(be):
        """True when no turn counts against this backend's slot and no save
        reads it."""
        claims = be["claims"]
        return claims.busy <= 0 and claims.saving <= 0

    def usable(self, be, tokens):
        """True if this backend is up, its slot is free, and it is big
        enough."""
        return (be["up"] and not be.get("draining") and self.free(be)
                and tokens <= be["n_ctx"])
