"""Every claim on the slots of a backend, and which slots are free."""

import time
from collections import Counter
from dataclasses import dataclass, field


@dataclass
class Claims:
    """What holds the slots of one backend. Only the Ledger reads it."""

    # Turns counted against the backend's slots: reads, and carried turns.
    busy: int = 0
    # Conversation -> the slot its turn in flight holds here.
    reading: dict = field(default_factory=dict)
    # Slots a carried turn was handed before its restore lands.
    handed: set = field(default_factory=set)
    # Slot id -> how many saves read it. Two pins can name one slot, so two
    # saves of it can overlap.
    saving: Counter = field(default_factory=Counter)
    # Bumped on every restart, so a save queued before one is skipped.
    generation: int = 0


class Ledger:
    """Claim a slot for a read, a generate or a save, and release it.

    Four accounts hold a slot: a turn in flight (`reading`), a save that
    reads it, a carried turn handed it before its restore lands, and the
    last poll. Every free-slot answer reads all four. There is no lock
    here: see Pool."""

    def __init__(self, pool):
        self.pool = pool

    # What is claimed.

    @staticmethod
    def busy(be):
        """How many turns count against this backend's slots."""
        return be["claims"].busy

    @staticmethod
    def copying(be):
        """True while a save reads any slot of this backend."""
        return bool(be["claims"].saving)

    @staticmethod
    def generation(be):
        """The backend's restart count."""
        return be["claims"].generation

    def restarted(self, be):
        """The backend lost every slot."""
        be["claims"].generation += 1

    def in_flight(self, conv):
        """True while a turn of this conversation holds a read claim."""
        return any(conv in be["claims"].reading for be in self.pool.backends)

    def turns_in_flight(self):
        """(backend, conversation, slot) for each turn in flight."""
        return [(be, conv, slot) for be in self.pool.backends
                for conv, slot in be["claims"].reading.items()]

    # Read claims.

    def claim_read(self, be, slot, conv=None):
        """A turn of `conv` reads in `slot`. With no conversation, this only
        counts the turn: a lent claim taken back."""
        be["claims"].busy += 1
        if conv:
            be["claims"].reading[conv] = slot

    def end_read(self, conv, keep_slot=False):
        """The turn of `conv` no longer holds a slot. `keep_slot` leaves its
        pin naming the slot its cache is still in."""
        self._drop_read(conv)
        record = self.pool.pins.get(conv) if conv else None
        if not record:
            return
        if not keep_slot:
            record["slot"] = None
        record["last"] = time.time()

    def release(self, be, conv=None):
        """The turn on this backend has ended. With no conversation, this
        only stops counting the turn: a lent claim."""
        be["claims"].busy -= 1
        if conv:
            self._drop_read(conv)
            record = self.pool.pins.get(conv)
            if record:
                record["last"] = time.time()

    def forget(self, conv):
        """The router keeps nothing of `conv`, so its turn holds no slot."""
        self._drop_read(conv)

    def _drop_read(self, conv):
        for be in self.pool.backends:
            be["claims"].reading.pop(conv, None)

    # Generate claims.

    def claim_generate(self, be, slot):
        """A carried turn takes `slot` before its restore lands."""
        be["claims"].busy += 1
        be["claims"].handed.add(slot)

    def land(self, be, slot, conv):
        """The carried turn's restore landed. Its read claim holds the slot
        now, and its pin says the cache is there."""
        be["claims"].handed.discard(slot)
        record = self.pool.pins.get(conv) if conv else None
        if record:
            self._drop_read(conv)
            be["claims"].reading[conv] = slot
            record.update(backend=be["name"], slot=slot)

    def end_generate(self, be, slot):
        """The restore into `slot` did not land. The carry gives it back."""
        self.release(be)
        be["claims"].handed.discard(slot)

    # Save claims.

    @staticmethod
    def claim_save(be, slot):
        be["claims"].saving[slot] += 1

    @staticmethod
    def release_save(be, slot):
        saving = be["claims"].saving
        saving[slot] -= 1
        if saving[slot] <= 0:
            del saving[slot]        # the last save of it lets it go

    # Which slots are free.

    def _free_slots(self, be, skip=None):
        """The slots of this backend that no claim holds, those the last poll
        saw idle, then those it saw working. `skip` leaves out one
        conversation's own claim."""
        claims = be["claims"]
        taken = self._turn_slots(be, skip) | set(claims.saving) | claims.handed
        ids = self._ids(be)
        working = self._working(be)
        free = [i for i in ids if i not in taken]
        return ([i for i in free if i not in working],
                [i for i in free if i in working])

    def pick_slot(self, be, conv):
        """The slot a read of this conversation takes on this backend, or
        None. A conversation holding a slot here keeps it, unless a save
        reads it or a carried turn was handed it."""
        pool = self.pool
        with pool.cv:
            record = pool.pins.get(conv) if conv else None
            claims = be["claims"]
            if (record and record["backend"] == be["name"]
                    and record["slot"] is not None
                    and record["slot"] not in claims.saving
                    and record["slot"] not in claims.handed):
                return record["slot"]
            idle, working = self._free_slots(be, skip=conv)
            free = idle or working
            return free[0] if free else None

    def free_to_generate(self, be):
        """The slots a carried turn can take now, no more than `busy` leaves
        room for. Only those the last poll saw idle."""
        room = be["slots"] - be["claims"].busy
        if room <= 0:
            return []
        idle, _ = self._free_slots(be)
        return idle[:room]

    def usable(self, be, tokens):
        """True if this backend is up, has a free slot, and is big enough. A
        slot a save reads counts as busy, unless a turn already counts it."""
        claims = be["claims"]
        copying = 0
        if claims.saving:
            owned = self._turn_slots(be)
            copying = sum(1 for slot in claims.saving if slot not in owned)
        return (be["up"] and not be.get("draining")
                and claims.busy + copying < be["slots"]
                and tokens <= be["n_ctx"])

    @staticmethod
    def _turn_slots(be, skip=None):
        """The slots on this backend a turn in flight holds."""
        held = {slot for conv, slot in be["claims"].reading.items()
                if conv != skip}
        held.discard(None)
        return held

    @staticmethod
    def _ids(be):
        detail = be.get("slots_detail") or []
        return [s["id"] for s in detail] or list(range(max(1, be.get("slots", 1))))

    @staticmethod
    def _working(be):
        return {s["id"] for s in be.get("slots_detail") or [] if s.get("busy")}
