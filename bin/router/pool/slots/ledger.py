"""Every claim on the slots of a backend, and which slots are free."""

import time
from collections import Counter
from dataclasses import dataclass, field


@dataclass
class Claims:
    """What holds the slots of one backend. Only the Ledger reads it."""

    # Turns counted against the backend's slots: reads, and carried turns.
    busy: int = 0
    # Slots a carried turn was handed before its restore lands.
    handed: set = field(default_factory=set)
    # Slot id -> how many saves read it. Two pins can name one slot, so two
    # saves of it can overlap.
    saving: Counter = field(default_factory=Counter)
    # Bumped on every restart, so a save queued before one is skipped.
    generation: int = 0


class Ledger:
    """Claim a slot for a read, a generate or a save, and release it.

    Four accounts hold a slot: a turn's pin (`using`, while `inflight`), a
    save that reads it, a carried turn handed it before its restore lands,
    and the last poll. Every free-slot answer reads all four. There is no
    lock here: see Pool."""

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

    # Read claims.

    def claim_read(self, be, slot, record=None):
        """A turn reads in `slot`. Its pin, when it has one, names the slot."""
        be["claims"].busy += 1
        if record is not None:
            record.update(using=slot, inflight=True)

    def lend(self, be):
        """The turn waits elsewhere and keeps its slot. The backend may read
        its next prompt in another one meanwhile."""
        be["claims"].busy -= 1

    def take_back(self, be):
        """End a lend: the turn counts against the backend again."""
        be["claims"].busy += 1

    @staticmethod
    def end_read(record, keep_slot=False):
        """The pin no longer holds a slot for a turn in flight. `keep_slot`
        leaves it naming the slot its cache is still in."""
        if not record:
            return
        if not keep_slot:
            record["slot"] = None
        record.pop("using", None)
        record["inflight"] = False
        record["last"] = time.time()

    def release(self, be, record=None):
        """The turn on this backend has ended."""
        be["claims"].busy -= 1
        if record:
            record["inflight"] = False
            record["last"] = time.time()

    # Generate claims.

    def claim_generate(self, be, slot):
        """A carried turn takes `slot` before its restore lands."""
        be["claims"].busy += 1
        be["claims"].handed.add(slot)

    def land(self, be, slot, record):
        """The carried turn's restore landed. Its pin holds the slot now."""
        be["claims"].handed.discard(slot)
        if record:
            # Both: `slot` is where the cache is, `using` what the turn holds.
            record.update(backend=be["name"], slot=slot, using=slot,
                          inflight=True)

    def refuse(self, be, slot):
        """The restore into `slot` failed. The carry gives the slot back."""
        be["claims"].busy -= 1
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

    def free_slots(self, be, skip=None):
        """The slots of this backend that no claim holds, those the last poll
        saw idle first. `skip` leaves out one conversation's own claim."""
        claims = be["claims"]
        taken = self._turn_slots(be, skip) | set(claims.saving) | claims.handed
        ids = self._ids(be)
        working = self._working(be)
        free = [i for i in ids if i not in taken]
        return ([i for i in free if i not in working]
                + [i for i in free if i in working])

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
            free = self.free_slots(be, skip=conv)
            return free[0] if free else None

    def free_to_generate(self, be):
        """The slots a carried turn can take now, no more than `busy` leaves
        room for. Only those the last poll saw idle."""
        room = be["slots"] - be["claims"].busy
        if room <= 0:
            return []
        working = self._working(be)
        return [i for i in self.free_slots(be) if i not in working][:room]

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

    def _turn_slots(self, be, skip=None):
        """The slots on this backend a turn in flight holds."""
        held = {p.get("using") for name, p in self.pool.pins.items()
                if name != skip and p.get("inflight")
                and p.get("backend") == be["name"]}
        held.discard(None)
        return held

    @staticmethod
    def _ids(be):
        detail = be.get("slots_detail") or []
        return [s["id"] for s in detail] or list(range(max(1, be.get("slots", 1))))

    @staticmethod
    def _working(be):
        return {s["id"] for s in be.get("slots_detail") or [] if s.get("busy")}
