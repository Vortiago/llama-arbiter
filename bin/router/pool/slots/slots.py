"""The slots: which one a turn takes, and whose cache is in it."""

from .lease import ReaderLease


class Slots:
    """Take a slot for a turn, and keep the records right about the slots.

    A turn takes its slot through Readers.acquire and gives it back through
    the lease it gets. Whether a slot is free is the Ledger's to say. There
    is no lock here: see Pool."""

    def __init__(self, pool):
        self.pool = pool

    def take(self, be, conv, tokens=0, turn=None):
        """Claim a backend's slot for turn number `turn`. Answers the
        ReaderLease, or None when the slot is held: by another turn, or by a
        copy being read out of it. Both are asked under one hold of the
        lock, because asked as two questions a copy could start on the slot
        between them, and the turn was refused where a busy box should
        queue."""
        pool = self.pool
        if not pool.ledger.free(be):
            return None
        be["served"] += 1
        pool.ledger.claim_read(be, conv, turn)
        if conv:
            pool.conversations.took_slot(conv, be["name"], tokens, turn)
        return ReaderLease(pool, be, conv)

    def forget(self, conv):
        """Drop what the router holds for a conversation it keeps nothing of:
        its record, and its copy."""
        pool = self.pool
        with pool.cv:
            record = pool.conversations.forget(conv)
            pool.ledger.forget(conv)
        if record and record.copy:
            pool.store.drop(record.copy.name)
            pool.copies.kept.save_conversations()

    def forget_slots(self, name):
        """This backend restarted or stopped, so its slot holds nothing.
        Held under the lock. The copies on disk are still good. A
        conversation mid-turn is left alone, because its own thread owns
        that slot, and so is one a save is reading."""
        pool = self.pool
        for conv, record in list(pool.conversations.items()):
            if (record.slot == name and not pool.ledger.in_flight(conv)
                    and not record.parking):
                pool.conversations.lost_slot(conv)
        pool.holds.forget(name)

    def take_slot(self, be, conv):
        """This conversation's cache goes into this backend's slot, so no
        other is in it any more. ensure_parked has copied whatever was worth
        a copy. A record left naming the slot was saved again before every
        later turn on the backend, with this conversation's cache under the
        other's name."""
        conversations = self.pool.conversations
        with self.pool.cv:
            for name, record in list(conversations.items()):
                if name != conv and record.slot == be["name"]:
                    conversations.lost_slot(name)

    def holds_slot(self, conv):
        """True when the router knows a slot holds this conversation."""
        with self.pool.cv:
            record = self.pool.conversations.get(conv)
            return bool(record) and record.slot is not None

    def has_cache(self, conv):
        """True when this conversation has a cache of its own, in a slot or
        on disk. Held under the lock."""
        record = self.pool.conversations.get(conv)
        return bool(record) and (record.copy is not None
                                 or record.slot is not None)

    def note_slot(self, conv, be):
        """This backend's slot holds this conversation's cache now: its read
        began there."""
        pool = self.pool
        with pool.cv:
            record = pool.conversations.get(conv)
            if record:
                record.cache_in(be["name"])
