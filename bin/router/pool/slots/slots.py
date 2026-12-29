"""The slots: which one a turn takes, and whose cache is in it."""

import time


class Slots:
    """Take a slot for a turn, and keep the pins right about the slots.

    A turn takes its slot through Readers.acquire and gives it back with
    release. Which slot is free is the Ledger's to say. There is no lock
    here: see Pool."""

    def __init__(self, pool):
        self.pool = pool

    def take(self, be, conv, tokens=0):
        """Claim a backend and a slot on it. Answers (backend, slot), or
        None when every slot here is held: one another turn was handed, or one
        a copy is being read out of. Both are claimed under one hold of the
        lock, because asked as two questions a copy could start on the last
        free slot between them, and the turn was refused where a busy box
        should queue."""
        pool = self.pool
        slot = pool.ledger.pick_slot(be, conv)
        if slot is None:
            return None
        be["served"] += 1
        record = None
        if conv:
            # Updated in place. A fresh record dropped `opening` and
            # `parked_at`, which other paths write.
            record = pool.pins.get(conv)
            if record is None:
                # Named here because several readers index them directly.
                record = pool.pins[conv] = {"parked": None, "bytes": 0,
                                            "parking": False}
            # Before the record moves: what it holds says how much is new.
            record["to_read"] = pool.readers.left_to_read(record, be, tokens)
            record.update(
                backend=be["name"],
                # A slot id only means something on its own backend.
                slot=record.get("slot") if record.get("backend") == be["name"] else None,
                tokens=tokens,
                last=time.time(),
                turns=record.get("turns", 0) + 1)
        # Here and not in pick_slot, where a first turn has no record yet, so
        # the next turn was handed the slot this one reads in.
        pool.ledger.claim_read(be, slot, conv)
        if conv:
            pool.pins.move_to_end(conv)
            self._evict_pins()
        return be, slot

    def _evict_pins(self):
        """Keep max_pins records, least recently used first to go. Never a
        record a save is reading or a turn is still on: evicting one drops its
        copy from the map and its claim from the ledger, and its slot can
        be handed out mid-read. A turn waiting for a generator holds no slot
        and no read claim, but keeps its turn until it finishes; its parked
        copy is the reply it will carry, so evicting the record would delete
        it and fail the carry. Held under the lock."""
        pool = self.pool
        while len(pool.pins) > pool.tuning.max_pins:
            victim = next((name for name, p in pool.pins.items()
                           if not p.get("parking")
                           and not pool.ledger.in_flight(name)
                           and name not in pool.waiting.turns), None)
            if victim is None:
                break
            dropped = pool.pins.pop(victim)
            if dropped.get("parked"):
                pool.store.drop(dropped["parked"])   # its copy is orphaned

    def release(self, be, conv=None):
        """Give the backend back. The copy on disk stays: it is behind the
        slot but still a prefix, and the next save replaces it."""
        pool = self.pool
        with pool.cv:
            pool.ledger.release(be, conv)
            pool.cv.notify_all()

    def forget(self, conv):
        """Drop what the router holds for a conversation it keeps nothing of:
        its record, and the copy that carried it."""
        pool = self.pool
        with pool.cv:
            record = pool.pins.pop(conv, None)
            pool.ledger.forget(conv)
        if record and record.get("parked"):
            pool.store.drop(record["parked"])
            pool.copies.kept.save_pins()

    def forget_slots(self, name):
        """Forget which slot on this backend held what. Held under the lock.
        A restarted backend loses every slot. The pins stay: the copies on
        disk are still good. A conversation mid-turn is left alone, because
        its own thread owns that slot.

        The generation moves with the restart. A queued save's record keeps
        its claim across the restart (it is `parking`, skipped below), so the
        claim alone would let it write whatever the fresh backend now holds in
        that slot. A queued park compares the generation it reserved with."""
        pool = self.pool
        for be in pool.backends:
            if be["name"] == name:
                pool.ledger.restarted(be)
                be["refused_at"] = None
        for conv, record in pool.pins.items():
            if (record.get("backend") == name
                    and not pool.ledger.in_flight(conv)
                    and not record.get("parking")):
                record["slot"] = None
        pool.holds.forget(name)

    def take_slot(self, be, slot, conv):
        """This conversation's cache goes into this slot, so no other is in
        it any more. ensure_parked has copied whatever was worth a copy. A
        claim left standing was saved again before every later turn on the
        backend, with this conversation's cache under the other's name."""
        with self.pool.cv:
            self.end_claims(be, slot, conv)

    def end_claims(self, be, slot, conv):
        """take_slot, held under the lock."""
        for name, record in self.pool.pins.items():
            if (name != conv and record.get("backend") == be["name"]
                    and record.get("slot") == slot):
                record["slot"] = None

    def holds_slot(self, conv):
        """True when the router knows which slot holds this conversation."""
        pool = self.pool
        with pool.cv:
            record = pool.pins.get(conv)
            return bool(record) and record["slot"] is not None

    def has_cache(self, conv):
        """True when this conversation has a cache of its own, in a slot or
        on disk. Held under the lock."""
        record = self.pool.pins.get(conv)
        return bool(record) and (bool(record.get("parked"))
                                 or record["slot"] is not None)

    def pin_slot(self, conv):
        """The slot this conversation's cache is in now, or None. Held under
        the lock: hand_off moves it between a read and the reply."""
        pool = self.pool
        with pool.cv:
            record = pool.pins.get(conv) if conv else None
            return record.get("slot") if record else None

    def note_slot(self, conv, slot):
        """Record which slot served this conversation, for the save."""
        pool = self.pool
        with pool.cv:
            record = pool.pins.get(conv) if conv else None
            if record:
                record["slot"] = slot
