"""The slots: which one a turn takes, and whose cache is in it."""

import time


class Slots:
    """Claim a slot for a turn, and keep the pins right about the slots.

    A turn takes its slot through Readers.acquire and gives it back with
    release. The handoff asks free_generator_slots.

    A slot is taken by four accounts: `using` on a pin in flight, `saving`
    while a copy is read out of it, `handed` while a carried turn is about to
    restore into it, and the last poll. There is no lock here: see Pool."""

    def __init__(self, pool):
        self.pool = pool

    def pick_slot(self, be, conv):
        """The slot this read should use on this backend. The router chooses:
        a reply names its slot only on some paths. A conversation holding a
        slot here keeps it. Otherwise one no other request was handed: the
        poll is two seconds old, so requests arriving together would all be
        told the same slot."""
        pool = self.pool
        with pool.cv:
            record = pool.pins.get(conv) if conv else None
            if (record and record["backend"] == be["name"]
                    and record["slot"] is not None
                    # Not while a save is reading it, even though the cache in
                    # it is this conversation's own: the read would write into
                    # the slot the copy is being taken from. ensure_parked can
                    # have started one between this turn's release and now.
                    # Nor while a carried turn is about to restore over it.
                    and record["slot"] not in be["saving"]
                    and record["slot"] not in be["handed"]):
                return record["slot"]
            taken = self._turn_slots(be, skip=conv)
            detail = be.get("slots_detail") or []
            ids = [s["id"] for s in detail] or list(
                range(max(1, be.get("slots", 1))))
            working = {s["id"] for s in detail if s.get("busy")}
            taken.update(be["saving"])
            taken.update(be["handed"])
            # Free by both accounts first. Then merely not handed out: the
            # poll is the older of the two.
            # None rather than ids[0]: a slot a save is still reading must
            # not be handed out, or the copy lands under the wrong
            # conversation's name. acquire treats the backend as full.
            return next((i for i in ids if i not in taken and i not in working),
                        next((i for i in ids if i not in taken), None))

    def free_generator_slots(self, be):
        """The slots on this generator a carried turn can take now, lowest
        first, no more than `busy` leaves room for. Held under the lock.

        The same three accounts pick_slot reads, for the generate side: a slot
        another turn was handed, a slot a copy is being read out of, and the
        poll. The poll alone is two seconds old, so two turns carried inside
        one window were told the same slot and the second restore landed on
        the first turn's cache. `handed` is the fourth: a slot this router
        gave a carry whose restore has not landed yet."""
        room = be["slots"] - be["busy"]
        if room <= 0:
            return []
        taken = self._turn_slots(be) | set(be["saving"]) | be["handed"]
        detail = be.get("slots_detail") or []
        ids = ([slot["id"] for slot in detail if not slot["busy"]] if detail
               else range(be["slots"]))      # nothing reported yet
        return [slot for slot in ids if slot not in taken][:room]

    def _turn_slots(self, be, skip=None):
        """The slots on this backend a turn owns. Held under the lock. `skip`
        leaves out one conversation's own, for a caller asking what is left
        for it."""
        held = {p.get("using") for name, p in self.pool.pins.items()
                if name != skip and p.get("inflight")
                and p.get("backend") == be["name"]}
        held.discard(None)
        return held

    def usable(self, be, tokens):
        """True if this backend is up, has a free slot, and is big enough.

        A slot a copy is being read out of counts as busy, because `busy` does
        not: the turn that filled it has its reply and has been released. Only
        the copies no turn is already counted for, or a turn saving over its
        own slot would fill two places at once."""
        copying = 0
        if be["saving"]:           # no copy, so nothing to count: no walk
            owned = self._turn_slots(be)
            copying = sum(1 for slot in be["saving"] if slot not in owned)
        return (be["up"] and not be.get("draining")
                and be["busy"] + copying < be["slots"]
                and tokens <= be["n_ctx"])

    def take(self, be, conv, tokens=0):
        """Claim a backend and a slot on it. Answers (backend, slot), or
        None when every slot here is held: one another turn was handed, or one
        a copy is being read out of. Both are claimed under one hold of the
        lock, because asked as two questions a copy could start on the last
        free slot between them, and the turn was refused where a busy box
        should queue."""
        pool = self.pool
        slot = self.pick_slot(be, conv)
        if slot is None:
            return None
        be["busy"] += 1
        be["served"] += 1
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
                inflight=True,
                # `_turn_slots` is built from `using`. Set here and not in
                # pick_slot, where a first turn has no record yet, so the
                # next turn was handed the slot this one reads in.
                using=slot,
                turns=record.get("turns", 0) + 1)
            pool.pins.move_to_end(conv)
            self._evict_pins()
        return be, slot

    def _evict_pins(self):
        """Keep max_pins records, least recently used first to go. Never a
        record a save is reading or a turn is still on: evicting one drops its
        copy from the map and its `using` from _turn_slots, and its slot can
        be handed out mid-read. A turn waiting for a generator holds no slot
        and no `inflight`, but keeps its claim until it finishes; its parked
        copy is the reply it will carry, so evicting the record would delete
        it and fail the carry. Held under the lock."""
        pool = self.pool
        while len(pool.pins) > pool.tuning.max_pins:
            victim = next((name for name, p in pool.pins.items()
                           if not p.get("inflight") and not p.get("parking")
                           and name not in pool.waiting.turns), None)
            if victim is None:
                break
            dropped = pool.pins.pop(victim)
            if dropped.get("parked"):
                pool.store.drop(dropped["parked"])   # its copy is orphaned

    def release(self, be, conv=None):
        """Give the backend back. The copy on disk stays: it is behind the
        slot but still a prefix, and the next save overwrites it under the
        same name."""
        pool = self.pool
        with pool.cv:
            be["busy"] -= 1
            record = pool.pins.get(conv) if conv else None
            if record:
                record["inflight"] = False
                record["last"] = time.time()
            pool.cv.notify_all()

    def forget(self, conv):
        """Drop what the router holds for a conversation it keeps nothing of:
        its record, and the copy that carried it."""
        pool = self.pool
        with pool.cv:
            record = pool.pins.pop(conv, None)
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
        that slot. `save_park` compares the generation the job captured."""
        pool = self.pool
        for be in pool.backends:
            if be["name"] == name:
                be["generation"] += 1
                be["refused_at"] = None
        for record in pool.pins.values():
            if (record.get("backend") == name
                    and not record.get("inflight")
                    and not record.get("parking")):
                record["slot"] = None
                record.pop("using", None)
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
