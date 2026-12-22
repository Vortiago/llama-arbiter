"""The generate queue: one queue for every generator of the pool."""

import math, time
from collections import Counter
from dataclasses import dataclass, field
from ...backend.link import LOOK_TIMEOUT
from ...backends import generates
from . import targets
from .carry import Carry, stay

# Polls a refused restore ranks a generator last for: see _refusal_lapse.
REFUSAL_POLLS = 3


@dataclass(eq=False)
class Place:
    """One carried turn's place in the generate queue. Compared by identity:
    two turns of one size, read on one reader, are still two places."""

    tokens: int
    source: dict
    path: str | None
    # The generators it counts against in GenerateQueue.waits.
    names: list = field(default_factory=list)
    # True until its handoff ends.
    waiting: bool = True
    # True while it holds a generator slot and restores into it. It then
    # keeps back no slot for itself, and keeps its place in case the
    # restore is refused.
    holding: bool = False
    # The generators that refused its restore. It does not take them again.
    refused: set = field(default_factory=set)


class GenerateQueue:
    """Hand a turn off to a generator, first come, first served.

    A turn calls hand_off, and stays to ask if it will move at all. The Pool
    asks waits_for and generators before it lets a prompt be read on a
    generator, and waiting for the dashboard. The Carry of each turn waits
    here for its slot.

    A slot is claimed in the backend's `busy` and `handed`, and a refusal is
    noted in `refused_at`. The Pool says which slots are free. There is no
    lock here: see Pool."""

    def __init__(self, pool):
        self.pool = pool
        # The carried turns waiting for a generator slot, first come first,
        # one queue for every generator. Written only by _join and _leave: a
        # place joins when the handoff begins and leaves when it has its
        # slot, or when the handoff ends.
        self.places = []
        # Backend name -> the turns in the generate queue it could serve.
        # Readers._owed asks for it: a read there would pass them.
        self.waits = Counter()

    def hand_off(self, conv, source, tokens, remove=None, alive=None,
                 migrate=True, path=None):
        """Move a conversation to the backend it generates on.

        The prefiller is released before the wait to generate. The other
        order left three prefillers idle for seven minutes on one reply.
        Between the save and the restore the conversation is parked, so a
        failure leaves it parked, not lost.

        Five ways out, and they say different things about who holds
        `source`:
          `source`  nothing was carried, and the caller still holds it
          None      the cache is parked and `source` is already released
          Gone      the client left before any of that. Nothing is parked,
                    the caller still holds `source`, and its ending is the
                    one that releases it and parks what the read got through
          Rejected  no generator could take it. The caller holds `source`
                    again, unless the exception's `reader_released` says the
                    reader was given back for the wait
          Overloaded  none did within generate_patience. As Rejected

        `migrate` false asks for a turn that is not worth carrying: a park and
        a recall of the whole slot, to write one token. A source that may not
        generate is carried anyway. Which instances answer is the operator's
        to say, not this turn's.
        """
        pool = self.pool
        remove = remove or pool.store.drop
        if not pool.tuning.handoff:
            return stay(source, "the handoff is turned off", path)
        deadline = time.time() + pool.tuning.generate_patience
        if not migrate and generates(source, path):
            return stay(source, "this turn is not worth carrying", path)
        with pool.cv:
            nowhere = (generates(source, path)
                       and not self.generators(tokens, source, path))
            place = (None if nowhere
                     else self._join(tokens, source, path))
        if nowhere:
            return stay(source, "nothing that generates can take it", path)
        try:
            return Carry(pool, conv, place, alive, deadline, remove).run()
        finally:
            with pool.cv:
                self._leave(place)

    def stays(self, source, path=None):
        """True when a turn read on `source` generates there, whatever comes
        up or goes down during the read. The turn's size is not asked: a
        generator not seen yet has `n_ctx` 0, and may be seen by then."""
        return generates(source, path) and not (
            self.pool.tuning.handoff
            and targets.ahead(self.pool.backends, source, path))

    def generators(self, tokens, source, path=None):
        """The generators a turn may take a slot on now: the eligible ones
        that are up and not draining, of the best pref among those. Empty
        when none is. Held under the lock."""
        return targets.best(
            [be for be in targets.eligible(self.pool.backends, tokens, source, path)
             if be["up"] and not be.get("draining")])

    def untried_generators(self, place):
        """The generators this place's turn may still take a slot on: up,
        and none that refused its restore. Held under the lock."""
        return [be for be in self.generators(place.tokens, place.source,
                                             place.path)
                if be["name"] not in place.refused]

    def _join(self, tokens, source, path=None):
        """Put a carried turn at the back of the generate queue. Returns its
        place. Held under the lock.

        It counts against the eligible generators of the best pref, up or
        down, fixed now. `_owed` keeps a read off them. A generator never
        seen since the router started has `n_ctx` 0, so it is not eligible
        and not counted, even once it comes up during the wait."""
        waited_for = targets.best(
            targets.eligible(self.pool.backends, tokens, source, path))
        place = Place(tokens, source, path, [be["name"] for be in waited_for])
        self.places.append(place)
        self._count_waits(place, +1)
        return place

    def _leave(self, place):
        """Take a turn out of the generate queue, whatever way its handoff
        ended. Twice is safe. Held under the lock."""
        if not place.waiting:
            return
        place.waiting = False
        self.places = [other for other in self.places
                       if other is not place]
        if not place.holding:
            self._count_waits(place, -1)
        self.pool.cv.notify_all()          # the next in the queue may be first

    def _count_waits(self, place, step):
        """Count a place in `waits`, or stop counting it. Held under
        the lock."""
        for name in place.names:
            self.waits[name] += step

    def wait_to_generate(self, place, alive, deadline=math.inf):
        """Wait in the queue until a generator has a slot for this place.
        Returns (backend, slot id), or None when the client left, the
        deadline passed, or no generator it may still try is up and the
        reader may answer this path itself.

        First come, first served. Polled, every waiter raced for a freed
        slot, and a turn that had waited minutes could lose it to one that
        had just arrived. A generator that drains or restarts keeps the
        turns in their places: they wait for its peers, or for it to come
        back."""
        source, path = place.source, place.path
        while True:
            with self.pool.cv:
                # Before the take: a turn nobody waits for gives its place
                # to the one behind it.
                if alive is not None and not alive():
                    return None
                got = self.claim_generator(place)
                if got is not None:
                    return got
                if (generates(source, path)
                        and not self.untried_generators(place)):
                    return None
                if time.time() > deadline:
                    return None
                self.pool.cv.wait(1.0)

    def claim_generator(self, place):
        """Claim a free generator slot for the turn at this place in the
        generate queue, or None. A turn ahead in the queue that could take
        the same generator takes it first. Held under the lock.

        Among free peers, the one that needs no save goes first, then the
        table order. The read is parked and restored whichever peer takes
        it, so a move between peers costs nothing more. A slot that holds
        another conversation's cache with no copy costs a save first."""
        found = self._best_slot(place, self._kept_for_those_ahead(place))
        if found is None:
            return None
        be, slot = found
        be["busy"] += 1                    # counted like a request
        # Recorded under the same hold, or a second carry inside this window
        # is handed the same slot and its restore lands on the first's cache.
        be["handed"].add(slot)
        # It has its slot, so it holds back no turn behind it from here.
        place.holding = True
        self._count_waits(place, -1)
        self.pool.cv.notify_all()
        return be, slot

    def _kept_for_those_ahead(self, place):
        """The free slots kept back for the turns ahead of this place. Each
        keeps the one it would take, and only that one: the others are free
        for the turns behind it. Held under the lock."""
        kept = set()
        for other in self.places:
            if other is place:
                break
            found = None if other.holding else self._best_slot(other, kept)
            if found:
                kept.add((found[0]["name"], found[1]))
        return kept

    def _best_slot(self, place, kept):
        """The free generator slot this place would take, less those `kept`
        for turns ahead of it, as (backend, slot), or None. Held under the
        lock."""
        free = [(be, slot) for be in self.untried_generators(place)
                for slot in self.pool.slots.free_generator_slots(be)
                if (be["name"], slot) not in kept]
        return min(free, key=lambda pair: self._generator_rank(*pair),
                   default=None)

    def _generator_rank(self, be, slot):
        """Order free generator slots: one on a generator not refused
        lately first, then one that needs no save, then the table order.
        Held under the lock."""
        pool = self.pool
        needs_save = any(p["slot"] == slot
                         for _, p in pool.copies.parks.unparked(be))
        order = next(i for i, other in enumerate(pool.backends)
                     if other is be)
        return self._refused_lately(be), needs_save, order

    def refused(self, place, target, slot):
        """The restore of this place's turn failed on `target`. Give the slot
        back. True when a peer the turn has not tried may still take it:
        the place then waits again from where it stood in the queue, not
        from the back. Held under the lock."""
        target["busy"] -= 1
        target["handed"].discard(slot)
        place.refused.add(target["name"])
        untried = self.untried_generators(place)
        if untried:
            # It will not take `target` again, so it keeps no read off it.
            place.names = [name for name in place.names
                           if name != target["name"]]
            place.holding = False
            self._count_waits(place, +1)
        self.pool.cv.notify_all()
        return bool(untried)

    def note_refusals(self, place, target):
        """The turn at this place was restored on `target`. The generators
        that refused it before are at fault, not its copy, so they rank after
        their peers for a while. A copy that every peer refuses marks none.
        `target` took a restore, so it is clear. Held under the lock."""
        now = time.time()
        for be in self.pool.backends:
            if be["name"] in place.refused:
                be["refused_at"] = now
        target["refused_at"] = None

    def _refusal_lapse(self):
        """How long a refusal ranks a generator after its peers. Its only job
        is to cover a crashed generator until the polls see it down: two
        polls must miss, each up to LOOK_TIMEOUT late. Three polls cover
        those two and the one under way."""
        return REFUSAL_POLLS * (self.pool.tuning.poll + LOOK_TIMEOUT)

    def _refused_lately(self, be):
        """True while a refusal ranks this generator after its peers."""
        refused_at = be.get("refused_at")
        return (refused_at is not None
                and time.time() - refused_at < self._refusal_lapse())

    def waits_for(self, be):
        """True when a turn in the queue counts against this generator. A
        read there would pass it. Held under the lock."""
        return bool(self.waits[be["name"]])

    def waiting(self):
        """How many turns wait in the queue. Held under the lock."""
        return sum(1 for place in self.places if not place.holding)
