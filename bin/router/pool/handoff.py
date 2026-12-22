"""The handoff: a turn read on one backend moves to a generator, through one
queue for every generator of the pool."""

import math, time
from collections import Counter
from dataclasses import dataclass, field
from ..backend.link import LOOK_TIMEOUT
from ..backends import generates
from ..identity import copy_is_current, short_key, worth_keeping
from ..transport import Gone, Overloaded, Rejected, reader_released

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

    A turn calls hand_off and nothing else. The Pool asks waits_for and
    generators before it lets a prompt be read on a generator, and waiting
    for the dashboard.

    A handoff moves a pin from one slot to another, so this writes both. In
    the pin: `backend`, `slot`, `using`, `inflight` and `last`. In the two
    backends: `busy`, `handed` and `refused_at`. The Pool says which slots
    are free, and Copies does the parks. There is no lock here: see Pool."""

    def __init__(self, pool):
        self.pool = pool
        # The carried turns waiting for a generator slot, first come first,
        # one queue for every generator. Written only by _join and _leave: a
        # place joins when the handoff begins and leaves when it has its
        # slot, or when the handoff ends.
        self.places = []
        # Backend name -> the turns in the generate queue it could serve.
        # Pool._owed asks for it: a read there would pass them.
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
            return self._stay(source, "the handoff is turned off", path)
        deadline = time.time() + pool.tuning.generate_patience
        if not migrate and generates(source, path):
            return self._stay(source, "this turn is not worth carrying", path)
        with pool.cv:
            nowhere = (generates(source, path)
                       and not self.generators(tokens, source, path))
            place = (None if nowhere
                     else self._join(tokens, source, path))
        if nowhere:
            return self._stay(source, "nothing that generates can take it",
                              path)
        try:
            return self._carry(conv, source, place, alive, deadline, remove)
        finally:
            with pool.cv:
                self._leave(place)

    def _carry(self, conv, source, place, alive, deadline, remove):
        """hand_off from the turn's place in the generate queue on. Its ways
        out are hand_off's."""
        pool = self.pool
        tokens, path = place.tokens, place.path
        released = False
        # Only for a reader that may not answer the path: one that may keeps
        # its slot, and answers itself when every generator is gone.
        with pool.cv:
            nothing_up = (not generates(source, path)
                          and not self.generators(tokens, source, path))
        if nothing_up:
            # Nothing generates this path yet and the instance holding it
            # does not. Park the read and give its slot back, then wait
            # holding nothing: a read left holding the slot starves every
            # other prefill on the instance, typed turns included, for as
            # long as the wait lasts.
            try:
                while nothing_up:
                    if alive is not None and not alive():
                        # The client leaving mid-turn. Past a release the
                        # cache is already parked and the caller's ending
                        # finishes it: `None` says so. Before one the
                        # give-up is the caller's to finish: it still holds
                        # `source` and parks what the read got through.
                        if released:
                            return None        # parked, and nobody to answer
                        raise Gone("while it waited for a slot to generate in")
                    if time.time() > deadline:
                        return self._out_of_patience(source, released, path)
                    if not released:
                        released = self._park_and_release(conv, source, remove)
                    with pool.cv:
                        pool.cv.wait(1.0)
                        nothing_up = not self.generators(tokens, source, path)
            except Exception as err:
                # Before a release the caller still holds the reader.
                if released:
                    raise reader_released(err)
                raise
        if not released:
            with pool.cv:
                record = pool.pins.get(conv)
                slot = record["slot"] if record else None
            if slot is None:
                return self._carry_failed(
                    source, "its prompt is in no slot to carry", path)

            if not pool.copies.save_park(conv, source, slot, remove,
                                         settle=False):
                return self._carry_failed(
                    source, "the slot had already changed hands", path)
            with pool.cv:
                record = pool.pins[conv]
                name = record["parked"]
                written = record.get("bytes") or 0
                got = self._claim_generator(place)
                if got is None:
                    released = self._let_go_for_the_wait(record, source, path)
                source["busy"] -= 1        # the reader takes the next prompt
                pool.flow.note(conv, "generate-queue")
                pool.cv.notify_all()
            if released:
                pool.store.settle(name)    # the wait can be long
        else:
            # The read is already parked and the slot it was read in given
            # back, so the copy is what travels from here; there is nothing
            # left to take out of `source`.
            with pool.cv:
                record = pool.pins.get(conv) or {}
                name = record.get("parked")
                written = record.get("bytes") or 0
            got = None
        queued = time.time()

        # A read is released only from a reader that may not answer this
        # path, so a way out below that answers on `source` finds the prompt
        # still in the slot this turn holds there.
        try:
            while True:
                if got is None:
                    try:
                        got = self._wait_to_generate(place, alive, deadline)
                    except Exception as err:
                        raise self._hand_back(source, released, err)
                if got is None:
                    if alive is not None and not alive():
                        if not released:
                            self._end_read_claim(conv)
                        return None            # parked, and nobody to answer
                    if not released:
                        with pool.cv:
                            source["busy"] += 1    # its slot is still claimed
                            gone = not self._untried_generators(place)
                        if gone and generates(source, path):
                            return source      # a slow answer beats none
                    return self._out_of_patience(source, released, path)
                target, free = got
                if self._restore(conv, target, free, name, remove):
                    break
                got = None
                with pool.cv:
                    retry = self._refused(place, target, free)
                    if retry and not released:
                        released = self._let_go_for_the_wait(
                            pool.pins.get(conv) or {}, source, path)
                        if released:
                            pool.store.settle(name)    # the wait can be long
                    elif not retry and not released:
                        source["busy"] += 1    # its slot is still claimed
                if retry:
                    continue                   # a peer it has not tried
                why = f"{target['name']} refused the restore"
                if released:
                    raise reader_released(Rejected(
                        f"no generator could take its prompt ({why})"))
                return self._carry_failed(source, why, path)
            waited = time.time() - queued

            with pool.cv:
                self._note_refusals(place, target)
                target["handed"].discard(free)
                record = pool.pins.get(conv)
                if record:
                    pool.end_claims(target, free, conv)
                    record["backend"] = target["name"]
                    record["slot"] = free
                    # Both: `slot` is where the cache is, `using` is what this
                    # turn was handed. _turn_slots answers from `using`, so
                    # without it a carried turn is invisible to the next chooser.
                    record["using"] = free
                    record["inflight"] = True
                pool.note_file("moved", conv, target, free, written)
                pool.flow.note(conv, "generate", target["name"], free)
                pool.cv.notify_all()
            pool.events.write("migrate", conv=short_key(conv), src=source["name"],
                         dst=target["name"], bytes=written,
                         waited=round(waited, 1))
            print(f"[router] {short_key(conv)} read on {source['name']}, "
                  f"generates on {target['name']} slot {free} after waiting "
                  f"{waited:.0f}s for it", flush=True)
            return target
        finally:
            pool.store.settle(name)        # read by the target, or by nobody

    def _restore(self, conv, target, slot, name, remove):
        """Put the carried copy into the generator slot. False when the
        generator refused it. The restore writes over the slot, as a read
        landing here would, so the cache in it is parked first. A save that
        throws is a refusal too: the slot and the busy count the carry took
        must still go back, or the generator keeps a slot no turn holds."""
        try:
            self.pool.copies.ensure_parked(target, conv, remove)
            self.pool.link.restore(target, slot, name)
        except Exception as err:
            print(f"[router] {short_key(conv)} could not be carried to "
                  f"{target['name']}: {err}", flush=True)
            return False
        return True

    def _park_and_release(self, conv, source, remove=None):
        """Park the read a waiting turn made and give its slot back, so the
        wait holds nothing and the instance is free to read the next prompt.

        False when there is no copy to wait on: the caller keeps holding
        `source`, as the give-up paths expect. The copy is the read's whole
        value, so once it is parked the slot is only where the prompt was
        read; another turn taking it loses nothing."""
        pool = self.pool
        with pool.cv:
            record = pool.pins.get(conv) if conv else None
            slot = record["slot"] if record else None
        if slot is None:
            return False
        # Settled: the wait to generate can run to generate_patience, so the
        # copy has to outlive the pages the read left behind.
        pool.copies.park_partial(conv, source, slot, remove)
        with pool.cv:
            record = pool.pins.get(conv)
            if not record or not copy_is_current(record):
                return False               # nothing to wait on yet; try again
            self._let_go_of_read(record)
            source["busy"] -= 1            # the reader takes the next prompt
            pool.flow.note(conv, "generate-queue")
            pool.cv.notify_all()
        return True

    def _end_read_claim(self, conv):
        """End the claim a held read keeps on its slot, for a hand_off that
        answers None: the caller then releases nothing. `busy` is already
        lowered. The slot and the copy both still hold the prompt, so the
        pin keeps naming both."""
        pool = self.pool
        with pool.cv:
            record = pool.pins.get(conv)
            if record:
                record.pop("using", None)
                record["inflight"] = False
                record["last"] = time.time()
            pool.cv.notify_all()

    def _let_go_for_the_wait(self, record, source, path):
        """Let go of the reader's slot for a wait to generate, when the
        reader may not answer this path. True when it let go. Held under
        the lock; `busy` is the caller's.

        Such a reader has no use for the slot during the wait, so the next
        prompt is read there. Held, it sat idle: 1154 of 1310 long waits on
        prefill ended within 3 s of a carry out of the reader holding it."""
        if generates(source, path):
            return False
        self._let_go_of_read(record)
        return True

    @staticmethod
    def _let_go_of_read(record):
        """Leave a parked read's pin holding no slot, so the next prompt can
        be read there. The pin then names only the copy. Held under the lock:
        the caller lowers `busy` in the same hold."""
        record["slot"] = None
        record.pop("using", None)
        record["inflight"] = False
        record["last"] = time.time()

    def _stay(self, source, why, path=None):
        """Generate where the prompt was read, because carrying it failed. Said
        aloud when the instance is set not to generate: nothing was carried,
        so there is no copy for a generator to restore."""
        if not generates(source, path):
            print(f"[router] generating on {source['name']} though it is set "
                  f"not to: {why}", flush=True)
        return source

    def _carry_failed(self, source, why, path=None):
        """Where to answer when the carry did not happen.

        Generating where the prompt was read is only a place when that
        backend may generate this path. One set not to must not answer it, so
        the turn fails cleanly instead: `Rejected` becomes the 502 the turn
        already sends for an error, never a reply from the reader. The
        caller's ending releases the read slot it still holds."""
        if not generates(source, path):
            raise Rejected(f"no generator could take its prompt ({why})")
        return self._stay(source, why, path)

    def _hand_back(self, source, released, err):
        """Settle who holds the reader for a fault nobody planned for in the
        wait to generate, where its `busy` is already lowered. A reader given
        back stays so, and the exception says it. One whose slot is still
        claimed is taken back for the caller's ending to release. Returns the
        exception, for `raise`."""
        if released:
            return reader_released(err)
        with self.pool.cv:
            source["busy"] += 1
        return err

    def _out_of_patience(self, source, released, path=None):
        """No generator took the turn within generate_patience. A reader
        that may answer this path answers it, slowly. Otherwise the turn is
        Overloaded, which the client sends again. `released` says the reader
        was given back for the wait, and the exception says so too."""
        why = f"no generator was free within {self.pool.tuning.generate_patience:.0f}s"
        if released:
            raise reader_released(Overloaded(why))
        if generates(source, path):
            return self._stay(source, why, path)
        raise Overloaded(why)

    def stays(self, source, path=None):
        """True when a turn read on `source` generates there, whatever comes
        up or goes down during the read. The turn's size is not asked: a
        generator not seen yet has `n_ctx` 0, and may be seen by then."""
        return generates(source, path) and not (
            self.pool.tuning.handoff and self._ahead(source, path))

    def _ahead(self, source, path=None):
        """Every backend that is a better place than `source` to generate
        this path, up or not, in pref order. pref is the operator's order of
        where to generate, so a turn only moves forward in it, and a peer of
        the same pref is no better place. A source that may not generate this
        path takes any generator. Whether the target also reads does not
        matter."""
        may_stay = generates(source, path)
        return [be for be in sorted(self.pool.backends, key=lambda b: b["pref"])
                if be is not source and generates(be, path)
                and not (may_stay and be["pref"] >= source["pref"])]

    def _eligible_generators(self, tokens, source, path=None):
        """Every backend a turn read on `source` may move to, up or not, in
        pref order: a better place, and big enough. Held under the lock."""
        return [be for be in self._ahead(source, path) if tokens <= be["n_ctx"]]

    def generators(self, tokens, source, path=None):
        """The generators a turn may take a slot on now: the eligible ones
        that are up and not draining, of the best pref among those. Peers of
        one pref are equal places. Empty when none is. Held under the
        lock."""
        ready = [be for be in self._eligible_generators(tokens, source, path)
                 if be["up"] and not be.get("draining")]
        return [be for be in ready if ready and be["pref"] == ready[0]["pref"]]

    def _waited_for(self, tokens, source, path=None):
        """The generators a turn in the generate queue counts against: the
        eligible ones of the best pref, up or down, fixed when it joins.
        `_owed` keeps a read off them. A generator never seen since the
        router started has `n_ctx` 0, so it is not eligible and not counted,
        even once it comes up during the wait. Held under the lock."""
        eligible = self._eligible_generators(tokens, source, path)
        return [be for be in eligible
                if eligible and be["pref"] == eligible[0]["pref"]]

    def _join(self, tokens, source, path=None):
        """Put a carried turn at the back of the generate queue. Returns its
        place. Held under the lock."""
        place = Place(tokens, source, path,
                      [be["name"]
                       for be in self._waited_for(tokens, source, path)])
        self.places.append(place)
        for name in place.names:
            self.waits[name] += 1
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

    def _refused(self, place, target, slot):
        """The restore of this place's turn failed on `target`. Give the slot
        back. True when a peer the turn has not tried may still take it:
        the place then waits again from where it stood in the queue, not
        from the back. Held under the lock."""
        target["busy"] -= 1
        target["handed"].discard(slot)
        place.refused.add(target["name"])
        untried = self._untried_generators(place)
        if untried:
            # It will not take `target` again, so it keeps no read off it.
            place.names = [name for name in place.names
                           if name != target["name"]]
            place.holding = False
            self._count_waits(place, +1)
        self.pool.cv.notify_all()
        return bool(untried)

    def _untried_generators(self, place):
        """The generators this place's turn may still take a slot on: up,
        and none that refused its restore. Held under the lock."""
        return [be for be in self.generators(place.tokens, place.source,
                                             place.path)
                if be["name"] not in place.refused]

    def _wait_to_generate(self, place, alive, deadline=math.inf):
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
                got = self._claim_generator(place)
                if got is not None:
                    return got
                if (generates(source, path)
                        and not self._untried_generators(place)):
                    return None
                if time.time() > deadline:
                    return None
                self.pool.cv.wait(1.0)

    def _claim_generator(self, place):
        """Claim a free generator slot for the turn at this place in the
        generate queue, or None. A turn ahead in the queue that could take
        the same generator takes it first. Held under the lock.

        Among free peers, the one that needs no save goes first, then the
        table order. The read is parked and restored whichever peer takes
        it, so a move between peers costs nothing more. A slot that holds
        another conversation's cache with no copy costs a save first."""
        # Each turn ahead keeps back the free slot it would take, and only
        # that one: the others are free for the turns behind it.
        kept = set()
        for other in self.places:
            if other is place:
                break
            if other.holding:
                continue
            open_slots = self._open_slots(other, kept)
            if open_slots:
                be, slot = min(open_slots,
                               key=lambda pair: self._generator_rank(*pair))
                kept.add((be["name"], slot))
        open_slots = self._open_slots(place, kept)
        if not open_slots:
            return None
        be, slot = min(open_slots, key=lambda pair: self._generator_rank(*pair))
        be["busy"] += 1                    # counted like a request
        # Recorded under the same hold, or a second carry inside this window
        # is handed the same slot and its restore lands on the first's cache.
        be["handed"].add(slot)
        # It has its slot, so it holds back no turn behind it from here.
        place.holding = True
        self._count_waits(place, -1)
        self.pool.cv.notify_all()
        return be, slot

    def _open_slots(self, place, kept):
        """The free generator slots this place may take, less those `kept`
        for turns ahead of it, as (backend, slot). Held under the lock."""
        return [(be, slot)
                for be in self.generators(place.tokens, place.source,
                                          place.path)
                if be["name"] not in place.refused
                for slot in self.pool.free_generator_slots(be)
                if (be["name"], slot) not in kept]

    def _generator_rank(self, be, slot):
        """Order free generator slots: one on a generator not refused
        lately first, then one that needs no save, then the table order.
        Held under the lock."""
        pool = self.pool
        needs_save = slot is not None and any(
            p.get("backend") == be["name"] and p.get("slot") == slot
            and not p.get("inflight") and not p.get("parking")
            and not copy_is_current(p) and worth_keeping(p, pool.tuning)
            for p in pool.pins.values())
        order = next(i for i, other in enumerate(pool.backends)
                     if other is be)
        return self._refused_lately(be), needs_save, order

    def _note_refusals(self, place, target):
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
