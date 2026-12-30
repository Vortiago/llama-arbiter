"""The move of one turn from the backend that read it to a generator."""

import time
from ...backends import generates
from ...identity import copy_is_current, short_key
from ...kinds import HANDOFF
from ...transport import Gone, Overloaded, Rejected
from ..copies import CARRY


def stay(source, why, path=None):
    """Generate where the prompt was read, because nothing carries it. Said
    aloud when the instance is set not to generate: nothing was carried, so
    there is no copy for a generator to restore."""
    if not generates(source, path):
        print(f"[router] generating on {source['name']} though it is set "
              f"not to: {why}", flush=True)
    return source


class Carry:
    """Park what the reader holds, wait for a generator, and restore it there.

    GenerateQueue.hand_off makes one for each turn, once it has a place in the
    queue. The ways out of run are hand_off's.

    The turn's lease says who holds the reader's slot: Carry lends it, gives
    it back or moves it. The lease also holds the generator slot from its
    claim until the restore lands, so every way out gives that back. Only a reader that may not answer this path is given
    back for the wait, so a way out that answers on `source` finds the prompt
    still in the slot. There is no lock here: see Pool."""

    def __init__(self, pool, conv, lease, place, alive, deadline, remove):
        self.pool = pool
        self.queue = pool.generate_queue
        self.conv = conv
        self.lease = lease
        self.place = place
        self.source, self.path = place.source, place.path
        self.alive = alive
        self.deadline = deadline
        self.remove = remove
        self.copy = None               # the file that travels
        self.size = 0

    def run(self):
        """Carry the turn. See GenerateQueue.hand_off."""
        if not self._wait_for_one_up():
            return None
        got = None
        if self.lease.given_back:
            self._find_copy()
        else:
            failed = self._park()
            if failed:
                return self._failed(failed)
            got = self._leave_reader()
        queued = time.time()
        try:
            while True:
                got = got or self._wait_for_slot()
                if got is None:
                    return self._no_slot()
                target, slot = got
                if self._restore(target, slot):
                    break
                got = None
                if not self._may_try_a_peer(target):
                    return self._failed(f"{target['name']} refused the restore")
            self._arrive(target, slot, time.time() - queued)
            return target
        finally:
            self.pool.store.settle(self.copy)  # read by the target, or by nobody

    def _client_left(self):
        return self.alive is not None and not self.alive()

    # Before the read is parked.

    def _wait_for_one_up(self):
        """Wait while nothing up generates this path and the reader may not
        either. False when the client left after its read was parked.

        The read is parked and its slot given back, and the turn waits
        holding nothing: a read left holding the slot starves every other
        prefill on the instance, typed turns included, for as long as the
        wait lasts. A reader that may answer keeps its slot, and answers
        itself when every generator is gone."""
        with self.pool.cv:
            nothing_up = (not generates(self.source, self.path)
                          and self._nothing_up())
        while nothing_up:
            if self._client_left():
                # Past a give-back the cache is parked. Before one the
                # caller still holds `source` and parks what the read got
                # through.
                if self.lease.given_back:
                    return False
                raise Gone("while it waited for a slot to generate in")
            if time.time() > self.deadline:
                raise Overloaded(self._impatience())
            if not self.lease.given_back:
                self._park_and_release()
            with self.pool.cv:
                self.pool.cv.wait(1.0)
                nothing_up = self._nothing_up()
        return True

    def _nothing_up(self):
        """True when no generator is up for this turn. Held under the lock."""
        return not self.queue.generators(self.place.tokens, self.source, self.path)

    def _park_and_release(self):
        """Park the read a waiting turn made and give its slot back, so the
        wait holds nothing and the instance is free to read the next prompt.

        With no copy to wait on, the lease stays held, as the give-up paths
        expect. The copy is the read's whole
        value, so once it is parked the slot is only where the prompt was
        read; another turn taking it loses nothing."""
        pool = self.pool
        slot = self._slot_read_in()
        if slot is None:
            return
        # Settled: the wait to generate can run to generate_patience, so the
        # copy has to outlive the pages the read left behind.
        pool.copies.parks.park_partial(self.conv, self.source, slot, self.remove)
        with pool.cv:
            record = pool.pins.get(self.conv)
            if not record or not copy_is_current(record):
                return                     # nothing to wait on yet; try again
            self.lease.give_back()         # the reader takes the next prompt
            pool.dashboard.flow.note(self.conv, "generate-queue")
            pool.cv.notify_all()

    # The park, and the slot on the reader.

    def _slot_read_in(self):
        with self.pool.cv:
            record = self.pool.pins.get(self.conv) if self.conv else None
            return record["slot"] if record else None

    def _park(self):
        """Save the read to disk. Returns why it could not, or None. The page
        cache keeps the copy, for a restore that follows at once."""
        slot = self._slot_read_in()
        if slot is None:
            return "its prompt is in no slot to carry"
        if not self.pool.copies.reserve_and_park(self.conv, self.source, CARRY,
                                                 slot, self.remove):
            return "the slot had already changed hands"
        return None

    def _find_copy(self):
        """The read is parked, so its copy is what travels from here."""
        with self.pool.cv:
            record = self.pool.pins.get(self.conv) or {}
            self.copy = record.get("parked")
            self.size = record.get("bytes") or 0

    def _leave_reader(self):
        """Take a generator slot if one is free now, and let the reader take
        its next prompt either way. Returns (backend, slot), or None."""
        pool = self.pool
        with pool.cv:
            self._find_copy()
            got = self.queue.claim_generator(self.place, self.lease)
            if got is None:
                self._let_go_for_the_wait()
            self.lease.lend()              # the reader takes the next prompt
            pool.dashboard.flow.note(self.conv, "generate-queue")
            pool.cv.notify_all()
        self._settle_for_the_wait()
        return got

    def _let_go_for_the_wait(self):
        """Let go of the reader's slot for a wait to generate, when the
        reader may not answer this path. Held under the lock.

        Such a reader has no use for the slot during the wait, so the next
        prompt is read there. Held, it sat idle: 1154 of 1310 long waits on
        prefill ended within 3 s of a carry out of the reader holding it."""
        if not generates(self.source, self.path):
            self.lease.give_back()

    def _settle_for_the_wait(self):
        """The wait can be long, so the copy leaves the page cache."""
        if self.lease.given_back:
            self.pool.store.settle(self.copy)

    # The wait, and the restore.

    def _wait_for_slot(self):
        """Wait in the queue for a generator slot."""
        return self.queue.wait_to_generate(self.place, self.lease,
                                           self.alive, self.deadline)

    def _restore(self, target, slot):
        """Put the carried copy into the generator slot. False when the
        generator refused it. The restore writes over the slot, as a read
        landing here would, so the cache in it is parked first. A save that
        throws is a refusal too."""
        try:
            self.pool.copies.parks.ensure_parked(target, self.conv, self.remove)
            with self.pool.store.loading():
                self.pool.link.restore(target, slot, self.copy)
        except Exception as err:
            print(f"[router] {short_key(self.conv)} could not be carried to "
                  f"{target['name']}: {err}", flush=True)
            return False
        return True

    def _may_try_a_peer(self, target):
        """Give back the slot of a restore that failed. True when the turn
        waits again for a peer it has not tried."""
        with self.pool.cv:
            self.lease.drop_generator()
            retry = self.queue.refused(self.place, target)
            if retry:
                self._let_go_for_the_wait()
        self._settle_for_the_wait()
        return retry

    def _arrive(self, target, slot, waited):
        """The turn is on its generator."""
        pool, conv = self.pool, self.conv
        with pool.cv:
            self.queue.note_refusals(self.place, target)
            record = pool.pins.get(conv)
            if record:
                pool.slots.end_claims(target, slot, conv)
            self.lease.move()
            pool.dashboard.note_file(HANDOFF, conv, target, slot, self.size,
                                     (record or {}).get("turn"))
            pool.dashboard.flow.note(conv, "generate", target["name"], slot)
            pool.cv.notify_all()
        pool.events.write("migrate", conv=short_key(conv),
                          src=self.source["name"], dst=target["name"],
                          bytes=self.size, waited=round(waited, 1))
        print(f"[router] {short_key(conv)} read on {self.source['name']}, "
              f"generates on {target['name']} slot {slot} after waiting "
              f"{waited:.0f}s for it", flush=True)

    # The ways out with no generator.

    def _no_slot(self):
        """The wait ended with no slot: the client left, or no generator took
        the turn. A reader that may answer this path answers it, slowly."""
        if self._client_left():
            # The slot and the copy both still hold the prompt, so the pin
            # keeps naming both.
            with self.pool.cv:
                self.lease.give_back(keep_slot=True)
                self.pool.cv.notify_all()
            return None                    # parked, and nobody to answer
        if self.lease.given_back:
            raise Overloaded(self._impatience())
        with self.pool.cv:
            gone = not self.queue.untried_generators(self.place)
        if not generates(self.source, self.path):
            raise Overloaded(self._impatience())
        if gone:
            return self.source             # a slow answer beats none
        return stay(self.source, self._impatience(), self.path)

    def _impatience(self):
        return (f"no generator was free within "
                f"{self.pool.tuning.generate_patience:.0f}s")

    def _failed(self, why):
        """Where to answer when the carry did not happen.

        Generating where the prompt was read is only a place when that
        backend may generate this path. One set not to must not answer it, so
        the turn fails cleanly instead: `Rejected` becomes the 502 the turn
        already sends for an error, never a reply from the reader. The
        caller's ending releases a read slot it still holds."""
        if generates(self.source, self.path):
            return stay(self.source, why, self.path)
        raise Rejected(f"no generator could take its prompt ({why})")
