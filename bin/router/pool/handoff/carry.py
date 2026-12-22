"""The move of one turn from the backend that read it to a generator."""

import time
from ...backends import generates
from ...identity import copy_is_current, short_key
from ...transport import Gone, Overloaded, Rejected, reader_released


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

    This moves a pin from one slot to another, so it writes `backend`, `slot`,
    `using`, `inflight` and `last`, and the reader's `busy`. There is no lock
    here: see Pool."""

    def __init__(self, pool, conv, place, alive, deadline, remove):
        self.pool = pool
        self.queue = pool.generate_queue
        self.conv = conv
        self.place = place
        self.source, self.path = place.source, place.path
        self.alive = alive
        self.deadline = deadline
        self.remove = remove
        # True once the reader is given back for the wait. Only a reader that
        # may not answer this path is, so a way out that answers on `source`
        # finds the prompt still in the slot this turn holds there.
        self.released = False
        self.copy = None               # the file that travels
        self.size = 0

    def run(self):
        """Carry the turn. See GenerateQueue.hand_off."""
        if not self._wait_for_one_up():
            return None
        got = None
        if self.released:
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
                if not self._may_try_a_peer(target, slot):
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
        try:
            while nothing_up:
                if self._client_left():
                    # Past a release the cache is parked and the caller's
                    # ending finishes it. Before one the give-up is the
                    # caller's to finish: it still holds `source` and parks
                    # what the read got through.
                    if self.released:
                        return False
                    raise Gone("while it waited for a slot to generate in")
                if time.time() > self.deadline:
                    raise Overloaded(self._impatience())
                if not self.released:
                    self.released = self._park_and_release()
                with self.pool.cv:
                    self.pool.cv.wait(1.0)
                    nothing_up = self._nothing_up()
        except Exception as err:
            # Before a release the caller still holds the reader.
            raise reader_released(err) if self.released else err
        return True

    def _nothing_up(self):
        """True when no generator is up for this turn. Held under the lock."""
        return not self.queue.generators(self.place.tokens, self.source, self.path)

    def _park_and_release(self):
        """Park the read a waiting turn made and give its slot back, so the
        wait holds nothing and the instance is free to read the next prompt.

        False when there is no copy to wait on: the caller keeps holding
        `source`, as the give-up paths expect. The copy is the read's whole
        value, so once it is parked the slot is only where the prompt was
        read; another turn taking it loses nothing."""
        pool = self.pool
        slot = self._slot_read_in()
        if slot is None:
            return False
        # Settled: the wait to generate can run to generate_patience, so the
        # copy has to outlive the pages the read left behind.
        pool.copies.parks.park_partial(self.conv, self.source, slot, self.remove)
        with pool.cv:
            record = pool.pins.get(self.conv)
            if not record or not copy_is_current(record):
                return False               # nothing to wait on yet; try again
            self._let_go_of_read(record)
            self.source["busy"] -= 1       # the reader takes the next prompt
            pool.dashboard.flow.note(self.conv, "generate-queue")
            pool.cv.notify_all()
        return True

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
        if not self.pool.copies.save_park(self.conv, self.source, slot,
                                          self.remove, settle=False):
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
            got = self.queue.claim_generator(self.place)
            if got is None:
                self._let_go_for_the_wait()
            self.source["busy"] -= 1       # the reader takes the next prompt
            pool.dashboard.flow.note(self.conv, "generate-queue")
            pool.cv.notify_all()
        self._settle_for_the_wait()
        return got

    def _let_go_for_the_wait(self):
        """Let go of the reader's slot for a wait to generate, when the
        reader may not answer this path. Held under the lock; `busy` is the
        caller's.

        Such a reader has no use for the slot during the wait, so the next
        prompt is read there. Held, it sat idle: 1154 of 1310 long waits on
        prefill ended within 3 s of a carry out of the reader holding it."""
        if not generates(self.source, self.path):
            self._let_go_of_read(self.pool.pins.get(self.conv) or {})
            self.released = True

    def _settle_for_the_wait(self):
        """The wait can be long, so the copy leaves the page cache."""
        if self.released:
            self.pool.store.settle(self.copy)

    @staticmethod
    def _let_go_of_read(record):
        """Leave a parked read's pin holding no slot, so the next prompt can
        be read there. The pin then names only the copy. Held under the lock:
        the caller lowers `busy` in the same hold."""
        record["slot"] = None
        record.pop("using", None)
        record["inflight"] = False
        record["last"] = time.time()

    # The wait, and the restore.

    def _wait_for_slot(self):
        """Wait in the queue for a generator slot. On a fault nobody planned
        for, the caller holds the reader again when its slot is still claimed.
        A reader given back stays so, and the exception says it."""
        try:
            return self.queue.wait_to_generate(self.place, self.alive,
                                               self.deadline)
        except Exception as err:
            if self.released:
                raise reader_released(err)
            with self.pool.cv:
                self.source["busy"] += 1
            raise

    def _restore(self, target, slot):
        """Put the carried copy into the generator slot. False when the
        generator refused it. The restore writes over the slot, as a read
        landing here would, so the cache in it is parked first. A save that
        throws is a refusal too: the slot and the busy count the carry took
        must still go back, or the generator keeps a slot no turn holds."""
        try:
            self.pool.copies.parks.ensure_parked(target, self.conv, self.remove)
            with self.pool.store.loading():
                self.pool.link.restore(target, slot, self.copy)
        except Exception as err:
            print(f"[router] {short_key(self.conv)} could not be carried to "
                  f"{target['name']}: {err}", flush=True)
            return False
        return True

    def _may_try_a_peer(self, target, slot):
        """Give back the slot of a restore that failed. True when the turn
        waits again for a peer it has not tried."""
        with self.pool.cv:
            retry = self.queue.refused(self.place, target, slot)
            if self.released:
                return retry
            if retry:
                self._let_go_for_the_wait()
            else:
                self.source["busy"] += 1   # its slot is still claimed
        self._settle_for_the_wait()
        return retry

    def _arrive(self, target, slot, waited):
        """The turn is on its generator."""
        pool, conv = self.pool, self.conv
        with pool.cv:
            self.queue.note_refusals(self.place, target)
            target["handed"].discard(slot)
            record = pool.pins.get(conv)
            if record:
                pool.slots.end_claims(target, slot, conv)
                record["backend"] = target["name"]
                record["slot"] = slot
                # Both: `slot` is where the cache is, `using` is what this
                # turn was handed. Slots._turn_slots answers from `using`, so
                # without it a carried turn is invisible to the next chooser.
                record["using"] = slot
                record["inflight"] = True
            pool.dashboard.note_file("moved", conv, target, slot, self.size)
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
            if not self.released:
                self._end_read_claim()
            return None                    # parked, and nobody to answer
        if self.released:
            raise reader_released(Overloaded(self._impatience()))
        with self.pool.cv:
            self.source["busy"] += 1       # its slot is still claimed
            gone = not self.queue.untried_generators(self.place)
        if not generates(self.source, self.path):
            raise Overloaded(self._impatience())
        if gone:
            return self.source             # a slow answer beats none
        return stay(self.source, self._impatience(), self.path)

    def _end_read_claim(self):
        """End the claim a held read keeps on its slot, for a hand_off that
        answers None: the caller then releases nothing. `busy` is already
        lowered. The slot and the copy both still hold the prompt, so the
        pin keeps naming both."""
        with self.pool.cv:
            record = self.pool.pins.get(self.conv)
            if record:
                record.pop("using", None)
                record["inflight"] = False
                record["last"] = time.time()
            self.pool.cv.notify_all()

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
        err = Rejected(f"no generator could take its prompt ({why})")
        raise reader_released(err) if self.released else err
