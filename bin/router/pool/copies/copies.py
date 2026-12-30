"""One parked copy: the save that writes it, and the recall that puts it back in
a slot."""

import time
from dataclasses import dataclass
from ...identity import short_key
from ...kinds import PARK, RECALL
from ...transport import Rejected
from .kept import Kept
from .parks import Parks
from .reservation import let_go, reserve, still_good
from .worker import ParkWorker


@dataclass
class Saved:
    """What one save did."""

    name: str
    turn: int | None          # how many turns the pin had at the save
    number: int | None = None  # the number of the turn the copy holds
    written: int = 0
    kept: bool = False
    # A short save means the slot holds somebody else. A failed save says
    # nothing about the slot: the cache is still there.
    lost: bool = False
    last: str | None = None   # the copy this one took the place of
    unnamed: bool = False     # no pin names the file it wrote
    tokens: int = 0           # the tokens of the conversation it holds
    holds: set | None = None  # the cuts of that prompt


class Copies:
    """Save a conversation's cache to disk, and recall it.

    A turn calls forget_stale_park and recall before the read. `parks` says
    which caches to save and when, `worker` saves one after the reply, and
    `kept` holds the disk to its budget. All of them reserve a park, then
    park it.

    A copy is part of a conversation's pin, so this reads and writes the
    pins: `parked`, `bytes`, `parked_at`, `parked_turn`, `parked_tokens`
    and `parked_holds` are its own
    fields, a reservation holds a record still with `parking`, and it moves
    `backend` and `slot` after a recall or a lost slot. A save claims the
    slot it reads in the Ledger.

    There is no lock here: see Pool."""

    def __init__(self, pool):
        self.pool = pool
        self.kept = Kept(pool)
        self.parks = Parks(pool, self)
        self.worker = ParkWorker(pool, self)

    def reserve(self, conv, be, policy, slot=None):
        """Reserve a park of `conv` from `slot`, by the rules of `policy`
        (see reservation.py). Returns a Reservation for park, or None."""
        with self.pool.cv:
            return reserve(self.pool, conv, be, policy, slot)

    def reserve_and_park(self, conv, be, policy, slot=None, remove=None,
                         timeout=None):
        """Reserve and park at once. False when there is nothing to park."""
        reservation = self.reserve(conv, be, policy, slot)
        return bool(reservation) and self.park(reservation, remove, timeout)

    def parking(self, conv):
        """A copy of this conversation is being written."""
        with self.pool.cv:
            return bool((self.pool.pins.get(conv) or {}).get("parking"))

    def park(self, reservation, remove=None, timeout=None):
        """Write one reserved cache to disk. Mark the pin only if it holds
        one. The reservation ends here, whatever happens."""
        conv, be, slot = reservation.conv, reservation.be, reservation.slot
        remove = remove or self.pool.store.drop
        if not self._claim_slot(reservation):
            print(f"[router] {short_key(conv)}'s slot changed hands or the "
                  f"backend restarted while its copy waited, so nothing was "
                  f"saved", flush=True)
            return False
        try:
            return self._park_slot(conv, be, slot, remove, timeout,
                              reservation.policy.settle)
        finally:
            self._let_go_of_slot(reservation)

    def _claim_slot(self, reservation):
        """Count this save as reading the slot. False, with the reservation
        ended, when a queued save finds its slot gone."""
        pool = self.pool
        with pool.cv:
            if not still_good(pool, reservation):
                let_go(pool, reservation)
                pool.cv.notify_all()
                return False
            pool.ledger.claim_save(reservation.be, reservation.slot)
            return True

    def _let_go_of_slot(self, reservation):
        """This save reads the slot no more."""
        pool = self.pool
        with pool.cv:
            pool.ledger.release_save(reservation.be, reservation.slot)
            let_go(pool, reservation)
            pool.cv.notify_all()

    def _park_slot(self, conv, be, slot, remove, timeout, settle):
        """The save itself. park owns the claim on the slot."""
        pool = self.pool
        began = time.time()
        saved = self._write(conv, be, slot, timeout)
        with pool.cv:
            self._note_saved(conv, be, slot, saved)
            spent = self.kept.trim(keep=conv)
            pool.cv.notify_all()
        # The map vouches for these files on the next run. Written from the
        # signal handler only, a crash or an OOM kill threw away every copy
        # this run made. A park is rare: 952 in three days.
        mapped = bool(saved.kept or spent) and self.kept.save_pins() is not None
        if saved.last and mapped:
            spent.append(saved.last)       # the map names the new copy now
        if saved.unnamed:
            spent.append(saved.name)
        self.kept.delete(spent, remove)
        if saved.kept and settle:
            pool.store.settle(saved.name)
        pool.events.write("park", conv=short_key(conv), backend=be["name"],
                          slot=slot, ok=saved.kept,
                          bytes=saved.written if saved.kept else 0,
                          secs=round(time.time() - began, 2))
        if saved.kept:
            print(f"[router] parked {short_key(conv)} from {be['name']} "
                  f"slot {slot}", flush=True)
        return saved.kept

    def _new_name(self, conv, record):
        """The one of a conversation's two file names that its copy does not
        have, and that is not waiting to be deleted. ext4 writes a file down
        before close returns when the file was truncated and written again,
        so a save over the last copy waited for the disk. file_safe makes no
        "~", so no key can be the second name. Held under the lock."""
        names = (conv + ".park", conv + "~2.park")
        parked = record.get("parked") if record else None
        return next((name for name in names if name != parked
                     and name not in self.kept.spending), parked or names[0])

    def _write(self, conv, be, slot, timeout):
        """Have the backend write the slot to disk, and look at what it
        wrote. Returns a Saved."""
        pool = self.pool
        # Which turn this save belongs to. A save can take post_timeout, and
        # the conversation's next turn can start inside that window.
        with pool.cv:
            record = pool.pins.get(conv)
            saved = Saved(self._new_name(conv, record),
                          record.get("turns") if record else None,
                          number=record.get("turn") if record else None,
                          tokens=(record.get("tokens") or 0) if record else 0)
            if record and record.get("holds") is not None:
                saved.holds = set(record["holds"])
        try:
            answer = pool.link.save(be, slot, saved.name, timeout) or {}
            # Ask the disk. Without
            # patches/slot-state-carries-checkpoints.patch the backend
            # reports the state without the checkpoint trailer: a 107 MB
            # file came back as 49 MB. Its figure is the fallback for a
            # stub. tests/live/test_llama_beliefs.py asserts the two agree.
            saved.written = (pool.store.size(saved.name)
                             or (answer.get("n_written") or 0))
            saved.kept = saved.written >= pool.tuning.park_floor
            if not saved.kept:
                saved.lost = True
                print(f"[router] {short_key(conv)} was gone from {be['name']} "
                      f"slot {slot}, nothing to park", flush=True)
        except Exception as err:
            print(f"[router] {short_key(conv)} park failed on {be['name']}: "
                  f"{err}", flush=True)
        return saved

    def _note_saved(self, conv, be, slot, saved):
        """Write down in the pin what a save did. Held under the lock."""
        record = self.pool.pins.get(conv)
        if saved.kept and record:
            if record.get("parked") != saved.name:
                saved.last = record.get("parked")
            record["parked"] = saved.name
            record["bytes"] = saved.written
            record["parked_at"] = time.time()
            record["parked_turn"] = saved.turn       # for copy_is_current
            record["parked_tokens"] = saved.tokens
            record["parked_holds"] = saved.holds
            self.pool.dashboard.note_file(PARK, conv, be, slot, saved.written,
                                          saved.number)
            return
        # The copy from an earlier turn stays: it is in the other file, and it
        # is still a prefix. The slot goes only if no later turn started while
        # the save ran: a later turn owns the record now.
        saved.unnamed = not record or record.get("parked") != saved.name
        if record and saved.lost and record.get("turns") == saved.turn:
            record["slot"] = None                    # it holds someone else

    def recall(self, conv, be, slot, remove=None):
        """Put a parked cache back on the backend about to serve it. Returns
        True when the cache is now on that backend."""
        pool = self.pool
        remove = remove or pool.store.drop
        with pool.cv:
            record = pool.pins.get(conv)
            if not record or not record.get("parked"):
                return False
            # Already here, and still in the slot asked for. The record's slot
            # alone is not enough: pick_slot refuses its own slot while a
            # carried turn was handed it and hands out a different one, so
            # the record keeps a stale claim. Comparing that claim against the
            # requested slot lets the restore land instead of reading cold for
            # the length of the other carry.
            if (record["backend"] == be["name"]
                    and record["slot"] is not None
                    and record["slot"] == slot):
                return False
            target_slot = slot
            name = record["parked"]

        began = time.time()
        try:
            with pool.store.loading():
                pool.link.restore(be, target_slot, name)
        except Exception as err:
            print(f"[router] {short_key(conv)} recall failed on {be['name']}: {err}",
                  flush=True)
            pool.events.write("recall", conv=short_key(conv), backend=be["name"],
                         slot=target_slot, ok=False, error=str(err)[:120],
                         secs=round(time.time() - began, 2))
            if isinstance(err, Rejected):
                self._forget_park(conv, name, remove)
            return False

        with pool.cv:
            record = pool.pins.get(conv)
            if record:
                record["backend"] = be["name"]
                record["slot"] = target_slot
            note_bytes = record.get("bytes", 0) if record else 0
            pool.dashboard.note_file(RECALL, conv, be, target_slot, note_bytes,
                                     (record or {}).get("turn"))
        pool.store.settle(name)
        pool.events.write("recall", conv=short_key(conv), backend=be["name"],
                     slot=target_slot, ok=True, bytes=note_bytes,
                     secs=round(time.time() - began, 2))
        print(f"[router] recalled {short_key(conv)} onto {be['name']} slot {target_slot}",
              flush=True)
        return True

    def _forget_park(self, conv, name, remove):
        """The backend refused the copy, so no backend will load it. Without
        it the turn can load a shared opening."""
        with self.pool.cv:
            record = self.pool.pins.get(conv)
            if not record or record.get("parked") != name:
                return            # parked again since
            record["parked"] = None
            record["bytes"] = 0
        remove(name)
        self.kept.save_pins()
        print(f"[router] {short_key(conv)} forgot its copy: the backend "
              f"refused the file", flush=True)

    def forget_stale_park(self, conv, cuts, remove=None):
        """Drop a copy whose opening the client has changed since. llama.cpp
        restores the state, finds no checkpoint before the point where the
        prompts part, and reads everything again. Measured once at 117,847
        tokens for prompts that parted at token 503. Without the copy the
        conversation loads a shared opening instead."""
        pool = self.pool
        remove = remove or pool.store.drop
        if not conv or not cuts:
            return False
        with pool.cv:
            record = pool.pins.get(conv)
            if not record or not record.get("parked"):
                return False
            was = record.get("opening")
            if was is None or was == cuts[0][1]:
                return False        # unchanged, or from before this was kept
            name = record["parked"]
            record["parked"] = None
            record["bytes"] = 0
            # Whatever is in the slot begins with the same dead opening.
            record["slot"] = None
        print(f"[router] {short_key(conv)} starts differently now, so its "
              f"copy is no use: reading from the opening instead", flush=True)
        remove(name)
        # Or the map goes on vouching for a file this run has deleted, until
        # whenever a turn next happens to park. Outside the lock, as the
        # delete above is: _park writes the map the same way.
        self.kept.save_pins()
        return True
