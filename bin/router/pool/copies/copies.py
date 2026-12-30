"""One parked copy: the save that writes it, and the recall that puts it back in
a slot."""

import time
from dataclasses import dataclass
from ...identity import short_key
from ...kinds import PARK, RECALL
from ...transport import Rejected
from ..conversations import ParkedCopy
from ..slots import ONE_SLOT
from .kept import Kept
from .parks import Parks
from .reservation import let_go, reserve


@dataclass
class Saved:
    """What one save did."""

    name: str
    hold: object = None       # the Hold the copy has, or None: no record
    written: int = 0
    kept: bool = False
    # A short save means the slot holds somebody else. A failed save says
    # nothing about the slot: the cache is still there.
    lost: bool = False
    last: str | None = None   # the copy this one took the place of
    unnamed: bool = False     # no record names the file it wrote


class Copies:
    """Save a conversation's cache to disk, and recall it.

    A turn calls forget_stale_park and recall before the read. `parks` says
    which caches to save and when, and `kept` holds the disk to its budget.
    Both reserve a park, then park it.

    A copy is part of a conversation's record. This writes it through the
    record's named changes: a copy written or dropped, its cache recalled
    into a slot, a slot lost. A reservation holds the record still. A save
    claims the slot it reads in the Ledger.

    There is no lock here: see Pool."""

    def __init__(self, pool):
        self.pool = pool
        self.kept = Kept(pool)
        self.parks = Parks(pool, self)

    def reserve(self, conv, be, policy):
        """Reserve a park of `conv` from the slot of `be`, by the rules of
        `policy` (see reservation.py). Returns a Reservation for park, or
        None."""
        with self.pool.cv:
            return reserve(self.pool, conv, be, policy)

    def reserve_and_park(self, conv, be, policy, remove=None, timeout=None):
        """Reserve and park at once. False when there is nothing to park."""
        reservation = self.reserve(conv, be, policy)
        return bool(reservation) and self.park(reservation, remove, timeout)

    def parking(self, conv):
        """A copy of this conversation is being written."""
        with self.pool.cv:
            record = self.pool.conversations.get(conv)
            return bool(record) and record.parking

    def wait_for_saves(self, timeout):
        """Wait until no save reads a slot. For a stop: park_all skips a
        record being copied. True when none is left."""
        pool, end = self.pool, time.time() + timeout
        with pool.cv:
            while any(pool.ledger.copying(be) for be in pool.backends):
                left = end - time.time()
                if left <= 0:
                    return False
                pool.cv.wait(min(left, 0.05))
            return True

    def park(self, reservation, remove=None, timeout=None):
        """Write one reserved cache to disk. Note the copy only if it holds
        one. The reservation ends here, whatever happens."""
        conv, be = reservation.conv, reservation.be
        remove = remove or self.pool.store.drop
        with self.pool.cv:
            self.pool.ledger.claim_save(be)
        try:
            return self._park_slot(conv, be, remove, timeout)
        finally:
            self._let_go_of_slot(reservation)

    def _let_go_of_slot(self, reservation):
        """This save reads the slot no more."""
        pool = self.pool
        with pool.cv:
            pool.ledger.release_save(reservation.be)
            let_go(pool, reservation)
            pool.cv.notify_all()

    def _park_slot(self, conv, be, remove, timeout):
        """The save itself. park owns the claim on the slot."""
        pool = self.pool
        began = time.time()
        saved = self._write(conv, be, timeout)
        with pool.cv:
            self._note_saved(conv, be, saved)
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
        if saved.kept:
            pool.store.settle(saved.name)
        pool.events.write("park", conv=short_key(conv), backend=be["name"],
                          slot=ONE_SLOT, ok=saved.kept,
                          bytes=saved.written if saved.kept else 0,
                          secs=round(time.time() - began, 2))
        if saved.kept:
            print(f"[router] parked {short_key(conv)} from {be['name']}",
                  flush=True)
        return saved.kept

    def _new_name(self, conv, record):
        """The one of a conversation's two file names that its copy does not
        have, and that is not waiting to be deleted. ext4 writes a file down
        before close returns when the file was truncated and written again,
        so a save over the last copy waited for the disk. file_safe makes no
        "~", so no key can be the second name. Held under the lock."""
        names = (conv + ".park", conv + "~2.park")
        parked = record.copy.name if record and record.copy else None
        return next((name for name in names if name != parked
                     and name not in self.kept.spending), parked or names[0])

    def _write(self, conv, be, timeout):
        """Have the backend write the slot to disk, and look at what it
        wrote. Returns a Saved."""
        pool = self.pool
        # Which turn this save belongs to. A save can take post_timeout, and
        # the conversation's next turn can start inside that window.
        with pool.cv:
            record = pool.conversations.get(conv)
            saved = Saved(self._new_name(conv, record),
                          record.hold if record else None)
        try:
            answer = pool.link.save(be, ONE_SLOT, saved.name, timeout) or {}
            # Ask the disk. Without
            # patches/slot-state-carries-checkpoints.patch the backend
            # reports the state without the checkpoint trailer: a 107 MB
            # file came back as 49 MB. Its figure is the fallback for a
            # stub. tests/live/test_llama_beliefs.py asserts the two agree.
            saved.written = (pool.store.size(saved.name)
                             or (answer.get("n_written") or 0))
            # 0 tokens saved: the slot held nothing. A file size says
            # nothing: a small model writes a small state.
            saved.kept = answer.get("n_saved") != 0
            if not saved.kept:
                saved.lost = True
                print(f"[router] {short_key(conv)} was gone from {be['name']}, "
                      f"nothing to park", flush=True)
        except Exception as err:
            print(f"[router] {short_key(conv)} park failed on {be['name']}: "
                  f"{err}", flush=True)
        return saved

    def _note_saved(self, conv, be, saved):
        """Write down in the record what a save did. Held under the lock."""
        record = self.pool.conversations.get(conv)
        if saved.kept and record:
            saved.last = record.copy_written(ParkedCopy(
                saved.name, saved.written, time.time(), saved.hold))
            self.pool.dashboard.note_file(PARK, conv, be, ONE_SLOT,
                                          saved.written, saved.hold.turn)
            return
        # The copy from an earlier turn stays: it is in the other file, and it
        # is still a prefix. The slot goes only if no later turn started while
        # the save ran: a later turn owns the record now.
        saved.unnamed = not record or not record.copy or record.copy.name != saved.name
        if record and saved.lost and record.hold.turns == saved.hold.turns:
            self.pool.conversations.lost_slot(conv)  # it holds someone else

    def recall(self, conv, be, remove=None):
        """Put a parked cache back on the backend about to serve it. Returns
        True when the cache is now in that backend's slot."""
        pool = self.pool
        remove = remove or pool.store.drop
        with pool.cv:
            record = pool.conversations.get(conv)
            if not record or not record.copy or record.slot == be["name"]:
                return False      # nothing to recall, or already there
            name = record.copy.name

        began = time.time()
        try:
            with pool.store.loading():
                pool.link.restore(be, ONE_SLOT, name)
        except Exception as err:
            print(f"[router] {short_key(conv)} recall failed on {be['name']}: {err}",
                  flush=True)
            pool.events.write("recall", conv=short_key(conv), backend=be["name"],
                              slot=ONE_SLOT, ok=False, error=str(err)[:120],
                              secs=round(time.time() - began, 2))
            if isinstance(err, Rejected):
                self._forget_park(conv, name, remove)
            return False

        with pool.cv:
            record = pool.conversations.get(conv)
            if record:
                record.cache_in(be["name"])
            note_bytes = record.copy.bytes if record and record.copy else 0
            pool.dashboard.note_file(RECALL, conv, be, ONE_SLOT, note_bytes,
                                     record.hold.turn if record else None)
        pool.store.settle(name)
        pool.events.write("recall", conv=short_key(conv), backend=be["name"],
                          slot=ONE_SLOT, ok=True, bytes=note_bytes,
                          secs=round(time.time() - began, 2))
        print(f"[router] recalled {short_key(conv)} onto {be['name']}",
              flush=True)
        return True

    def _forget_park(self, conv, name, remove):
        """The backend refused the copy, so no backend will load it. Without
        it the turn can load a shared opening."""
        with self.pool.cv:
            record = self.pool.conversations.get(conv)
            if not record or not record.copy or record.copy.name != name:
                return            # parked again since
            self.pool.conversations.copy_dropped(conv)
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
            record = pool.conversations.get(conv)
            if not record or not record.copy:
                return False
            was = record.copy.hold.opening
            if was is None or was == cuts[0][1]:
                return False        # unchanged, or from before this was kept
            # Whatever is in the slot begins with the same dead opening.
            record.lost_slot()
            name = pool.conversations.copy_dropped(conv)
        print(f"[router] {short_key(conv)} starts differently now, so its "
              f"copy is no use: reading from the opening instead", flush=True)
        remove(name)
        # Or the map goes on vouching for a file this run has deleted, until
        # whenever a turn next happens to park. Outside the lock, as the
        # delete above is: _park writes the map the same way.
        self.kept.save_pins()
        return True
