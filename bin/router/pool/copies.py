"""The parked copies one pool keeps: the save that writes one, the recall that
puts it back in a slot, and what park_budget has room for."""

import queue, threading, time
from ..backends import prefills
from ..identity import copy_is_current, last_used, short_key, worth_keeping
from ..transport import Rejected


class Copies:
    """Park a conversation's cache, recall it, and keep the copies.

    What a turn asks for: ensure_parked before anything lands in a slot,
    forget_stale_park and recall before the read, park_later or park_partial
    after it. The handoff parks with save_park and park_partial. A stop or a
    drain asks for drain_parks, park_all and save_pins.

    A copy is part of a conversation's pin, so this reads and writes the
    pins: `parked`, `bytes`, `parked_at` and `parked_turn` are its own
    fields, it holds a record still with `parking`, and it moves `backend`
    and `slot` after a recall or a lost slot. It also counts the saves that
    read a slot, in the backend's `saving`.

    There is no lock here: see Pool."""

    def __init__(self, pool):
        self.pool = pool
        # The park worker starts on the first park, so tests start no thread.
        self.park_jobs = queue.Queue()
        self.parker = None
        self.stopping = False         # set by stop_parks, and never unset

    def ensure_parked(self, be, skip_conv, remove=None):
        """Copy every cache on this backend to disk before a request lands. A
        save reads a slot, so it only works while the cache is still in one.
        Each conversation is tried once, or a save that does not stick loops
        forever."""
        pool = self.pool
        remove = remove or pool.store.drop
        tried = set()
        while True:
            with pool.cv:
                at_risk = [(conv, p) for conv, p in pool.pins.items()
                           if p["backend"] == be["name"]
                           and conv != skip_conv
                           and conv not in tried
                           and not p["inflight"]
                           and not p.get("parking")
                           and p["slot"] is not None
                           and not copy_is_current(p)
                           and worth_keeping(p, pool.tuning)]
                if not at_risk:
                    return
                conv, record = min(at_risk, key=lambda item: item[1]["last"])
                record["parking"] = True       # hold it still while it copies
                slot = record["slot"]
                tried.add(conv)

            self.save_park(conv, be, slot, remove)

    def save_park(self, conv, be, slot, remove=None, timeout=None,
                  settle=True, claim=False, generation=None):
        """Write one cache to disk. Mark the pin only if it holds one.
        `settle` false leaves the copy in the page cache for a restore that
        follows at once; that caller settles it.

        `claim` re-checks, under the lock, that the record still names this
        slot: a queued job waits, and take_slot can give its slot to another
        conversation in the meantime. Saved anyway, the copy lands under the
        wrong conversation's name. `park_partial` writes a slot its record
        does not claim yet, so it leaves this off.

        `generation` is the backend's counter when the job was queued. A
        restart bumps it, and the record keeps its slot claim across the
        restart, so the claim alone would save what the fresh backend holds.
        A queued job passes the generation it captured."""
        pool = self.pool
        remove = remove or pool.store.drop
        stale = False
        with pool.cv:
            record = pool.pins.get(conv)
            if claim and (record is None or record.get("inflight")
                          or record.get("backend") != be["name"]
                          or record.get("slot") != slot
                          or generation != be["generation"]):
                stale = True
                if record:
                    # The job is skipped, so give back the claim park_later
                    # took; the finally below never runs.
                    record["parking"] = False
                pool.cv.notify_all()
            else:
                # Counted, not a set: two pins can name one slot, so two
                # saves of it can overlap. A set let whichever finished first
                # drop the claim, and the slot was handed out while the other
                # copy was still being read out of it.
                be["saving"][slot] += 1
        if stale:
            print(f"[router] {short_key(conv)}'s slot changed hands or the "
                  f"backend restarted while its copy waited, so nothing was "
                  f"saved", flush=True)
            return False
        try:
            return self._park(conv, be, slot, remove, timeout, settle)
        finally:
            with pool.cv:
                if be["saving"][slot] <= 1:
                    del be["saving"][slot]     # the last writer lets it go
                else:
                    be["saving"][slot] -= 1
                record = pool.pins.get(conv)
                if record:
                    # Whatever happened, and whatever turn the record is on
                    # now. Every path that starts a copy refuses one already
                    # running, so the writer here is the one that set this.
                    # Left behind, it refuses every later copy of this
                    # conversation for the life of the process.
                    record["parking"] = False
                pool.cv.notify_all()

    def _park(self, conv, be, slot, remove, timeout, settle):
        """The save itself. save_park owns the claim on the slot."""
        pool = self.pool
        name = conv + ".park"
        short = short_key(conv)
        kept = False
        written = 0
        # A short save means the slot holds somebody else. A failed save says
        # nothing about the slot: the cache is still there.
        lost = False
        refused = False
        began = time.time()
        # Which turn this save belongs to. A save can take post_timeout, and
        # the conversation's next turn can start inside that window. Clearing
        # `parking` for the wrong turn un-reserves a record being copied.
        with pool.cv:
            record = pool.pins.get(conv)
            turn = record.get("turns") if record else None
        try:
            answer = pool.link.save(be, slot, name, timeout) or {}
            # Ask the disk. Without
            # patches/slot-state-carries-checkpoints.patch the backend
            # reports the state without the checkpoint trailer: a 107 MB
            # file came back as 49 MB. Its figure is the fallback for a
            # stub. tests/live/test_llama_beliefs.py asserts the two agree.
            written = pool.store.size(name) or (answer.get("n_written") or 0)
            kept = written >= pool.tuning.park_floor
            if not kept:
                lost = True
                print(f"[router] {short} was gone from {be['name']} slot {slot}, "
                      f"nothing to park", flush=True)
                remove(name)
        except Exception as err:
            refused = True
            print(f"[router] {short} park failed on {be['name']}: {err}", flush=True)

        with pool.cv:
            record = pool.pins.get(conv)
            if record:
                # Only if no later turn started while the save ran. A later
                # turn owns the record and its slot now.
                mine = record.get("turns") == turn
                if kept:
                    record["parked"] = name
                    record["bytes"] = written
                    record["parked_at"] = time.time()
                    # For copy_is_current.
                    record["parked_turn"] = turn
                    pool.note_file("parked", conv, be, slot, written)
                elif not refused and mine:
                    record["parked"] = None
                    record["bytes"] = 0
                # A refused call keeps the copy it had: the file is still on
                # disk and still a prefix. Clearing it orphaned the file, off
                # the budget sweep and off the max_pins eviction.
                if lost and mine:
                    # The slot holds someone else.
                    record["slot"] = None
            spent = self._trim_copies(keep=conv)
            pool.cv.notify_all()
        for gone in spent:
            remove(gone)
        # The map vouches for these files on the next run. Written from the
        # signal handler only, a crash or an OOM kill threw away every copy
        # this run made. A park is rare: 952 in three days.
        if kept or spent:
            self.save_pins()
        if kept and settle:
            pool.store.settle(name)
        pool.events.write("park", conv=short, backend=be["name"], slot=slot,
                     ok=bool(kept), bytes=written if kept else 0,
                     secs=round(time.time() - began, 2))
        if kept:
            print(f"[router] parked {short} from {be['name']} slot {slot}", flush=True)
        return kept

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
            pool.note_file("recalled", conv, be, target_slot, note_bytes)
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
        self.save_pins()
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
        self.save_pins()
        return True

    def park_partial(self, conv, be, slot, remove=None):
        """Keep what an abandoned read got through, so the retry starts there.
        Thrown away, a prompt too long for the client's patience is never
        read: every attempt gives up in the same place. Measured once at a
        114,354 token turn, abandoned twice after an hour, two thirds read
        each time."""
        pool = self.pool
        remove = remove or pool.store.drop
        if not conv:
            return False
        with pool.cv:
            record = pool.pins.get(conv)
            if not record:
                return False
            if copy_is_current(record):
                return False               # already on disk for this turn.
                                           # A save from a slot it has left
                                           # would delete the copy.
            if record.get("parking"):
                return False               # a copy is running: two of them
                                           # write the same file at once
            record["parking"] = True       # hold it still while it copies
        return self.save_park(conv, be, slot, remove)

    def park_later(self, be, conv, ticket, remove=None, path=None):
        """Copy a cache out of a backend that cannot read it, on a worker: the
        copy runs to gigabytes and the client already has its reply.
        `parking` reserves the record before this returns. The turn ticket
        goes with the job, because the copy overwrites the file the next turn
        restores from. Returns False, with the ticket still the caller's,
        when there is nothing to copy."""
        pool = self.pool
        remove = remove or pool.store.drop
        if prefills(be, path):
            return False              # it can be read again here
        with pool.cv:
            if self.stopping:
                return False          # stop_parks has been through: a job now
                                      # would start a worker nothing stops
            record = pool.pins.get(conv) if conv else None
            if not record or record["slot"] is None:
                return False
            if not worth_keeping(record, pool.tuning):
                return False          # shorter to read again than to copy
            if record.get("parking"):
                return False               # a copy is running: two of them
                                           # write the same file at once
            slot = record["slot"]
            record["parking"] = True       # hold it still while it copies
            # The generation travels with the job. A restart between now and
            # the worker waking bumps the backend's, and the save is skipped.
            generation = be["generation"]
            # Under the lock, so a stop_parks sentinel cannot overtake the
            # job: an unbounded Queue.put never blocks.
            self.park_jobs.put((conv, be, slot, remove, ticket, generation))
            if self.parker is None:
                self.parker = threading.Thread(target=self._run_parks,
                                               name="park", daemon=True)
                self.parker.start()
        return True

    def stop_parks(self):
        """End the park worker once the copies it has are written.

        The loop below blocks on its queue, not on the condition, so the way
        every other loop is stopped cannot reach it. A router exits without
        this; a test that leaves it running holds its pool, its store and its
        directory for the rest of the process.

        Final: park_later refuses after this, so a job arriving late cannot
        start a second worker that nothing is left to stop."""
        with self.pool.cv:
            self.stopping = True
            parker, self.parker = self.parker, None
        if parker is None:
            return
        self.park_jobs.put(None)          # after the jobs already queued
        parker.join(30)

    def _run_parks(self):
        """Write the queued copies. One worker: two multi-gigabyte writes at
        once only divide the same disk."""
        while True:
            job = self.park_jobs.get()
            if job is None:               # stop_parks, once the queue is dry
                self.park_jobs.task_done()
                return
            conv, be, slot, remove, ticket, generation = job
            try:
                self.save_park(conv, be, slot, remove, claim=True,
                               generation=generation)
            except Exception as err:
                print(f"[router] {short_key(conv)} could not be put away: "
                      f"{err}", flush=True)
            finally:
                # Whatever happened above. claim_turn has no deadline, so a
                # lost ticket wedges the conversation until a restart.
                self.pool.finish_turn(conv, ticket)
                self.park_jobs.task_done()

    def drain_parks(self, timeout=30.0):
        """Wait for the queued copies to land. For tests and for shutdown."""
        end = time.time() + timeout
        while time.time() < end:
            if self.park_jobs.unfinished_tasks == 0:
                return True
            time.sleep(0.01)
        return self.park_jobs.unfinished_tasks == 0

    def park_all(self, timeout=None, only=None, budget=None):
        """Copy live caches to disk, so a stop does not throw them away. `only`
        names one backend, for a drain. A conversation mid-turn is skipped:
        its slot is busy. Each conversation is tried once, or a refused save
        loops forever. A full disk at SIGTERM spun here."""
        pool = self.pool
        timeout = pool.tuning.post_timeout if timeout is None else timeout
        parked = 0
        # `budget` is a wall clock across every backend: the signal handler
        # gets 90 s from stop-all.sh. A drain passes none.
        stop = time.time() + budget if budget else None
        for be in pool.backends:
            if not be["up"] or (only and be["name"] != only):
                continue
            tried = set()
            while True:
                with pool.cv:
                    live = [(conv, record["slot"])
                            for conv, record in pool.pins.items()
                            if record["backend"] == be["name"]
                            and conv not in tried
                            and record["slot"] is not None
                            and not record["inflight"]
                            and not record.get("parking")
                            and not copy_is_current(record)
                            and worth_keeping(record, pool.tuning)]
                    if not live:
                        break
                    # The per-save timeout is capped by what is left of the
                    # budget, asked with work in hand.
                    each = timeout
                    if stop is not None:
                        each = min(timeout, stop - time.time())
                        if each <= 0:
                            print(f"[router] out of time with "
                                  f"{len(live)} cache(s) still in a slot on "
                                  f"{be['name']}", flush=True)
                            return parked
                    conv, slot = live[0]
                    pool.pins[conv]["parking"] = True    # hold it still
                    tried.add(conv)
                if self.save_park(conv, be, slot, timeout=each):
                    parked += 1
        return parked

    def _sweep_order(self, keep=None):
        """The pinned copies in the order park_budget spends them: used most
        recently first, with `keep` (the copy just written) moved to the
        front, where the drop loop exempts it. Held under the lock."""
        held = sorted((c for c, p in self.pool.pins.items() if p.get("parked")),
                      key=lambda c: last_used(self.pool.pins[c]))
        held.reverse()                     # used most recently first
        if keep in held:
            held.remove(keep)
            held.insert(0, keep)
        return held

    def _doomed(self, held, keep=None):
        """Which of `held` a park_budget sweep drops, in _sweep_order order.
        The rule both halves of the sweep read: a copy past the budget goes,
        except `keep` (the copy just written, which _sweep_order front-loads),
        any record with `parking` set, which is the copy being written now
        and must not have its file pulled out from under it, and the copy of
        a conversation whose turn is open: a turn waiting for a generator is
        only in its copy. Held under the lock."""
        pool = self.pool
        doomed, total = set(), 0
        for name in held:
            record = pool.pins[name]
            total += record.get("bytes") or 0
            if (total > pool.tuning.park_budget and name != keep
                    and not record.get("parking") and name not in pool.turns):
                doomed.add(name)
        return doomed

    def _trim_copies(self, keep=None):
        """Drop copies until they fit park_budget, least recently used first.
        Returns the file names to delete. Held under the lock.

        `keep` names one copy that stays whatever its age: the one just
        written. Dropping that only has it written again, which is how cpu1_0
        wrote the same 9.45 GiB copy 1,456 times in four and a half hours.

        Ordered by write time instead, a copy the migration had just
        rewritten looked fresh though nobody had asked for it, and a
        conversation somebody was working in was dropped for a question
        answered days ago.

        `parking` is the other exemption: that record is the copy currently
        being written, and a concurrent park sweeping it removed the file the
        writer was filling. `_doomed` holds the rule for both this and the
        dashboard's mark."""
        held = self._sweep_order(keep)
        doomed = self._doomed(held, keep)
        spent = []
        for name in held:
            if name in doomed:
                record = self.pool.pins[name]
                spent.append(record["parked"])
                record["parked"] = None
        return spent

    def report(self):
        """A row for each copy, for the dashboard. Held under the lock."""
        # `slot` is set only while the slot still holds the cache, or
        # three copies naming one single-slot backend look like three
        # caches in one slot. `parked_at` is the park_budget sweep order.
        # `doomed` is the router's own mark for the next sweep. It reads
        # the same rule _trim_copies applies, through `_doomed`: the copies
        # past park_budget in _sweep_order, minus one being written now
        # (`parking`) and minus `keep` when a sweep is in flight.
        doomed = self._doomed(self._sweep_order())
        return [{"name": p["parked"], "kind": "copy", "conv": short_key(conv),
                 "bytes": p.get("bytes") or 0, "backend": p["backend"],
                 "slot": p.get("slot"), "parked_at": p.get("parked_at"),
                 "used": last_used(p), "doomed": conv in doomed}
                for conv, p in self.pool.pins.items() if p.get("parked")]

    def read_last_run(self):
        """The copies the last run vouched for: each file, and its row in
        the pin map that run wrote."""
        kept = self.pool.store.read_pins()
        # Both fields: a row without a conv raised KeyError at startup.
        return {row["file"]: row for row in kept
                if isinstance(row, dict) and row.get("file") and row.get("conv")}

    def adopt(self, rows):
        """Pin the copies the last run left, then drop what park_budget has
        no room for. `rows` is each file and its row from read_last_run.
        Returns the file names to delete. Held under the lock."""
        pool = self.pool
        for name, row in rows.items():
            pool.pins[row["conv"]] = {
                # Not a live name, so recall restores the copy first.
                "backend": "(before the restart)",
                "slot": None, "tokens": row.get("tokens", 0),
                # When it last ran, not now: the sweep drops what has
                # gone longest without a turn, and `now` for every copy
                # hides exactly that.
                "last": row.get("last") or pool.store.mtime(name),
                "inflight": False, "parking": False,
                "turns": row.get("turns", 1), "parked": name,
                "bytes": row.get("bytes", 0),
                # Without it every copy reads as age zero.
                "parked_at": row.get("parked_at") or pool.store.mtime(name)}
        # The budget is spent here too, not only where a copy is written.
        # Lowering it otherwise did nothing until the next turn parked,
        # and on a quiet router that is never: 251 GiB of copies sat
        # under a 64 GiB budget with one conversation in a slot.
        return self._trim_copies()

    def save_pins(self):
        """Write down whose cache each copy holds, for the next run."""
        pool = self.pool
        with pool.cv:
            kept = [{"conv": conv, "file": record["parked"],
                     "tokens": record.get("tokens", 0),
                     "bytes": record.get("bytes", 0),
                     "turns": record.get("turns", 1),
                     # What the budget sweep orders by, so it has to outlive
                     # the process: restored as `now`, every copy reads as
                     # freshly used and the first sweep after a restart has
                     # nothing to tell them apart by.
                     "last": record.get("last"),
                     # For adopt, which dates a file the last run vouched for.
                     "parked_at": record.get("parked_at")}
                    for conv, record in pool.pins.items() if record.get("parked")]
        pool.store.write_pins(kept)
        return len(kept)
