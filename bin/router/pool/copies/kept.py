"""Which copies are kept: what park_budget has room for, what park_max_age has
not run out for, and the list the next run reads."""

import threading
from ...identity import aged_out, copy_tokens, last_used, short_key


class Kept:
    """The copies on disk, against park_budget and park_max_age.

    A save asks for trim and save_pins. The watch asks for drop_aged. At
    startup Pool.adopt calls read_last_run and adopt. The dashboard reads
    report.

    The pool's lock guards the pins and `spending`: see Pool. `_map` puts
    the writes of the map in the order of the rows they hold.

    `spending` holds the file names that no pin names now but that are not
    deleted yet. A save does not write to one of them: delete would take
    the new copy."""

    def __init__(self, pool):
        self.pool = pool
        self._map = threading.Lock()     # taken before the pool's lock
        self.spending = set()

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

    def _doomed(self, held, keep=None, budget=True):
        """Which of `held` a sweep drops, in _sweep_order order. The rule
        both halves of the sweep read: a copy past the budget goes, and one
        whose conversation has not run for park_max_age, except `keep` (the
        copy just written, which _sweep_order front-loads), any record with
        `parking` set, which is the copy being written now and must not have
        its file pulled out from under it, and the copy of a conversation
        whose turn is open: a turn waiting for a generator is only in its
        copy. A copy that goes for its age takes no room in the budget.
        `budget` False asks for the age alone. Held under the lock."""
        pool = self.pool
        doomed, total = set(), 0
        for name in held:
            record = pool.pins[name]
            exempt = (name == keep or record.get("parking")
                      or name in pool.waiting.turns)
            if not exempt and aged_out(record, pool.tuning):
                doomed.add(name)
                continue
            total += record.get("bytes") or 0
            if not exempt and budget and total > pool.tuning.park_budget:
                doomed.add(name)
        return doomed

    def trim(self, keep=None, budget=True):
        """Drop the copies past park_max_age, then the least recently used
        until the rest fit park_budget. Returns the file names to delete.
        Held under the lock.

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
        doomed = self._doomed(held, keep, budget)
        spent = []
        for name in held:
            if name in doomed:
                record = self.pool.pins[name]
                spent.append(record["parked"])
                record["parked"] = None
        self.spending.update(spent)
        return spent

    def delete(self, names, remove=None):
        """Delete files from `spending`, and free their names. Not under
        the lock."""
        remove = remove or self.pool.store.drop
        for name in names:
            try:
                remove(name)
            finally:
                with self.pool.cv:
                    self.spending.discard(name)

    def drop_aged(self):
        """Delete the copies past park_max_age, for a model that saves none.
        The budget waits for a save: here no `keep` names the copy just
        written, and one larger than the budget would go after each turn."""
        with self.pool.cv:
            spent = self.trim(budget=False)
        if spent:
            self.save_pins()
        self.delete(spent)

    def report(self):
        """A row for each copy, for the dashboard. Held under the lock."""
        # `slot` is set only while the slot still holds the cache, or
        # three copies naming one single-slot backend look like three
        # caches in one slot. `parked_at` is the park_budget sweep order.
        # `doomed` is the router's own mark for the next sweep. It reads
        # the same rule trim applies, through `_doomed`: the copies
        # past park_budget or park_max_age, minus one being written now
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
        """Pin the copies the last run left, then drop what trim drops.
        `rows` is each file and its row from read_last_run.
        Returns the file names to delete, through delete. Held under the
        lock."""
        pool = self.pool
        for name, row in rows.items():
            pool.pins[row["conv"]] = {
                # Not a live name, so recall restores the copy first.
                "backend": "(before the restart)",
                "slot": None, "tokens": row.get("tokens", 0),
                "parked_tokens": row.get("tokens", 0),
                # When it last ran, not now: the sweep drops what has
                # gone longest without a turn, and `now` for every copy
                # hides exactly that. None when the row does not say: the
                # file's time is no turn, and park_max_age counts turns.
                "last": row.get("last"),
                "parking": False,
                "turns": row.get("turns", 1), "parked": name,
                "bytes": row.get("bytes", 0),
                # Without it every copy reads as age zero.
                "parked_at": row.get("parked_at") or pool.store.mtime(name)}
        # The budget is spent here too, not only where a copy is written.
        # Lowering it otherwise did nothing until the next turn parked,
        # and on a quiet router that is never: 251 GiB of copies sat
        # under a 64 GiB budget with one conversation in a slot.
        return self.trim()

    def save_pins(self):
        """Write down whose cache each copy holds, for the next run. Returns
        how many, or None when the map could not be written."""
        with self._map:
            return self._save_pins()

    def _save_pins(self):
        pool = self.pool
        with pool.cv:
            kept = [{"conv": conv, "file": record["parked"],
                     # The slot is gone at the next start.
                     "tokens": copy_tokens(record),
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
        return len(kept) if pool.store.write_pins(kept) else None
