"""Which copies are kept: what park_budget has room for, what park_max_age has
not run out for, and the list the next run reads."""

import threading
from ...identity import short_key
from ..conversations import Conversation, Hold, ParkedCopy


class Kept:
    """The copies on disk, against park_budget and park_max_age.

    A save asks for trim and save_conversations. The watch asks for drop_aged. At
    startup Pool.adopt calls read_last_run and adopt. The dashboard reads
    report.

    The pool's lock guards the records and `spending`: see Pool. `_map`
    puts the writes of the map in the order of the rows they hold.

    `spending` holds the file names that no record names now but that are
    not deleted yet. A save does not write to one of them: delete would take
    the new copy."""

    def __init__(self, pool):
        self.pool = pool
        self._map = threading.Lock()     # taken before the pool's lock
        self.spending = set()

    def _sweep_order(self, keep=None):
        """The copies in the order park_budget spends them: used most
        recently first, with `keep` (the copy just written) moved to the
        front, where the drop loop exempts it. Held under the lock."""
        held = [conv for conv, record in sorted(
            self.pool.conversations.parked(),
            key=lambda item: item[1].last_used())]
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
        whose turn is open: a turn waiting for a slot is only in its
        copy. A copy that goes for its age takes no room in the budget.
        `budget` False asks for the age alone. Held under the lock."""
        pool = self.pool
        doomed, total = set(), 0
        for name in held:
            record = pool.conversations[name]
            exempt = (name == keep or record.parking
                      or name in pool.waiting.turns)
            if not exempt and record.aged_out(pool.tuning):
                doomed.add(name)
                continue
            total += record.copy.bytes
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
                spent.append(self.pool.conversations.copy_dropped(name))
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
            self.save_conversations()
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
        return [{"name": record.copy.name, "kind": "copy",
                 "conv": short_key(conv), "bytes": record.copy.bytes,
                 "backend": record.slot, "parked_at": record.copy.at,
                 "used": record.last_used(), "doomed": conv in doomed}
                for conv, record in self.pool.conversations.parked()]

    def read_last_run(self):
        """The copies the last run vouched for: each file, and its row in
        the map that run wrote."""
        kept = self.pool.store.read_conversations()
        # Both fields: a row without a conv raised KeyError at startup.
        return {row["file"]: row for row in kept
                if isinstance(row, dict) and row.get("file") and row.get("conv")}

    def adopt(self, rows):
        """Keep a record of each copy the last run left, then drop what trim
        drops. `rows` is each file and its row from read_last_run. No slot
        holds anything after a restart. Returns the file names to delete,
        through delete. Held under the lock."""
        pool = self.pool
        for name, row in rows.items():
            hold = Hold(tokens=row.get("tokens", 0), turns=row.get("turns", 1))
            # Without its time every copy reads as age zero.
            copy = ParkedCopy(name, row.get("bytes", 0),
                              row.get("parked_at") or pool.store.mtime(name), hold)
            # When it last ran, not now: the sweep drops what has gone
            # longest without a turn, and `now` for every copy hides exactly
            # that. None when the row does not say: the file's time is no
            # turn, and park_max_age counts turns.
            pool.conversations.add(row["conv"],
                                   Conversation.from_copy(copy, row.get("last")))
        # The budget is spent here too, not only where a copy is written.
        # Lowering it otherwise did nothing until the next turn parked,
        # and on a quiet router that is never: 251 GiB of copies sat
        # under a 64 GiB budget with one conversation in a slot.
        return self.trim()

    def save_conversations(self):
        """Write down whose cache each copy holds, for the next run. Returns
        how many, or None when the map could not be written."""
        with self._map:
            return self._save_conversations()

    def _save_conversations(self):
        pool = self.pool
        with pool.cv:
            # The slot is gone at the next start, so a row is the copy's.
            kept = [{"conv": conv, "file": record.copy.name,
                     "tokens": record.copy.hold.tokens,
                     "bytes": record.copy.bytes,
                     "turns": record.copy.hold.turns,
                     # What the budget sweep orders by, so it has to outlive
                     # the process: restored as `now`, every copy reads as
                     # freshly used and the first sweep after a restart has
                     # nothing to tell them apart by.
                     "last": record.last,
                     # For adopt, which dates a file the last run vouched for.
                     "parked_at": record.copy.at}
                    for conv, record in pool.conversations.parked()]
        return len(kept) if pool.store.write_conversations(kept) else None
