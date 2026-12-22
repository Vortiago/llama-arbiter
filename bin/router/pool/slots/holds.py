"""What each slot holds, so that a later request can start from it."""

from collections import OrderedDict
from ...identity import short_key
from ...protocol.body import deepest_shared


class Holds:
    """Remember the cuts in each slot, and what each new conversation could
    have started from.

    A turn calls note when it ends, and Openings calls note_choice. Nothing
    is decided from it: it is for the dashboard and the log. There is no lock
    here: see Pool."""

    def __init__(self, pool):
        self.pool = pool
        # (backend, slot) -> the cuts that slot holds.
        self.slots = {}
        # (backend, slot) -> deepest message index held. -1: system prompt.
        self.depth = {}
        # conversation -> what warm_prefix found and did.
        self.choices = OrderedDict()
        # conversation -> (parent, depth), so a fork is logged once a depth.
        self.forked = OrderedDict()

    def note(self, conv, be, cuts):
        """Record what a slot holds now, for a later request to start from."""
        pool = self.pool
        with pool.cv:
            record = pool.pins.get(conv) if conv else None
            if not record or not cuts:
                return
            # The opening this turn left on, for forget_stale_park.
            record["opening"] = cuts[0][1]
            # Every cut, kept past the slot, for the fork measurement.
            record["holds"] = {key for _, key in cuts}
            if record["slot"] is None:
                return
            self.slots[(be["name"], record["slot"])] = {key for _, key in cuts}
            self.depth[(be["name"], record["slot"])] = max(i for i, _ in cuts)

    def forget(self, name):
        """This backend restarted, so its slots hold nothing. Held under the
        lock."""
        for key in [k for k in self.slots if k[0] == name]:
            del self.slots[key]
            self.depth.pop(key, None)

    def note_choice(self, conv, cuts, stored, shelf, plan):
        """Record what a new conversation could have started from, beside
        what it starts from: `stored`, the deepest opening kept for it, on
        `shelf`, and the `plan` warm_prefix made. Held under the lock."""
        base = cuts[0]
        # Measurement only, both of these: how deep a fork could have
        # started. `shared` needs the parent to hold a slot, so the rate
        # it shows is a floor. A parked copy restores as an opening does.
        held = set().union(*self.slots.values()) if self.slots else set()
        shared = deepest_shared(cuts, held)
        copied, copied_from = self._deepest_copy(conv, cuts)
        self._remember(self.choices, conv,
                       {"cuts": len(cuts),
                        "stored": stored[0] if stored else None,
                        "shared": shared[0] if shared else None,
                        "copied": copied[0] if copied else None,
                        "held": len(held)})
        # A request sharing more than the base opening has branched off
        # somebody's session.
        if shared and shared[1] != base[1]:
            self._note_fork(conv, cuts, shared)
        # The cut keys, so an offline report can match them to copies.
        self.pool.events.write(
            "choice", conv=short_key(conv), base=short_key(base[1]),
            stored=stored[0] if stored else None,
            stored_key=short_key(stored[1]) if stored else None,
            shelf=shelf,
            shared=shared[0] if shared else None,
            shared_key=short_key(shared[1]) if shared else None,
            copied=copied[0] if copied else None,
            copied_key=short_key(copied[1]) if copied else None,
            copied_from=short_key(copied_from) if copied else None,
            cuts_deep=cuts[-1][0] if cuts else None,
            plan=plan)

    def _deepest_copy(self, conv, cuts):
        """The deepest cut past the base opening that another conversation's
        parked copy shares, and that conversation. Held under the lock."""
        copied, copied_from = None, None
        for other, pin in self.pool.pins.items():
            if other == conv or not pin.get("parked"):
                continue
            hit = deepest_shared(cuts, pin.get("holds") or ())
            if hit and hit[1] != cuts[0][1] and (copied is None
                                                 or hit[0] > copied[0]):
                copied, copied_from = hit, other
        return copied, copied_from

    def _note_fork(self, conv, cuts, shared):
        """Log whose session this one branched off, once a depth. The pins
        say whose slot holds the deep cut. Held under the lock."""
        parent = next((c for c, p in self.pool.pins.items()
                       if shared[1] in self.slots.get(
                           (p["backend"], p["slot"]), ())), None)
        if (not parent or parent == conv
                or self.forked.get(conv) == (parent, shared[0])):
            return
        self._remember(self.forked, conv, (parent, shared[0]))
        self.pool.events.write("fork", conv=short_key(conv),
                               parent=short_key(parent), depth=shared[0],
                               cuts=len(cuts))

    def _remember(self, table, conv, what):
        """Keep the last few conversations. Assigning an existing key does not
        move it: without the move the same fork was written twice."""
        table[conv] = what
        table.move_to_end(conv)
        while len(table) > self.pool.tuning.recent_requests:
            table.popitem(last=False)

    def report(self):
        """A row for each slot that holds something. Held under the lock."""
        return [{"backend": name, "slot": slot, "cuts": len(keys),
                 "through": self.depth.get((name, slot))}
                for (name, slot), keys in sorted(self.slots.items()) if keys]
