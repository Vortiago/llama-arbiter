"""Which opening a new conversation starts from."""

import time
from collections import deque
from ...protocol.body import (deepest_shared, head_of, lead_key, shared_start,
                              start_key)
from ...store.files import shelf_of
from .builder import Builder
from .plan import Plan, Prompt, Start
from .shelf import Shelf


class Openings:
    """Start a new conversation from an opening.

    A turn calls warm_prefix. `shelf` has the openings on disk, and `builder`
    reads the one nobody has yet.

    No conversation's record is read here. Slots answers has_cache, and
    Holds.note_choice measures what the records and the holds could have
    offered. There is no lock here: see Pool."""

    def __init__(self, pool):
        self.pool = pool
        self.shelf = Shelf(pool)
        self.builder = Builder(pool)
        # Base key -> the last few messages that came after it.
        self.heads = {}

    def warm_prefix(self, conv, cuts, messages, system, tools, be, slot,
                    dialect, alive=None, template=None, turn=None):
        """Load the opening this request shares into a slot on this backend,
        or read and save the one nobody has yet. Returns True when an
        opening was loaded. `turn` is the number of the turn that asks."""
        pool = self.pool
        prompt = Prompt(messages, system, tools, be, slot, dialect, alive,
                        template, turn)
        with pool.cv:
            if pool.slots.has_cache(conv):
                return False       # its own cache is better
            files = self.shelf.files
            stored = deepest_shared(cuts, files) if cuts else None
            plan = self._plan(cuts, stored, prompt)
            if cuts:
                pool.holds.note_choice(conv, cuts, stored,
                                       shelf_of(files[stored[1]]) if stored else None,
                                       plan.do if plan else None)
            if plan is None:
                return False
            # Last here, so nothing that raises can sit between this and the
            # finally in Builder.read. A key left behind makes every later
            # conversation with this system prompt wait build_patience for
            # nothing.
            if plan.do in ("read", "start"):
                self.builder.building[plan.key] = time.time()

        if plan.do == "load":
            return self.shelf.load(plan.key, plan.name, be, slot, turn)
        if plan.do == "wait":
            return self.builder.wait_for(plan.key, be, slot, alive, turn)
        return self.builder.read(plan, prompt)

    def _plan(self, cuts, stored, prompt):
        """What to do for this request, or None. `stored` is the deepest of
        its cuts with an opening on disk. Held under the lock."""
        # The first cut is a system prompt by construction. A short one is no
        # cut, and then there is no base.
        base = cuts[0] if cuts else None
        unsaved = base is not None and base[1] not in self.shelf.files
        if not unsaved and stored in (None, base):
            deeper = self._plan_start(base, prompt)
            if deeper:
                return deeper
        if stored:
            return Plan("load", stored[1], name=self.shelf.files[stored[1]])
        if unsaved:
            # Nobody has this opening: one request reads it, the others wait.
            return Plan("wait" if base[1] in self.builder.building else "read",
                        base[1], upto=base[0] + 1)
        return None

    def _plan_start(self, base, prompt):
        """Deeper than the system prompt, into the first user message: a start
        that message shares with an earlier one. Load it, read it, or None.
        Held under the lock."""
        lead = head_of(prompt.messages)
        if not lead:
            return None
        index, head = lead
        anchor = lead_key(prompt.system, prompt.tools, prompt.messages[:index],
                          prompt.template)
        plan = None
        found = self.shelf.start_under(anchor, head)
        if found:
            plan = Plan("load", found, name=self.shelf.files[found])
        else:
            text = shared_start(head, self.heads.get(anchor, ()),
                                self.pool.tuning.system_min_chars)
            key = text and start_key(anchor, text)
            if key and key not in self.builder.building:
                # The base opening ends where the start begins, so it is
                # loaded first and only the start is read.
                under = base if base and base[0] == index - 1 else None
                plan = Plan("start", key, upto=index,
                            start=Start(text, anchor, under))
        kept = self.heads.setdefault(anchor, deque(maxlen=8))
        if head not in kept:
            kept.append(head)
        return plan
