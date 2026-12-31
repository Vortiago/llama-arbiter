"""Read an opening nobody has yet, and keep a copy of it."""

import time
from ...identity import short_key
from .render import render_block


class Builder:
    """Read an opening into a slot, and save the slot.

    One request reads an opening. The others that need it wait for it. There
    is no lock here: see Pool."""

    def __init__(self, pool):
        self.pool = pool
        # Opening key -> when its read began. Openings.warm_prefix claims a
        # key here, and read gives it back.
        self.building = {}

    def read(self, plan, prompt):
        """Read the opening this plan claimed, and end the claim. The request
        was going to read those tokens anyway, so it pays only the save.
        Returns True when the slot holds an opening."""
        pool = self.pool
        try:
            under = plan.start and plan.start.under
            if under and not self._load_under(under, prompt):
                return False
            # A failed read or save leaves the base opening in the slot.
            return self._build(plan, prompt) or bool(under)
        finally:
            with pool.cv:
                self.building.pop(plan.key, None)
                pool.cv.notify_all()

    def wait_for(self, key, be, slot, alive=None, turn=None):
        """Wait for another request to save the opening, then load it.
        Measured: five sessions starting together read 92,000 tokens where
        24,000 would do, and the last finished after seventeen minutes."""
        pool = self.pool
        deadline = time.time() + pool.tuning.build_patience
        with pool.cv:
            while key in self.building and time.time() < deadline:
                if alive is not None and not alive():
                    return False    # this wait holds a prefill slot
                pool.cv.wait(1.0)
            name = pool.openings.shelf.files.get(key)
            if not name:
                return False        # it failed or timed out, so read it here
        return pool.openings.shelf.load(key, name, be, slot, turn)

    def _load_under(self, base, prompt):
        """Load the system prompt's opening, so only the start is read."""
        shelf = self.pool.openings.shelf
        return shelf.load(base[1], shelf.files.get(base[1]),
                          prompt.be, prompt.slot, prompt.turn)

    def _build(self, plan, prompt):
        """Read one opening into the slot, then keep a copy of the slot."""
        pool, be, slot = self.pool, prompt.be, prompt.slot
        kind = "deep" if plan.start else "base"
        text = plan.start.text if plan.start else None
        name = f"{kind}-{plan.key}.park"
        began = time.time()
        pool.store.link_block(name)   # so the save lands on the faster disk
        try:
            block = render_block(prompt.system, prompt.tools,
                                 prompt.messages[:plan.upto], be, pool.link,
                                 prompt.dialect, prompt.alive, prompt.template,
                                 start=text)
            # The zero-token reply's timings: tokens processed and cached.
            read = pool.link.prefill(be, block, slot, prompt.alive,
                                     pool.tuning.read_timeout) or {}
            answer = pool.link.save(be, slot, name) or {}
        except Exception as err:
            print(f"[router] opening {plan.key[:8]} failed to save on "
                  f"{be['name']}: {err}", flush=True)
            return self._failed(plan, prompt, name, kind, began, str(err)[:120])
        # From the disk, as Copies.park: unpatched backends under-report.
        written = pool.store.size(name) or (answer.get("n_written") or 0)
        if answer.get("n_saved") == 0:
            return self._failed(plan, prompt, name, kind, began,
                                "the slot held nothing")
        pool.openings.shelf.keep(
            plan.key, name, written, be, slot,
            start=(plan.start.anchor, len(text)) if text else None,
            turn=prompt.turn)
        timing = read.get("timings") or {}
        pool.events.write("build", key=short_key(plan.key), shelf=kind,
                          backend=be["name"], slot=slot, ok=True,
                          secs=round(time.time() - began, 1), bytes=written,
                          chars=len(text) if text else None,
                          prompt_n=timing.get("prompt_n"),
                          cache_n=timing.get("cache_n"))
        print(f"[router] read and kept opening {plan.key[:8]} on {be['name']} "
              f"slot {slot}"
              + (f": {len(text)} characters into the message" if text else ""),
              flush=True)
        return True

    def _failed(self, plan, prompt, name, kind, began, error):
        """No copy was kept. Take back the link made before the read."""
        self.pool.store.drop(name)
        self.pool.events.write("build", key=short_key(plan.key), shelf=kind,
                               backend=prompt.be["name"], slot=prompt.slot,
                               ok=False, error=error,
                               secs=round(time.time() - began, 1))
        return False
