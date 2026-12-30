"""Who waits, and for what."""

import itertools
import time
from ...backends import prefills
from ...identity import short_key

# Each turn's number: its wait ticket. One count for the whole router, so two
# models never give one number. A restart counts from 1 again.
NUMBERS = itertools.count(1)


class Waiting:
    """Count the requests with no slot yet, and let one turn of a
    conversation run at a time.

    A turn calls begin and end around its wait, and claim_turn and
    finish_turn around itself. Readers.acquire calls note_reason. The
    dashboard reads report. There is no lock here: see Pool."""

    def __init__(self, pool):
        self.pool = pool
        # conversation -> the wait ticket of the turn serving it now. A
        # conversation is one pin, one slot and one copy on disk. Two turns at
        # once corrupt all three: seen once as one conversation recalled onto
        # two backends ninety seconds apart.
        self.turns = {}
        self.waiters = {}         # ticket -> the waiting request

    def begin(self, conv, tokens, images=0, image_tokens_=0):
        """Count a request as waiting until end. Returns its ticket, which
        is the turn's number."""
        with self.pool.cv:
            ticket = next(NUMBERS)
            self.waiters[ticket] = {
                "conv": conv, "tokens": tokens,
                "images": images, "image_tokens": image_tokens_,
                "reason": None,        # note_reason sets it during the wait
                "asks": None,          # Readers.acquire sets it: see _passes
                "since": time.time()}
            return ticket

    def end(self, ticket):
        """Stop counting a request as waiting. Returns why it waited, for the
        request record: the reason snapshotted while it was still in the
        queue, or None when it never had to wait."""
        with self.pool.cv:
            waiter = self.waiters.pop(ticket, None)
            self.pool.cv.notify_all()      # a younger one may go now
            return (waiter or {}).get("reason")

    def note_reason(self, ticket):
        """Snapshot why a waiter is about to wait, onto the waiter. Held under
        the lock: `_reason` has to run while the waiter is still in the
        queue and before Slots.take re-points the record at the backend that
        takes it. Classified any later, every served request reads `pinned`
        and `turn`/`big` are unreachable."""
        waiter = self.waiters.get(ticket) if ticket is not None else None
        if waiter is not None:
            waiter["reason"] = self._reason(ticket, waiter)

    def claim_turn(self, conv, ticket, alive=None, kind=None):
        """Hold this conversation until finish_turn. One turn of it at a time.

        Returns True when the turn holds it. False means the client left and
        nothing is held. No deadline: a re-read costs more than any wait."""
        pool = self.pool
        if not conv:
            return True
        began = None
        with pool.cv:
            while conv in self.turns and self.turns[conv] != ticket:
                if alive is not None and not alive():
                    return False
                began = began or time.time()
                # Snapshot before the wait: this is a wait for the turn ahead.
                self.note_reason(ticket)
                pool.cv.wait(1.0)
            self.turns[conv] = ticket
            # Noted here, not in begin: a waiting turn must not move the
            # row of the turn ahead, which is keyed by conversation too.
            # `kind` rides along, or a queue of typed questions shows as
            # a queue of unlabelled rows until each one starts reading.
            pool.dashboard.flow.note(conv, "queued", kind=kind, turn=ticket)
        if began is not None:
            print(f"[router] {short_key(conv)} waited "
                  f"{time.time() - began:.0f}s for the turn ahead of it",
                  flush=True)
        return True

    def finish_turn(self, conv, ticket):
        """Let the next turn of this conversation start. The ticket must
        match: a turn that gave up waiting never held it."""
        pool = self.pool
        if not conv:
            return
        with pool.cv:
            if self.turns.get(conv) == ticket:
                del self.turns[conv]
                pool.cv.notify_all()

    def _reason(self, ticket, w):
        """Why one waiter is waiting: `turn`, `pinned`, `big` or `prefill`, or
        None when there is no such waiter. Held under the lock."""
        pool = self.pool
        if w is None:
            return None
        takers = [be for be in pool.backends
                  if be["up"] and not be.get("draining") and prefills(be)]
        largest = max([be["n_ctx"] for be in takers], default=0)
        record = pool.pins.get(w["conv"]) if w["conv"] else None
        pinned = record["backend"] if record else None
        held = self.turns.get(w["conv"]) if w["conv"] else None
        if held is not None and held != ticket:
            return "turn"
        if pinned and any(be["name"] == pinned and be["up"]
                          and prefills(be) for be in pool.backends):
            return "pinned"
        if w["tokens"] > largest:
            return "big"
        return "prefill"

    def report(self, now):
        """Each waiter, and what it waits for. Held under the lock. A pin is
        named only when acquire would wait for it: a pin to a generator is
        dropped at once."""
        rows = []
        for ticket, w in self.waiters.items():
            waiting_on = self._reason(ticket, w)
            record = self.pool.pins.get(w["conv"]) if w["conv"] else None
            pinned = record["backend"] if record else None
            rows.append({"conv": short_key(w["conv"]), "turn": ticket,
                         "since": w["since"],
                         "waited": round(now - w["since"], 1),
                         "tokens": w["tokens"], "waiting_on": waiting_on,
                         "images": w.get("images", 0),
                         "image_tokens": w.get("image_tokens", 0),
                         "backend": pinned if waiting_on == "pinned" else None})
        rows.sort(key=lambda r: r["since"])
        return rows
