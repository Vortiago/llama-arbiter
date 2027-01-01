"""Who waits, and for what."""

import itertools
import time
from ...identity import short_key
from ..turn.turn import Turn

# Each turn's number: its wait ticket. One count for the whole router, so two
# models never give one number. A restart counts from 1 again.
NUMBERS = itertools.count(1)


class Waiting:
    """Count the requests with no slot yet, and let one turn of a
    conversation run at a time.

    begin makes a turn's record, and the turn calls end once its wait is
    over. The record claims its conversation and releases it through claim
    and release. Readers.acquire calls note_reason. The dashboard reads
    report. There is no lock here: see Pool."""

    def __init__(self, pool):
        self.pool = pool
        # conversation -> the record of the turn serving it now. A
        # conversation is one record, one slot and one copy on disk. Two
        # turns at once corrupt all three: seen once as one conversation
        # recalled onto two backends ninety seconds apart.
        self.turns = {}
        self.waiters = {}         # ticket -> the waiting request

    def begin(self, conv, tokens, images=0, image_tokens_=0, kind=None, **about):
        """Count a turn as waiting until end, and put it on the flow board.
        Returns the turn's record, with its number. `about` is what Turn
        keeps of the request: its asked model, effort and client."""
        with self.pool.cv:
            turn = Turn(next(NUMBERS), conv, kind, waiting=self, **about)
            self.pool.dashboard.flow.note(turn, "queued")
            self.waiters[turn.number] = {
                "conv": conv, "tokens": tokens,
                "images": images, "image_tokens": image_tokens_,
                "reason": None,        # note_reason sets it during the wait
                "asks": False,         # Readers.acquire sets it: see _passes
                "card": False,         # True while it waits for the card again
                "asked": turn.asked,
                "since": time.time()}
            return turn

    def end(self, turn):
        """Stop counting a turn as waiting. Returns why it waited, for the
        request record: the reason snapshotted while it was still in the
        queue, or None when it never had to wait."""
        with self.pool.cv:
            waiter = self.waiters.pop(turn.number, None)
            self.pool.cv.notify_all()      # a younger one may go now
            return (waiter or {}).get("reason")

    def note_reason(self, ticket):
        """Snapshot why a waiter is about to wait, onto the waiter. Held under
        the lock: `_reason` has to run while the waiter is still in the
        queue and before Slots.take re-points the record at the backend that
        takes it. Classified any later, `turn` and `big` are unreachable."""
        waiter = self.waiters.get(ticket) if ticket is not None else None
        if waiter is not None:
            waiter["reason"] = self._reason(ticket, waiter)
            self.pool.dashboard.flow.note_why(ticket, waiter["reason"])

    def claim(self, turn, alive=None):
        """Hold the turn's conversation until its release. See Turn.claim."""
        pool, conv = self.pool, turn.conv
        began = None
        with pool.cv:
            while conv and conv in self.turns:
                if alive is not None and not alive():
                    return False
                began = began or time.time()
                # Snapshot before the wait: this is a wait for the turn ahead.
                self.note_reason(turn.number)
                pool.cv.wait(1.0)
            if conv:
                self.turns[conv] = turn
            turn.held = True
        if began is not None:
            print(f"[router] {short_key(conv)} waited "
                  f"{time.time() - began:.0f}s for the turn ahead of it",
                  flush=True)
        return True

    def release(self, turn):
        """End the turn's row on the flow board, and let the next turn of its
        conversation start. A turn that never held its conversation has
        nothing else to give back. See Turn.release."""
        pool, conv = self.pool, turn.conv
        with pool.cv:
            pool.dashboard.flow.note(turn, "done")
            if not turn.held:
                return
            turn.held = False
            if conv:
                del self.turns[conv]
                pool.conversations.settle(conv)
            pool.cv.notify_all()

    def _reason(self, ticket, w):
        """Why one waiter is waiting, or None when there is no such waiter:
        `card`, the card is closed to its model and it is back in the card's
        queue. `turn`, the turn ahead of it holds its conversation. `prefill`, a
        backend in service holds it, and its slot is busy. `down`, every
        backend that holds it is down or draining. `big`, no backend holds
        it. Held under the lock."""
        pool = self.pool
        if w is None:
            return None
        if w.get("card"):
            return "card"
        held = self.turns.get(w["conv"]) if w["conv"] else None
        if held is not None and held.number != ticket:
            return "turn"
        fits = [be for be in pool.backends if w["tokens"] <= be["n_ctx"]]
        if any(self._takes_work(be) for be in fits):
            return "prefill"
        if fits or not any(self._takes_work(be) for be in pool.backends):
            return "down"
        return "big"

    @staticmethod
    def _takes_work(be):
        return be["up"] and not be.get("draining")

    def report(self, now):
        """Each waiter, and what it waits for. Held under the lock."""
        rows = []
        for ticket, w in self.waiters.items():
            rows.append({"conv": short_key(w["conv"]), "turn": ticket,
                         "asked": w.get("asked"),
                         "since": w["since"],
                         "waited": round(now - w["since"], 1),
                         "tokens": w["tokens"],
                         "waiting_on": self._reason(ticket, w),
                         "images": w.get("images", 0),
                         "image_tokens": w.get("image_tokens", 0)})
        rows.sort(key=lambda r: r["since"])
        return rows
