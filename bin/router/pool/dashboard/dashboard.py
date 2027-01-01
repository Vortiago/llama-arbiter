"""What the Pool reports to the dashboard."""

import time
from collections import deque
from ...backends import by_place, engine
from ...identity import short_key
from ...kinds import MOVES
from ...store.files import shelf_of
from ..machine import Flow
from ..slots import ONE_SLOT
from .kept import kept, stay


def disk_summary(conversations, openings, opening_bytes, tuning):
    """What the two slot directories hold against their budgets.
    `conversations` is the Pool's records.

    `tuning` has no default. Both budgets below are the operator's to
    set, so a caller that dropped it drew one number while the sweeps
    enforced another."""
    copies = [record.copy for _, record in conversations.parked()]
    kinds = [shelf_of(name) for name in openings.values()]
    return {"copies": {"count": len(copies),
                       "bytes": sum(copy.bytes for copy in copies),
                       "budget": tuning.park_budget},
            # One budget over both shelves.
            "openings": {"count": len(openings),
                         "bytes": sum(opening_bytes.values()),
                         "budget": tuning.block_budget},
            "bases": {"count": kinds.count("base")},
            "deeps": {"count": kinds.count("deep")}}


class Dashboard:
    """Remember the turns of the last while, and report the whole Pool.

    The parts of the Pool call note_file, note_stage and note_request. The
    dashboard's page reads status. There is no lock here: see Pool."""

    def __init__(self, pool):
        self.pool = pool
        most = pool.tuning.turns_most
        self.flow = Flow(most)
        # The slot files written or read.
        self.files = deque(maxlen=most)
        # The requests that ended, with what each one started from.
        self.requests = deque(maxlen=most)

    def note_file(self, did, name, be, slot, size=0, turn=None):
        """Record one slot file written or read, and the number of the turn
        it serves. `did` is a word of kinds.MOVES. Held under the lock."""
        if did not in MOVES:
            raise ValueError(f"{did!r} is no file move")
        self.files.appendleft({"did": did, "name": name[:8], "turn": turn,
                               "at": time.time(), "backend": be["name"],
                               "slot": slot, "bytes": size})

    def note_stage(self, turn, stage, backend=None, slot=None):
        """Move a turn along its stages, for the flow dashboard. `turn` is
        its record."""
        with self.pool.cv:
            self.flow.note(turn, stage, backend, slot)

    def note_start(self, turn, started):
        """Say how a live turn started, once its cache is in its slot."""
        with self.pool.cv:
            self.flow.note_start(turn, started)

    def note_request(self, conv, be, path, took, waited, started, tokens,
                     turn=None, read_prompt_n=None, read_cache_n=None,
                     images=0, image_tokens_=0, **extra):
        """Record one finished request for the dashboard. `tokens` has the
        reply room taken off. The two read counts come from the reply's
        `timings`, None for a turn that never read. `extra` is the decomposed
        request event's own fields, carried through so the dashboard and the
        log say the same thing.

        The names differ by reader: the dashboard row shows them as `read`
        and `reused`, the event keeps the reply's own `read_prompt_n` and
        `read_cache_n` (see turn/run.py)."""
        with self.pool.cv:
            row = {"conv": short_key(conv), "turn": turn,
                   "backend": be["name"], "path": path,
                   "took": round(took, 1), "waited": round(waited, 1),
                   "started": started, "tokens": tokens,
                   "read": read_prompt_n, "reused": read_cache_n,
                   "images": images, "image_tokens": image_tokens_,
                   "at": time.time()}
            row.update({k: v for k, v in extra.items() if v is not None})
            self.requests.appendleft(row)

    def status(self):
        """Report what the backends are doing. `busy` is what this router
        admitted. `active` is what the backend says: they differ when
        something else talks to the backends, or after a router restart."""
        pool = self.pool
        now = time.time()
        mounts = pool.watch.read_mounts(now)
        # An engine that answers its state says its settings itself.
        # Before the lock: read_settings stats a backend's log, and reads it
        # when it has changed. This runs on every /router/json and once a
        # second for each open dashboard, and the condition below is the one
        # every turn's claim, acquire and release waits on.
        configs = {be["name"]: {} if be.get("engine_settings")
                   else pool.watch.read_settings(be) for be in pool.backends}
        with pool.cv:
            self._keep(now)
            openings = pool.openings.shelf.report()
            choices = pool.holds.choices
            return {"backends": [self._backend_row(be, configs[be["name"]])
                                 for be in sorted(pool.backends, key=lambda b:
                                                  by_place(b["name"]))],
                    "slots_hold": pool.holds.report(),
                    "flow": self.flow.report(),
                    "rates_since": pool.watch.rates.since,
                    "cache_choices": [dict(choices[c], conv=short_key(c))
                                      for c in reversed(choices)],
                    "machine": pool.watch.machine.report(pool.backends),
                    "waiting": len(pool.waiting.waiters),
                    "waiting_detail": pool.waiting.report(now),
                    "conversations": len(pool.conversations),
                    "saved_prompts": len(pool.openings.shelf.files),
                    "recent_files": list(self.files),
                    "recent_requests": list(self.requests),
                    "turns_keep": pool.tuning.turns_keep,
                    "history": pool.watch.history.snapshot(),
                    "openings": openings,
                    "disk": self._disk(openings, mounts)}

    def _keep(self, now):
        """Drop each turn that is out of the Turns card's window, with all
        its rows. The window ends at the newest step, or now while a turn
        runs. Held under the lock."""
        tuning, flow = self.pool.tuning, self.flow
        live = set(flow.live)
        end = now if live or not flow.log else flow.log[0]["at"]
        since = end - tuning.turns_keep
        turns = stay((flow.log, self.files, self.requests), since, live)
        flow.log = deque(kept(flow.log, since, turns, tuning.flow_log), maxlen=tuning.turns_most)
        self.files = deque(kept(self.files, since, turns, tuning.recent_files), maxlen=tuning.turns_most)
        self.requests = deque(kept(self.requests, since, turns, tuning.recent_requests),
                              maxlen=tuning.turns_most)

    def _backend_row(self, be, config):
        """One backend, as the dashboard lists it. Held under the lock."""
        busy = self.pool.ledger.busy(be)
        keys = ("name", "url", "model", "slots", "n_ctx", "up", "served",
                "stats", "cache", "draining", "down_reason")
        detail = be.get("slots_detail") or []
        return dict({k: be[k] for k in keys},
                    slots_detail=[dict(s, turn=self.pool.ledger.turn_in(be)
                                       if s["id"] == ONE_SLOT else None)
                                  for s in detail],
                    engine=engine(be),
                    state=be.get("state"),
                    engine_settings=be.get("engine_settings"),
                    # The model's, so the settings page shows them per row.
                    park_min_tokens=self.pool.tuning.park_min_tokens,
                    park_min_new_tokens=self.pool.tuning.park_min_new_tokens,
                    config=config or {},
                    busy=busy,
                    active=(sum(1 for s in detail if s["busy"]) if detail
                            else busy))

    def _disk(self, openings, mounts):
        """The slot files and the disks they are on. Held under the lock."""
        pool = self.pool
        disk = disk_summary(pool.conversations, pool.openings.shelf.files, pool.openings.shelf.sizes,
                            pool.tuning)
        disk["files"] = (openings["bases"] + openings["deeps"]
                         + pool.copies.kept.report())
        disk["mounts"] = mounts
        return disk
