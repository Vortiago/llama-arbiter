"""The slots, the pins, and everything a turn moves."""

import math, queue, threading, time
from collections import Counter, OrderedDict, deque
from dataclasses import dataclass, field
from ..backends import by_place, generates, prefills
from ..identity import copy_is_current, last_used, short_key, worth_keeping
from ..protocol.body import (common_prefix, deepest_shared, head_of,
                             lead_key, shared_start, start_key, template_route)
from ..settings import Tuning
from ..sizing import VISION
from ..store.backendlog import CacheWatch, read_config, read_vision
from ..store.events import EventLog
from ..store.files import adopt_files, opening_key, shelf_of, trim_openings
from ..transport import Gone, Overloaded, Rejected, reader_released
from ..backend.link import LOOK_TIMEOUT, Link
from ..backend.poll import (accepted_positions, counters, read_rate,
                            slot_state, stats)
from .turn import Turn
from .machine import Flow, History, Machine

def disk_summary(pins, openings, opening_bytes, tuning):
    """What the two slot directories hold against their budgets.

    `tuning` has no default. Both budgets below are the operator's to
    set, so a caller that dropped it drew one number while the sweeps
    enforced another."""
    copies = [(conv, p) for conv, p in pins.items() if p.get("parked")]
    kinds = [shelf_of(name) for name in openings.values()]
    return {"copies": {"count": len(copies),
                       "bytes": sum(p.get("bytes") or 0 for _, p in copies),
                       "budget": tuning.park_budget},
            # One budget over both shelves.
            "openings": {"count": len(openings),
                         "bytes": sum(opening_bytes.values()),
                         "budget": tuning.block_budget},
            "bases": {"count": kinds.count("base")},
            "deeps": {"count": kinds.count("deep")}}


# Polls a refused restore ranks a generator last for: see _refusal_lapse.
REFUSAL_POLLS = 3


@dataclass(eq=False)
class Place:
    """One carried turn's place in the generate queue. Compared by identity:
    two turns of one size, read on one reader, are still two places."""

    tokens: int
    source: dict
    path: str | None
    # The generators it counts against in Pool.generate_waits.
    names: list = field(default_factory=list)
    # True until its handoff ends.
    waiting: bool = True
    # True while it holds a generator slot and restores into it. It then
    # keeps back no slot for itself, and keeps its place in case the
    # restore is refused.
    holding: bool = False
    # The generators that refused its restore. It does not take them again.
    refused: set = field(default_factory=set)


class Pool:
    """Track free slots. Keep each conversation on one backend."""

    # Not running totals, so since_reset leaves them alone. The first five
    # are llama-server's own `gauges` (server-task.cpp). n_tokens_max sits
    # in its `counters` list but is built with std::max.
    GAUGES = ("prompt_tokens_seconds", "predicted_tokens_seconds",
              "requests_processing", "requests_deferred",
              "n_busy_slots_per_decode", "n_tokens_max")

    def __init__(self, backends, *, store, tuning=None, events=None,
                 link=None, capture_dir=None, watch=True, model=None):
        """`store` is where this run keeps its copies, `tuning` the numbers it
        was tuned to, `events` the log of what the cache decided. There is no
        default store on purpose: a Pool that made its own would make the one
        the checkout uses, and a test that forgot to pass one would write
        where a live router keeps its caches.

        `model` is the model every backend here serves, or None when the
        table names none. A backend that reports another model is kept out
        of service."""
        self.cv = threading.Condition()
        # One poll at a time: resume polls too, beside the watch loop.
        self.polling = threading.Lock()
        self.store = store
        self.model = model
        # Where a turn writes down what the client sent, or None.
        # build() sets it from CAPTURE.
        self.capture_dir = capture_dir
        self.tuning = tuning or Tuning()
        # Off unless a caller hands in a live one, so that building a Pool
        # starts no writer thread.
        self.events = events or EventLog(on=False)
        # Every call to a backend goes through here. A test hands in a Link
        # that answers without a socket.
        self.link = link or Link(post_timeout=self.tuning.post_timeout)
        self.backends = [dict(b, slots=1, n_ctx=0, busy=0, up=False, served=0, model="",
                              stats={}, slots_detail=[], slot_prev={}, misses=0,
                              cache={}, draining=False, down_reason=None,
                              # slot id -> how many saves are reading it.
                              saving=Counter(),
                              # Slots a carried turn was handed before its
                              # restore lands and it is recorded as `using`.
                              handed=set(),
                              # Bumped on every restart. A save queued before
                              # one cannot write a slot the fresh backend now
                              # holds, even though its record kept the claim.
                              generation=0,
                              # When it last refused a restore that a peer
                              # then took, or None. See _refused_lately.
                              refused_at=None)
                         for b in backends]
        # Each backend reports prompt cache evictions only in its own log.
        self.cache_watch = {be["name"]: CacheWatch(
            self.store.log(be["name"]),
            sink=lambda kind, value, name=be["name"]: self.events.write(
                "backend", backend=name, kind=kind, amount=value))
            for be in self.backends}
        self.pins = OrderedDict()
        # conversation -> the wait ticket of the turn serving it now. A
        # conversation is one pin, one slot and one copy on disk. Two turns at
        # once corrupt all three: seen once as one conversation recalled onto
        # two backends ninety seconds apart.
        self.turns = {}
        # Opening key -> its file, least recently used first.
        self.openings = OrderedDict()
        self.opening_bytes = {}        # the same keys, and what each takes
        # (backend, slot) -> the cuts that slot holds.
        self.holds = {}
        # (backend, slot) -> deepest message index held. -1: system prompt.
        self.holds_depth = {}
        # conversation -> what warm_prefix found and did, for the dashboard.
        self.choices = OrderedDict()
        # conversation -> (parent, depth), so a fork is logged once a depth.
        self.forked = OrderedDict()
        # Counters at the last reset, per backend.
        self.rates_from = {}
        self.rates_since = None
        # Openings being read now. A session that needs one waits for it.
        self.building = {}
        # Deep opening key -> (base key, characters of the message it holds).
        self.starts = {}
        # Base key -> the last few messages that came after it.
        self.heads = {}
        self.waiting = 0          # requests with no free slot yet
        self.waiters = {}         # ticket -> the waiting request
        # The carried turns waiting for a generator slot, first come first,
        # one queue for every generator. Written only by _join_generate_queue
        # and _leave_generate_queue: a place joins when the handoff begins
        # and leaves when it has its slot, or when the handoff ends.
        self.generate_queue = []
        # Backend name -> the turns in the generate queue it could serve.
        # _owed reads it: a read there would pass them.
        self.generate_waits = Counter()
        self.wait_seq = 0
        self.flow = Flow(self.tuning.flow_log)
        # The last few slot files written or read.
        self.recent = deque(maxlen=self.tuning.recent_files)
        # The last few requests, with what each one started from.
        self.recent_requests = deque(maxlen=self.tuning.recent_requests)
        self.history = History(self.tuning.history_keep, self.tuning.history_step,
                               self.tuning.stall_rate)
        self.machine = Machine(gpu_poll=self.tuning.gpu_poll)
        # The long-memory `sample` event: the poll it is due on, the counters
        # and slot-seconds charged since the last one. The 10-minute History
        # keeps none of this past its window.
        self.poll_count = 0
        self.sample_at = None
        self.sample_since = None
        self.sample_counters = {}
        self.sample_delta = {}
        self.sample_charge = {}
        # backend name -> [(phase, tg_rate)] the last poll saw. Slot-seconds
        # are charged to this, the earlier poll's phase, as History charges
        # its own `state`.
        self.sample_slots = {}
        self.loads = {}           # opening key -> times a request loaded it
        self.mounts = []          # disk usage, refreshed every mount_poll
        self.mounts_at = 0.0
        # The park worker starts on the first park, so tests start no thread.
        self.park_jobs = queue.Queue()
        self.parker = None
        self.stopping = False         # set by stop_parks, and never unset
        # Set after the first poll of every backend. Before it, every
        # backend looks down.
        self.first_poll = threading.Event()
        if watch:
            threading.Thread(target=self._watch, daemon=True).start()
        else:
            self.first_poll.set()

    def wait_first_poll(self, patience):
        """Wait until every backend was polled once. False on a timeout."""
        return self.first_poll.wait(patience)

    def turn(self, ask, client):
        """Run one turn of one conversation. See pool/turn.py."""
        return Turn(self).run(ask, client)

    def adopt(self, names=None, remove=None):
        """Take over what the last run left in the slot directory."""
        remove = remove or self.store.drop
        if names is None:
            names = self.store.parked_names()
        # The order and load count each opening earned last run. Without it
        # the only order is the file mtime, which link_block sets once. An
        # opening the file does not name sorts at the back, by mtime.
        remembered = [row for row in self.store.read_openings()
                      if isinstance(row, dict) and row.get("key")]
        was = {row["key"]: rank for rank, row in enumerate(remembered)}
        self.loads.update({row["key"]: row.get("loads") or 0
                           for row in remembered})
        starts = {row["key"]: (row["base"], row["chars"]) for row in remembered
                  if row.get("base") and isinstance(row.get("chars"), int)}
        names.sort(key=lambda n: was.get(opening_key(n), len(was)))
        kept = self.store.read_pins()
        # Both fields: a row without a conv raised KeyError at startup.
        by_file = {row["file"]: row for row in kept
                   if isinstance(row, dict) and row.get("file") and row.get("conv")}
        openings, sizes, parked, spent = adopt_files(names, set(by_file),
                                                    store=self.store,
                                                    tuning=self.tuning,
                                                    deep=set(starts))
        with self.cv:
            self.openings, self.opening_bytes = openings, sizes
            self.starts = {key: starts[key] for key in openings if key in starts}
            for name in parked:
                row = by_file[name]
                self.pins[row["conv"]] = {
                    # Not a live name, so recall restores the copy first.
                    "backend": "(before the restart)",
                    "slot": None, "tokens": row.get("tokens", 0),
                    # When it last ran, not now: the sweep drops what has
                    # gone longest without a turn, and `now` for every copy
                    # hides exactly that.
                    "last": row.get("last") or self.store.mtime(name),
                    "inflight": False, "parking": False,
                    "turns": row.get("turns", 1), "parked": name,
                    "bytes": row.get("bytes", 0),
                    # Without it every copy reads as age zero.
                    "parked_at": row.get("parked_at") or self.store.mtime(name)}
            # The budget is spent here too, not only where a copy is written.
            # Lowering it otherwise did nothing until the next turn parked,
            # and on a quiet router that is never: 251 GiB of copies sat
            # under a 64 GiB budget with one conversation in a slot.
            spent += self._trim_copies()
            # After the trim, not `parked`, which counts what the last run
            # left rather than what this one is keeping: the line read
            # "131 conversation(s)" on a start that kept 19.
            keeping = sum(1 for p in self.pins.values() if p.get("parked"))
        for name in spent:
            remove(name)
        self.save_openings()      # trimmed, so write it
        if spent:
            # Or the map still vouches for files this start has deleted,
            # until whenever the next turn happens to park.
            self.save_pins()
        if openings or keeping or spent:
            kinds = [shelf_of(name) for name in openings.values()]
            print(f"[router] kept {kinds.count('base')} system prompt(s), "
                  f"{kinds.count('deep')} deeper opening(s) and {keeping} "
                  f"conversation(s), dropped {len(spent)} stale file(s)",
                  flush=True)

    def _sweep_order(self, keep=None):
        """The pinned copies in the order park_budget spends them: used most
        recently first, with `keep` (the copy just written) moved to the
        front, where the drop loop exempts it. Held under the lock."""
        held = sorted((c for c, p in self.pins.items() if p.get("parked")),
                      key=lambda c: last_used(self.pins[c]))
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
        doomed, total = set(), 0
        for name in held:
            record = self.pins[name]
            total += record.get("bytes") or 0
            if (total > self.tuning.park_budget and name != keep
                    and not record.get("parking") and name not in self.turns):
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
                record = self.pins[name]
                spent.append(record["parked"])
                record["parked"] = None
        return spent

    def note_file(self, did, name, be, slot, size=0):
        """Record one slot file written or read. Held under the lock."""
        self.recent.appendleft({"did": did, "name": name[:8], "at": time.time(),
                                "backend": be["name"], "slot": slot,
                                "bytes": size})

    def note_stage(self, conv, stage, backend=None, slot=None, kind=None,
                   stays=None):
        """Move a turn along its stages, for the flow dashboard. `stays` says
        the turn answers where it is read and never moves to a generator."""
        with self.cv:
            self.flow.note(conv, stage, backend, slot, kind)
            record = self.pins.get(conv) if conv else None
            if record is not None and stays is not None:
                record["stays"] = stays

    def begin_wait(self, conv, tokens, images=0, image_tokens_=0):
        """Count a request as waiting until end_wait. Returns its ticket."""
        with self.cv:
            self.wait_seq += 1
            self.waiters[self.wait_seq] = {"conv": conv, "tokens": tokens,
                                           "images": images,
                                           "image_tokens": image_tokens_,
                                           # Set by _note_wait while this
                                           # request is still waiting.
                                           "reason": None,
                                           "since": time.time()}
            self.waiting = len(self.waiters)
            return self.wait_seq

    def end_wait(self, ticket):
        """Stop counting a request as waiting. Returns why it waited, for the
        request record: the reason snapshotted while it was still in the
        queue, or None when it never had to wait."""
        with self.cv:
            waiter = self.waiters.pop(ticket, None)
            self.waiting = len(self.waiters)
            return (waiter or {}).get("reason")

    def _note_wait(self, ticket):
        """Snapshot why a waiter is about to wait, onto the waiter. Held under
        the lock: `_wait_reason` has to run while the waiter is still in the
        queue and before `_take` re-points the record at the backend that
        takes it. Classified any later, every served request reads `pinned`
        and `turn`/`big` are unreachable."""
        waiter = self.waiters.get(ticket) if ticket is not None else None
        if waiter is not None:
            waiter["reason"] = self._wait_reason(ticket, waiter)

    def claim_turn(self, conv, ticket, alive=None, kind=None):
        """Hold this conversation until finish_turn. One turn of it at a time.

        Returns True when the turn holds it. False means the client left and
        nothing is held. No deadline: a re-read costs more than any wait."""
        if not conv:
            return True
        began = None
        with self.cv:
            while conv in self.turns and self.turns[conv] != ticket:
                if alive is not None and not alive():
                    return False
                began = began or time.time()
                # Snapshot before the wait: this is a wait for the turn ahead.
                self._note_wait(ticket)
                self.cv.wait(1.0)
            self.turns[conv] = ticket
            # Noted here, not in begin_wait: a waiting turn must not move the
            # row of the turn ahead, which is keyed by conversation too.
            # `kind` rides along, or a queue of typed questions shows as
            # a queue of unlabelled rows until each one starts reading.
            self.flow.note(conv, "queued", kind=kind)
        if began is not None:
            print(f"[router] {short_key(conv)} waited "
                  f"{time.time() - began:.0f}s for the turn ahead of it",
                  flush=True)
        return True

    def finish_turn(self, conv, ticket):
        """Let the next turn of this conversation start. The ticket must
        match: a turn that gave up waiting never held it."""
        if not conv:
            return
        with self.cv:
            if self.turns.get(conv) == ticket:
                del self.turns[conv]
                self.cv.notify_all()

    def _wait_reason(self, ticket, w):
        """Why one waiter is waiting: `turn`, `pinned`, `big` or `prefill`, or
        None when there is no such waiter. Held under the lock."""
        if w is None:
            return None
        takers = [be for be in self.backends
                  if be["up"] and not be.get("draining") and prefills(be)]
        largest = max([be["n_ctx"] for be in takers], default=0)
        record = self.pins.get(w["conv"]) if w["conv"] else None
        pinned = record["backend"] if record else None
        held = self.turns.get(w["conv"]) if w["conv"] else None
        if held is not None and held != ticket:
            return "turn"
        if pinned and any(be["name"] == pinned and be["up"]
                          and prefills(be) for be in self.backends):
            return "pinned"
        if w["tokens"] > largest:
            return "big"
        return "prefill"

    def _waiting_detail(self, now):
        """Each waiter, and what it waits for. Held under the lock. A pin is
        named only when acquire would wait for it: a pin to a generator is
        dropped at once."""
        rows = []
        for ticket, w in self.waiters.items():
            waiting_on = self._wait_reason(ticket, w)
            record = self.pins.get(w["conv"]) if w["conv"] else None
            pinned = record["backend"] if record else None
            rows.append({"conv": short_key(w["conv"]), "since": w["since"],
                         "waited": round(now - w["since"], 1),
                         "tokens": w["tokens"], "waiting_on": waiting_on,
                         "images": w.get("images", 0),
                         "image_tokens": w.get("image_tokens", 0),
                         "backend": pinned if waiting_on == "pinned" else None})
        rows.sort(key=lambda r: r["since"])
        return rows

    def note_request(self, conv, be, path, took, waited, started, tokens,
                     read_prompt_n=None, read_cache_n=None,
                     images=0, image_tokens_=0, **extra):
        """Record one finished request for the dashboard. `tokens` has the
        reply room taken off. The two read counts come from the reply's
        `timings`, None for a turn that never read. `extra` is the decomposed
        request event's own fields, carried through so the dashboard and the
        log say the same thing.

        The names differ by reader: the dashboard row shows them as `read`
        and `reused`, the event keeps the reply's own `read_prompt_n` and
        `read_cache_n` (see turn.run)."""
        with self.cv:
            row = {"conv": short_key(conv), "backend": be["name"], "path": path,
                   "took": round(took, 1), "waited": round(waited, 1),
                   "started": started, "tokens": tokens,
                   "read": read_prompt_n, "reused": read_cache_n,
                   "images": images, "image_tokens": image_tokens_,
                   "at": time.time()}
            row.update({k: v for k, v in extra.items() if v is not None})
            self.recent_requests.appendleft(row)

    def _read_mounts(self, now):
        """Free space on the disks the slot files land on, refreshed every
        mount_poll."""
        if now - self.mounts_at < self.tuning.mount_poll:
            return self.mounts
        rows = self.store.disks()
        self.mounts, self.mounts_at = rows, now
        return rows

    def reset_rates(self, counters=None):
        """Start the averages again from now."""
        with self.cv:
            self.rates_from = {}
            for be in self.backends:
                if counters is True:
                    self.rates_from[be["name"]] = dict(be.get("counters") or {})
                elif counters is not None:
                    self.rates_from[be["name"]] = dict(counters)
            self.rates_since = time.time()
        return self.rates_since

    def since_reset(self, be, counters):
        """The counters as they read since the last reset.

        A counter that went backwards means a restart, so it is taken as it
        stands. GAUGES are left alone: subtracting n_tokens_max read 0, and
        n_busy_slots_per_decode went from 2.40 to 0.01, 320-fold off."""
        # `is None`: a backend down at the reset has an empty baseline.
        was = self.rates_from.get(be["name"])
        if was is None:
            return counters
        out = {}
        for name, now in counters.items():
            if name in self.GAUGES:
                out[name] = now
                continue
            before = was.get(name, 0)
            out[name] = now - before if now >= before else now
        return out

    def read_settings(self, be):
        """A backend's startup settings, from its log. Read again when the
        inode changes: restart-backend.sh moves the old log aside, and the
        size alone misses a restart whose new log passes the old offset."""
        path = self.store.log(be["name"])
        try:
            stat = path.stat()
            size, ino = stat.st_size, stat.st_ino
        except OSError:
            return be.get("config") or {}
        if (be.get("config") and ino == be.get("config_ino")
                and size >= be.get("config_at", 0)):
            return be["config"]
        head = []
        try:
            with open(path, errors="replace") as handle:
                for _ in range(1500):   # loading prints hundreds of lines
                    head.append(next(handle))
        except (OSError, StopIteration):
            pass
        be["config"] = read_config(head)
        be["vision"] = read_vision(head)
        be["config_at"] = size
        be["config_ino"] = ino
        return be["config"]

    def vision(self):
        """Every vision encoder's geometry the fleet printed, one per distinct
        mmproj, or the shipped one when none has. A mixed fleet sizes an image
        by the dearest of them; naming only the first charged it by the wrong
        one. Read each time, so a restart onto a different mmproj is picked
        up."""
        said = []
        for be in self.backends:
            self.read_settings(be)
            vision = be.get("vision")
            if vision and vision not in said:
                said.append(vision)
        return said or [VISION]

    def _read_metrics(self, be):
        """Read the counters llama-server keeps, for the dashboard."""
        text = self.link.metrics(be)
        if text is None:
            return
        value = counters(text)
        be["counters"] = dict(value)      # raw, so a reset can mark this point
        be["stats"] = stats(self.since_reset(be, value), accepted_positions(text),
                            value)

    def _read_slots(self, be, raw=None):
        """Per-slot state, so a 3-slot backend is not a single average. `raw`
        is what /slots answered, for tests."""
        if raw is None:
            raw = self.link.slots(be)
            if raw is None:
                return
        be["slot_prev"], detail = slot_state(
            raw, be.get("slot_prev") or {}, self.tuning.rate_window, time.time())
        be["slots_detail"] = detail
        # The sum of the slots, not /metrics' lifetime average. Only the slots
        # doing that work now: a slot keeps the rate of its last turn.
        stat = be.setdefault("stats", {})
        stat["pp_live"] = round(sum(d["pp_rate"] or 0 for d in detail
                                    if d["phase"] == "reading"), 1)
        stat["tg_live"] = round(sum(d["tg_rate"] or 0 for d in detail
                                    if d["phase"] == "generating"), 1)

    def _watch(self):
        """Check each backend. Read its slot count, context size and
        counters."""
        while True:
            for be in self.backends:
                self._poll(be)
            self.first_poll.set()
            now = time.time()
            try:
                self.machine.sample(now)
            except Exception as err:          # never stop the poll for load
                print(f"[router] machine sample failed: {err}", flush=True)
            with self.cv:
                self.history.push(self.backends, now)
                self.history.push_load(self.machine.gauges(self.backends))
            self._sample(now)
            time.sleep(self.tuning.poll)

    def _poll(self, be):
        """Check one backend, and put it in or out of service."""
        with self.polling:
            self._poll_once(be)

    def _poll_once(self, be):
        try:
            props = self.link.props(be)
            if props is None:
                # Down, or too slow to answer. Same verdict either way,
                # and the except below is where that verdict is made.
                raise OSError("no answer from /props")
            be["slots"] = int(props.get("total_slots") or 1)
            be["n_ctx"] = int(props["default_generation_settings"]["n_ctx"])
            be["model"] = props.get("model_alias") or ""
            self._check_model(be)
            self._read_metrics(be)
            self._read_slots(be)
            up = True
        except Exception:
            up = False
        # The log is read even while the backend is down: that is
        # where a crash says why, and the poll where it went down is
        # the only one that sees the line.
        self._read_cache(be)
        # Two misses before down: a loaded box can miss a 3 second
        # deadline once, and down re-pins every waiting conversation.
        # A backend of another model is out at once: one turn sent there
        # offers it this model's copies.
        if up:
            be["misses"] = 0
        else:
            be["misses"] = be.get("misses", 0) + 1
            up = be["up"] and be["misses"] < 2 and not be.get("wrong_model")
        came_back = up and not be["up"] and be.get("seen")
        if up != be["up"]:
            if up:
                # The build and the settings are printed once, and
                # read here: the one line that says which code this
                # instance runs.
                self._note_up(be)
                print(f"[router] {be['name']} is up: "
                      f"{be['slots']} slots, {be['n_ctx']} ctx each", flush=True)
            else:
                self._note_down(be)
                print(f"[router] {be['name']} is down"
                      + (f": {be['down_reason']}" if be["down_reason"]
                         else ""), flush=True)
        elif not up:
            # Already down. A later error line replaces why it is.
            self._note_down_reason(be)
        with self.cv:
            be["up"] = up
            if up:
                be["seen"] = True
                # A backend that came back has empty slots. Without
                # this recall refused and the turn read its whole
                # prompt with a good copy on disk.
                if came_back:
                    self.forget_slots(be["name"])
                self.cv.notify_all()

    def _check_model(self, be):
        """Raise when the backend serves another model than this pool's. The
        reason is kept, and said once when it first shows."""
        wrong = (f"serves {be['model'] or 'no named model'}, not {self.model}"
                 if self.model and be["model"] != self.model else None)
        if wrong and wrong != be.get("wrong_model"):
            print(f"[router] {be['name']} {wrong}: out of service", flush=True)
        be["wrong_model"] = wrong
        if wrong:
            raise OSError(wrong)

    @staticmethod
    def _charge_empty():
        return {"read": 0.0, "gen": 0.0, "stalled": 0.0}

    def _sample(self, now):
        """Charge one poll's slot-seconds, and every sample_every polls write
        the `sample` event. The 10-minute History drops what this keeps: it is
        the series a slow question is answered from.

        Slot-seconds follow History's rule: between two polls a slot stays in
        the phase the earlier poll saw, so a phase boundary is charged to the
        phase that opened the interval, not the one that closed it. The
        earlier poll's phases are kept in `sample_slots`, as History keeps
        them in its own `state`."""
        self.poll_count += 1
        dt = now - (self.sample_at or now)
        self.sample_at = now
        with self.cv:
            for be in self.backends:
                name = be["name"]
                charge = self.sample_charge.setdefault(name, self._charge_empty())
                for phase, rate in self.sample_slots.get(name) or ():
                    if phase == "reading":
                        charge["read"] += dt
                    elif phase == "generating":
                        stalled = (rate is not None
                                   and rate < self.tuning.stall_rate)
                        charge["stalled" if stalled else "gen"] += dt
                # Counters are cumulative, so the sample carries the rise
                # since the last one. A counter that went backwards is a
                # restart, taken as it stands, as since_reset takes it.
                now_counters = be.get("counters") or {}
                was = self.sample_counters.get(name)
                if was is not None:
                    delta = self.sample_delta.setdefault(name, {})
                    for key, value in now_counters.items():
                        grew = (value - was.get(key, 0) if value >= was.get(key, 0)
                                else value)
                        delta[key] = delta.get(key, 0) + grew
                self.sample_counters[name] = dict(now_counters)
            # The phase this poll saw, for the interval that follows it.
            self.sample_slots = {
                be["name"]: [(s.get("phase"), s.get("tg_rate"))
                             for s in be.get("slots_detail") or []]
                for be in self.backends if be.get("up")}
        if self.poll_count % self.tuning.sample_every:
            return
        counters = {name: dict(delta) for name, delta in self.sample_delta.items()}
        charges = {}
        for be in self.backends:
            name = be["name"]
            charges[name] = {k: round(v, 1)
                             for k, v in self.sample_charge[name].items()}
            self.sample_charge[name] = self._charge_empty()
        self.sample_delta = {}
        # model, seconds and up first: the models view reads them from the
        # head of the row (store/stats.py) and parses nothing else.
        self.events.write(
            "sample", model=self.model,
            seconds=round(now - (self.sample_since or now), 1),
            up=sum(1 for be in self.backends if be.get("up")),
            machine=self.machine.gauges(self.backends),
            counters=counters,
            cache={be["name"]: dict(be.get("cache") or {})
                   for be in self.backends},
            disk=self.store.disks(),
            slot_seconds=charges)
        self.sample_since = now

    def _read_cache(self, be):
        """Total the prompt cache events this backend has logged."""
        watch = self.cache_watch[be["name"]]
        before = watch.stats["evictions"]
        watch.poll()
        be["cache"] = dict(watch.stats)
        if watch.stats["evictions"] > before:
            print(f"[router] {be['name']} prompt cache: "
                  f"{watch.stats['evictions']} evictions, "
                  f"{watch.stats['evicted_mib']:.0f} MiB dropped, "
                  f"holding {watch.stats['prompts']} prompts "
                  f"in {watch.stats['used_mib']:.0f} of "
                  f"{watch.stats['limit_mib']:.0f} MiB", flush=True)

    def _note_up(self, be):
        """One `up` event: the code and settings this instance came back
        with, read from its log. The build is the one line that says which
        code is running, and the poll is where the log has just been read."""
        config = self.read_settings(be)
        be["down_reason"] = None
        self.events.write("up", backend=be["name"], build=config.get("build"),
                          config=config, ctx=be["n_ctx"], node=be.get("node"))

    @staticmethod
    def _why_down(be):
        """Why a backend is out: the model it serves when that is not this
        pool's, or else the last error its log showed."""
        return be.get("wrong_model") or (be.get("cache") or {}).get("last_error")

    def _note_down(self, be):
        """Remember why a backend went down, from the last error its log
        showed, and write one `down` event for the outage. Downtime is
        otherwise invisible except by inference from the next `up`."""
        reason = self._why_down(be)
        be["down_reason"] = reason
        be["down_since"] = time.time()
        self.events.write("down", backend=be["name"], node=be.get("node"),
                          reason=reason, since=be["down_since"])

    def _note_down_reason(self, be):
        """A later error line during an outage is why it is down now. The
        poll reads the log while the backend is down, so this is where a
        `CUDA error` or `failed to allocate` that arrives after the
        transition replaces the reason on record. Held by the caller."""
        reason = self._why_down(be)
        if reason and reason != be.get("down_reason"):
            be["down_reason"] = reason

    def pick_slot(self, be, conv):
        """The slot this read should use on this backend. The router chooses:
        a reply names its slot only on some paths. A conversation holding a
        slot here keeps it. Otherwise one no other request was handed: the
        poll is two seconds old, so requests arriving together would all be
        told the same slot."""
        with self.cv:
            record = self.pins.get(conv) if conv else None
            if (record and record["backend"] == be["name"]
                    and record["slot"] is not None
                    # Not while a save is reading it, even though the cache in
                    # it is this conversation's own: the read would write into
                    # the slot the copy is being taken from. ensure_parked can
                    # have started one between this turn's release and now.
                    # Nor while a carried turn is about to restore over it.
                    and record["slot"] not in be["saving"]
                    and record["slot"] not in be["handed"]):
                return record["slot"]
            taken = self._turn_slots(be, skip=conv)
            detail = be.get("slots_detail") or []
            ids = [s["id"] for s in detail] or list(
                range(max(1, be.get("slots", 1))))
            working = {s["id"] for s in detail if s.get("busy")}
            taken.update(be["saving"])
            taken.update(be["handed"])
            # Free by both accounts first. Then merely not handed out: the
            # poll is the older of the two.
            # None rather than ids[0]: a slot a save is still reading must
            # not be handed out, or the copy lands under the wrong
            # conversation's name. acquire treats the backend as full.
            return next((i for i in ids if i not in taken and i not in working),
                        next((i for i in ids if i not in taken), None))

    def _reading_rank(self, be):
        """Order backends for a prompt that must be read somewhere. A socket
        already reading comes last: two reads on one socket roughly halve
        each other. A generating slot competes for nothing a read needs."""
        def reads(backend):
            return sum(1 for slot in (backend.get("slots_detail") or [])
                       if slot.get("phase") == "reading")

        node = be.get("node")
        on_node = sum(reads(other) for other in self.backends
                      if other.get("node") == node)
        # Within a node a quiet instance beats a second slot on a busy one:
        # llama.cpp lets the first reading slot take the whole batch. Then
        # the faster reader, as measured. One not measured yet goes first,
        # or it never is. Between equals the better generator, so the turn
        # needs no move.
        rate = self._read_rate(be)
        return (on_node, reads(be), -(math.inf if rate is None else rate),
                be["pref"], be["busy"])

    @staticmethod
    def _read_rate(be):
        """Prompt tokens a second over the backend's life, or None."""
        return read_rate(be.get("counters") or {})

    def _turn_slots(self, be, skip=None):
        """The slots on this backend a turn owns. Held under the lock. `skip`
        leaves out one conversation's own, for a caller asking what is left
        for it."""
        held = {p.get("using") for name, p in self.pins.items()
                if name != skip and p.get("inflight")
                and p.get("backend") == be["name"]}
        held.discard(None)
        return held

    def _usable(self, be, tokens):
        """True if this backend is up, has a free slot, and is big enough.

        A slot a copy is being read out of counts as busy, because `busy` does
        not: the turn that filled it has its reply and has been released. Only
        the copies no turn is already counted for, or a turn saving over its
        own slot would fill two places at once."""
        copying = 0
        if be["saving"]:           # no copy, so nothing to count: no walk
            owned = self._turn_slots(be)
            copying = sum(1 for slot in be["saving"] if slot not in owned)
        return (be["up"] and not be.get("draining")
                and be["busy"] + copying < be["slots"]
                and tokens <= be["n_ctx"])

    def drain(self, name, deadline=None):
        """Take a backend out of service so it can be restarted. Requests wait
        in acquire rather than fail. The caches in its slots are copied out."""
        deadline = self.tuning.drain_deadline if deadline is None else deadline
        be = next((b for b in self.backends if b["name"] == name), None)
        if be is None:
            return None
        with self.cv:
            be["draining"] = True
            self.cv.notify_all()      # waiters can pick the other backend now

        # Killing running work throws away a read of up to twenty minutes.
        stop = time.time() + deadline
        while True:
            with self.cv:
                quiet = be["busy"] <= 0
                if quiet or time.time() > stop:
                    break
                self.cv.wait(0.2)

        parked = self.park_all(only=name) if quiet else 0
        # A save that timed out or was refused leaves a cache only in a slot.
        # The caller must know, or restart-backend.sh kills it anyway. One
        # park_all skips as not worth a copy is not left: nobody kept it.
        with self.cv:
            left = sum(1 for p in self.pins.values()
                       if p["backend"] == name and p["slot"] is not None
                       and not p["inflight"] and not p.get("parking")
                       and not copy_is_current(p)
                       and worth_keeping(p, self.tuning))
        print(f"[router] {name} is drained: "
              f"{'quiet' if quiet else 'still busy'}, {parked} cache(s) parked"
              + (f", {left} still only in a slot" if left else ""), flush=True)
        return {"backend": name, "quiet": quiet, "parked": parked, "left": left}

    def resume(self, name):
        """Put a backend back in service. It is polled first: a restart
        resumes once the backend answers, and the last poll may still say
        down. Down and not draining, every turn waiting for it fails."""
        be = next((b for b in self.backends if b["name"] == name), None)
        if be is None:
            return False
        self._poll(be)
        with self.cv:
            be["draining"] = False
            self.cv.notify_all()
        print(f"[router] {name} is back in service", flush=True)
        return True

    def largest(self, path=None):
        """The largest prompt of this path that can be served: one an up
        prefiller reads and a generator of the path holds. A generator that
        is down counts at its last ctx, because a turn waits for it. So does
        a draining prefiller: a drain is a restart, and it comes back."""
        read = max([be["n_ctx"] for be in self.backends
                    if (be["up"] or be.get("draining")) and prefills(be, path)],
                   default=0)
        made = max([be["n_ctx"] for be in self.backends
                    if generates(be, path)], default=0)
        return min(read, made)

    def acquire(self, conv, tokens, alive=None, path=None, ticket=None):
        """Take a slot on the backend holding this conversation. Answers
        (backend, slot), or None.

        A busy box is a queue, not a refusal, so the wait has no deadline. It
        ends when a slot frees, when no backend can serve the request, or when
        `alive` says the client left. A pin holds for pin_patience.

        `ticket` is this request's wait ticket: the reason it waited is
        snapshotted before each wait, while `_wait_reason` still reads the
        queue and the un-re-pointed record (see `_note_wait`)."""
        patience = time.time() + self.tuning.pin_patience
        spill = False              # set once the pin is given up on
        kept = set()               # free backends held back for generating
        got, lines = None, ()

        while True:
            with self.cv:
                # Read the pin under the lock. Another thread may evict it.
                record = None if spill else self.pins.get(conv)
                pinned = record["backend"] if record else None
                target = next((b for b in self.backends if b["name"] == pinned), None)

                if target:
                    if prefills(target, path) and self._usable(target, tokens):
                        if self._owed(target, conv, tokens, path):
                            kept.add(target["name"])
                        else:
                            got = self._take(target, conv, tokens)
                            if got:
                                lines = self._said_kept(conv, kept, got)
                                break
                    # A fifth of turns re-read everything: prefillers only.
                    if (not target["up"] or tokens > target["n_ctx"]
                            or not prefills(target, path)):
                        spill = True          # it can never take this request
                        target = None
                else:
                    spill = spill or pinned is not None   # gone backend

                if not target:
                    free = [b for b in self.backends
                            if self._reads_for(b, conv, path)
                            and self._usable(b, tokens)]
                    owed = {b["name"] for b in free
                            if self._owed(b, conv, tokens, path)}
                    kept |= owed
                    for be in sorted(free, key=self._reading_rank):
                        if be["name"] in owed:
                            continue
                        got = self._take(be, conv, tokens)
                        if got:
                            lines = self._said_kept(conv, kept, got)
                            break
                    if got:
                        break

                # Nothing that could serve this is up, or draining to come
                # back after a restart. Waiting cannot help.
                served_by = target is not None or any(
                    (b["up"] or b.get("draining")) and self._reads_for(b, conv, path)
                    for b in self.backends)
                if not served_by:
                    return None
                if alive is not None and not alive():
                    return None

                # A pin is worth a short wait, not an idle backend.
                if target and time.time() > patience:
                    spill = True

                # Snapshot the reason before the wait. Once a slot is taken,
                # the record points at the taker and every reason reads pinned.
                self._note_wait(ticket)
                self.cv.wait(1.0)

        # Printed with the lock let go: the condition is the one every turn's
        # claim, acquire and release waits on.
        for line in lines:
            print(line, flush=True)
        return got

    @staticmethod
    def _reads_for(be, conv, path=None):
        """May this turn be read on `be`. A turn with no conversation has no
        pin, so no slot to carry: it is read only where it may generate."""
        return prefills(be, path) and (bool(conv) or generates(be, path))

    def needs_carry_key(self, path=None):
        """True when no backend may both read and answer this path. A turn
        with no conversation then needs a key of its own to be carried, or
        it has nowhere to be read."""
        return not any(self._reads_for(be, None, path) for be in self.backends)

    def forget(self, conv):
        """Drop what the router holds for a conversation it keeps nothing of:
        its record, and the copy that carried it."""
        with self.cv:
            record = self.pins.pop(conv, None)
        if record and record.get("parked"):
            self.store.drop(record["parked"])
            self.save_pins()

    def _owed(self, be, conv, tokens, path=None):
        """True when reading this turn here would keep another turn from
        generating here. Held under the lock.

        A read cannot be stopped once it starts, and while it runs the
        backend generates for nobody. So a backend that turns move to takes
        a read only when the read should end before the first of them needs
        it: no turn waits to generate here, no turn whose cache is in a slot
        here waits to come back, and the read ends before every read in
        flight whose turn moves here, at the rates each reader has shown. A
        read onto the conversation's own cache in a slot here is held only
        for a turn in the generate queue, which a read must never pass: read
        anywhere else, it costs a copy out and a carry back."""
        if not generates(be, path):
            return False
        if self.generate_waits[be["name"]]:
            return True
        record = self.pins.get(conv) if conv else None
        if self._holds_here(record, be):
            return False
        for w in self.waiters.values():
            other = self.pins.get(w["conv"]) if w["conv"] != conv else None
            # A waiter that cannot fit on `be` must spill elsewhere, so it
            # holds nothing here. Left in, it kept the generator idle for a
            # turn that would never run on it.
            if (self._holds_here(other, be) and not other.get("inflight")
                    and w["tokens"] <= be["n_ctx"]):
                return True
        # Only what is measured holds a read back. A guess either way could
        # hold it for as long as the other read runs, and one read measures.
        rate = self._read_rate(be)
        if not rate:
            return False
        soonest = None
        names = {b["name"]: b for b in self.backends}
        for name, other in self.pins.items():
            reader = names.get(other.get("backend"))
            if (name == conv or not other.get("inflight") or other.get("stays")
                    or reader is None
                    or reader is be or not self._read_rate(reader)
                    or all(peer is not be
                           for peer in self._generators(0, reader, path))):
                continue
            left = self._read_left(reader, other)
            if left is None:
                continue                  # it generates where it was read
            ends = left / self._read_rate(reader)
            soonest = ends if soonest is None else min(soonest, ends)
        if soonest is None:
            return False
        return self._left_to_read(record, be, tokens) / rate > soonest

    @staticmethod
    def _holds_here(record, be):
        """True when this conversation's cache is in a slot on `be`."""
        return (bool(record) and record.get("backend") == be["name"]
                and record.get("slot") is not None)

    def _left_to_read(self, record, be, tokens):
        """About how many tokens a turn of this size reads on `be`: what came
        after its cache, when its cache is here or on disk, else all of it."""
        if record and (record.get("parked") or self._holds_here(record, be)):
            return max(0, tokens - (record.get("tokens") or 0))
        return tokens

    @staticmethod
    def _read_left(reader, record):
        """What a turn in flight on `reader` still has to read, or None when
        it is generating there. The slot's own count once a poll shows it
        reading, the turn's estimate before that."""
        slot = next((s for s in reader.get("slots_detail") or []
                     if s.get("id") == record.get("using")), None)
        phase = slot.get("phase") if slot else None
        if phase == "generating":
            return None
        if phase == "reading":
            return slot.get("prompt") or 0
        return record.get("to_read", record.get("tokens") or 0)

    def _said_kept(self, conv, kept, got):
        """Note which free backends this turn was kept off, once it has a
        reader. Returns the lines to print once the lock is let go, so a
        print cannot stall a turn on the condition every turn waits on."""
        kept.discard(got[0]["name"])
        said = []
        for name in sorted(kept):
            self.events.write("keep", conv=short_key(conv) if conv else None,
                              backend=name, reader=got[0]["name"])
            said.append(
                f"[router] {short_key(conv) if conv else 'a turn'} reads on "
                f"{got[0]['name']}: {name} is kept free to generate")
        return said

    def _take(self, be, conv, tokens=0):
        """Claim a backend and a slot on it. Answers (backend, slot), or
        None when every slot here is held: one another turn was handed, or one
        a copy is being read out of. Both are claimed under one hold of the
        lock, because asked as two questions a copy could start on the last
        free slot between them, and the turn was refused where a busy box
        should queue."""
        slot = self.pick_slot(be, conv)
        if slot is None:
            return None
        be["busy"] += 1
        be["served"] += 1
        if conv:
            # Updated in place. A fresh record dropped `opening` and
            # `parked_at`, which other paths write.
            record = self.pins.get(conv)
            if record is None:
                # Named here because several readers index them directly.
                record = self.pins[conv] = {"parked": None, "bytes": 0,
                                            "parking": False}
            # Before the record moves: what it holds says how much is new.
            record["to_read"] = self._left_to_read(record, be, tokens)
            record.update(
                backend=be["name"],
                # A slot id only means something on its own backend.
                slot=record.get("slot") if record.get("backend") == be["name"] else None,
                tokens=tokens,
                last=time.time(),
                inflight=True,
                # `_turn_slots` is built from `using`. Set here and not in
                # pick_slot, where a first turn has no record yet, so the
                # next turn was handed the slot this one reads in.
                using=slot,
                turns=record.get("turns", 0) + 1)
            self.pins.move_to_end(conv)
            while len(self.pins) > self.tuning.max_pins:
                # Least recently used first, but never a record a save is
                # reading or a turn is still on: evicting one drops its copy
                # from the map and its `using` from _turn_slots, and its slot
                # can be handed out mid-read. A turn waiting for a generator
                # holds no slot and no `inflight`, but keeps its claim until
                # it finishes; its parked copy is the reply it will carry, so
                # evicting the record would delete it and fail the carry.
                victim = next((name for name, p in self.pins.items()
                               if not p.get("inflight") and not p.get("parking")
                               and name not in self.turns),
                              None)
                if victim is None:
                    break
                dropped = self.pins.pop(victim)
                if dropped.get("parked"):
                    self.store.drop(dropped["parked"])   # its copy is orphaned
        return be, slot

    def release(self, be, conv=None):
        """Give the backend back. The copy on disk stays: it is behind the
        slot but still a prefix, and the next save overwrites it under the
        same name."""
        with self.cv:
            be["busy"] -= 1
            record = self.pins.get(conv) if conv else None
            if record:
                record["inflight"] = False
                record["last"] = time.time()
            self.cv.notify_all()

    def lost_every_slot(self):
        """Every backend of this pool restarted or stopped, so no slot holds
        a cache. See forget_slots."""
        with self.cv:
            for be in self.backends:
                self.forget_slots(be["name"])

    def wait_up(self, timeout):
        """Wait until every backend of this pool is up. False when the
        timeout comes first. A backend that is down is polled first: a swap
        waits here once the new backend answers, and the next poll can be
        seconds away."""
        for be in self.backends:
            if not be["up"]:
                self._poll(be)
        with self.cv:
            return self.cv.wait_for(
                lambda: all(be["up"] for be in self.backends), timeout=timeout)

    def forget_slots(self, name):
        """Forget which slot on this backend held what. Held under the lock.
        A restarted backend loses every slot. The pins stay: the copies on
        disk are still good. A conversation mid-turn is left alone, because
        its own thread owns that slot.

        The generation moves with the restart. A queued save's record keeps
        its claim across the restart (it is `parking`, skipped below), so the
        claim alone would let it write whatever the fresh backend now holds in
        that slot. `_save_park` compares the generation the job captured."""
        for be in self.backends:
            if be["name"] == name:
                be["generation"] += 1
                be["refused_at"] = None
        for record in self.pins.values():
            if (record.get("backend") == name
                    and not record.get("inflight")
                    and not record.get("parking")):
                record["slot"] = None
                record.pop("using", None)
        for key in [k for k in self.holds if k[0] == name]:
            del self.holds[key]
            self.holds_depth.pop(key, None)

    def take_slot(self, be, slot, conv):
        """This conversation's cache goes into this slot, so no other is in
        it any more. ensure_parked has copied whatever was worth a copy. A
        claim left standing was saved again before every later turn on the
        backend, with this conversation's cache under the other's name."""
        with self.cv:
            self._end_claims(be, slot, conv)

    def _end_claims(self, be, slot, conv):
        """take_slot, held under the lock."""
        for name, record in self.pins.items():
            if (name != conv and record.get("backend") == be["name"]
                    and record.get("slot") == slot):
                record["slot"] = None

    def holds_slot(self, conv):
        """True when the router knows which slot holds this conversation."""
        with self.cv:
            record = self.pins.get(conv)
            return bool(record) and record["slot"] is not None

    def pin_slot(self, conv):
        """The slot this conversation's cache is in now, or None. Held under
        the lock: hand_off moves it between a read and the reply."""
        with self.cv:
            record = self.pins.get(conv) if conv else None
            return record.get("slot") if record else None

    def readers_on_node(self, node):
        """Slots reading a prompt on this node now, for the request record:
        a read is what makes a generator crawl, and it is already too late
        once the reply is out."""
        with self.cv:
            return sum(1 for be in self.backends if be.get("node") == node
                       for slot in (be.get("slots_detail") or [])
                       if slot.get("phase") == "reading")

    def note_slot(self, conv, slot):
        """Record which slot served this conversation, for the save."""
        with self.cv:
            record = self.pins.get(conv) if conv else None
            if record:
                record["slot"] = slot

    def _free_generator_slots(self, be):
        """The slots on this generator a carried turn can take now, lowest
        first, no more than `busy` leaves room for. Held under the lock.

        The same three accounts pick_slot reads, for the generate side: a slot
        another turn was handed, a slot a copy is being read out of, and the
        poll. The poll alone is two seconds old, so two turns carried inside
        one window were told the same slot and the second restore landed on
        the first turn's cache. `handed` is the fourth: a slot this router
        gave a carry whose restore has not landed yet."""
        room = be["slots"] - be["busy"]
        if room <= 0:
            return []
        taken = self._turn_slots(be) | set(be["saving"]) | be["handed"]
        detail = be.get("slots_detail") or []
        ids = ([slot["id"] for slot in detail if not slot["busy"]] if detail
               else range(be["slots"]))      # nothing reported yet
        return [slot for slot in ids if slot not in taken][:room]

    def ensure_parked(self, be, skip_conv, remove=None):
        """Copy every cache on this backend to disk before a request lands. A
        save reads a slot, so it only works while the cache is still in one.
        Each conversation is tried once, or a save that does not stick loops
        forever."""
        remove = remove or self.store.drop
        tried = set()
        while True:
            with self.cv:
                at_risk = [(conv, p) for conv, p in self.pins.items()
                           if p["backend"] == be["name"]
                           and conv != skip_conv
                           and conv not in tried
                           and not p["inflight"]
                           and not p.get("parking")
                           and p["slot"] is not None
                           and not copy_is_current(p)
                           and worth_keeping(p, self.tuning)]
                if not at_risk:
                    return
                conv, record = min(at_risk, key=lambda item: item[1]["last"])
                record["parking"] = True       # hold it still while it copies
                slot = record["slot"]
                tried.add(conv)

            self._save_park(conv, be, slot, remove)

    def _save_park(self, conv, be, slot, remove=None, timeout=None,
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
        remove = remove or self.store.drop
        stale = False
        with self.cv:
            record = self.pins.get(conv)
            if claim and (record is None or record.get("inflight")
                          or record.get("backend") != be["name"]
                          or record.get("slot") != slot
                          or generation != be["generation"]):
                stale = True
                if record:
                    # The job is skipped, so give back the claim park_later
                    # took; the finally below never runs.
                    record["parking"] = False
                self.cv.notify_all()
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
            with self.cv:
                if be["saving"][slot] <= 1:
                    del be["saving"][slot]     # the last writer lets it go
                else:
                    be["saving"][slot] -= 1
                record = self.pins.get(conv)
                if record:
                    # Whatever happened, and whatever turn the record is on
                    # now. Every path that starts a copy refuses one already
                    # running, so the writer here is the one that set this.
                    # Left behind, it refuses every later copy of this
                    # conversation for the life of the process.
                    record["parking"] = False
                self.cv.notify_all()

    def _park(self, conv, be, slot, remove, timeout, settle):
        """The save itself. _save_park owns the claim on the slot."""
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
        with self.cv:
            record = self.pins.get(conv)
            turn = record.get("turns") if record else None
        try:
            answer = self.link.save(be, slot, name, timeout) or {}
            # Ask the disk. Without
            # patches/slot-state-carries-checkpoints.patch the backend
            # reports the state without the checkpoint trailer: a 107 MB
            # file came back as 49 MB. Its figure is the fallback for a
            # stub. tests/live/test_llama_beliefs.py asserts the two agree.
            written = self.store.size(name) or (answer.get("n_written") or 0)
            kept = written >= self.tuning.park_floor
            if not kept:
                lost = True
                print(f"[router] {short} was gone from {be['name']} slot {slot}, "
                      f"nothing to park", flush=True)
                remove(name)
        except Exception as err:
            refused = True
            print(f"[router] {short} park failed on {be['name']}: {err}", flush=True)

        with self.cv:
            record = self.pins.get(conv)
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
                    self.note_file("parked", conv, be, slot, written)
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
            self.cv.notify_all()
        for gone in spent:
            remove(gone)
        # The map vouches for these files on the next run. Written from the
        # signal handler only, a crash or an OOM kill threw away every copy
        # this run made. A park is rare: 952 in three days.
        if kept or spent:
            self.save_pins()
        if kept and settle:
            self.store.settle(name)
        self.events.write("park", conv=short, backend=be["name"], slot=slot,
                     ok=bool(kept), bytes=written if kept else 0,
                     secs=round(time.time() - began, 2))
        if kept:
            print(f"[router] parked {short} from {be['name']} slot {slot}", flush=True)
        return kept

    def recall(self, conv, be, slot, remove=None):
        """Put a parked cache back on the backend about to serve it. Returns
        True when the cache is now on that backend."""
        remove = remove or self.store.drop
        with self.cv:
            record = self.pins.get(conv)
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
            self.link.restore(be, target_slot, name)
        except Exception as err:
            print(f"[router] {short_key(conv)} recall failed on {be['name']}: {err}",
                  flush=True)
            self.events.write("recall", conv=short_key(conv), backend=be["name"],
                         slot=target_slot, ok=False, error=str(err)[:120],
                         secs=round(time.time() - began, 2))
            if isinstance(err, Rejected):
                self._forget_park(conv, name, remove)
            return False

        with self.cv:
            record = self.pins.get(conv)
            if record:
                record["backend"] = be["name"]
                record["slot"] = target_slot
            note_bytes = record.get("bytes", 0) if record else 0
            self.note_file("recalled", conv, be, target_slot, note_bytes)
        self.store.settle(name)
        self.events.write("recall", conv=short_key(conv), backend=be["name"],
                     slot=target_slot, ok=True, bytes=note_bytes,
                     secs=round(time.time() - began, 2))
        print(f"[router] recalled {short_key(conv)} onto {be['name']} slot {target_slot}",
              flush=True)
        return True

    def _forget_park(self, conv, name, remove):
        """The backend refused the copy, so no backend will load it. Without
        it the turn can load a shared opening."""
        with self.cv:
            record = self.pins.get(conv)
            if not record or record.get("parked") != name:
                return            # parked again since
            record["parked"] = None
            record["bytes"] = 0
        remove(name)
        self.save_pins()
        print(f"[router] {short_key(conv)} forgot its copy: the backend "
              f"refused the file", flush=True)

    def warm_prefix(self, conv, cuts, messages, system, tools, be, slot,
                    path, alive=None, template=None):
        """Load the opening this request shares into a slot on this backend,
        or read and save the one nobody has yet. Returns True when an
        opening was loaded."""
        with self.cv:
            record = self.pins.get(conv)
            if record and (record.get("parked") or record["slot"] is not None):
                return False       # its own cache is better
            saved = self.openings
            stored = deepest_shared(cuts, saved) if cuts else None

            # The first cut is a system prompt by construction. A short one
            # is no cut, and then there is no base.
            base = cuts[0] if cuts else None
            unsaved = base is not None and base[1] not in saved
            # Nobody has this opening: one request reads it, the others wait.
            plan = None
            if stored:
                plan = ("load", stored[1], saved[stored[1]], slot)
            elif unsaved:
                if base[1] in self.building:
                    plan = ("wait", base[1], None, None)
                else:
                    plan = ("read", base[1], None, slot)
            # Deeper than the system prompt, into the first user message: a
            # start that message shares with an earlier one.
            start = None
            lead = head_of(messages)
            if lead and not unsaved and (stored is None or stored == base):
                index, head = lead
                anchor = lead_key(system, tools, messages[:index], template)
                found = self._stored_start(anchor, head)
                if found:
                    plan = ("load", found, saved[found], slot)
                else:
                    text = shared_start(head, self.heads.get(anchor, ()),
                                        self.tuning.system_min_chars)
                    key = text and start_key(anchor, text)
                    if key and key not in self.building:
                        # The base opening ends where the start begins, so
                        # it is loaded first and only the start is read.
                        under = base if base and base[0] == index - 1 else None
                        start = (key, text, anchor, index, under)
                        plan = ("start", key, None, slot)
                kept = self.heads.setdefault(anchor, deque(maxlen=8))
                if head not in kept:
                    kept.append(head)
            if not cuts:
                if plan is None:
                    return False
                if plan[0] == "start":
                    self.building[plan[1]] = time.time()
            if cuts:
                # Measurement only, both of these: how deep a fork could have
                # started. `shared` needs the parent to hold a slot, so the rate
                # it shows is a floor. A parked copy restores as an opening does.
                seen = set().union(*self.holds.values()) if self.holds else set()
                shared = deepest_shared(cuts, seen)
                copied, copied_from = None, None
                for other, other_pin in self.pins.items():
                    if other == conv or not other_pin.get("parked"):
                        continue
                    hit = deepest_shared(cuts, other_pin.get("holds") or ())
                    if hit and hit[1] != base[1] and (copied is None
                                                      or hit[0] > copied[0]):
                        copied, copied_from = hit, other

                self.choices[conv] = {"cuts": len(cuts),
                                      "stored": stored[0] if stored else None,
                                      "shared": shared[0] if shared else None,
                                      "copied": copied[0] if copied else None,
                                      "held": len(seen)}
                self.choices.move_to_end(conv)
                while len(self.choices) > self.tuning.recent_requests:
                    self.choices.popitem(last=False)

                # A request sharing more than the base opening has branched off
                # somebody's session. The pins say whose slot holds the deep cut.
                if shared and shared[1] != base[1]:
                    holder = next((c for c, p in self.pins.items()
                                   if shared[1] in self.holds.get(
                                       (p["backend"], p["slot"]), ())), None)
                    if holder and holder != conv \
                            and self.forked.get(conv) != (holder, shared[0]):
                        self.forked[conv] = (holder, shared[0])
                        # Assigning an existing key does not move it. Without
                        # this the dedupe above wrote the same fork twice.
                        self.forked.move_to_end(conv)
                        while len(self.forked) > self.tuning.recent_requests:
                            self.forked.popitem(last=False)
                        self.events.write("fork", conv=short_key(conv),
                                     parent=short_key(holder), depth=shared[0],
                                     cuts=len(cuts))
                # The cut keys, so an offline report can match them to copies.
                self.events.write("choice", conv=short_key(conv),
                             base=short_key(base[1]),
                             stored=stored[0] if stored else None,
                             stored_key=short_key(stored[1]) if stored else None,
                             shelf=shelf_of(saved[stored[1]]) if stored else None,
                             shared=shared[0] if shared else None,
                             shared_key=short_key(shared[1]) if shared else None,
                             copied=copied[0] if copied else None,
                             copied_key=short_key(copied[1]) if copied else None,
                             copied_from=short_key(copied_from) if copied else None,
                             cuts_deep=cuts[-1][0] if cuts else None,
                             plan=plan[0] if plan else None)

                if plan is None:
                    return False
                # Next to the finally that pops it, so nothing that raises
                # can sit between. A key left behind makes every later
                # conversation with this system prompt wait build_patience
                # for nothing.
                if plan[0] in ("read", "start"):
                    self.building[plan[1]] = time.time()

        if plan[0] == "load":
            return self._load_prefix(plan[1], plan[2], be, plan[3])
        if plan[0] == "wait":
            return self._wait_for_opening(plan[1], be, slot, alive)
        if plan[0] == "start":
            try:
                return self._read_start(start, messages, system, tools,
                                        be, slot, path, alive, template)
            finally:
                with self.cv:
                    self.building.pop(plan[1], None)
                    self.cv.notify_all()
        try:
            return self._read_prefix(base, messages, system, tools, be,
                                     plan[3], path, alive, template)
        finally:
            with self.cv:
                self.building.pop(plan[1], None)
                self.cv.notify_all()

    def _stored_start(self, anchor, head):
        """The deepest saved opening that runs under this lead into a message
        starting as this one does. Held under the lock."""
        best = None
        for key, (lead, chars) in self.starts.items():
            if (lead == anchor and key in self.openings and len(head) >= chars
                    and start_key(lead, head[:chars]) == key
                    and (best is None or chars > self.starts[best][1])):
                best = key
        return best

    def _read_start(self, start, messages, system, tools, be, slot, path,
                    alive, template):
        """Read on into the start the message shares, from the system prompt's
        opening where there is one, and keep that as a deep opening. The
        request was going to read those tokens anyway, so it pays only the
        save. False only when the base would not load and nothing was read."""
        key, text, anchor, index, under = start
        if under and not self._load_prefix(under[1], self.openings.get(under[1]),
                                           be, slot):
            return False
        name = f"deep-{key}.park"
        began = time.time()
        self.store.link_block(name)
        try:
            block = self._render_block(system, tools, messages[:index],
                                       be, self.link, path, alive, template,
                                       start=text)
            read = self.link.prefill(be, block, slot, alive,
                                     self.tuning.read_timeout) or {}
            answer = self.link.save(be, slot, name) or {}
        except Exception as err:
            print(f"[router] opening {key[:8]} failed to save on "
                  f"{be['name']}: {err}", flush=True)
            self.store.drop(name)
            self.events.write("build", key=short_key(key), shelf="deep",
                              backend=be["name"], slot=slot, ok=False,
                              error=str(err)[:120],
                              secs=round(time.time() - began, 1))
            return bool(under)
        written = self.store.size(name) or (answer.get("n_written") or 0)
        with self.cv:
            self.openings[key] = name
            self.openings.move_to_end(key)
            self.opening_bytes[key] = written
            self.starts[key] = (anchor, len(text))
            self.note_file("kept opening", key, be, slot, written)
            dropped = trim_openings(self.openings, self.opening_bytes,
                                    keep=set(self.building),
                                    budget=self.tuning.block_budget)
            for gone in dropped:
                self.starts.pop(opening_key(gone), None)
        self.store.settle(name)
        for extra in dropped:
            self.store.drop(extra)
        self.save_openings()
        timing = read.get("timings") or {}
        self.events.write("build", key=short_key(key), shelf="deep",
                          backend=be["name"], slot=slot, ok=True,
                          secs=round(time.time() - began, 1), bytes=written,
                          chars=len(text), prompt_n=timing.get("prompt_n"),
                          cache_n=timing.get("cache_n"))
        print(f"[router] read and kept opening {key[:8]} on {be['name']} "
              f"slot {slot}: {len(text)} characters into the message",
              flush=True)
        return True

    def _wait_for_opening(self, key, be, slot, alive=None):
        """Wait for another request to save the opening, then load it.
        Measured: five sessions starting together read 92,000 tokens where
        24,000 would do, and the last finished after seventeen minutes."""
        deadline = time.time() + self.tuning.build_patience
        with self.cv:
            while key in self.building and time.time() < deadline:
                if alive is not None and not alive():
                    return False    # this wait holds a prefill slot
                self.cv.wait(1.0)
            name = self.openings.get(key)
            if not name:
                return False        # it failed or timed out, so read it here
        return self._load_prefix(key, name, be, slot)

    def park_all(self, timeout=None, only=None, budget=None):
        """Copy live caches to disk, so a stop does not throw them away. `only`
        names one backend, for a drain. A conversation mid-turn is skipped:
        its slot is busy. Each conversation is tried once, or a refused save
        loops forever. A full disk at SIGTERM spun here."""
        timeout = self.tuning.post_timeout if timeout is None else timeout
        parked = 0
        # `budget` is a wall clock across every backend: the signal handler
        # gets 90 s from stop-all.sh. A drain passes none.
        stop = time.time() + budget if budget else None
        for be in self.backends:
            if not be["up"] or (only and be["name"] != only):
                continue
            tried = set()
            while True:
                with self.cv:
                    live = [(conv, record["slot"])
                            for conv, record in self.pins.items()
                            if record["backend"] == be["name"]
                            and conv not in tried
                            and record["slot"] is not None
                            and not record["inflight"]
                            and not record.get("parking")
                            and not copy_is_current(record)
                            and worth_keeping(record, self.tuning)]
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
                    self.pins[conv]["parking"] = True    # hold it still
                    tried.add(conv)
                if self._save_park(conv, be, slot, timeout=each):
                    parked += 1
        return parked

    def save_openings(self):
        """Write down what each opening has earned, for the next run: the
        shelf order and the load counts."""
        with self.cv:
            rows = [dict({"key": key, "file": name,
                          "loads": self.loads.get(key, 0)},
                         **({"base": self.starts[key][0],
                             "chars": self.starts[key][1]}
                            if key in self.starts else {}))
                    for key, name in self.openings.items()]
        self.store.write_openings(rows)
        return len(rows)

    def save_pins(self):
        """Write down whose cache each copy holds, for the next run."""
        with self.cv:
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
                    for conv, record in self.pins.items() if record.get("parked")]
        self.store.write_pins(kept)
        return len(kept)

    def hand_off(self, conv, source, tokens, remove=None, alive=None,
                 migrate=True, path=None):
        """Move a conversation to the backend it generates on.

        The prefiller is released before the wait to generate. The other
        order left three prefillers idle for seven minutes on one reply.
        Between the save and the restore the conversation is parked, so a
        failure leaves it parked, not lost.

        Five ways out, and they say different things about who holds
        `source`:
          `source`  nothing was carried, and the caller still holds it
          None      the cache is parked and `source` is already released
          Gone      the client left before any of that. Nothing is parked,
                    the caller still holds `source`, and its ending is the
                    one that releases it and parks what the read got through
          Rejected  no generator could take it. The caller holds `source`
                    again, unless the exception's `reader_released` says the
                    reader was given back for the wait
          Overloaded  none did within generate_patience. As Rejected

        `migrate` false asks for a turn that is not worth carrying: a park and
        a recall of the whole slot, to write one token. A source that may not
        generate is carried anyway. Which instances answer is the operator's
        to say, not this turn's.
        """
        remove = remove or self.store.drop
        if not self.tuning.handoff:
            return self._stay(source, "the handoff is turned off", path)
        deadline = time.time() + self.tuning.generate_patience
        if not migrate and generates(source, path):
            return self._stay(source, "this turn is not worth carrying", path)
        with self.cv:
            nowhere = (generates(source, path)
                       and not self._generators(tokens, source, path))
            place = (None if nowhere
                     else self._join_generate_queue(tokens, source, path))
        if nowhere:
            return self._stay(source, "nothing that generates can take it",
                              path)
        try:
            return self._carry(conv, source, place, alive, deadline, remove)
        finally:
            with self.cv:
                self._leave_generate_queue(place)

    def _carry(self, conv, source, place, alive, deadline, remove):
        """hand_off from the turn's place in the generate queue on. Its ways
        out are hand_off's."""
        tokens, path = place.tokens, place.path
        released = False
        # Only for a reader that may not answer the path: one that may keeps
        # its slot, and answers itself when every generator is gone.
        with self.cv:
            nothing_up = (not generates(source, path)
                          and not self._generators(tokens, source, path))
        if nothing_up:
            # Nothing generates this path yet and the instance holding it
            # does not. Park the read and give its slot back, then wait
            # holding nothing: a read left holding the slot starves every
            # other prefill on the instance, typed turns included, for as
            # long as the wait lasts.
            try:
                while nothing_up:
                    if alive is not None and not alive():
                        # The client leaving mid-turn. Past a release the
                        # cache is already parked and the caller's ending
                        # finishes it: `None` says so. Before one the
                        # give-up is the caller's to finish: it still holds
                        # `source` and parks what the read got through.
                        if released:
                            return None        # parked, and nobody to answer
                        raise Gone("while it waited for a slot to generate in")
                    if time.time() > deadline:
                        return self._out_of_patience(source, released, path)
                    if not released:
                        released = self._park_and_release(conv, source, remove)
                    with self.cv:
                        self.cv.wait(1.0)
                        nothing_up = not self._generators(tokens, source, path)
            except Exception as err:
                # Before a release the caller still holds the reader.
                if released:
                    raise reader_released(err)
                raise
        if not released:
            with self.cv:
                record = self.pins.get(conv)
                slot = record["slot"] if record else None
            if slot is None:
                return self._carry_failed(
                    source, "its prompt is in no slot to carry", path)

            if not self._save_park(conv, source, slot, remove, settle=False):
                return self._carry_failed(
                    source, "the slot had already changed hands", path)
            with self.cv:
                record = self.pins[conv]
                name = record["parked"]
                written = record.get("bytes") or 0
                got = self._claim_generator(place)
                if got is None:
                    released = self._let_go_for_the_wait(record, source, path)
                source["busy"] -= 1        # the reader takes the next prompt
                self.flow.note(conv, "generate-queue")
                self.cv.notify_all()
            if released:
                self.store.settle(name)    # the wait can be long
        else:
            # The read is already parked and the slot it was read in given
            # back, so the copy is what travels from here; there is nothing
            # left to take out of `source`.
            with self.cv:
                record = self.pins.get(conv) or {}
                name = record.get("parked")
                written = record.get("bytes") or 0
            got = None
        queued = time.time()

        # A read is released only from a reader that may not answer this
        # path, so a way out below that answers on `source` finds the prompt
        # still in the slot this turn holds there.
        try:
            while True:
                if got is None:
                    try:
                        got = self._wait_to_generate(place, alive, deadline)
                    except Exception as err:
                        raise self._hand_back(source, released, err)
                if got is None:
                    if alive is not None and not alive():
                        if not released:
                            self._end_read_claim(conv)
                        return None            # parked, and nobody to answer
                    if not released:
                        with self.cv:
                            source["busy"] += 1    # its slot is still claimed
                            gone = not self._untried_generators(place)
                        if gone and generates(source, path):
                            return source      # a slow answer beats none
                    return self._out_of_patience(source, released, path)
                target, free = got
                if self._restore(conv, target, free, name, remove):
                    break
                got = None
                with self.cv:
                    retry = self._refused(place, target, free)
                    if retry and not released:
                        released = self._let_go_for_the_wait(
                            self.pins.get(conv) or {}, source, path)
                        if released:
                            self.store.settle(name)    # the wait can be long
                    elif not retry and not released:
                        source["busy"] += 1    # its slot is still claimed
                if retry:
                    continue                   # a peer it has not tried
                why = f"{target['name']} refused the restore"
                if released:
                    raise reader_released(Rejected(
                        f"no generator could take its prompt ({why})"))
                return self._carry_failed(source, why, path)
            waited = time.time() - queued

            with self.cv:
                self._note_refusals(place, target)
                target["handed"].discard(free)
                record = self.pins.get(conv)
                if record:
                    self._end_claims(target, free, conv)
                    record["backend"] = target["name"]
                    record["slot"] = free
                    # Both: `slot` is where the cache is, `using` is what this
                    # turn was handed. _turn_slots answers from `using`, so
                    # without it a carried turn is invisible to the next chooser.
                    record["using"] = free
                    record["inflight"] = True
                self.note_file("moved", conv, target, free, written)
                self.flow.note(conv, "generate", target["name"], free)
                self.cv.notify_all()
            self.events.write("migrate", conv=short_key(conv), src=source["name"],
                         dst=target["name"], bytes=written,
                         waited=round(waited, 1))
            print(f"[router] {short_key(conv)} read on {source['name']}, "
                  f"generates on {target['name']} slot {free} after waiting "
                  f"{waited:.0f}s for it", flush=True)
            return target
        finally:
            self.store.settle(name)        # read by the target, or by nobody

    def _restore(self, conv, target, slot, name, remove):
        """Put the carried copy into the generator slot. False when the
        generator refused it. The restore writes over the slot, as a read
        landing here would, so the cache in it is parked first. A save that
        throws is a refusal too: the slot and the busy count the carry took
        must still go back, or the generator keeps a slot no turn holds."""
        try:
            self.ensure_parked(target, conv, remove)
            self.link.restore(target, slot, name)
        except Exception as err:
            print(f"[router] {short_key(conv)} could not be carried to "
                  f"{target['name']}: {err}", flush=True)
            return False
        return True

    def _park_and_release(self, conv, source, remove=None):
        """Park the read a waiting turn made and give its slot back, so the
        wait holds nothing and the instance is free to read the next prompt.

        False when there is no copy to wait on: the caller keeps holding
        `source`, as the give-up paths expect. The copy is the read's whole
        value, so once it is parked the slot is only where the prompt was
        read; another turn taking it loses nothing."""
        with self.cv:
            record = self.pins.get(conv) if conv else None
            slot = record["slot"] if record else None
        if slot is None:
            return False
        # Settled: the wait to generate can run to generate_patience, so the
        # copy has to outlive the pages the read left behind.
        self.park_partial(conv, source, slot, remove)
        with self.cv:
            record = self.pins.get(conv)
            if not record or not copy_is_current(record):
                return False               # nothing to wait on yet; try again
            self._let_go_of_read(record)
            source["busy"] -= 1            # the reader takes the next prompt
            self.flow.note(conv, "generate-queue")
            self.cv.notify_all()
        return True

    def _end_read_claim(self, conv):
        """End the claim a held read keeps on its slot, for a hand_off that
        answers None: the caller then releases nothing. `busy` is already
        lowered. The slot and the copy both still hold the prompt, so the
        pin keeps naming both."""
        with self.cv:
            record = self.pins.get(conv)
            if record:
                record.pop("using", None)
                record["inflight"] = False
                record["last"] = time.time()
            self.cv.notify_all()

    def _let_go_for_the_wait(self, record, source, path):
        """Let go of the reader's slot for a wait to generate, when the
        reader may not answer this path. True when it let go. Held under
        the lock; `busy` is the caller's.

        Such a reader has no use for the slot during the wait, so the next
        prompt is read there. Held, it sat idle: 1154 of 1310 long waits on
        prefill ended within 3 s of a carry out of the reader holding it."""
        if generates(source, path):
            return False
        self._let_go_of_read(record)
        return True

    @staticmethod
    def _let_go_of_read(record):
        """Leave a parked read's pin holding no slot, so the next prompt can
        be read there. The pin then names only the copy. Held under the lock:
        the caller lowers `busy` in the same hold."""
        record["slot"] = None
        record.pop("using", None)
        record["inflight"] = False
        record["last"] = time.time()

    def _stay(self, source, why, path=None):
        """Generate where the prompt was read, because carrying it failed. Said
        aloud when the instance is set not to generate: nothing was carried,
        so there is no copy for a generator to restore."""
        if not generates(source, path):
            print(f"[router] generating on {source['name']} though it is set "
                  f"not to: {why}", flush=True)
        return source

    def _carry_failed(self, source, why, path=None):
        """Where to answer when the carry did not happen.

        Generating where the prompt was read is only a place when that
        backend may generate this path. One set not to must not answer it, so
        the turn fails cleanly instead: `Rejected` becomes the 502 the turn
        already sends for an error, never a reply from the reader. The
        caller's ending releases the read slot it still holds."""
        if not generates(source, path):
            raise Rejected(f"no generator could take its prompt ({why})")
        return self._stay(source, why, path)

    def _hand_back(self, source, released, err):
        """Settle who holds the reader for a fault nobody planned for in the
        wait to generate, where its `busy` is already lowered. A reader given
        back stays so, and the exception says it. One whose slot is still
        claimed is taken back for the caller's ending to release. Returns the
        exception, for `raise`."""
        if released:
            return reader_released(err)
        with self.cv:
            source["busy"] += 1
        return err

    def _out_of_patience(self, source, released, path=None):
        """No generator took the turn within generate_patience. A reader
        that may answer this path answers it, slowly. Otherwise the turn is
        Overloaded, which the client sends again. `released` says the reader
        was given back for the wait, and the exception says so too."""
        why = f"no generator was free within {self.tuning.generate_patience:.0f}s"
        if released:
            raise reader_released(Overloaded(why))
        if generates(source, path):
            return self._stay(source, why, path)
        raise Overloaded(why)

    def _eligible_generators(self, tokens, source, path=None):
        """Every backend a turn read on `source` may move to, up or not, in
        pref order: it generates this path and is big enough. pref is the
        operator's order of where to generate, so a turn only moves forward
        in it, and a peer of the same pref is no better place. A source
        that may not generate this path takes any generator. Whether the
        target also reads does not matter. Held under the lock."""
        stays = generates(source, path)
        return [be for be in sorted(self.backends, key=lambda b: b["pref"])
                if be is not source and generates(be, path)
                and tokens <= be["n_ctx"]
                and not (stays and be["pref"] >= source["pref"])]

    def _generators(self, tokens, source, path=None):
        """The generators a turn may take a slot on now: the eligible ones
        that are up and not draining, of the best pref among those. Peers of
        one pref are equal places. Empty when none is. Held under the
        lock."""
        ready = [be for be in self._eligible_generators(tokens, source, path)
                 if be["up"] and not be.get("draining")]
        return [be for be in ready if ready and be["pref"] == ready[0]["pref"]]

    def _waited_for(self, tokens, source, path=None):
        """The generators a turn in the generate queue counts against: the
        eligible ones of the best pref, up or down, fixed when it joins.
        `_owed` keeps a read off them. A generator never seen since the
        router started has `n_ctx` 0, so it is not eligible and not counted,
        even once it comes up during the wait. Held under the lock."""
        eligible = self._eligible_generators(tokens, source, path)
        return [be for be in eligible
                if eligible and be["pref"] == eligible[0]["pref"]]

    def _join_generate_queue(self, tokens, source, path=None):
        """Put a carried turn at the back of the generate queue. Returns its
        place. Held under the lock."""
        place = Place(tokens, source, path,
                      [be["name"]
                       for be in self._waited_for(tokens, source, path)])
        self.generate_queue.append(place)
        for name in place.names:
            self.generate_waits[name] += 1
        return place

    def _leave_generate_queue(self, place):
        """Take a turn out of the generate queue, whatever way its handoff
        ended. Twice is safe. Held under the lock."""
        if not place.waiting:
            return
        place.waiting = False
        self.generate_queue = [other for other in self.generate_queue
                               if other is not place]
        if not place.holding:
            self._count_waits(place, -1)
        self.cv.notify_all()               # the next in the queue may be first

    def _count_waits(self, place, step):
        """Count a place in generate_waits, or stop counting it. Held under
        the lock."""
        for name in place.names:
            self.generate_waits[name] += step

    def _refused(self, place, target, slot):
        """The restore of this place's turn failed on `target`. Give the slot
        back. True when a peer the turn has not tried may still take it:
        the place then waits again from where it stood in the queue, not
        from the back. Held under the lock."""
        target["busy"] -= 1
        target["handed"].discard(slot)
        place.refused.add(target["name"])
        untried = self._untried_generators(place)
        if untried:
            # It will not take `target` again, so it keeps no read off it.
            place.names = [name for name in place.names
                           if name != target["name"]]
            place.holding = False
            self._count_waits(place, +1)
        self.cv.notify_all()
        return bool(untried)

    def _untried_generators(self, place):
        """The generators this place's turn may still take a slot on: up,
        and none that refused its restore. Held under the lock."""
        return [be for be in self._generators(place.tokens, place.source,
                                              place.path)
                if be["name"] not in place.refused]

    def _wait_to_generate(self, place, alive, deadline=math.inf):
        """Wait in the queue until a generator has a slot for this place.
        Returns (backend, slot id), or None when the client left, the
        deadline passed, or no generator it may still try is up and the
        reader may answer this path itself.

        First come, first served. Polled, every waiter raced for a freed
        slot, and a turn that had waited minutes could lose it to one that
        had just arrived. A generator that drains or restarts keeps the
        turns in their places: they wait for its peers, or for it to come
        back."""
        source, path = place.source, place.path
        while True:
            with self.cv:
                # Before the take: a turn nobody waits for gives its place
                # to the one behind it.
                if alive is not None and not alive():
                    return None
                got = self._claim_generator(place)
                if got is not None:
                    return got
                if (generates(source, path)
                        and not self._untried_generators(place)):
                    return None
                if time.time() > deadline:
                    return None
                self.cv.wait(1.0)

    def _claim_generator(self, place):
        """Claim a free generator slot for the turn at this place in the
        generate queue, or None. A turn ahead in the queue that could take
        the same generator takes it first. Held under the lock.

        Among free peers, the one that needs no save goes first, then the
        table order. The read is parked and restored whichever peer takes
        it, so a move between peers costs nothing more. A slot that holds
        another conversation's cache with no copy costs a save first."""
        # Each turn ahead keeps back the free slot it would take, and only
        # that one: the others are free for the turns behind it.
        kept = set()
        for other in self.generate_queue:
            if other is place:
                break
            if other.holding:
                continue
            open_slots = self._open_slots(other, kept)
            if open_slots:
                be, slot = min(open_slots,
                               key=lambda pair: self._generator_rank(*pair))
                kept.add((be["name"], slot))
        open_slots = self._open_slots(place, kept)
        if not open_slots:
            return None
        be, slot = min(open_slots, key=lambda pair: self._generator_rank(*pair))
        be["busy"] += 1                    # counted like a request
        # Recorded under the same hold, or a second carry inside this window
        # is handed the same slot and its restore lands on the first's cache.
        be["handed"].add(slot)
        # It has its slot, so it holds back no turn behind it from here.
        place.holding = True
        self._count_waits(place, -1)
        self.cv.notify_all()
        return be, slot

    def _open_slots(self, place, kept):
        """The free generator slots this place may take, less those `kept`
        for turns ahead of it, as (backend, slot). Held under the lock."""
        return [(be, slot)
                for be in self._generators(place.tokens, place.source,
                                           place.path)
                if be["name"] not in place.refused
                for slot in self._free_generator_slots(be)
                if (be["name"], slot) not in kept]

    def _generator_rank(self, be, slot):
        """Order free generator slots: one on a generator not refused
        lately first, then one that needs no save, then the table order.
        Held under the lock."""
        needs_save = slot is not None and any(
            p.get("backend") == be["name"] and p.get("slot") == slot
            and not p.get("inflight") and not p.get("parking")
            and not copy_is_current(p) and worth_keeping(p, self.tuning)
            for p in self.pins.values())
        order = next(i for i, other in enumerate(self.backends)
                     if other is be)
        return self._refused_lately(be), needs_save, order

    def _note_refusals(self, place, target):
        """The turn at this place was restored on `target`. The generators
        that refused it before are at fault, not its copy, so they rank after
        their peers for a while. A copy that every peer refuses marks none.
        `target` took a restore, so it is clear. Held under the lock."""
        now = time.time()
        for be in self.backends:
            if be["name"] in place.refused:
                be["refused_at"] = now
        target["refused_at"] = None

    def _refusal_lapse(self):
        """How long a refusal ranks a generator after its peers. Its only job
        is to cover a crashed generator until the polls see it down: two
        polls must miss, each up to LOOK_TIMEOUT late. Three polls cover
        those two and the one under way."""
        return REFUSAL_POLLS * (self.tuning.poll + LOOK_TIMEOUT)

    def _refused_lately(self, be):
        """True while a refusal ranks this generator after its peers."""
        refused_at = be.get("refused_at")
        return (refused_at is not None
                and time.time() - refused_at < self._refusal_lapse())

    def park_later(self, be, conv, ticket, remove=None, path=None):
        """Copy a cache out of a backend that cannot read it, on a worker: the
        copy runs to gigabytes and the client already has its reply.
        `parking` reserves the record before this returns. The turn ticket
        goes with the job, because the copy overwrites the file the next turn
        restores from. Returns False, with the ticket still the caller's,
        when there is nothing to copy."""
        remove = remove or self.store.drop
        if prefills(be, path):
            return False              # it can be read again here
        with self.cv:
            if self.stopping:
                return False          # stop_parks has been through: a job now
                                      # would start a worker nothing stops
            record = self.pins.get(conv) if conv else None
            if not record or record["slot"] is None:
                return False
            if not worth_keeping(record, self.tuning):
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
        with self.cv:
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
                self._save_park(conv, be, slot, remove, claim=True,
                                generation=generation)
            except Exception as err:
                print(f"[router] {short_key(conv)} could not be put away: "
                      f"{err}", flush=True)
            finally:
                # Whatever happened above. claim_turn has no deadline, so a
                # lost ticket wedges the conversation until a restart.
                self.finish_turn(conv, ticket)
                self.park_jobs.task_done()

    def drain_parks(self, timeout=30.0):
        """Wait for the queued copies to land. For tests and for shutdown."""
        end = time.time() + timeout
        while time.time() < end:
            if self.park_jobs.unfinished_tasks == 0:
                return True
            time.sleep(0.01)
        return self.park_jobs.unfinished_tasks == 0

    def park_partial(self, conv, be, slot, remove=None):
        """Keep what an abandoned read got through, so the retry starts there.
        Thrown away, a prompt too long for the client's patience is never
        read: every attempt gives up in the same place. Measured once at a
        114,354 token turn, abandoned twice after an hour, two thirds read
        each time."""
        remove = remove or self.store.drop
        if not conv:
            return False
        with self.cv:
            record = self.pins.get(conv)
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
        return self._save_park(conv, be, slot, remove)

    def note_holds(self, conv, be, cuts):
        """Record what a slot holds now, for a later request to start from."""
        with self.cv:
            record = self.pins.get(conv) if conv else None
            if not record or not cuts:
                return
            # The opening this turn left on, for forget_stale_park.
            record["opening"] = cuts[0][1]
            # Every cut, kept past the slot, for the fork measurement.
            record["holds"] = {key for _, key in cuts}
            if record["slot"] is None:
                return
            self.holds[(be["name"], record["slot"])] = {key for _, key in cuts}
            self.holds_depth[(be["name"], record["slot"])] = max(i for i, _ in cuts)

    def forget_stale_park(self, conv, cuts, remove=None):
        """Drop a copy whose opening the client has changed since. llama.cpp
        restores the state, finds no checkpoint before the point where the
        prompts part, and reads everything again. Measured once at 117,847
        tokens for prompts that parted at token 503. Without the copy the
        conversation loads a shared opening instead."""
        remove = remove or self.store.drop
        if not conv or not cuts:
            return False
        with self.cv:
            record = self.pins.get(conv)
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

    def _load_prefix(self, key, name, be, slot):
        """Put a saved opening back into a slot."""
        began = time.time()
        try:
            self.link.restore(be, slot, name)
        except Exception as err:
            print(f"[router] opening {key[:8]} failed to load on "
                  f"{be['name']}: {err}", flush=True)
            self.events.write("load", key=short_key(key), backend=be["name"],
                         slot=slot, ok=False, error=str(err)[:120])
            if isinstance(err, Rejected):
                self._drop_opening(key, name)
            return False
        self.store.settle(name)
        # Sized: the dashboard draws each file event over its byte count.
        read = self.store.size(name)
        with self.cv:
            shelf = None
            if key in self.openings:
                self.openings.move_to_end(key)  # in use, so keep it longest
                shelf = shelf_of(self.openings[key])
            self.loads[key] = self.loads.get(key, 0) + 1
            self.note_file("loaded opening", key, be, slot, read)
            loads = self.loads[key]
        self.save_openings()      # a load earns an opening its place
        self.events.write("load", key=short_key(key), shelf=shelf,
                     backend=be["name"], slot=slot, ok=True,
                     bytes=read, secs=round(time.time() - began, 2),
                     loads=loads)
        print(f"[router] loaded opening {key[:8]} onto {be['name']} "
              f"slot {slot}", flush=True)
        return True

    def _drop_opening(self, key, name):
        """The backend refused the file, so no backend will load it: one
        saved by another llama.cpp state version, for one. The next request
        reads the opening again and keeps a new copy."""
        with self.cv:
            if self.openings.get(key) != name:
                return            # another request has dropped or replaced it
            del self.openings[key]
            self.opening_bytes.pop(key, None)
            self.starts.pop(key, None)
        self.store.drop(name)
        self.save_openings()
        print(f"[router] dropped opening {key[:8]}: the backend refused "
              f"its file", flush=True)

    def _read_prefix(self, cut, messages, system, tools, be, slot, path,
                     alive, template=None):
        """Read one opening into a slot, then keep a copy of the slot."""
        index, key = cut
        name = f"base-{key}.park"
        began = time.time()
        self.store.link_block(name)   # so the save lands on the faster disk
        try:
            block = self._render_block(system, tools, messages[:index + 1],
                                       be, self.link, path, alive, template)
            # The zero-token reply's timings: tokens processed and cached.
            read = self.link.prefill(be, block, slot, alive,
                                     self.tuning.read_timeout) or {}
            answer = self.link.save(be, slot, name) or {}
        except Exception as err:
            print(f"[router] opening {key[:8]} failed to save on "
                  f"{be['name']}: {err}", flush=True)
            self.store.drop(name)  # take back the link made before the read
            self.events.write("build", key=short_key(key), shelf="base",
                         backend=be["name"], slot=slot, ok=False,
                         error=str(err)[:120],
                         secs=round(time.time() - began, 1))
            return False
        # From the disk, as _save_park: unpatched backends under-report.
        written = self.store.size(name) or (answer.get("n_written") or 0)
        if written < self.tuning.park_floor:
            self.store.drop(name)  # the slot had already changed hands
            self.events.write("build", key=short_key(key), shelf="base",
                         backend=be["name"], slot=slot, ok=False,
                         error="slot changed hands",
                         secs=round(time.time() - began, 1))
            return False

        with self.cv:
            self.openings[key] = name
            self.openings.move_to_end(key)      # just read, so the newest
            self.opening_bytes[key] = written
            self.note_file("kept opening", key, be, slot, written)
            # `building` has no file to count yet.
            dropped = trim_openings(self.openings, self.opening_bytes,
                                    keep=set(self.building),
                                    budget=self.tuning.block_budget)
        self.store.settle(name)
        for extra in dropped:
            self.store.drop(extra)
        self.save_openings()
        timing = read.get("timings") or {}
        self.events.write("build", key=short_key(key), shelf="base",
                     backend=be["name"], slot=slot, ok=True,
                     secs=round(time.time() - began, 1),
                     bytes=written,
                     prompt_n=timing.get("prompt_n"),
                     cache_n=timing.get("cache_n"))
        print(f"[router] read and kept opening {key[:8]} on {be['name']} "
              f"slot {slot}", flush=True)
        return True

    @staticmethod
    def _render_block(system, tools, head, be, link, path, alive,
                      template=None, start=None):
        """One opening, as the backend's own template renders it: what two
        renderings that differ only after the opening share. /apply-template
        refuses anthropic tool_use and tool_result blocks, so an opening from
        /v1/messages goes through the anthropic route."""
        route = template_route(path)
        extra = {"tools": tools} if tools else {}
        # The request's template options. They can change the top of the
        # prompt: this model's template writes a reasoning line into the
        # system prompt unless thinking is off.
        if template:
            extra["chat_template_kwargs"] = template
        # The anthropic route takes the system prompt in its own field, where
        # llama.cpp normalises it: server-chat.cpp
        # normalize_anthropic_billing_header rewrites Claude Code's cch=<hash>
        # to cch=fffff. Sent as a message it went through untouched, and the
        # saved block parted from every real turn about fifteen tokens in.
        opening = list(head)
        if system:
            if route.startswith("/v1/messages"):
                extra["system"] = system
            else:
                opening = [{"role": "system", "content": system}] + opening
        if start is not None:
            # Into a user message: rendered with a mark after the shared
            # start, and cut at the mark.
            mark = "\u2063\u2063mark\u2063\u2063"
            said = link.render(be, route, dict(extra, messages=opening + [
                {"role": "user", "content": start + mark}]), alive)
            return said["prompt"].split(mark)[0]
        def said(more):
            return link.render(be, route, dict(extra, messages=opening + more),
                               alive)["prompt"]

        # What every rendering the template accepts shares: a user turn next,
        # and no turn next. Some templates refuse no turn ("No user query
        # found in messages"); no real request takes it then, so the bound
        # is another user turn, apart only in its text.
        turn = said([{"role": "user", "content": "x"}])
        try:
            other = said([])
        except Overloaded:
            raise
        except Rejected:
            other = said([{"role": "user", "content": "y"}])
        return common_prefix(turn, other)

    def status(self):
        """Report what the backends are doing. `busy` is what this router
        admitted. `active` is what the backend says: they differ when
        something else talks to the backends, or after a router restart."""
        now = time.time()
        mounts = self._read_mounts(now)
        # Before the lock: read_settings stats a backend's log, and reads it
        # when it has changed. This runs on every /router/json and once a
        # second for each open dashboard, and the condition below is the one
        # every turn's claim, acquire and release waits on.
        configs = {be["name"]: self.read_settings(be) for be in self.backends}
        with self.cv:
            keys = ("name", "url", "model", "slots", "n_ctx", "busy", "up", "served",
                    "stats", "slots_detail", "cache", "draining", "down_reason")
            rows = []
            for be in sorted(self.backends, key=lambda b: by_place(b["name"])):
                row = {k: be[k] for k in keys}
                # The raw setting, not a yes/no: a list names the paths this
                # backend may serve, and "generates anything" hid it.
                row["prefill"] = be.get("prefill", True)
                row["generate"] = be.get("generate", True)
                row["node"] = be.get("node")
                row["config"] = configs.get(be["name"]) or {}
                detail = be.get("slots_detail") or []
                row["active"] = (sum(1 for s in detail if s["busy"]) if detail
                                 else be["busy"])
                rows.append(row)

            # Sizes from opening_bytes, not a stat each, under the lock.
            def shelf(which, kind):
                return [{"name": key[:8], "file": name, "kind": kind,
                         "bytes": self.opening_bytes.get(key, 0),
                         "loads": self.loads.get(key, 0)}
                        for key, name in self.openings.items()
                        if shelf_of(name) == which]
            openings = {"bases": shelf("base", "system prompt"),
                        "deeps": shelf("deep", "shared history")}
            # `slot` is set only while the slot still holds the cache, or
            # three copies naming one single-slot backend look like three
            # caches in one slot. `parked_at` is the park_budget sweep order.
            # `doomed` is the router's own mark for the next sweep. It reads
            # the same rule _trim_copies applies, through `_doomed`: the copies
            # past park_budget in _sweep_order, minus one being written now
            # (`parking`) and minus `keep` when a sweep is in flight.
            doomed = self._doomed(self._sweep_order())
            copies = [{"name": p["parked"], "kind": "copy", "conv": short_key(conv),
                       "bytes": p.get("bytes") or 0, "backend": p["backend"],
                       "slot": p.get("slot"), "parked_at": p.get("parked_at"),
                       "used": last_used(p), "doomed": conv in doomed}
                      for conv, p in self.pins.items() if p.get("parked")]
            disk = disk_summary(self.pins, self.openings,
                                self.opening_bytes, self.tuning)
            disk["files"] = openings["bases"] + openings["deeps"] + copies
            disk["mounts"] = mounts
            machine = self.machine.report(self.backends)
            held = [{"backend": name, "slot": slot, "cuts": len(keys),
                     "through": self.holds_depth.get((name, slot))}
                    for (name, slot), keys in sorted(self.holds.items()) if keys]
            return {"backends": rows,
                    "slots_hold": held,
                    "flow": self.flow.report(),
                    "rates_since": self.rates_since,
                    "cache_choices": [dict(self.choices[c], conv=short_key(c))
                                      for c in reversed(self.choices)],
                    "machine": machine,
                    "waiting": len(self.waiters),
                    "waiting_to_generate": sum(
                        1 for place in self.generate_queue
                        if not place.holding),
                    "waiting_detail": self._waiting_detail(now),
                    "pinned_conversations": len(self.pins),
                    "saved_prompts": len(self.openings),
                    "recent_files": list(self.recent),
                    "recent_requests": list(self.recent_requests),
                    "history": self.history.snapshot(),
                    "openings": openings,
                    "disk": disk}
