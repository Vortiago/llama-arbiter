"""The watch one pool keeps on its backends: the poll that puts one in or out of
service, and what the polls add up to."""

import threading, time
from ...backend.poll import accepted_positions, counters, slot_state, stats
from ...sizing import VISION
from ...store.backendlog import CacheWatch, read_config, read_vision
from ..machine import History, Machine


class Watch:
    """Poll every backend, and keep what the polls say.

    The Pool starts it, and polls one backend itself to put it back in
    service. A turn asks for vision and read_settings. The dashboard reads
    `history`, `machine`, `rates_since`, read_mounts and read_settings, and
    calls reset_rates.

    A poll writes the backend's own record: `up`, `slots`, `n_ctx`, `model`,
    `misses`, `seen`, `stats`, `counters`, `cache`, `config` and why it is
    down. It touches no pin. A backend that came back has empty slots, and
    Pool.forget_slots deals with that.

    `polling` allows one poll at a time. For the rest there is no lock here:
    see Pool."""

    # Not running totals, so since_reset leaves them alone. The first five
    # are llama-server's own `gauges` (server-task.cpp). n_tokens_max sits
    # in its `counters` list but is built with std::max.
    GAUGES = ("prompt_tokens_seconds", "predicted_tokens_seconds",
              "requests_processing", "requests_deferred",
              "n_busy_slots_per_decode", "n_tokens_max")

    def __init__(self, pool):
        self.pool = pool
        # One poll at a time: resume polls too, beside the watch loop.
        self.polling = threading.Lock()
        # Each backend reports prompt cache evictions only in its own log.
        self.cache_watch = {be["name"]: CacheWatch(
            pool.store.log(be["name"]),
            sink=lambda kind, value, name=be["name"]: pool.events.write(
                "backend", backend=name, kind=kind, amount=value))
            for be in pool.backends}
        # Counters at the last reset, per backend.
        self.rates_from = {}
        self.rates_since = None
        self.history = History(pool.tuning.history_keep, pool.tuning.history_step,
                               pool.tuning.stall_rate)
        self.machine = Machine(gpu_poll=pool.tuning.gpu_poll)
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
        self.mounts = []          # disk usage, refreshed every mount_poll
        self.mounts_at = 0.0
        # Set after the first poll of every backend. Before it, every
        # backend looks down.
        self.first_poll = threading.Event()

    def start(self):
        """Poll from a thread of its own until the process ends."""
        threading.Thread(target=self._watch, daemon=True).start()

    def wait_first_poll(self, patience):
        """Wait until every backend was polled once. False on a timeout."""
        return self.first_poll.wait(patience)

    def _watch(self):
        """Check each backend. Read its slot count, context size and
        counters."""
        pool = self.pool
        while True:
            for be in pool.backends:
                self.poll(be)
            self.first_poll.set()
            now = time.time()
            try:
                self.machine.sample(now)
            except Exception as err:          # never stop the poll for load
                print(f"[router] machine sample failed: {err}", flush=True)
            with pool.cv:
                self.history.push(pool.backends, now)
                self.history.push_load(self.machine.gauges(pool.backends))
            self._sample(now)
            time.sleep(pool.tuning.poll)

    def poll(self, be):
        """Check one backend, and put it in or out of service."""
        with self.polling:
            self._poll_once(be)

    def _poll_once(self, be):
        pool = self.pool
        try:
            props = pool.link.props(be)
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
        with pool.cv:
            be["up"] = up
            if up:
                be["seen"] = True
                # A backend that came back has empty slots. Without
                # this recall refused and the turn read its whole
                # prompt with a good copy on disk.
                if came_back:
                    pool.forget_slots(be["name"])
                pool.cv.notify_all()

    def _check_model(self, be):
        """Raise when the backend serves another model than this pool's. The
        reason is kept, and said once when it first shows."""
        pool = self.pool
        wrong = (f"serves {be['model'] or 'no named model'}, not {pool.model}"
                 if pool.model and be["model"] != pool.model else None)
        if wrong and wrong != be.get("wrong_model"):
            print(f"[router] {be['name']} {wrong}: out of service", flush=True)
        be["wrong_model"] = wrong
        if wrong:
            raise OSError(wrong)

    def _read_metrics(self, be):
        """Read the counters llama-server keeps, for the dashboard."""
        text = self.pool.link.metrics(be)
        if text is None:
            return
        value = counters(text)
        be["counters"] = dict(value)      # raw, so a reset can mark this point
        be["stats"] = stats(self.since_reset(be, value), accepted_positions(text),
                            value)

    def _read_slots(self, be, raw=None):
        """Per-slot state, so a 3-slot backend is not a single average. `raw`
        is what /slots answered, for tests."""
        pool = self.pool
        if raw is None:
            raw = pool.link.slots(be)
            if raw is None:
                return
        be["slot_prev"], detail = slot_state(
            raw, be.get("slot_prev") or {}, pool.tuning.rate_window, time.time())
        be["slots_detail"] = detail
        # The sum of the slots, not /metrics' lifetime average. Only the slots
        # doing that work now: a slot keeps the rate of its last turn.
        stat = be.setdefault("stats", {})
        stat["pp_live"] = round(sum(d["pp_rate"] or 0 for d in detail
                                    if d["phase"] == "reading"), 1)
        stat["tg_live"] = round(sum(d["tg_rate"] or 0 for d in detail
                                    if d["phase"] == "generating"), 1)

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

    def read_settings(self, be):
        """A backend's startup settings, from its log. Read again when the
        inode changes: restart-backend.sh moves the old log aside, and the
        size alone misses a restart whose new log passes the old offset."""
        path = self.pool.store.log(be["name"])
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
        for be in self.pool.backends:
            self.read_settings(be)
            vision = be.get("vision")
            if vision and vision not in said:
                said.append(vision)
        return said or [VISION]

    def _note_up(self, be):
        """One `up` event: the code and settings this instance came back
        with, read from its log. The build is the one line that says which
        code is running, and the poll is where the log has just been read."""
        config = self.read_settings(be)
        be["down_reason"] = None
        self.pool.events.write("up", backend=be["name"], build=config.get("build"),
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
        self.pool.events.write("down", backend=be["name"], node=be.get("node"),
                          reason=reason, since=be["down_since"])

    def _note_down_reason(self, be):
        """A later error line during an outage is why it is down now. The
        poll reads the log while the backend is down, so this is where a
        `CUDA error` or `failed to allocate` that arrives after the
        transition replaces the reason on record. Held by the caller."""
        reason = self._why_down(be)
        if reason and reason != be.get("down_reason"):
            be["down_reason"] = reason

    def reset_rates(self, counters=None):
        """Start the averages again from now."""
        pool = self.pool
        with pool.cv:
            self.rates_from = {}
            for be in pool.backends:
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
        pool = self.pool
        self.poll_count += 1
        dt = now - (self.sample_at or now)
        self.sample_at = now
        with pool.cv:
            for be in pool.backends:
                name = be["name"]
                charge = self.sample_charge.setdefault(name, self._charge_empty())
                for phase, rate in self.sample_slots.get(name) or ():
                    if phase == "reading":
                        charge["read"] += dt
                    elif phase == "generating":
                        stalled = (rate is not None
                                   and rate < pool.tuning.stall_rate)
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
                for be in pool.backends if be.get("up")}
        if self.poll_count % pool.tuning.sample_every:
            return
        counters = {name: dict(delta) for name, delta in self.sample_delta.items()}
        charges = {}
        for be in pool.backends:
            name = be["name"]
            charges[name] = {k: round(v, 1)
                             for k, v in self.sample_charge[name].items()}
            self.sample_charge[name] = self._charge_empty()
        self.sample_delta = {}
        # model, seconds and up first: the models view reads them from the
        # head of the row (store/stats.py) and parses nothing else.
        pool.events.write(
            "sample", model=pool.model,
            seconds=round(now - (self.sample_since or now), 1),
            up=sum(1 for be in pool.backends if be.get("up")),
            machine=self.machine.gauges(pool.backends),
            counters=counters,
            cache={be["name"]: dict(be.get("cache") or {})
                   for be in pool.backends},
            disk=pool.store.disks(),
            slot_seconds=charges)
        self.sample_since = now

    def read_mounts(self, now):
        """Free space on the disks the slot files land on, refreshed every
        mount_poll."""
        pool = self.pool
        if now - self.mounts_at < pool.tuning.mount_poll:
            return self.mounts
        rows = pool.store.disks()
        self.mounts, self.mounts_at = rows, now
        return rows
