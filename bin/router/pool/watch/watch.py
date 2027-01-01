"""The watch one pool keeps on its backends: the poll that puts one in or out of
service, and what the polls add up to."""

import threading, time
from ...backend.engine_state import state_of
from ...backend.poll import accepted_positions, counters, slot_state, stats
from ...sizing import VISION
from ...store.backendlog import CacheWatch, read_config, read_vision
from ..disks import Disks
from ..machine import History, Machine
from .backend_nodes import backend_nodes
from .rates import Rates
from .samples import Samples


class Watch:
    """Poll every backend, and keep what the polls say.

    The Pool starts it, and polls one backend itself to put it back in
    service. A turn asks for vision and read_settings. The dashboard reads
    `history`, `machine`, `rates`, read_mounts and read_settings.

    A poll writes the backend's own record: `up`, `slots`, `n_ctx`, `model`,
    `misses`, `seen`, `stats`, `counters`, `cache`, `config`, `nodes`, the
    engine's `state` and `engine_settings`, and why it is down. It touches no conversation's record. A backend that came back has
    an empty slot, and Slots.forget_slots deals with that.

    `polling` allows one poll at a time. For the rest there is no lock here:
    see Pool."""

    def __init__(self, pool):
        self.pool = pool
        # One poll at a time: resume polls too, beside the watch loop.
        self.polling = threading.Lock()
        # Each backend reports its rereads only in its own log.
        self.cache_watch = {be["name"]: CacheWatch(
            pool.store.log(be["name"]),
            sink=lambda kind, value, name=be["name"]: pool.events.write(
                "backend", backend=name, kind=kind, amount=value))
            for be in pool.backends}
        self.history = History(pool.tuning.history_keep, pool.tuning.history_step)
        self.machine = Machine(
            gpu_poll=pool.tuning.gpu_poll,
            disks=Disks((pool.store.slots, pool.store.blocks)))
        self.rates = Rates(pool)
        self.samples = Samples(pool, self.machine)
        self.mounts = []          # disk usage, refreshed every mount_poll
        self.mounts_at = 0.0
        self.aged_at = 0.0        # the last look for copies past their age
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
            self.samples.take(now)
            if now - self.aged_at >= pool.tuning.mount_poll:
                self.aged_at = now
                pool.copies.kept.drop_aged()
            time.sleep(pool.tuning.poll)

    def poll(self, be):
        """Check one backend, and put it in or out of service."""
        with self.polling:
            self._poll_once(be)

    def off_card(self, be):
        """The backend's model leaves the card: out of service at once, and
        no poll puts it back until on_card. It still answers until the swap
        releases or stops it, and a released one answers 503 with two misses
        before down."""
        with self.polling:
            be["off_card"] = True
            if be["up"]:
                self._note_down(be, "off the card")
            self._put_in_service(be, False)

    def on_card(self, be):
        """The backend's model comes on the card: polls may put it back."""
        with self.polling:
            be.pop("off_card", None)

    def _poll_once(self, be):
        self._read_state(be)
        answered = self._ask(be)
        # The log is read even while the backend is down: that is where a
        # crash says why, and the poll where it went down is the only one
        # that sees the line.
        self._read_cache(be)
        up = self._still_up(be, answered) and not be.get("off_card")
        if up and not be["up"]:
            self._note_up(be)
        elif be["up"] and not up:
            self._note_down(be)
        elif not up:
            self._note_down_reason(be)
        self._put_in_service(be, up)

    def _ask(self, be):
        """Read what the backend says about itself. False when it is down, too
        slow to answer, or serves another model."""
        try:
            props = self.pool.link.props(be)
            if props is None:
                return False
            be["slots"] = int(props.get("total_slots") or 1)
            be["n_ctx"] = int(props["default_generation_settings"]["n_ctx"])
            be["model"] = props.get("model_alias") or ""
            if not self._right_model(be):
                return False
            self._read_metrics(be)
            self._read_slots(be)
            return True
        except Exception:
            return False

    def _read_state(self, be):
        """The engine's state now, or None when it did not answer. The
        settings of its last take stay while it does not."""
        try:
            be["state"], settings = state_of(self.pool.link.engine_state(be))
        except Exception:
            be["state"], settings = None, None
        if settings is not None:
            be["engine_settings"] = settings

    @staticmethod
    def _still_up(be, answered):
        """Two misses before down: a loaded box can miss a 3 second deadline
        once, and down sends every waiting turn to another backend. A backend of
        another model is out at once: one turn sent there offers it this
        model's copies."""
        if answered:
            be["misses"] = 0
            return True
        be["misses"] = be.get("misses", 0) + 1
        return be["up"] and be["misses"] < 2 and not be.get("wrong_model")

    def _put_in_service(self, be, up):
        """Say whether turns may use this backend, and wake those that wait."""
        pool = self.pool
        with pool.cv:
            came_back = up and not be["up"] and be.get("seen")
            be["up"] = up
            if not up:
                return
            be["seen"] = True
            # A backend that came back has empty slots. Without this recall
            # refused and the turn read its whole prompt with a good copy on
            # disk.
            if came_back:
                pool.slots.forget_slots(be["name"])
            pool.cv.notify_all()

    def _right_model(self, be):
        """False when the backend serves another model than this pool's. The
        reason is kept, and said once when it first shows."""
        pool = self.pool
        wrong = (f"serves {be['model'] or 'no named model'}, not {pool.model}"
                 if pool.model and be["model"] != pool.model else None)
        if wrong and wrong != be.get("wrong_model"):
            print(f"[router] {be['name']} {wrong}: out of service", flush=True)
        be["wrong_model"] = wrong
        return not wrong

    def _read_metrics(self, be):
        """Read the counters llama-server keeps, for the dashboard."""
        text = self.pool.link.metrics(be)
        if text is None:
            return
        value = counters(text)
        be["counters"] = dict(value)      # raw, so a reset can mark this point
        be["stats"] = stats(self.rates.since_reset(be, value), accepted_positions(text),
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
        """Total what this backend has logged about its cache and memory."""
        watch = self.cache_watch[be["name"]]
        watch.poll()
        be["cache"] = dict(watch.stats)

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
        code is running, and the poll is where the log has just been read.
        The NUMA nodes come from the process that came up."""
        config = self.read_settings(be)
        be["down_reason"] = None
        be["nodes"] = backend_nodes(self.pool.store.pid(be["name"]),
                                    self.machine.nodes)
        self.pool.events.write("up", backend=be["name"],
                               build=config.get("build"), config=config,
                               ctx=be["n_ctx"], nodes=be["nodes"])
        print(f"[router] {be['name']} is up: "
              f"{be['slots']} slots, {be['n_ctx']} ctx each", flush=True)

    @staticmethod
    def _why_down(be):
        """Why a backend is out: the model it serves when that is not this
        pool's, the engine's last failure when it says it failed, or else the
        last error its log showed."""
        failure = (be.get("engine_settings") or {}).get("last_failure") or {}
        said = failure.get("text") if be.get("state") == "failed" else None
        return be.get("wrong_model") or said or (be.get("cache") or {}).get("last_error")

    def _note_down(self, be, reason=None):
        """Remember why a backend went down, from the last error its log
        showed, and write one `down` event for the outage. Downtime is
        otherwise invisible except by inference from the next `up`."""
        reason = reason or self._why_down(be)
        be["down_reason"] = reason
        be["down_since"] = time.time()
        self.pool.events.write("down", backend=be["name"], reason=reason, since=be["down_since"])
        print(f"[router] {be['name']} is down"
              + (f": {reason}" if reason else ""), flush=True)

    def _note_down_reason(self, be):
        """A later error line during an outage is why it is down now. The
        poll reads the log while the backend is down, so this is where a
        `CUDA error` or `failed to allocate` that arrives after the
        transition replaces the reason on record. Held by the caller."""
        reason = self._why_down(be)
        if reason and reason != be.get("down_reason"):
            be["down_reason"] = reason

    def read_mounts(self, now):
        """Free space on the disks the slot files land on, refreshed every
        mount_poll."""
        pool = self.pool
        if now - self.mounts_at < pool.tuning.mount_poll:
            return self.mounts
        rows = pool.store.disks()
        self.mounts, self.mounts_at = rows, now
        return rows
