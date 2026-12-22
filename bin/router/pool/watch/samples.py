"""The `sample` event: the series a slow question is answered from."""

from .rates import rise


class Samples:
    """Add up what each poll saw, and write it every sample_every polls. The
    10-minute History drops what this keeps.

    The watch loop calls take after each round of polls, and nothing else
    does."""

    def __init__(self, pool, machine):
        self.pool = pool
        self.machine = machine
        self.polls = 0
        self.last_poll = None
        self.last_event = None
        self.counters = {}             # backend name -> what it last read
        self.rises = {}                # backend name -> the rise since the event
        self.charge = {}               # backend name -> its slot-seconds
        # backend name -> [(phase, tg_rate)] the last poll saw. Slot-seconds
        # are charged to this, the earlier poll's phase, as History charges
        # its own `state`.
        self.phases = {}

    def take(self, now):
        """Charge one poll, and write the event when it is due."""
        pool = self.pool
        self.polls += 1
        seconds = now - (self.last_poll or now)
        self.last_poll = now
        with pool.cv:
            for be in pool.backends:
                self._charge_slots(be["name"], seconds)
                self._add_rises(be)
            # The phase this poll saw, for the interval that follows it.
            self.phases = {
                be["name"]: [(s.get("phase"), s.get("tg_rate"))
                             for s in be.get("slots_detail") or []]
                for be in pool.backends if be.get("up")}
        if self.polls % pool.tuning.sample_every == 0:
            self._write(now)

    @staticmethod
    def _charge_empty():
        return {"read": 0.0, "gen": 0.0, "stalled": 0.0}

    def _charge_slots(self, name, seconds):
        """Slot-seconds follow History's rule: between two polls a slot stays
        in the phase the earlier poll saw, so a phase boundary is charged to
        the phase that opened the interval, not the one that closed it."""
        charge = self.charge.setdefault(name, self._charge_empty())
        for phase, rate in self.phases.get(name) or ():
            if phase == "reading":
                charge["read"] += seconds
            elif phase == "generating":
                stalled = rate is not None and rate < self.pool.tuning.stall_rate
                charge["stalled" if stalled else "gen"] += seconds

    def _add_rises(self, be):
        """Counters are cumulative, so the event carries their rise."""
        name, now = be["name"], be.get("counters") or {}
        was = self.counters.get(name)
        if was is not None:
            rises = self.rises.setdefault(name, {})
            for key, value in now.items():
                rises[key] = rises.get(key, 0) + rise(was.get(key, 0), value)
        self.counters[name] = dict(now)

    def _write(self, now):
        """Write what has added up since the last event, and start again."""
        pool = self.pool
        rises, self.rises = self.rises, {}
        charges = {}
        for be in pool.backends:
            name = be["name"]
            charges[name] = {k: round(v, 1) for k, v in self.charge[name].items()}
            self.charge[name] = self._charge_empty()
        # model, seconds and up first: the models view reads them from the
        # head of the row (store/stats.py) and parses nothing else.
        pool.events.write(
            "sample", model=pool.model,
            seconds=round(now - (self.last_event or now), 1),
            up=sum(1 for be in pool.backends if be.get("up")),
            machine=self.machine.gauges(pool.backends),
            counters=rises,
            cache={be["name"]: dict(be.get("cache") or {})
                   for be in pool.backends},
            disk=pool.store.disks(),
            slot_seconds=charges)
        self.last_event = now
