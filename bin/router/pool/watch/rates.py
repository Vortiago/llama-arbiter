"""The averages the dashboard shows, counted from the last reset."""

import time


class Rates:
    """Where each backend's counters stood at the last reset.

    A reset comes from the dashboard, and the poll asks since_reset. `since`
    is when it was, or None. There is no lock here: see Pool."""

    # Not running totals, so since_reset leaves them alone. The first five
    # are llama-server's own `gauges` (server-task.cpp). n_tokens_max sits
    # in its `counters` list but is built with std::max.
    GAUGES = ("prompt_tokens_seconds", "predicted_tokens_seconds",
              "requests_processing", "requests_deferred",
              "n_busy_slots_per_decode", "n_tokens_max")

    def __init__(self, pool):
        self.pool = pool
        self.start = {}                # backend name -> its counters then
        self.since = None

    def reset(self, counters=None):
        """Start the averages again from now."""
        pool = self.pool
        with pool.cv:
            self.start = {}
            for be in pool.backends:
                if counters is True:
                    self.start[be["name"]] = dict(be.get("counters") or {})
                elif counters is not None:
                    self.start[be["name"]] = dict(counters)
            self.since = time.time()
        return self.since

    def since_reset(self, be, counters):
        """The counters as they read since the last reset.

        A counter that went backwards means a restart, so it is taken as it
        stands. GAUGES are left alone: subtracting n_tokens_max read 0, and
        n_busy_slots_per_decode went from 2.40 to 0.01, 320-fold off."""
        # `is None`: a backend down at the reset has an empty baseline.
        was = self.start.get(be["name"])
        if was is None:
            return counters
        return {name: now if name in self.GAUGES else rise(was.get(name, 0), now)
                for name, now in counters.items()}


def rise(before, now):
    """How far a counter rose. One that went backwards is a restart, and is
    taken as it stands."""
    return now - before if now >= before else now
