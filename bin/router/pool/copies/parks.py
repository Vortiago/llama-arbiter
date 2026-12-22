"""Which caches are parked, and when."""

import time
from ...identity import copy_is_current, worth_keeping


class Parks:
    """Find the caches that are only in a slot, and have each one copied.

    A turn calls ensure_parked before anything lands in a slot, and
    park_partial after a read the client gave up on. A stop or a drain calls
    park_all.

    `parking` on a pin holds its record still while it is copied. There is no
    lock here: see Pool."""

    def __init__(self, pool, copies):
        self.pool = pool
        self.copies = copies

    def unparked(self, be):
        """The conversations whose cache is only in a slot on this backend
        and is worth a copy, each with its pin. One mid-turn or being copied
        is left out. Held under the lock."""
        return [(conv, p) for conv, p in self.pool.pins.items()
                if p["backend"] == be["name"] and p["slot"] is not None
                and not p["inflight"] and not p.get("parking")
                and not copy_is_current(p)
                and worth_keeping(p, self.pool.tuning)]

    def wait_for_copy(self, conv, alive=None):
        """Wait while another turn's save of this conversation runs: a recall
        wants the file it writes, and the save deletes the one before it.
        Called with the turn open, so no other save starts after this.
        Returns False when the client left first."""
        pool = self.pool
        with pool.cv:
            while (pool.pins.get(conv) or {}).get("parking"):
                if alive and not alive():
                    return False
                pool.cv.wait(1.0)
        return True

    def ensure_parked(self, be, skip_conv, remove=None):
        """Copy every cache on this backend to disk before a request lands. A
        save reads a slot, so it only works while the cache is still in one.
        Each conversation is tried once, or a save that does not stick loops
        forever."""
        pool = self.pool
        remove = remove or pool.store.drop
        tried = set()
        while True:
            with pool.cv:
                at_risk = [(conv, p) for conv, p in self.unparked(be)
                           if conv != skip_conv and conv not in tried]
                if not at_risk:
                    return
                conv, record = min(at_risk, key=lambda item: item[1]["last"])
                record["parking"] = True       # hold it still while it copies
                slot = record["slot"]
                tried.add(conv)

            self.copies.save_park(conv, be, slot, remove)

    def park_partial(self, conv, be, slot, remove=None):
        """Keep what an abandoned read got through, so the retry starts there.
        Thrown away, a prompt too long for the client's patience is never
        read: every attempt gives up in the same place. Measured once at a
        114,354 token turn, abandoned twice after an hour, two thirds read
        each time."""
        pool = self.pool
        remove = remove or pool.store.drop
        if not conv:
            return False
        with pool.cv:
            record = pool.pins.get(conv)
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
        return self.copies.save_park(conv, be, slot, remove)

    def park_all(self, timeout=None, only=None, budget=None):
        """Copy live caches to disk, so a stop does not throw them away. `only`
        names one backend, for a drain. `budget` is a wall clock across every
        backend: the signal handler gets 90 s from stop-all.sh. A drain passes
        none. Returns how many were copied."""
        timeout = self.pool.tuning.post_timeout if timeout is None else timeout
        stop = time.time() + budget if budget else None
        parked = 0
        for be in self.pool.backends:
            if not be["up"] or (only and be["name"] != only):
                continue
            count, in_time = self._park_backend(be, timeout, stop)
            parked += count
            if not in_time:
                break
        return parked

    def _park_backend(self, be, timeout, stop):
        """Copy the live caches of one backend. A conversation mid-turn is
        skipped: its slot is busy. Each conversation is tried once, or a
        refused save loops forever. A full disk at SIGTERM spun here. Returns
        how many were copied, and False when `stop` came first."""
        pool = self.pool
        parked, tried = 0, set()
        while True:
            with pool.cv:
                live = [(conv, p["slot"]) for conv, p in self.unparked(be)
                        if conv not in tried]
                if not live:
                    return parked, True
                # Asked with work in hand: each save gets what is left.
                each = timeout if stop is None else min(timeout,
                                                        stop - time.time())
                if each <= 0:
                    print(f"[router] out of time with {len(live)} cache(s) "
                          f"still in a slot on {be['name']}", flush=True)
                    return parked, False
                conv, slot = live[0]
                pool.pins[conv]["parking"] = True    # hold it still
                tried.add(conv)
            if self.copies.save_park(conv, be, slot, timeout=each):
                parked += 1
