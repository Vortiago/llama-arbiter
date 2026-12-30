"""The openings on disk."""

import time
from collections import OrderedDict
from ...identity import short_key
from ...kinds import PARK_OPENING, RECALL_OPENING
from ...protocol.body import start_key
from ...store.files import opening_key, shelf_of, trim_openings
from ...transport import Rejected


class Shelf:
    """Keep the openings that are on disk, and load one into a slot.

    Openings asks start_under and load, and Builder asks keep. At startup
    Pool.adopt calls read_last_run, adopt and save. The dashboard reads
    report, `files` and `sizes`. There is no lock here: see Pool."""

    def __init__(self, pool):
        self.pool = pool
        # Opening key -> its file, least recently used first.
        self.files = OrderedDict()
        self.sizes = {}                # the same keys, and what each takes
        # Deep opening key -> (base key, characters of the message it holds).
        self.starts = {}
        self.loads = {}                # opening key -> times a request loaded it

    def start_under(self, anchor, head):
        """The deepest saved opening that runs under this lead into a message
        starting as this one does. Held under the lock."""
        best = None
        for key, (lead, chars) in self.starts.items():
            if (lead == anchor and key in self.files and len(head) >= chars
                    and start_key(lead, head[:chars]) == key
                    and (best is None or chars > self.starts[best][1])):
                best = key
        return best

    def load(self, key, name, be, slot):
        """Put a saved opening back into a slot."""
        pool = self.pool
        began = time.time()
        try:
            with pool.store.loading():
                pool.link.restore(be, slot, name)
        except Exception as err:
            print(f"[router] opening {key[:8]} failed to load on "
                  f"{be['name']}: {err}", flush=True)
            pool.events.write("load", key=short_key(key), backend=be["name"],
                              slot=slot, ok=False, error=str(err)[:120])
            if isinstance(err, Rejected):
                self._refused(key, name)
            return False
        pool.store.settle(name)
        # Sized: the dashboard draws each file event over its byte count.
        read = pool.store.size(name)
        with pool.cv:
            shelf = None
            if key in self.files:
                self.files.move_to_end(key)  # in use, so keep it longest
                shelf = shelf_of(self.files[key])
            self.loads[key] = self.loads.get(key, 0) + 1
            pool.dashboard.note_file(RECALL_OPENING, key, be, slot, read,
                                     pool.dashboard.flow.turn_at(be["name"], slot))
            loads = self.loads[key]
        self.save()      # a load earns an opening its place
        pool.events.write("load", key=short_key(key), shelf=shelf,
                          backend=be["name"], slot=slot, ok=True,
                          bytes=read, secs=round(time.time() - began, 2),
                          loads=loads)
        print(f"[router] recalled opening {key[:8]} onto {be['name']} "
              f"slot {slot}", flush=True)
        return True

    def _refused(self, key, name):
        """The backend refused the file, so no backend will load it: one
        saved by another llama.cpp state version, for one. The next request
        reads the opening again and keeps a new copy."""
        with self.pool.cv:
            if self.files.get(key) != name:
                return            # another request has dropped or replaced it
            del self.files[key]
            self.sizes.pop(key, None)
            self.starts.pop(key, None)
        self.pool.store.drop(name)
        self.save()
        print(f"[router] dropped opening {key[:8]}: the backend refused "
              f"its file", flush=True)

    def keep(self, key, name, size, be, slot, start=None):
        """Take in an opening that was just saved, and drop what the budget
        has no room for. `start` says where a deep one ends."""
        pool = self.pool
        with pool.cv:
            self.files[key] = name
            self.files.move_to_end(key)      # just read, so the newest
            self.sizes[key] = size
            if start:
                self.starts[key] = start
            pool.dashboard.note_file(PARK_OPENING, key, be, slot, size,
                                     pool.dashboard.flow.turn_at(be["name"], slot))
            # `building` has no file to count yet.
            dropped = trim_openings(self.files, self.sizes,
                                    keep=set(pool.openings.builder.building),
                                    budget=pool.tuning.block_budget)
            for gone in dropped:
                self.starts.pop(opening_key(gone), None)
        pool.store.settle(name)
        for extra in dropped:
            pool.store.drop(extra)
        self.save()

    def report(self):
        """A row for each opening, by shelf, for the dashboard. Held under
        the lock."""
        # Sizes from `sizes`, not a stat each, under the lock.
        def shelf(which, kind):
            return [{"name": key[:8], "file": name, "kind": kind,
                     "bytes": self.sizes.get(key, 0),
                     "loads": self.loads.get(key, 0)}
                    for key, name in self.files.items()
                    if shelf_of(name) == which]
        return {"bases": shelf("base", "system prompt"),
                "deeps": shelf("deep", "shared history")}

    def read_last_run(self, names):
        """Read what each opening earned last run: take over its load count,
        and sort `names`, the files that run left, in its order. Returns
        where each deep opening ends, for adopt."""
        # The order and load count each opening earned last run. Without it
        # the only order is the file mtime, which link_block sets once. An
        # opening the file does not name sorts at the back, by mtime.
        remembered = [row for row in self.pool.store.read_openings()
                      if isinstance(row, dict) and row.get("key")]
        was = {row["key"]: rank for rank, row in enumerate(remembered)}
        self.loads.update({row["key"]: row.get("loads") or 0
                           for row in remembered})
        starts = {row["key"]: (row["base"], row["chars"]) for row in remembered
                  if row.get("base") and isinstance(row.get("chars"), int)}
        names.sort(key=lambda n: was.get(opening_key(n), len(was)))
        return starts

    def adopt(self, files, sizes, starts):
        """Take over the openings the last run left. Held under the lock."""
        self.files, self.sizes = files, sizes
        self.starts = {key: starts[key] for key in files if key in starts}

    def save(self):
        """Write down what each opening has earned, for the next run: the
        shelf order and the load counts."""
        with self.pool.cv:
            rows = [dict({"key": key, "file": name,
                          "loads": self.loads.get(key, 0)},
                         **({"base": self.starts[key][0],
                             "chars": self.starts[key][1]}
                            if key in self.starts else {}))
                    for key, name in self.files.items()]
        self.pool.store.write_openings(rows)
        return len(rows)
