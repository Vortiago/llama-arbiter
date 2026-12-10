"""Several models that take turns on the card.

Only one model is loaded at a time. Each model has its own backends and its
own Pool, with its own RUN and BLOCK_DIR, because a saved slot or opening
only loads on the model that made it. The router reads the "model" field of
each request and holds the request until that model is loaded:

- A request for the loaded model, or one naming no known model, goes on.
- A request for another model waits. The swap runs when the loaded model has
  no request running. If such a request has waited max_wait seconds, the
  loaded model takes no new requests, so its running ones end and the swap
  comes. One swap serves every waiting request of that model.

The swap itself is __main__'s: park the conversations, restart the backends
on the other model, and point the server at that model's Pool.
"""
import collections
import threading
import time


class Models:
    def __init__(self, models, loaded, swap, max_wait=300.0, on_swap=None):
        """models: model set -> model id, as the backend reports it.
        swap(old, new) loads the new model and raises if it did not come up.
        on_swap(record) gets each swap's record, for the event log."""
        if loaded not in models:
            raise ValueError(f"loaded model {loaded!r} is not one of {sorted(models)}")
        self.models = dict(models)
        self.loaded = loaded
        self.swap = swap
        self.on_swap = on_swap
        self.max_wait = float(max_wait)
        self.cv = threading.Condition()
        self.running = 0
        self.waiting = {m: [] for m in models}   # arrival times, oldest first
        self.swapping = None                     # the model a swap is loading
        self.failed = {}                         # model -> (when, message)
        self.swaps = collections.deque(maxlen=50)
        self.names = {}
        for name, mid in self.models.items():
            for alias in (name, mid, mid.removesuffix("-mtp")):
                self.names[alias.lower()] = name

    def model_set(self, name):
        """The model a request names, or None for no known model."""
        if not isinstance(name, str):
            return None
        return self.names.get(name.strip().lower())

    def _closed(self, now):
        """The loaded model takes no new work: another has waited too long."""
        return any(times and now - times[0] >= self.max_wait
                   for m, times in self.waiting.items() if m != self.loaded)

    def _next(self):
        """The model to load next: the one whose request waited longest."""
        heads = [(times[0], m) for m, times in self.waiting.items()
                 if times and m != self.loaded]
        return min(heads)[1] if heads else None

    def enter(self, want):
        """Block until `want` (None: any) is loaded and open. Returns None to go
        on, then call leave(); or an error message when the swap failed."""
        with self.cv:
            key = want or self.loaded
            arrived = time.monotonic()
            self.waiting[key].append(arrived)
            try:
                while True:
                    fail = self.failed.get(want)
                    if fail and arrived <= fail[0]:
                        return fail[1]
                    if self.swapping is None and not self._closed(time.monotonic()) and \
                            (want is None or want == self.loaded):
                        self.running += 1
                        return None
                    if self.swapping is None and self.running == 0 and \
                            want == self._next():
                        self._swap_to(want)
                        continue
                    self.cv.wait(0.1)
            finally:
                self.waiting[key].remove(arrived)
                self.cv.notify_all()

    def leave(self):
        with self.cv:
            self.running -= 1
            self.cv.notify_all()

    def _swap_to(self, new):
        """Called with the lock held; drops it while the swap runs."""
        old, started = self.loaded, time.monotonic()
        self.swapping = new
        self.cv.release()
        error = None
        try:
            self.swap(old, new)
        except Exception as e:   # noqa: BLE001 - any failure goes to the waiters
            error = f"loading {new} failed: {e}"
            try:
                self.swap(new, old)
            except Exception as e2:   # noqa: BLE001
                error += f"; loading {old} again failed too: {e2}"
        finally:
            self.cv.acquire()
        self.swapping = None
        if error is None:
            self.loaded = new
            self.failed.pop(new, None)
        else:
            self.failed[new] = (time.monotonic(), error)
        now = time.monotonic()
        waiting = self.waiting[new]       # the requests this swap was for
        record = {"from": old, "to": new, "ok": error is None,
                  "seconds": round(now - started, 2),
                  "waiters": len(waiting),
                  "oldest_wait": round(now - waiting[0], 2) if waiting else 0.0,
                  "at": time.strftime("%Y-%m-%d %H:%M:%S"), "error": error}
        self.swaps.append(record)
        print(f"[router] swap {old} -> {new}: "
              + ("done" if error is None else error)
              + f" in {record['seconds']} s", flush=True)
        if self.on_swap:
            self.on_swap(dict(record))
        self.cv.notify_all()

    def status(self):
        with self.cv:
            now = time.monotonic()
            return {"loaded": self.loaded, "models": dict(self.models),
                    "swapping": self.swapping is not None, "swap_to": self.swapping,
                    "waiting": {m: len(t) for m, t in self.waiting.items()},
                    "oldest_wait": {m: round(now - t[0], 1) if t else 0
                                    for m, t in self.waiting.items()},
                    "running": self.running, "max_wait": self.max_wait,
                    "swaps": list(self.swaps)}

    def model_list(self):
        """/v1/models, as llama-server answers it in its own router mode."""
        created = int(time.time())
        with self.cv:
            loaded = self.loaded
        return {"object": "list", "data": [
            {"id": mid, "object": "model", "created": created, "owned_by": "llamacpp",
             "status": {"value": "loaded" if name == loaded else "unloaded"}}
            for name, mid in self.models.items()]}
