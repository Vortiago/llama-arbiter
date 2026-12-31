"""Per-model statistics over time, for the dashboard's models view.

The source is the router's event log (store/events.py), which persists, so
the numbers go on across swaps and restarts:

- `request`: one per turn. Tokens read, taken from the cache and generated,
  the prefill time and the generate rate. `model` names the model that
  served it (pool/turn.py).
- `sample`: one a minute per model's pool. `seconds` is the time since the
  last one, `up` how many of its backends were up. A model's time on the
  card is the time of its samples with a backend up.
- `swap`: one per swap (router/card.py).

A row with no model is the default model's: a router that served one model
wrote none. Each read goes on from where the last one stopped, so a call
reads only what was appended.
"""

import bisect, json, re, statistics, threading, time
from pathlib import Path
from ..kinds import start_of
from .turn_points import columns, read_rate, wait_of, write_rate

# range -> (bucket seconds, buckets)
RANGES = {"hour": (60, 60), "day": (1800, 48), "week": (10800, 56), "month": (86400, 30)}
KEEP = 31 * 86400              # the longest range, and a day for the bucket edge

# A sample row is long (machine gauges, cache totals). Its head holds what is
# needed: take that, parse nothing else. Older rows have no model and no up.
SAMPLE = re.compile(r'^\{"ts":\s*([0-9.]+),\s*"event":\s*"sample",'
                    r'(?:\s*"model":\s*"([^"]*)",)?\s*"seconds":\s*([0-9.]+)'
                    r'(?:,\s*"up":\s*([0-9]+))?')
# Which rows to parse. The event name is a quoted value, whatever the spacing.
KIND = re.compile(r'"event":\s*"(sample|request|swap)"')

# What the view shows of a swap.
SWAP_FIELDS = ("from", "to", "ok", "seconds", "park_seconds", "waiters", "oldest_wait",
               "error")

# The usual swap time looks this many days back. KEEP holds them all.
USUAL_DAYS = 30


def add(rows, row):
    """Keep `rows` in time order: append, or insert by time the rare row
    that came out of order."""
    if rows and row[0] < rows[-1][0]:
        bisect.insort(rows, row, key=lambda r: r[0])
    else:
        rows.append(row)


def usual_swap(swaps, now, days=USUAL_DAYS):
    """{model: the median seconds of the swaps to it that worked}, over the
    last `days`. `swaps` is [(ts, {field: value})] in time order."""
    seconds = {}
    for _, row in swaps[bisect.bisect_left(swaps, (now - days * 86400,)):]:
        if row.get("ok") and row.get("to") and row.get("seconds") is not None:
            seconds.setdefault(row["to"], []).append(row["seconds"])
    return {model: round(statistics.median(v), 1) for model, v in seconds.items()}


def percentiles(values):
    """[p10, p50, p90] by nearest rank, or None for no values."""
    if not values:
        return None
    v = sorted(values)
    return [round(v[round(q * (len(v) - 1))], 1) for q in (0.1, 0.5, 0.9)]


class ModelStats:
    def __init__(self, events, models, default, utc_offset=None, colours=None):
        """events: the router's EventLog, whose files this reads. models: the
        served models in the router's order. default: the model of a row that
        names none. colours: {model: the colour it sets, or None}."""
        self.directory = Path(events.directory) if events.directory else None
        self.name = events.name
        self.models = list(models)
        self.default = default
        self.colours = dict(colours or {})
        # Buckets of an hour or more start at local midnight, not UTC's.
        self.utc_offset = (time.localtime().tm_gmtoff if utc_offset is None
                           else utc_offset)
        self.lock = threading.Lock()
        self.offsets = {}          # file -> bytes read
        # Each list in time order. The files are read in date order and each
        # is written about in time order, so a row goes at the end but for
        # the few that two threads wrote out of order (add).
        # (ts, read, cached, out, tg, pre_ms, client, started, ctx, wait)
        self.requests = {m: [] for m in self.models}
        self.samples = {m: [] for m in self.models}   # (ts, seconds)
        self.swaps = []                                # (ts, {field: value})

    def read_in_background(self, now=None):
        """Read the history now, on a thread: the first read of a month of
        logs takes seconds, and the first dashboard visit need not wait."""
        def run():
            with self.lock:
                self._read(time.time() if now is None else now)
        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        return thread

    # ------------------------------------------------------------ reading
    def _read(self, now):
        if self.directory is None:
            return
        oldest = time.strftime("%Y%m%d", time.localtime(now - KEEP))
        for path in sorted(self.directory.glob(f"{self.name}-*.jsonl")):
            if path.stem[len(self.name) + 1:] >= oldest:
                self._read_file(path)
        cut = now - KEEP
        for rows in (*self.requests.values(), *self.samples.values(), self.swaps):
            del rows[:bisect.bisect_left(rows, (cut,))]

    def _read_file(self, path):
        start = self.offsets.get(path, 0)
        try:
            with path.open("rb") as f:
                f.seek(start)
                chunk = f.read()
        except OSError:
            return
        end = chunk.rfind(b"\n") + 1        # a line still being written waits
        if not end:
            return
        self.offsets[path] = start + end
        for raw in chunk[:end].decode("utf-8", "replace").splitlines():
            kind = KIND.search(raw)
            if not kind:
                continue
            if kind[1] == "sample":
                m = SAMPLE.match(raw)
                if m and (m[4] is None or int(m[4]) > 0):
                    add(self._of(m[2], self.samples), (float(m[1]), float(m[3])))
                continue
            try:
                row = json.loads(raw)
            except ValueError:
                continue
            if row["event"] == "swap":
                add(self.swaps, (row["ts"], {k: row.get(k) for k in SWAP_FIELDS}))
            else:
                add(self._of(row.get("model"), self.requests), (
                    row["ts"], row.get("read_prompt_n") or 0, row.get("read_cache_n") or 0,
                    row.get("gen_n") or 0, row.get("tg"), row.get("pre_ms"),
                    row.get("client") or "other", start_of(row.get("started")) or "other",
                    row.get("ctx"), wait_of(row)))

    def _of(self, model, rows):
        """The list a row of `model` goes in. A model no longer served is
        dropped."""
        return rows.get(model or self.default, [])

    def usual_swap(self, now=None):
        """The usual swap time of each model (usual_swap), read from the log."""
        now = time.time() if now is None else now
        with self.lock:
            self._read(now)
            return usual_swap(self.swaps, now)

    # ------------------------------------------------------------ turns
    def turns(self, range_name=None, now=None):
        """Every kept turn of each model as columns (turn_points.py). A
        range cuts the start to its length back from now."""
        if range_name is not None and range_name not in RANGES:
            raise ValueError(f"no range {range_name!r}: one of {', '.join(RANGES)}")
        now = time.time() if now is None else now
        step, count = RANGES.get(range_name, (KEEP, 1))
        start = now - step * count
        with self.lock:
            self._read(now)
            models = [columns(m, self.requests[m], start) for m in self.models]
        return {"start": start, "now": now, "models": models}

    # ------------------------------------------------------------ summary
    def summary(self, range_name, now=None):
        if range_name not in RANGES:
            raise ValueError(f"no range {range_name!r}: one of {', '.join(RANGES)}")
        now = time.time() if now is None else now
        step, count = RANGES[range_name]
        off = self.utc_offset
        end = ((now + off) // step + 1) * step - off       # the end of the bucket holding now
        start = end - step * count
        with self.lock:
            self._read(now)
            models = [dict(self._model(m, start, step, count),
                           colour=self.colours.get(m)) for m in self.models]
            first = bisect.bisect_left(self.swaps, (start,))
            swaps = [dict(row, ts=ts) for ts, row in self.swaps[first:] if ts < end]
        return {"range": range_name, "step": step, "start": start, "end": end,
                "now": now, "models": models, "swaps": swaps}

    def _model(self, model, start, step, count):
        index = lambda ts: int((ts - start) // step)
        b = {"t": [start + i * step for i in range(count)],
             "requests": [0] * count, "tokens_read": [0] * count,
             "tokens_cached": [0] * count, "tokens_out": [0] * count,
             "card_s": [0.0] * count}
        gen = [[] for _ in range(count)]
        pre = [[] for _ in range(count)]
        clients, starts = {}, {}
        rows = self.requests[model]
        for ts, read, cached, out, tg, pre_ms, client, started, _, _ in rows[bisect.bisect_left(rows, (start,)):]:
            i = index(ts)
            if i >= count:
                break
            b["requests"][i] += 1
            b["tokens_read"][i] += read
            b["tokens_cached"][i] += cached
            b["tokens_out"][i] += out
            if (rate := write_rate(out, tg)) is not None:
                gen[i].append(rate)
            if (rate := read_rate(read, pre_ms)) is not None:
                pre[i].append(rate)
            clients[client] = clients.get(client, 0) + 1
            starts[started] = starts.get(started, 0) + 1
        samples = self.samples[model]
        for ts, seconds in samples[bisect.bisect_left(samples, (start,)):]:
            # A sample covers the seconds before it. Split it at bucket edges.
            lo, hi = max(start, ts - seconds), ts
            while lo < hi:
                i = index(lo)
                if i >= count:
                    break
                edge = min(hi, start + (i + 1) * step)
                b["card_s"][i] += edge - lo
                lo = edge
        b["card_s"] = [round(v, 1) for v in b["card_s"]]
        b["gen_tps"] = [percentiles(v) for v in gen]
        b["pre_tps"] = [percentiles(v) for v in pre]
        totals = {k: sum(b[k]) for k in ("requests", "tokens_read", "tokens_cached", "tokens_out")}
        totals["card_s"] = round(sum(b["card_s"]), 1)
        totals["gen_tps"] = percentiles([v for vs in gen for v in vs])
        totals["pre_tps"] = percentiles([v for vs in pre for v in vs])
        totals["clients"] = clients
        totals["starts"] = starts
        return {"name": model, "buckets": b, "totals": totals,
                "last_used": rows[-1][0] if rows else None}
