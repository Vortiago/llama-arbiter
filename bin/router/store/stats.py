"""Per-model statistics over time, for the dashboard's models view.

The source is the event log each model's pool writes already
(store/events.py), one directory per model:

- `request`: one per turn. Tokens read, taken from the cache and generated,
  the prefill time and the generate rate.
- `sample`: one a minute while the model's pool runs, which is while the
  model is on the card. `seconds` is the time since the last one.
- `swap`: one per model swap (router/models.py).

The files persist, so the numbers go on across swaps and restarts. Each read
continues where the last stopped, so a call reads only what was appended.
"""

import json, re, threading, time
from pathlib import Path

# range -> (bucket seconds, buckets)
RANGES = {"hour": (60, 60), "day": (1800, 48), "week": (10800, 56), "month": (86400, 30)}
KEEP = 31 * 86400              # the longest range, and a day for the bucket edge

# A turn too short to measure says more about overhead than about speed.
# Qwen4 on 9-10 Dec 2026: reads under 256 tokens ran at about 70 tok/s, reads
# of 256 or more at 255-300 tok/s.
MIN_READ = 256
MIN_GEN = 16

# A sample row is long (machine gauges, cache totals). It starts
# {"ts":...,"event":"sample","seconds":...}: take those two, parse nothing else.
SAMPLE = re.compile(r'^\{"ts":\s*([0-9.]+),\s*"event":\s*"sample",\s*"seconds":\s*([0-9.]+)')
# Which rows to parse. The event name is a quoted value, whatever the spacing.
KIND = re.compile(r'"event":\s*"(sample|request|swap)"')


def percentiles(values):
    """[p10, p50, p90] by nearest rank, or None for no values."""
    if not values:
        return None
    v = sorted(values)
    return [round(v[round(q * (len(v) - 1))], 1) for q in (0.1, 0.5, 0.9)]


class ModelStats:
    def __init__(self, directories, ids=None, name="cache-events", utc_offset=None):
        """directories: model name -> the directory of its event log.
        ids: model name -> the id clients use, where it differs."""
        self.directories = {m: Path(d) for m, d in directories.items()}
        self.ids = dict(ids or {})
        self.name = name
        # Buckets of an hour or more start at local midnight, not UTC's.
        self.utc_offset = (time.localtime().tm_gmtoff if utc_offset is None
                           else utc_offset)
        self.lock = threading.Lock()
        self.offsets = {}          # file -> bytes read
        self.requests = {m: [] for m in self.directories}
        self.samples = {m: [] for m in self.directories}
        self.swaps = []

    # ------------------------------------------------------------ reading
    def _read(self, now):
        oldest = time.strftime("%Y%m%d", time.localtime(now - KEEP))
        for model, directory in self.directories.items():
            for path in sorted(directory.glob(f"{self.name}-*.jsonl")):
                if path.stem[len(self.name) + 1:] >= oldest:
                    self._read_file(model, path)
        cut = now - KEEP
        for rows in (*self.requests.values(), *self.samples.values(), self.swaps):
            while rows and rows[0][0] < cut:
                rows.pop(0)

    def _read_file(self, model, path):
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
                if m:
                    self.samples[model].append((float(m[1]), float(m[2])))
            else:
                try:
                    row = json.loads(raw)
                except ValueError:
                    continue
                if row["event"] == "swap":
                    self.swaps.append((row["ts"], row))
                else:
                    self.requests[model].append((row["ts"], row))
        for rows in (self.requests[model], self.samples[model], self.swaps):
            rows.sort(key=lambda r: r[0])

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
            models = [self._model(m, start, step, count) for m in self.directories]
            swaps = [dict(row, ts=ts) for ts, row in self.swaps if start <= ts < end]
        return {"range": range_name, "ranges": list(RANGES), "step": step,
                "start": start, "end": end, "now": now, "models": models, "swaps": swaps}

    def _model(self, model, start, step, count):
        index = lambda ts: int((ts - start) // step)
        b = {"t": [start + i * step for i in range(count)],
             "requests": [0] * count, "tokens_read": [0] * count,
             "tokens_cached": [0] * count, "tokens_out": [0] * count,
             "card_s": [0.0] * count}
        gen = [[] for _ in range(count)]
        pre = [[] for _ in range(count)]
        clients = {}
        rows = self.requests[model]
        for ts, row in rows:
            i = index(ts)
            if not 0 <= i < count:
                continue
            b["requests"][i] += 1
            b["tokens_read"][i] += row.get("read_prompt_n") or 0
            b["tokens_cached"][i] += row.get("read_cache_n") or 0
            b["tokens_out"][i] += row.get("gen_n") or 0
            if (row.get("gen_n") or 0) >= MIN_GEN and row.get("tg"):
                gen[i].append(row["tg"])
            if (row.get("read_prompt_n") or 0) >= MIN_READ and row.get("pre_ms"):
                pre[i].append(row["read_prompt_n"] / row["pre_ms"] * 1000)
            client = row.get("client") or "other"
            clients[client] = clients.get(client, 0) + 1
        for ts, seconds in self.samples[model]:
            # A sample covers the seconds before it. Split it at bucket edges.
            lo, hi = ts - seconds, ts
            while lo < hi:
                i = index(lo)
                edge = min(hi, start + (i + 1) * step)
                if 0 <= i < count:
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
        return {"name": model, "id": self.ids.get(model, model), "buckets": b,
                "totals": totals, "last_used": rows[-1][0] if rows else None}
