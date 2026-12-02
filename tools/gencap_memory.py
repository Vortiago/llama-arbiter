"""The memory guard of gencap: a cell must not evict the model from the page cache.

Swap and MemFree are not read: swap may be zram that other work uses, and
says nothing about the bench.
"""

import subprocess
from pathlib import Path

# The KV, the compute buffers and the draft of one process, at the live context.
GIB_PER_PROCESS = 8

# A repetition read with the model partly evicted measures the disk, not the layout.
MAX_MODEL_EVICT_GIB = 8

GIB = 1 << 30


def read_meminfo():
    return parse_meminfo(Path("/proc/meminfo").read_text())


def parse_meminfo(text):
    """Map each /proc/meminfo field to bytes."""
    fields = {}
    for line in text.splitlines():
        name, _, rest = line.partition(":")
        fields[name] = int(rest.split()[0]) * 1024
    return fields


def model_files(model, draft):
    """Every shard of a split model, and the draft."""
    head = model.name.split("-00001-of-")[0]
    files = list(model.parent.glob(f"{head}*.gguf")) + [draft]
    return [path for path in files if path.exists()]


def model_resident_bytes(model, draft):
    """The model's pages in the page cache now, which MemAvailable counts as free."""
    files = model_files(model, draft)
    if not files:
        return 0
    output = subprocess.run(["fincore", "--bytes", "--noheadings", "--output", "RES", *files],
                            check=True, capture_output=True, text=True).stdout
    return parse_fincore(output)


def parse_fincore(output):
    return sum(int(line) for line in output.split())


def refuse_without_memory(meminfo, resident, processes, gib_per_process):
    spare = meminfo["MemAvailable"] - resident
    needed = processes * gib_per_process * GIB
    if spare < needed:
        raise SystemExit(f"expected {needed / GIB:.1f} GiB spare for {processes} processes,"
                         f" found {spare / GIB:.1f} GiB (MemAvailable less the model's resident pages)")


def refuse_eviction(cached_at_start, cached_now, limit_gib):
    evicted = cached_at_start - cached_now
    if evicted > limit_gib * GIB:
        raise RuntimeError(f"expected the model's cached pages to fall by at most {limit_gib:.1f} GiB,"
                           f" found {evicted / GIB:.1f} GiB: the cell evicts the model")
