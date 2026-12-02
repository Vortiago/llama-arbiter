"""Where the threads of a gencap backend may run: cpu sets, and the check of a cell's pinning.

llama.cpp has two thread pools: one for a step of one token, and the batch
pool for every step of more (a prefill batch, an MTP verify step). Given
--threads-batch, the batch pool takes no cpu mask and no strictness from
--cpu-range and --cpu-strict, so only --cpu-range-batch and
--cpu-strict-batch pin it (postprocess_cpu_params in common/arg.cpp). This
build runs both pools on one OpenMP team, and a pool without a mask leaves
each thread where the other pool put it. So the check below measures where
the CPU time went, not which flags a cell gave.
"""

from dataclasses import dataclass
from pathlib import Path

# A strict backend with more of its CPU time than this on free threads is not
# held to its cpus. The HTTP and helper threads are free and use almost none.
MAX_FREE_SHARE = 0.05


@dataclass(frozen=True)
class Split:
    """A backend's threads and CPU seconds inside its cpus, and outside them."""
    threads_inside: int
    threads_free: int
    cpu_s_inside: float
    cpu_s_free: float

    @property
    def free_share(self):
        total = self.cpu_s_inside + self.cpu_s_free
        return self.cpu_s_free / total if total else 0.0


def cpu_set(text):
    """The cpus of a set like 24-31+56-63, or of a kernel list like 0-3,8."""
    return number_ranges(text.replace("+", ","))


def number_ranges(text):
    """The numbers of ranges joined by commas, like 8080-8083,8090."""
    numbers = set()
    for part in text.split(","):
        low, _, high = part.partition("-")
        numbers.update(range(int(low), int(high or low) + 1))
    return numbers


def batch_pin_flags(cpus, is_strict):
    """The flags that pin the batch pool as the single-token pool is pinned."""
    ranges = [flag for part in cpus.split("+") for flag in ("--cpu-range-batch", part)]
    return [*ranges, "--cpu-strict-batch", "1" if is_strict else "0"]


def read_threads(pid):
    """Each thread of a process: its allowed cpus and its CPU ticks. A thread that ends is left out."""
    threads = {}
    for task in (Path("/proc") / str(pid) / "task").iterdir():
        try:
            threads[task.name] = (parse_allowed((task / "status").read_text()),
                                  parse_ticks((task / "stat").read_text()))
        except (OSError, ValueError):
            continue
    return threads


def parse_ticks(stat):
    """utime plus stime of a /proc stat line."""
    fields = stat[stat.rindex(")") + 2:].split()
    return int(fields[11]) + int(fields[12])


def parse_allowed(status):
    """The Cpus_allowed_list of a /proc/<pid>/task/<tid>/status text."""
    for line in status.splitlines():
        if line.startswith("Cpus_allowed_list:"):
            return cpu_set(line.split(":", 1)[1].strip())
    raise ValueError("expected a Cpus_allowed_list line, found none")


def split_threads(before, after, cpus, ticks_per_second):
    """Split the CPU time a backend used between two reads by where its threads may run now.

    A thread's mask is the one it has at the end: a pool sets it at its first step.
    """
    inside = [tid for tid, (mask, _) in after.items() if mask <= cpus]
    free = [tid for tid in after if tid not in inside]

    def seconds(tids):
        return sum(after[tid][1] - before.get(tid, (None, 0))[1] for tid in tids) / ticks_per_second

    return Split(len(inside), len(free), seconds(inside), seconds(free))
