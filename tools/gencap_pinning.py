"""Where the threads of a gencap backend may run: cpu sets, and the check of a cell's pinning.

llama.cpp has two thread pools: one for a step of one token, and the batch
pool for every step of more (a prefill batch, an MTP verify step). Given
--threads-batch, the batch pool takes no cpu mask and no strictness from
--cpu-range and --cpu-strict, so only --cpu-range-batch and
--cpu-strict-batch pin it (postprocess_cpu_params in common/arg.cpp).
"""

from pathlib import Path


def cpu_set(text):
    """The cpus of a set like 24-31+56-63, or of a kernel list like 0-3,8."""
    cpus = set()
    for part in text.replace("+", ",").split(","):
        low, _, high = part.partition("-")
        cpus.update(range(int(low), int(high or low) + 1))
    return cpus


def batch_pin_flags(cpus, is_strict):
    """The flags that pin the batch pool as the single-token pool is pinned."""
    ranges = [flag for part in cpus.split("+") for flag in ("--cpu-range-batch", part)]
    return [*ranges, "--cpu-strict-batch", "1" if is_strict else "0"]


def read_thread_masks(pid):
    """The allowed cpus of every thread of a process. A thread that ends while read is left out."""
    masks = []
    for task in (Path("/proc") / str(pid) / "task").iterdir():
        try:
            masks.append(parse_allowed((task / "status").read_text()))
        except (OSError, ValueError):
            continue
    return masks


def parse_allowed(status):
    """The Cpus_allowed_list of a /proc/<pid>/task/<tid>/status text."""
    for line in status.splitlines():
        if line.startswith("Cpus_allowed_list:"):
            return cpu_set(line.split(":", 1)[1].strip())
    raise ValueError("expected a Cpus_allowed_list line, found none")


def count_pinned(masks, cpus):
    """Threads held inside the cell's cpus, and threads free to run outside them."""
    inside = sum(1 for mask in masks if mask <= cpus)
    return inside, len(masks) - inside
