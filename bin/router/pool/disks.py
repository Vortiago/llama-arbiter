"""How fast the disks read and write, from the kernel's own counters."""

import os
from pathlib import Path

SECTOR = 512      # what /proc/diskstats counts in, whatever the disk uses


def disk_bytes(text):
    """/proc/diskstats -> {(major, minor): (bytes read, bytes written)}."""
    out = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 10:
            out[int(parts[0]), int(parts[1])] = (int(parts[5]) * SECTOR,
                                                 int(parts[9]) * SECTOR)
    return out


def speeds(before, after, seconds):
    """(read, write) in bytes a second between two counts, or None for each."""
    if before is None or seconds <= 0:
        return None, None
    return tuple(max(0, round((new - old) / seconds))
                 for old, new in zip(before, after))


def mount_of(folder):
    """The top folder of the disk that holds this one, made or not."""
    folder = Path(folder).resolve()
    while not os.path.ismount(folder):
        folder = folder.parent
    return folder


class Disks:
    """The disks under some folders, sampled beside the backend poll. A folder
    on no disk, such as one in a tmpfs, is left out."""

    def __init__(self, folders=(), stats=Path("/proc/diskstats")):
        self.stats = stats
        self.mounts = {}          # (major, minor) -> the disk's top folder
        for mount in map(mount_of, folders):
            device = os.stat(mount).st_dev
            self.mounts[os.major(device), os.minor(device)] = str(mount)
        self.at, self.moved = 0.0, {}
        self.speed = {}           # a disk's top folder -> (read, write)

    def sample(self, now):
        try:
            moved = disk_bytes(self.stats.read_text())
        except (OSError, ValueError):
            moved = {}
        self.speed = {
            mount: speeds(self.moved.get(device), moved[device], now - self.at)
            for device, mount in self.mounts.items() if device in moved}
        self.at, self.moved = now, moved

    def gauges(self):
        """The series the history keeps, in bytes a second."""
        return {f"disk.{mount}.{way}": value for mount, speed in self.speed.items()
                for way, value in zip(("read", "write"), speed)}

    def report(self):
        return [{"path": mount, "read": read, "write": write}
                for mount, (read, write) in self.speed.items()]
