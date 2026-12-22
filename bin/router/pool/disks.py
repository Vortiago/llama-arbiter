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


def mount_of(folder):
    """The top folder of the disk that holds this one."""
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
        for folder in folders:
            try:
                device = os.stat(folder).st_dev
                self.mounts.setdefault((os.major(device), os.minor(device)),
                                       str(mount_of(folder)))
            except OSError:
                continue
        self.at, self.moved = None, {}
        self.speed = {}           # a disk's top folder -> (read, write)

    def sample(self, now):
        try:
            moved = disk_bytes(self.stats.read_text())
        except (OSError, ValueError):
            moved = {}
        past = now - self.at if self.at is not None else 0
        self.speed = {
            mount: tuple(max(0, round((new - old) / past)) for new, old in
                         zip(moved[device], self.moved[device]))
            if past > 0 and device in self.moved else (None, None)
            for device, mount in self.mounts.items() if device in moved}
        self.at, self.moved = now, moved

    def gauges(self):
        """The series the history keeps, in bytes a second."""
        return {f"disk.{mount}.{way}": value for mount, speed in self.speed.items()
                for way, value in zip(("read", "write"), speed)}

    def report(self):
        return [{"path": mount, "read": read, "write": write}
                for mount, (read, write) in self.speed.items()]
