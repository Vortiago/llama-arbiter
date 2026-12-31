"""The day files of the text log: one file a day, the days before packed
with gzip, and the oldest files deleted when the folder is over its limit."""

import gzip, re, shutil
from pathlib import Path

NAME = re.compile(r"^texts-(\d{8})\.jsonl(\.gz)?$")


def name_of(day):
    return f"texts-{day}.jsonl"


def day_files(directory):
    """The text log's files in the folder, oldest first. Nothing else there
    is read or deleted."""
    try:
        found = [p for p in Path(directory).iterdir() if NAME.match(p.name)]
    except FileNotFoundError:
        return []
    return sorted(found, key=lambda p: p.name)


def pack(path):
    """Pack one day's file with gzip, and delete it. The pack is built in a
    .part file, so a pack that stops half way leaves the old one whole."""
    target = path.with_name(path.name + ".gz")
    part = path.with_name(path.name + ".gz.part")
    try:
        with part.open("wb") as raw:
            if target.exists():
                # The day came again, as after a clock change. gzip reads
                # two members one after the other.
                with target.open("rb") as before:
                    shutil.copyfileobj(before, raw, 1 << 20)
            with path.open("rb") as src, gzip.open(raw, "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
        part.replace(target)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    path.unlink()


class DayFiles:
    """The file of the day the writer is on. One thread uses it."""

    def __init__(self, directory, limit):
        self.directory = Path(directory)
        self.limit = limit
        self.day = None                    # None: no file is open
        self.handle = None
        self.used = 0                      # bytes of every day file

    def open(self, day):
        """Begin writing the file of `day`. Pack the other days first."""
        self.close()
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / name_of(day)
        for old in day_files(self.directory):
            if old.suffix == ".jsonl" and old != path:
                try:
                    pack(old)
                except OSError as err:
                    # Today is written all the same. The next day tries again.
                    print(f"[router] text log: could not pack {old.name}: {err}",
                          flush=True)
        handle = path.open("ab")
        if handle.tell() and not self._ends_whole(path):
            handle.write(b"\n")            # a line that broke off before
        self.handle, self.day = handle, day
        self.used = sum(p.stat().st_size for p in day_files(self.directory))
        self._trim()

    def write(self, data):
        self.handle.write(data)
        self.handle.flush()
        self.used += len(data)
        if self.used > self.limit:
            self._trim()

    def close(self):
        """Close the file. The next write opens it again."""
        handle, self.handle, self.day = self.handle, None, None
        if handle:
            try:
                handle.close()
            except OSError:
                pass

    @staticmethod
    def _ends_whole(path):
        with path.open("rb") as f:
            f.seek(-1, 2)
            return f.read(1) == b"\n"

    def _trim(self):
        """Delete the oldest files until the folder is under its limit. The
        file being written stays."""
        current = name_of(self.day) if self.day else None
        for old in day_files(self.directory):
            if self.used <= self.limit:
                break
            if old.name == current:
                continue
            size = old.stat().st_size
            old.unlink()
            self.used -= size
            print(f"[router] text log over {self.limit / 1e9:g} GB: deleted "
                  f"{old.name}", flush=True)
