"""Everything one run keeps on disk."""

import json, os, queue, shutil, threading, time
from contextlib import contextmanager
from pathlib import Path
from collections import OrderedDict
from ..identity import SHELF_MARKS

# The file in the default model's slot directory that names that model.
DEFAULT_MARK = "default-model"

# Settling a slot file takes both calls. macOS has neither: it cannot be told
# to drop a file's pages.
CAN_DROP_PAGES = hasattr(os, "fdatasync") and hasattr(os, "posix_fadvise")

# Seconds from a settle to its write down. The load of the next conversation
# starts within a second of the save before it, and a write down that has begun
# cannot be stopped.
SETTLE_AFTER = 1.0

# The endings of the files a store keeps: copies and openings, the pin and
# opening maps, and a map while it is written.
STORE_SUFFIXES = (".park", ".json", ".new")


class Store:
    """Everything one run keeps on disk: the parked copies, the openings,
    the two maps that say what they are, and the backend logs.

    A caller names a file. Where that file lives is this class's business.
    Nothing outside it reads a directory, so nothing outside it can be
    pointed at a live router's run/slots.
    """

    def __init__(self, run_dir, block_dir=None, model=None):
        """`model` names a model other than the default, whose files live in
        a folder of that name under each directory. The default model, or
        the one model of a table that names none, keeps the directories
        themselves."""
        self.run = Path(run_dir)
        # A backend writes here under --slot-save-path, so bin/common.sh
        # must name the same directory. llama-server refuses a slot file
        # name with a folder in it, so a model's folder is its backends'
        # whole --slot-save-path.
        self.slots = self.run / "slots"
        # Openings go on the faster disk where there are two, under
        # block_budget. Parked copies stay under the run directory, under
        # park_budget.
        self.blocks = Path(block_dir) if block_dir else self.run / "blocks"
        if model:
            self.slots, self.blocks = self.slots / model, self.blocks / model
        self._settles = queue.SimpleQueue()
        self._settler = None
        self._settler_lock = threading.Lock()
        self.loads = 0                # the restores running now
        self._loads_changed = threading.Condition()

    def __repr__(self):
        return f"Store({str(self.run)!r}, {str(self.blocks)!r})"

    def claim(self, model):
        """Mark the files in this store as the default model's. The first
        start that names a model writes the mark and deletes nothing: the
        files a router that named no model left are that model's. Stops the
        router when the mark names another model, whose backends would refuse
        these files, and each refusal deletes one."""
        marked = self.marked()
        if marked and marked != model:
            raise SystemExit(
                f"[router] the files in {self.slots} belong to model "
                f"{marked}, but DEFAULT_MODEL is {model}. Set DEFAULT_MODEL "
                f"back to {marked}, or move {self.slots} and {self.blocks} "
                f"away and start again")
        if not marked:
            self.slots.mkdir(parents=True, exist_ok=True)
            self.mark.write_text(model + "\n")

    @property
    def mark(self):
        """The file that names the model these files belong to."""
        return self.slots / DEFAULT_MARK

    def marked(self):
        """The model the mark names, or None when there is no mark."""
        try:
            return self.mark.read_text().strip() or None
        except FileNotFoundError:
            return None

    def holds_copies(self):
        """True when a copy or an opening is in the slot directory."""
        return any(self.slots.glob("*.park"))

    def size(self, name):
        """Bytes in one slot file, or 0 when it is gone."""
        try:
            return (self.slots / name).stat().st_size
        except OSError:
            return 0

    def mtime(self, name):
        """When one slot file was last written, or 0 when it is gone."""
        try:
            return (self.slots / name).stat().st_mtime
        except OSError:
            return 0

    def drop(self, name):
        """Delete a slot file, and whatever it points at. Never raises: it
        runs before the turn ticket goes back, and claim_turn has no
        deadline, so a throw here would hold the conversation for the life
        of the process."""
        path = self.slots / name
        try:
            if path.is_symlink():
                path.readlink().unlink(missing_ok=True)
            path.unlink(missing_ok=True)
        except OSError as err:
            print(f"[router] could not delete {name}: {err}", flush=True)

    def settle(self, name):
        """Drop a slot file's pages from the page cache, on a worker. The
        backend holds the cache in its own memory, and these pages push the
        model's out. Returns at once: forcing a gigabyte down takes seconds.
        It starts after SETTLE_AFTER, once no load is running.
        Where the OS cannot drop pages (CAN_DROP_PAGES), it does nothing."""
        if not CAN_DROP_PAGES:
            return
        with self._settler_lock:
            if self._settler is None:
                self._settler = threading.Thread(target=self._run_settles,
                                                 name="settle", daemon=True)
                self._settler.start()
        self._settles.put((time.monotonic() + SETTLE_AFTER, name))

    @contextmanager
    def loading(self):
        """A backend reads a slot file inside this. No write down starts
        until it ends: the two share a disk, and a turn waits for the load."""
        with self._loads_changed:
            self.loads += 1
        try:
            yield
        finally:
            with self._loads_changed:
                self.loads -= 1
                self._loads_changed.notify_all()

    def _run_settles(self):
        while True:
            due, name = self._settles.get()
            time.sleep(max(0.0, due - time.monotonic()))
            with self._loads_changed:
                self._loads_changed.wait_for(lambda: not self.loads)
            try:
                fd = os.open(self.slots / name, os.O_RDONLY)
            except OSError:
                continue                  # deleted since: nothing to drop
            try:
                os.fdatasync(fd)          # DONTNEED skips a dirty page
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except Exception as err:
                print(f"[router] could not settle {name}: {err}", flush=True)
            finally:
                os.close(fd)

    def link_block(self, name):
        """Point the slot directory at a block on the faster disk. A backend
        takes a bare filename under --slot-save-path and rejects a directory
        in it, so a link is the only way to put one file elsewhere."""
        link = self.slots / name
        try:
            self.slots.mkdir(parents=True, exist_ok=True)
            self.blocks.mkdir(parents=True, exist_ok=True)
        except OSError as err:
            print(f"[router] cannot make {self.slots} and {self.blocks}, "
                  f"keeping blocks with the rest: {err}", flush=True)
            return
        if link.is_symlink() or link.exists():
            # missing_ok, as drop above: the test and the unlink are two
            # syscalls, and every other thread's sweep deletes slot files. A
            # raise here escapes Builder.read before its try and answers a
            # client whose prompt had already been read with a 502.
            link.unlink(missing_ok=True)
        # Absolute: the kernel resolves a relative target against the link's
        # directory.
        link.symlink_to(self.blocks.resolve() / name)

    def parked_names(self):
        """Every parked copy the last run left, oldest first. Drops a link
        whose target is already gone."""
        if not self.slots.is_dir():
            return []
        names = []

        def when(path):
            """A file deleted between the glob and here sorts first and is
            dropped by the loop below. Unguarded, one unlinked copy raised
            FileNotFoundError out of the whole startup adoption."""
            try:
                return path.lstat().st_mtime
            except OSError:
                return 0

        for found in sorted(self.slots.glob("*.park"), key=when):
            if found.exists():
                names.append(found.name)
            else:
                found.unlink(missing_ok=True)   # a dangling link
        return names

    def read_pins(self):
        """The pin rows the last run wrote."""
        return self._rows(self.slots / "pins.json")

    def write_pins(self, rows):
        return self._write(self.slots / "pins.json", rows)

    def read_openings(self):
        """What the openings earned last run."""
        return self._rows(self.slots / "openings.json")

    def write_openings(self, rows):
        return self._write(self.slots / "openings.json", rows)

    @staticmethod
    def _rows(path):
        """The rows the last run wrote, or [] when there are none to trust."""
        try:
            kept = json.loads(path.read_bytes())
        except Exception:
            return []             # no file, or one we cannot trust
        return kept if isinstance(kept, list) else []

    @staticmethod
    def _write(path, rows):
        """Write beside the file and rename over it, so half of one can never
        be read back. A half file reads as empty, and adopt then deletes
        every file it vouched for."""
        spare = path.with_suffix(".json.new")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            # Written and forced down before the rename, or the rename can
            # become durable while the bytes are not: an empty pins.json is a
            # delete-everything order, and adopt would drop every copy on
            # disk. The rename alone only rules out reading half of one.
            with open(spare, "w") as handle:
                handle.write(json.dumps(rows, indent=1))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(spare, path)
            return True
        except OSError as err:
            print(f"[router] could not write {path.name}: {err}", flush=True)
            spare.unlink(missing_ok=True)
            return False

    def log(self, name):
        """A backend's own log. The router reads it for the settings that
        backend started with. It also reads the cache lines that appear in no
        other file."""
        return self.run / f"{name}.log"

    def disks(self):
        """Free space on the disks the slot files land on. One row for each
        disk. Slots and blocks are often on the same one."""
        rows, seen = [], set()
        for path in (self.slots, self.blocks):
            try:
                resolved = path.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                usage = shutil.disk_usage(resolved)
                rows.append({"path": str(path), "total": usage.total,
                             "free": usage.free})
            except OSError:
                continue
        return rows


def opening_key(name):
    """The key inside a saved opening's file name, or None if it is not one."""
    for mark in SHELF_MARKS:
        if name.startswith(mark) and name.endswith(".park"):
            return name[len(mark):-len(".park")]
    return None


def shelf_of(name):
    """Which shelf a saved opening's file name puts it on."""
    return "base" if name.startswith("base-") else "deep"


def adopt_files(names, vouched=(), size=None, store=None, *, tuning,
                deep=()):
    """Sort the files the last run left behind, oldest first. A saved
    opening is named after its contents. A conversation's copy is good only
    if the pin file vouches for it. The pin file is asked first, because a
    client can make a key look like an opening."""
    # Said here rather than deep in the loop: the old signature fell back to a
    # module function, and this one has nothing to fall back to. Called with
    # neither, it raised AttributeError on None one screen further down.
    if size is None:
        if store is None:
            raise TypeError("adopt_files needs a size function or a store")
        size = store.size
    openings, bytes_ = OrderedDict(), {}
    parked, spent = [], []
    for name in names:
        if name in vouched:
            parked.append(name)
            continue
        key = opening_key(name)
        # A deep opening only if the last run said where in a message it
        # ends: nothing else can match one.
        if key and (shelf_of(name) == "base" or key in deep):
            openings[key] = name
            bytes_[key] = size(name)
        else:
            spent.append(name)      # an unvouched copy, or a deep cut:
                                    # nothing reads one
    spent += trim_openings(openings, bytes_, budget=tuning.block_budget)
    return openings, bytes_, parked, spent


def trim_openings(openings, bytes_, keep=(), *, budget):
    """Drop openings until they fit the block budget, least useful first: deeper
    cuts before system prompts, then least recently used. One is always
    kept. `keep` names openings being built, which are not on disk yet.
    Returns the file names dropped."""
    order = sorted(openings, key=lambda k: shelf_of(openings[k]) == "base")
    dropped = []
    for key in order:
        if sum(bytes_.values()) <= budget or len(openings) <= 1:
            break
        if key in keep:
            continue
        bytes_.pop(key, None)
        dropped.append(openings.pop(key))
    return dropped


def store_for(model, default, run, block_dir=None):
    """The store of one model. Every model but the default has a folder of
    its own name. Its backends' --slot-save-path names the same folder:
    `python3 -m router.rows` gives them its SLOT_DIR."""
    return Store(run, block_dir, model if model != default else None)
