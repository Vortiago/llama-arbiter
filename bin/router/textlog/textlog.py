"""The text log: the text of each request and its answer, kept as
training data for draft models. Off unless TEXT_LOG_DIR names a folder.

A turn hands its record to one writer thread after the answer ends. A full
queue drops the record, and a write that fails drops it too. Each gives one
log line, and the turn goes on as if the log were off.
"""

import json, queue, threading, time
from pathlib import Path

from .files import DayFiles
from .heard import Heard
from .lines import Lines

GIB = 1024 ** 3
LIMIT_GB = 50

# Test requests. A User-Agent that starts with one of these is not logged.
SKIPPED_AGENTS = ("curl/", "Python-urllib/")


class TextLog:
    """The text log of one router. Off when `directory` is None: then it
    starts no thread and writes nothing."""

    def __init__(self, directory=None, limit=LIMIT_GB * GIB, maxsize=64):
        self.on = directory is not None
        self.queue = queue.Queue(maxsize=maxsize)
        self.files = DayFiles(directory, limit) if self.on else None
        self.lines = Lines()
        self.newest = 0.0                  # the latest turn start written
        self.dropped = 0
        if self.on:
            threading.Thread(target=self._run, name="text-log",
                             daemon=True).start()

    @classmethod
    def from_env(cls, env):
        """TEXT_LOG_DIR turns it on. TEXT_LOG_LIMIT_GB is the folder's
        limit, 50 by default."""
        directory = (env.get("TEXT_LOG_DIR") or "").strip()
        if not directory:
            return cls()
        limit = float(env.get("TEXT_LOG_LIMIT_GB") or LIMIT_GB)
        return cls(Path(directory), limit=int(limit * GIB))

    def listen(self, ask, client):
        """A Heard for this turn, or None when nothing of it is kept: the log
        is off, the body has no messages, or a test tool sent it."""
        if not self.on or ask.plan is not None:
            return None
        fields = ask.fields
        if not (isinstance(fields, dict)
                and isinstance(fields.get("messages"), list)):
            return None
        if (client.agent or "").startswith(SKIPPED_AGENTS):
            return None
        return Heard(ask)

    def keep(self, record):
        """Hand one record to the writer. Never blocks, never raises."""
        if not self.on:
            return
        try:
            self.queue.put_nowait(record)
        except queue.Full:
            self.dropped += 1
            print("[router] text log: the queue is full, a turn was not "
                  "written", flush=True)

    def flush(self, timeout=None):
        """Wait until every record handed in so far is written or dropped.
        False when `timeout` seconds ran out first."""
        deadline = None if timeout is None else time.monotonic() + timeout
        done = self.queue.all_tasks_done
        with done:
            while self.queue.unfinished_tasks:
                left = None if deadline is None else deadline - time.monotonic()
                if left is not None and left <= 0:
                    return False
                done.wait(left)
        return True

    def _run(self):
        while True:
            record = self.queue.get()
            try:
                self._write(record)
            except Exception as err:
                # The next record opens the file again and starts every
                # conversation again, so no line names one that is lost.
                self.files.close()
                print(f"[router] text log: could not write: {err}", flush=True)
            finally:
                self.queue.task_done()

    def _write(self, record):
        # The day never moves back: a turn that began before midnight and
        # ends after a later one must not open yesterday's file again.
        self.newest = max(self.newest, record["time"])
        day = time.strftime("%Y%m%d", time.localtime(self.newest))
        if day != self.files.day:
            self.files.open(day)
            self.lines = Lines()
        self.files.write(b"".join(
            json.dumps(line, separators=(",", ":")).encode() + b"\n"
            for line in self.lines.of(record)))
