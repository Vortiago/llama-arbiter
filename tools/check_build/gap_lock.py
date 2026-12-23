"""The lock file for work on the card, and the files that go before it."""
import fcntl
import time
from pathlib import Path

# The checkout of this file. It can be a worktree, and the sessions that work
# there put their gap files in it, not in the checkout of the live router.
CHECKOUT = Path(__file__).resolve().parents[2]
LOCK = "run/exp/bonsai-opt/gap.lock"
# Another session puts one of these down for its turn between two holds: a
# restart of the router, or work that needs the CPU to itself.
GAP_FILES = ("run/router-restart-wanted", "run/cpu-gap-wanted")


class GapLock:
    def __init__(self, path, root, poll, gap_limit):
        """`gap_limit`: a gap file that nobody serves counts for so many
        seconds in which the lock was free."""
        self.path = Path(path or root / LOCK)
        self.gap_files = [folder / name for folder in {root.resolve(), CHECKOUT} for name in GAP_FILES]
        self.poll, self.gap_limit = poll, gap_limit
        self.waited = {}

    def _gaps(self):
        """The gap files that still count. One that is made again counts anew."""
        found = []
        for path in self.gap_files:
            try:
                found.append((path, path.stat().st_mtime_ns))
            except FileNotFoundError:
                pass
        return [gap for gap in found if self.waited.get(gap, 0) < self.gap_limit]

    def take(self):
        """Wait for the lock. Returns the open file that holds it."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock = open(self.path, "a")
        try:
            while True:
                while gaps := self._gaps():
                    try:
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        fcntl.flock(lock, fcntl.LOCK_UN)
                        for gap in gaps:
                            self.waited[gap] = self.waited.get(gap, 0) + self.poll
                    except BlockingIOError:
                        pass
                    time.sleep(self.poll)
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not self._gaps():
                    return lock
                fcntl.flock(lock, fcntl.LOCK_UN)
        except BaseException:
            lock.close()
            raise
