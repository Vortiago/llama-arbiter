"""The worker that writes a copy after the client has its reply."""

import queue, threading, time
from ...backends import prefills
from ...identity import short_key, worth_keeping


class ParkWorker:
    """Write copies one at a time, on a thread of its own.

    A turn calls park_later once it has replied. A stop calls drain, and a
    test calls stop.

    There is no lock here: see Pool."""

    def __init__(self, pool, copies):
        self.pool = pool
        self.copies = copies
        self.jobs = queue.Queue()
        self.thread = None            # starts on the first park, so tests start none
        self.stopping = False         # set by stop, and never unset

    def park_later(self, be, conv, ticket, remove=None, path=None):
        """Copy a cache out of a backend that cannot read it, on a worker: the
        copy runs to gigabytes and the client already has its reply.
        `parking` reserves the record before this returns. The turn ticket
        goes with the job, because the copy replaces the file the next turn
        restores from. Returns False, with the ticket still the caller's,
        when there is nothing to copy."""
        pool = self.pool
        remove = remove or pool.store.drop
        if prefills(be, path):
            return False              # it can be read again here
        with pool.cv:
            if self.stopping:
                return False          # stop has been through: a job now
                                      # would start a worker nothing stops
            record = pool.pins.get(conv) if conv else None
            if not record or record["slot"] is None:
                return False
            if not worth_keeping(record, pool.tuning):
                return False          # shorter to read again than to copy
            if record.get("parking"):
                return False               # a copy is running: two of them
                                           # write the same file at once
            slot = record["slot"]
            record["parking"] = True       # hold it still while it copies
            # The generation travels with the job. A restart between now and
            # the worker waking bumps the backend's, and the save is skipped.
            generation = pool.ledger.generation(be)
            # Under the lock, so a stop sentinel cannot overtake the
            # job: an unbounded Queue.put never blocks.
            self.jobs.put((conv, be, slot, remove, ticket, generation))
            if self.thread is None:
                self.thread = threading.Thread(target=self._run,
                                               name="park", daemon=True)
                self.thread.start()
        return True

    def stop(self):
        """End the park worker once the copies it has are written.

        The loop below blocks on its queue, not on the condition, so the way
        every other loop is stopped cannot reach it. A router exits without
        this; a test that leaves it running holds its pool, its store and its
        directory for the rest of the process.

        Final: park_later refuses after this, so a job arriving late cannot
        start a second worker that nothing is left to stop."""
        with self.pool.cv:
            self.stopping = True
            thread, self.thread = self.thread, None
        if thread is None:
            return
        self.jobs.put(None)          # after the jobs already queued
        thread.join(30)

    def _run(self):
        """Write the queued copies. One worker: two multi-gigabyte writes at
        once only divide the same disk."""
        while True:
            job = self.jobs.get()
            if job is None:               # stop, once the queue is dry
                self.jobs.task_done()
                return
            conv, be, slot, remove, ticket, generation = job
            try:
                self.copies.save_park(conv, be, slot, remove, claim=True,
                                      generation=generation)
            except Exception as err:
                print(f"[router] {short_key(conv)} could not be put away: "
                      f"{err}", flush=True)
            finally:
                # Whatever happened above. claim_turn has no deadline, so a
                # lost ticket wedges the conversation until a restart.
                self.pool.waiting.finish_turn(conv, ticket)
                self.jobs.task_done()

    def _idle(self):
        """No copy is queued, and none is being written: a turn writes the
        ones in its way itself."""
        with self.pool.cv:
            return (self.jobs.unfinished_tasks == 0
                    and not any(self.pool.ledger.copying(be)
                                for be in self.pool.backends))

    def drain(self, timeout=30.0):
        """Wait for the copies to land. For tests and for shutdown."""
        end = time.time() + timeout
        while time.time() < end:
            if self._idle():
                return True
            time.sleep(0.01)
        return self._idle()
