"""What one request waited for before a backend took it."""

import time
from contextlib import contextmanager


class Wait:
    """What one request waited for before a backend took it: its place in
    a queue, and model swaps. Seconds. `arrived` is when it came, and
    `spans` the named parts of the turn with their times, oldest first:
    [why, began, ended] in unix seconds, for the dashboard."""

    def __init__(self):
        self.queue = 0.0
        self.swap = 0.0
        self.arrived = time.time()
        self.spans = []

    def add(self, queue, swap=0.0):
        self.queue += queue
        self.swap += swap

    @contextmanager
    def timed(self, swap_clock, why=None):
        """Add the time spent inside. What swap_clock(), the seconds spent
        swapping so far, grew by meanwhile is swap; the rest is queue. A
        `why` names the wait as a span."""
        began, swapped = time.monotonic(), swap_clock()
        with self.step(why):
            try:
                yield
            finally:
                waited = time.monotonic() - began
                swap = min(waited, swap_clock() - swapped)
                self.add(waited - swap, swap)

    @contextmanager
    def step(self, why):
        """Keep the time spent inside as a span named `why`. None keeps
        nothing, and neither does a span under a millisecond: it did no
        work that a time axis can show."""
        began = time.time()
        try:
            yield
        finally:
            ended = time.time()
            if why is not None and ended - began >= 0.001:
                self.spans.append([why, round(began, 3), round(ended, 3)])

    def fields(self):
        """Milliseconds, as the request event and the reply headers give them."""
        queue, swap = round(1000 * self.queue), round(1000 * self.swap)
        return {"queue_ms": queue, "swap_ms": swap, "wait_ms": queue + swap}
