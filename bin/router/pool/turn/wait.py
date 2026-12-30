"""What one request waited for before a backend took it."""

import time
from contextlib import contextmanager


class Wait:
    """What one request waited for before a backend took it: its place in
    a queue, and model swaps. Seconds."""

    def __init__(self):
        self.queue = 0.0
        self.swap = 0.0

    def add(self, queue, swap=0.0):
        self.queue += queue
        self.swap += swap

    @contextmanager
    def timed(self, swap_clock):
        """Add the time spent inside. What swap_clock(), the seconds spent
        swapping so far, grew by meanwhile is swap; the rest is queue."""
        began, swapped = time.monotonic(), swap_clock()
        try:
            yield
        finally:
            waited = time.monotonic() - began
            swap = min(waited, swap_clock() - swapped)
            self.add(waited - swap, swap)

    def fields(self):
        """Milliseconds, as the request event and the reply headers give them."""
        queue, swap = round(1000 * self.queue), round(1000 * self.swap)
        return {"queue_ms": queue, "swap_ms": swap, "wait_ms": queue + swap}
