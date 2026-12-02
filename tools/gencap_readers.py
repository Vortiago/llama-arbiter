"""The readers of a gencap cell: backends that read a long prompt beside the streams.

A reader reads its prompt cold, in a loop. A second thread polls the reader's
GET /slots, and each answer gives slot 0's n_prompt_tokens_processed at that
moment. A real server answers between two batches, so each sample sits on a
batch boundary. The reader's rate in a span is the tokens over the seconds of
the intervals between samples that lie at least half inside that span.
"""

import http.client
import json
import threading
import time
import urllib.request
from dataclasses import dataclass

# A real server answers a poll only at the next batch boundary, so this only
# keeps an idle reader from being polled in a busy loop.
POLL_SECONDS = 0.25

# The longest wait for the sample that closes a span, before a read has shown
# its batch time. A batch of 512 tokens on a slow reader takes tens of seconds.
BATCH_SECONDS = 60


@dataclass(frozen=True)
class Sample:
    """The tokens slot 0 has read of its read `task`, at monotonic second `at`."""
    at: float
    task: int
    processed: int


@dataclass(frozen=True)
class Rate:
    """A reader's tok/s in a span, and the share of the counted seconds inside the span."""
    tok_s: float
    inside: float


def reader_tok_s(samples, start, end):
    """Tokens over seconds of the intervals of one read that lie at least half inside [start, end].

    An interval is two consecutive samples of the same read. A batch of a slow
    reader is longer than the span, so a rule of whole intervals would count
    none. Nothing, not zero, when no interval counts.
    """
    counted = [(a, b, overlap(a.at, b.at, start, end)) for a, b in zip(samples, samples[1:])
               if a.task == b.task and b.at > a.at]
    counted = [(a, b, inside) for a, b, inside in counted if 2 * inside >= b.at - a.at]
    seconds = sum(b.at - a.at for a, b, _ in counted)
    if not seconds:
        return None
    tokens = sum(b.processed - a.processed for a, b, _ in counted)
    return Rate(tokens / seconds, sum(inside for _, _, inside in counted) / seconds)


def overlap(low, high, start, end):
    return max(0.0, min(high, end) - max(low, start))


def batch_seconds(samples):
    """The longest interval of one read so far: the time one batch takes."""
    intervals = [b.at - a.at for a, b in zip(samples, samples[1:]) if a.task == b.task]
    return max(intervals) if intervals else BATCH_SECONDS


def parse_slot_sample(slots, at):
    """Slot 0 of a GET /slots answer, or nothing before its first read."""
    slot = slots[0]
    if "id_task" not in slot or "n_prompt_tokens_processed" not in slot:
        return None
    return Sample(at, slot["id_task"], slot["n_prompt_tokens_processed"])


class Reader:
    """One reader backend, its read loop and its progress samples."""

    def __init__(self, backend, prompt):
        self.backend = backend
        self.prompt = prompt
        # Written only by the poll thread, read by tok_s() after a repetition.
        self.samples = []
        self.is_done = threading.Event()
        self.threads = [threading.Thread(target=self.read, daemon=True),
                        threading.Thread(target=self.poll, daemon=True)]

    def start(self):
        for thread in self.threads:
            thread.start()

    def stop(self):
        """Stop at once: stopping the backend cuts the read in flight, which no rate needs."""
        self.is_done.set()
        self.backend.stop()
        for thread in self.threads:
            thread.join(timeout=10)

    def tok_s(self, start, end):
        return reader_tok_s(list(self.samples), start, end)

    def wait_for_sample_after(self, at):
        """Wait for the sample that closes the interval over `at`, for one batch time at most."""
        deadline = time.monotonic() + batch_seconds(list(self.samples))
        while time.monotonic() < deadline and not self.is_done.is_set():
            if self.samples and self.samples[-1].at > at:
                return
            time.sleep(POLL_SECONDS)

    def read(self):
        while not self.is_done.is_set():
            try:
                self.backend.complete({"prompt": self.prompt, "n_predict": 1, "cache_prompt": False})
            except (OSError, http.client.HTTPException):
                return  # the stop cut the read in flight

    def poll(self):
        url = f"http://127.0.0.1:{self.backend.port}/slots"
        while not self.is_done.is_set():
            try:
                with urllib.request.urlopen(url, timeout=600) as response:
                    sample = parse_slot_sample(json.load(response), time.monotonic())
            except (OSError, http.client.HTTPException):
                return  # the stop ended the backend
            if sample:
                self.samples.append(sample)
            time.sleep(POLL_SECONDS)
