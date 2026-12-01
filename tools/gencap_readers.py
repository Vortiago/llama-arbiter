"""The readers of a gencap cell: backends that read a long prompt beside the streams.

A reader reads its prompt cold, in a loop. A second thread polls the reader's
GET /slots, and each answer gives slot 0's n_prompt_tokens_processed at that
moment. A real server answers between two batches, so each sample sits on a
batch boundary. The reader's rate in a span is the tokens over the seconds
between the samples inside that span.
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


@dataclass(frozen=True)
class Sample:
    """The tokens slot 0 has read of its read `task`, at monotonic second `at`."""
    at: float
    task: int
    processed: int


def reader_tok_s(samples, start, end):
    """Tokens over seconds between consecutive samples of one read, inside [start, end].

    Nothing, not zero, when fewer than two samples of one read fall in the span.
    """
    inside = [s for s in samples if start <= s.at <= end]
    pairs = [(a, b) for a, b in zip(inside, inside[1:]) if a.task == b.task]
    seconds = sum(b.at - a.at for a, b in pairs)
    if not seconds:
        return None
    return sum(b.processed - a.processed for a, b in pairs) / seconds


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
