"""Every conversation the router keeps a record of."""

import time
from collections import OrderedDict
from .conversation import Conversation


class Conversations:
    """The record of each conversation, the one used longest ago first.

    A turn makes a record when it takes a slot. After a restart Kept.adopt
    makes one for each copy the last run left. There is no lock here: see
    Pool."""

    def __init__(self, pool):
        self.pool = pool
        self._records = OrderedDict()

    def get(self, key):
        """The record of this conversation, or None."""
        return self._records.get(key) if key else None

    def __getitem__(self, key):
        return self._records[key]

    def __contains__(self, key):
        return key in self._records

    def __len__(self):
        return len(self._records)

    def __iter__(self):
        return iter(self._records)

    def items(self):
        return self._records.items()

    def values(self):
        return self._records.values()

    def parked(self):
        """(key, record) for each conversation with a parked copy."""
        return [(key, record) for key, record in self._records.items()
                if record.copy is not None]

    def add(self, key, record):
        """Keep this record for this conversation."""
        self._records[key] = record
        return record

    def took_slot(self, key, backend, tokens, turn=None):
        """A turn of this conversation took this backend's slot. Makes the
        record of a new conversation. Returns the record."""
        record = self._records.get(key) or self.add(key, Conversation())
        record.took_slot(backend, tokens, turn, now=time.time())
        self._records.move_to_end(key)
        self._evict()
        return record

    def forget(self, key):
        """Drop the record of a conversation the router keeps nothing of.
        Returns it, or None."""
        return self._records.pop(key, None)

    def _evict(self):
        """Keep max_pins records, least recently used first to go. Never a
        record a save is reading or a turn is still on: evicting one drops its
        copy from the map and its claim from the ledger, and its slot can
        be handed out mid-read. Nor a record whose conversation holds its
        turn: a turn waiting for a slot keeps its claim on the record."""
        pool = self.pool
        while len(self._records) > pool.tuning.max_pins:
            victim = next((key for key, record in self._records.items()
                           if not record.parking
                           and not pool.ledger.in_flight(key)
                           and key not in pool.waiting.turns), None)
            if victim is None:
                break
            dropped = self._records.pop(victim)
            if dropped.copy:
                pool.store.drop(dropped.copy.name)   # its copy is orphaned
