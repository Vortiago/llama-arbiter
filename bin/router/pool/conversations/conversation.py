"""The router's record of one conversation."""

import time
from dataclasses import dataclass, field, replace
from .hold import Hold
from .parked_copy import ParkedCopy


@dataclass
class Conversation:
    """One conversation: the conversation's slot, its hold, its parked copy,
    when it last ran, and whether a park reservation holds it.

    Only the named changes below write a field. Every other part reads.
    There is no lock here: see Pool."""

    # The backend whose slot holds its cache, or None. A backend is one slot.
    slot: str | None = None
    hold: Hold = field(default_factory=Hold)
    copy: ParkedCopy | None = None
    # When it last ran. None: the record does not say.
    last: float | None = None
    # A park reservation holds it.
    parking: bool = False

    @classmethod
    def from_copy(cls, copy, last=None):
        """The record of a conversation the router knows only by its copy:
        after a restart, no slot holds anything."""
        return cls(slot=None, hold=copy.hold, copy=copy, last=last)

    # The rules.

    def copy_is_current(self):
        """True when the copy holds the turns the conversation holds."""
        return self.copy is not None and self.copy.is_of(self.hold)

    def copy_will_do(self, tuning):
        """True when the copy is close enough behind that a sweep keeps it.
        See ParkedCopy.will_do."""
        return self.copy is not None and self.copy.will_do(self.hold, tuning)

    def last_used(self):
        """When this conversation last ran. park_budget keeps the copies used
        most recently, so what goes is what nobody has come back to.

        Size is deliberately not in it. Measured over 131 real copies at a
        64 GiB budget: ranking a copy by the tokens it holds against its bytes
        kept 19 of them but only 7 of the 16 conversations in use that week,
        because the big copies of finished work outranked the small ones
        somebody was still typing into. Ranking by when each was last used
        kept 18, and all 16.

        A record that does not say is ranked by when its copy was written."""
        return self.last or (self.copy.at if self.copy else None) or 0

    def aged_out(self, tuning, now=None):
        """Whether this conversation has not run for park_max_age. A record
        that does not say when it last ran is not old, and neither is one
        from a clock that was ahead. The time of its file says nothing: see
        last_used."""
        if tuning.park_max_age <= 0 or not self.last:
            return False
        return (time.time() if now is None else now) - self.last > tuning.park_max_age

    def worth_keeping(self, tuning):
        """Whether a copy of this conversation earns a place on disk.

        Only about storing one. The copy that salvages a read the client gave
        up on is kept whatever it holds: the alternative is reading an hour
        of prompt again from nothing.

        One past park_max_age earns none. Its cache can still be in a slot,
        and copied from there it would only be deleted and copied again."""
        if self.aged_out(tuning):
            return False
        if not tuning.park_min_tokens:
            return True
        return self.hold.tokens - tuning.reply_tokens >= tuning.park_min_tokens

    # The named changes.

    def took_slot(self, backend, tokens, turn, now):
        """A turn took this backend's slot. The cache is in it only if it
        was already: a turn from another backend recalls or reads first. The
        cuts stay until the turn ends."""
        if self.slot != backend:
            self.slot = None
        self.hold = replace(self.hold, tokens=tokens, turns=self.hold.turns + 1,
                            turn=turn)
        self.last = now

    def cache_in(self, backend):
        """Its cache is in this backend's slot now: a read began there, or a
        copy was recalled there."""
        self.slot = backend

    def lost_slot(self):
        """Its slot holds someone else now, or nothing."""
        self.slot = None

    def held(self, cuts):
        """The turn ended, and the slot holds these cuts: (index, key) pairs,
        the opening first."""
        self.hold = replace(self.hold, cuts=frozenset(key for _, key in cuts),
                            opening=cuts[0][1])

    def ran(self, now):
        """A turn of it ended."""
        self.last = now

    def copy_written(self, copy):
        """A park wrote this copy. Returns the file of the copy it took the
        place of, or None."""
        was = self.copy.name if self.copy and self.copy.name != copy.name else None
        self.copy = copy
        return was

    def copy_dropped(self):
        """The copy goes. Returns its file name, or None."""
        name = self.copy.name if self.copy else None
        self.copy = None
        return name

    def park_started(self):
        """A park reservation holds it still."""
        self.parking = True

    def park_ended(self):
        """The park reservation is over, whatever the park did."""
        self.parking = False
