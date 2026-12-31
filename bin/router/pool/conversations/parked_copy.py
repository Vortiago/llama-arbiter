"""What a park leaves on disk."""

from dataclasses import dataclass, field
from .hold import Hold


@dataclass(frozen=True)
class ParkedCopy:
    """A conversation's cache on disk: the file, its size, when it was
    written, and its hold."""

    name: str
    bytes: int = 0
    at: float | None = None
    hold: Hold = field(default_factory=Hold)

    def is_of(self, hold):
        """True when this copy holds as many turns as `hold`."""
        return self.hold.turns == hold.turns

    def will_do(self, hold, tuning):
        """True when this copy is fewer than park_min_new_tokens behind
        `hold`, so a sweep keeps it. A prompt that went back is always
        written again: one shorter than the copy, or one without a cut the
        copy holds. So is a copy that does not say which cuts it holds."""
        least = tuning.park_min_new_tokens
        if least <= 0 or self.hold.cuts is None:
            return False
        new = hold.tokens - self.hold.tokens
        return 0 <= new < least and self.hold.cuts <= (hold.cuts or frozenset())
