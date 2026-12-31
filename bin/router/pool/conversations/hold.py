"""What a cache holds."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Hold:
    """What a cache holds. A slot has one, and so has a parked copy.

    Frozen, so a copy can take the slot's hold as it is when the copy is
    reserved, and nothing that runs later changes it."""

    # The prompt's tokens, with reply_tokens of room for the reply.
    tokens: int = 0
    # How many turns of the conversation it holds.
    turns: int = 0
    # The keys of the cuts it covers. None: it does not say.
    cuts: frozenset | None = None
    # The number of the turn it comes from.
    turn: int | None = None
    # The key of the opening it starts with. None: it does not say.
    opening: str | None = None
