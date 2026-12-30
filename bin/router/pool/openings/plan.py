"""What is passed on between choosing an opening and reading it."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Prompt:
    """One request's prompt, and the slot it is read into."""
    messages: list
    system: str
    tools: list
    be: dict
    slot: int
    dialect: object                   # the request's protocol
    alive: object = None
    template: dict | None = None      # the request's template options
    turn: int | None = None           # the number of the turn that reads it


@dataclass(frozen=True)
class Start:
    """What the first user message starts with, and an earlier one did too."""
    text: str
    anchor: str                       # the key of all that comes before it
    under: tuple | None               # the base opening, if it ends there


@dataclass(frozen=True)
class Plan:
    """What to do for one request: `load`, `wait`, `read` a system prompt, or
    read on to a `start`."""
    do: str
    key: str
    name: str | None = None           # the file to load
    upto: int = 0                     # how many whole messages to read
    start: Start | None = None
