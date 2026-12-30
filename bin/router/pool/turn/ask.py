"""What one client sent for one turn, as the router reads it."""

from dataclasses import dataclass
from functools import cached_property

from ...identity import conversation_id, prompt_key
from ...protocol.body import fields_of
from ...protocol.dialect import dialect_of


def name_conversation(ask):
    """Which conversation this turn belongs to, and how the router knew it.

    The conversation the client named beats a guess from the prompt, and
    covers /v1/messages, where the system prompt is a separate field. Read it
    as Ask.naming, which decides once per request: a request that waits for
    the card is named for the card's queue and again for its pool.
    """
    if ask.conv:
        return ask.conv, "header"
    named = prompt_key(ask.fields)
    if named:
        return named, "cache_key"
    named = conversation_id(ask.fields)
    return named, ("hash" if named else "none")


@dataclass(frozen=True)
class Ask:
    """What one client sent for one turn, as the router reads it.

    `conv` is the conversation a header named, which beats any guess from the
    prompt. The rest of what a turn needs it reads out of the body.
    """

    path: str
    body: bytes
    conv: str | None = None
    # What a typed question asks for, or None for an ordinary turn. The
    # handler plans it: a body it cannot plan is a 400 the public port owes
    # the client.
    plan: dict | None = None
    # What the client posted, when `body` is not it. A typed question's body
    # is rebuilt from the plan, and what came in is not: a capture of the
    # rebuilt one says nothing about the client. None means `body` is it.
    sent: bytes | None = None

    @cached_property
    def fields(self):
        """The body as json, or None when it is not json. Parsed at the first
        look and never again: a body is megabytes. Every step of the turn
        reads this one, so nothing may change it."""
        return fields_of(self.body)

    naming = cached_property(name_conversation)

    @cached_property
    def dialect(self):
        """The chat protocol the client speaks, chosen once from the path."""
        return dialect_of(self.path)
