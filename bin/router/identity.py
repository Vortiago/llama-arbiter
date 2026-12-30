"""What names a conversation, and what its files are called."""

import hashlib, re, time, uuid
from .protocol.body import text_of

def conversation_id(fields):
    """Identify a conversation by its opening: the system messages and the
    first user message. Anything later grows every turn."""
    # A body that is not an object raised before any status line went out.
    if not isinstance(fields, dict):
        return None

    messages = fields.get("messages")
    if isinstance(messages, list):
        opening = []
        for message in messages:
            # A non-dict here raised before any status line went out.
            if not isinstance(message, dict):
                break
            role = message.get("role")
            if role == "assistant":
                break                      # the reply
            text = message.get("content")
            if isinstance(text, list):     # multimodal message
                # The top level of a block, which is what this hash has
                # always read. Every conversation key on disk was made this
                # way, so a different reading here renames every parked copy
                # and orphans it. prompt_cuts sizes a message with
                # content_size instead: a name must never change, and a
                # measure has to be right.
                text = text_of(text)
            opening.append(f"{role}:{text}")
            if role == "user":
                break                      # the first user message
        start = "\n".join(opening)
    elif isinstance(fields.get("prompt"), str):
        start = fields["prompt"]
    else:
        return None
    if not start:
        return None
    return hashlib.sha256(start.encode("utf-8", "replace")).hexdigest()


# Opening file-name prefixes. A conversation key must not start with one.
SHELF_MARKS = ("base-", "deep-")


def once_key():
    """A key for one turn that names no conversation, so its read can be
    carried to a generator. Nothing is kept under it after the reply."""
    return f"once-{uuid.uuid4().hex}"


def copy_is_current(record):
    """True when the copy on disk is of the turn the conversation last ran.
    An older copy is a prefix, not a replacement for a newer one."""
    return bool(record.get("parked")) and record.get("parked_turn") == record.get("turns")


def copy_tokens(record):
    """The tokens the copy on disk holds. The conversation can hold more: a
    sweep keeps a copy a few tokens behind. A record from before this was
    kept says only what the conversation holds."""
    held = record.get("parked_tokens")
    return (record.get("tokens") or 0) if held is None else held


def copy_will_do(record, tuning):
    """True when the copy on disk is fewer than park_min_new_tokens behind
    its conversation, so a sweep keeps it. A prompt that went back is always
    written again: one shorter than the copy, or one without a cut the copy
    holds. So is a copy that does not say which cuts it holds."""
    least = tuning.park_min_new_tokens
    held = record.get("parked_holds")
    if least <= 0 or not record.get("parked") or held is None:
        return False
    if record.get("parked_tokens") is None:
        return False
    new = (record.get("tokens") or 0) - record["parked_tokens"]
    return 0 <= new < least and held <= set(record.get("holds") or ())


def last_used(record):
    """When this conversation last ran. park_budget keeps the copies used
    most recently, so what goes is what nobody has come back to.

    Size is deliberately not in it. Measured over 131 real copies at a
    64 GiB budget: ranking a copy by the tokens it holds against its bytes
    kept 19 of them but only 7 of the 16 conversations in use that week,
    because the big copies of finished work outranked the small ones
    somebody was still typing into. Ranking by when each was last used kept
    18, and all 16.

    A record that does not say is ranked by when its copy was written."""
    return record.get("last") or record.get("parked_at") or 0


def aged_out(record, tuning):
    """Whether this conversation has not run for park_max_age. A record that
    does not say when it last ran is not old, and neither is one from a clock
    that was ahead. The time of its file says nothing: see last_used."""
    if tuning.park_max_age <= 0 or not record.get("last"):
        return False
    return time.time() - record["last"] > tuning.park_max_age


def worth_keeping(record, tuning):
    """Whether a copy of this conversation earns a place on disk.

    Only about storing one. A copy written to carry a turn to another
    instance is transport, and travels whatever it holds; so is the one that
    salvages a read the client gave up on, where the alternative is reading
    an hour of prompt again from nothing.

    One past park_max_age earns none. Its cache can still be in a slot, and
    copied from there it would only be deleted and copied again."""
    if aged_out(record, tuning):
        return False
    if not tuning.park_min_tokens:
        return True
    return (record.get("tokens") or 0) - tuning.reply_tokens >= tuning.park_min_tokens


def file_safe(key):
    """A conversation key that also works as a file name.

    llama.cpp's fs_validate_filename (common/common.cpp) refuses a colon, a
    path separator, a control character, ".." and a name over 255
    characters, with a 400 on every save and restore."""
    keep = "-._"
    safe = "".join(c if c.isalnum() and c.isascii() or c in keep else "-"
                   for c in key).strip("-. ") or "conversation"
    # The tail is kept: keys are prefixed, and ".park" goes on the end.
    while ".." in safe:
        safe = safe.replace("..", ".")
    safe = safe[-200:].strip("-. ") or "conversation"
    return "c-" + safe if safe.startswith(SHELF_MARKS) else safe


def short_key(conv):
    """A conversation key short enough to read. A subagent's key ends in
    its agent id, so both ends show."""
    conv = conv or ""
    return conv[:8] if len(conv) <= 36 else f"{conv[:8]}/{conv[-6:]}"


def _lower(headers):
    """One header map, keyed the way this module asks for them. Written twice,
    the two readers drifted apart the first time either was taught a shape the
    other did not know."""
    return {str(name).lower(): value for name, value in dict(headers).items()}


def session_key(headers):
    """Name the conversation from Claude Code's session headers, or None. A
    subagent runs its own prompt, so it is a separate conversation."""
    lower = _lower(headers)
    session = (lower.get("x-claude-code-session-id") or "").strip()
    if not session:
        return None
    agent = (lower.get("x-claude-code-agent-id") or "").strip()
    # The key names a slot file. A colon is not allowed in one.
    return file_safe(f"{session}-{agent}") if agent else file_safe(session)


def client_kind(headers):
    """Which client sent this, by its user agent, or None."""
    agent = (_lower(headers).get("user-agent") or "").lower()
    if "claude" in agent:
        return "claude-code"
    if "opencode" in agent:
        return "opencode"
    return agent.split("/")[0][:24] or None


CLAUDE_VERSION_RE = re.compile(
    r"claude-cli/(\d{1,4}\.\d{1,4}\.\d{1,6})(?![\w.])")


SESSION_ID_RE = re.compile(r"[0-9A-Za-z-]{8,64}")


def client_facts(headers):
    """What a client says about itself, for the request event: the timeout
    its SDK runs with in seconds, the retry this is, the Claude Code
    version and the session. Only a bounded number, a version pattern or
    an id pattern is kept, never header text, so nothing a header smuggles
    in reaches the log."""
    lower = _lower(headers)
    facts = {
        "client_timeout": _count(lower.get("x-stainless-timeout"), 10 ** 7),
        "client_retry": _count(lower.get("x-stainless-retry-count"), 1000),
    }
    version = CLAUDE_VERSION_RE.search(lower.get("user-agent") or "")
    facts["client_version"] = version.group(1) if version else None
    # Ties a session's conversations together: its subagents send the
    # same id, and a runner sets it with `claude --session-id`.
    session = (lower.get("x-claude-code-session-id") or "").strip()
    facts["session"] = session if SESSION_ID_RE.fullmatch(session) else None
    return {name: value for name, value in facts.items() if value is not None}


def _count(text, most):
    """A whole number from 0 to `most` out of a header, or None."""
    try:
        number = float(text)
    except (TypeError, ValueError):
        return None
    return int(number) if 0 <= number <= most else None


def prompt_key(fields):
    """Name the conversation from prompt_cache_key, or None. OpenCode sends
    it when setCacheKey is on."""
    if not isinstance(fields, dict):
        return None
    key = fields.get("prompt_cache_key")
    if not isinstance(key, str) or not key.strip():
        return None
    return file_safe(key.strip())     # the client chose it
