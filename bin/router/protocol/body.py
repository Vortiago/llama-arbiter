"""Reading a request body: its cuts, its system prompt, its shape.

A turn parses its body once, with fields_of, and every step reads the same
fields. So a step takes any json at all, or None, and never changes what it
was given: a step that changes the request returns new fields.
"""

import hashlib, json
from ..settings import Tuning


def fields_of(body):
    """The json a request body holds, or None when it is not json."""
    try:
        return json.loads(body)
    except Exception:
        return None


def text_of(value):
    """The words in a system prompt, whether it is a string or a list of
    parts."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "".join(part.get("text", "") for part in value
                       if isinstance(part, dict))
    return ""


def content_size(value):
    """How many characters of a message a backend will read.

    Every string it holds, at any depth, because each shape of block keeps
    its words under a different key: `text` on a text part, `content` on a
    tool_result, `input` on a tool call. Naming the keys instead measured the
    two that were named and zero for the rest, so an agentic conversation
    reached no bar and named no cut.

    Base64 image data is left out, for the reason request_cost leaves it out:
    it is hundreds of times longer than what the vision encoder charges for
    it, and one screenshot would carry the bar for a whole conversation.

    Not text_of, which reads the top level of a block and is what names a
    conversation. Changing that one renames every copy on disk."""
    if isinstance(value, str):
        return 0 if value.startswith("data:image/") else len(value)
    if isinstance(value, list):
        return sum(content_size(part) for part in value)
    if isinstance(value, dict):
        size = 0
        for key, part in value.items():
            if (key == "source" and isinstance(part, dict)
                    and str(part.get("media_type", "")).startswith("image/")):
                continue                   # base64, charged by the encoder
            size += content_size(part)
        return size
    return 0


def message_shape(message):
    """Everything about one message that a later request must match. The
    backend renders the whole message, not only its words. Sorted keys and
    compact separators, so the same message gives the same bytes."""
    try:
        return json.dumps(without_ignored(message),
                          sort_keys=True, separators=(",", ":"),
                          default=str).encode()
    except (TypeError, ValueError):
        return text_of(message.get("content")).encode("utf-8", "replace")


# Per-request fields that do not change the rendered prompt.
IGNORED_KEYS = frozenset(("cache_control",))


def without_ignored(value):
    """The same body with IGNORED_KEYS dropped, however deep they sit.
    `cache_control` sits on a content block, not on the message."""
    if isinstance(value, dict):
        return {k: without_ignored(v) for k, v in value.items()
                if k not in IGNORED_KEYS}
    if isinstance(value, list):
        return [without_ignored(v) for v in value]
    return value


def closes(message):
    """True when a template can end a prompt after this message. It refuses
    to end after an assistant tool call: "Cannot continue an assistant
    message that contains tool calls". The tool result that answers it is
    the next cut."""
    if message.get("role") != "assistant":
        return True
    if message.get("tool_calls"):
        return False
    content = message.get("content")
    return not (isinstance(content, list)
                and any(isinstance(part, dict) and part.get("type") == "tool_use"
                        for part in content))


def prompt_cuts(fields, tuning=None):
    """Every point in this request that another request could share. Each
    cut is at a message boundary, hashed onto the cut before it. Returns the
    cuts deepest last, the messages, the system prompt when the request
    keeps it apart, and the tools it declares."""
    tuning = tuning or Tuning()
    if not isinstance(fields, dict):
        return [], [], "", []
    messages = fields.get("messages")
    if not isinstance(messages, list):
        return [], [], "", []

    system = text_of(fields.get("system"))     # /v1/messages keeps it apart
    tools = fields.get("tools")
    tools = tools if isinstance(tools, list) else []
    running = hashlib.sha256()
    # They change what the template writes, so two requests that differ only
    # here share no opening.
    template = fields.get("chat_template_kwargs")
    if template:
        running.update(b"template\x00" + json.dumps(
            template, sort_keys=True).encode("utf-8", "replace"))
    size = 0
    cuts = []
    # The template renders the tools inside the system block. For Claude
    # Code they are most of it: 25 tools and 56,371 characters against 6,111
    # of system prompt.
    written = json.dumps(tools, separators=(",", ":")) if tools else ""
    if system or written:
        # "replace": json allows a lone surrogate, str.encode refuses one.
        running.update(b"system\x00" + system.encode("utf-8", "replace"))
        running.update(b"tools\x00" + written.encode("utf-8", "replace"))
        size += len(system) + len(written)
        # Tools alone are not a prompt: the template refuses an empty one.
        if system and size >= tuning.system_min_chars:
            cuts.append((-1, running.hexdigest()[:16]))   # before any message
    # An openai body carries its system prompt as its first message.
    lead = leading_system(messages)
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            break
        # The whole message, not only its words: two agentic conversations
        # hashed by text_of got the same cut names at every depth.
        running.update(f"{message.get('role')}\x00".encode())
        running.update(message_shape(message))
        size += content_size(message.get("content"))
        bar = tuning.system_min_chars if index < lead else tuning.prefix_min_chars
        if size >= bar and closes(message):
            cuts.append((index, running.hexdigest()[:16]))
    return cuts, messages, system, tools


def deepest_shared(cuts, known):
    """The furthest cut in this request that something else also has."""
    for cut in reversed(cuts):
        if cut[1] in known:
            return cut
    return None


def head_of(messages):
    """The first user message, as (index, text), when only system messages
    come before it and it is plain text. Requests that share a system
    prompt part there first, and it is the one place a long shared start
    inside a message is worth finding."""
    for index, message in enumerate(messages or ()):
        if not isinstance(message, dict):
            return None
        role = message.get("role")
        if role in SYSTEM_ROLES:
            continue
        content = message.get("content")
        if role == "user" and isinstance(content, str):
            return index, content
        return None
    return None


def lead_key(system, tools, lead, template):
    """What comes before the first user message, as a key: the system
    prompt, the tools, the messages before it and the template's options.
    A shared start is only shared under the same lead."""
    said = json.dumps([system, tools, lead, template], sort_keys=True,
                      separators=(",", ":"))
    return hashlib.sha256(said.encode("utf-8", "replace")).hexdigest()[:16]


def shared_start(text, others, least):
    """The text this message starts with that another recent one also starts
    with, ending at a line break, or None when it is shorter than `least`.
    The shortest such start, so that two messages which happen to share more
    do not each make a file nobody else will match."""
    best = None
    for other in others:
        if other == text:
            continue                    # the same message again: a retry
        same = common_prefix(text, other)
        cut = same.rfind("\n") + 1
        if cut >= least and (best is None or cut < best):
            best = cut
    return text[:best] if best else None


def start_key(base_key, text):
    """The name of an opening that runs from a base cut into a message."""
    running = hashlib.sha256(f"{base_key}\x00start\x00".encode())
    running.update(text.encode("utf-8", "replace"))
    return running.hexdigest()[:16]


def common_prefix(first, second):
    """The text two renderings share. It ends where the messages differ."""
    limit = min(len(first), len(second))
    n = 0
    while n < limit and first[n] == second[n]:
        n += 1
    return first[:n]


def request_shape(fields):
    """Describe a request's shape without keeping its text."""
    if not isinstance(fields, dict):
        return None
    messages = fields.get("messages")
    roles = [m.get("role") for m in messages if isinstance(m, dict)] \
        if isinstance(messages, list) else []
    return {"system": type(fields["system"]).__name__ if "system" in fields else None,
            "roles": roles,
            "tools": len(fields.get("tools") or [])}


SYSTEM_ROLES = ("system", "developer")


def leading_system(messages):
    """How many messages at the front of this list are the system prompt."""
    lead = 0
    while lead < len(messages) and isinstance(messages[lead], dict) \
            and messages[lead].get("role") in SYSTEM_ROLES:
        lead += 1
    return lead


def hoist_system(fields):
    """Turn a late system message into a user message, where it stands.
    Returns the fields it was given when there is none.

    The template refuses a system message that is not at the front. Claude
    Code ends every turn with a token counter as a system message. Moved to
    the front it would end the shared prefix a few thousand tokens in."""
    if not isinstance(fields, dict):
        return fields
    messages = fields.get("messages")
    if not isinstance(messages, list):
        return fields

    lead = leading_system(messages)
    later = [m for m in messages[lead:]
             if isinstance(m, dict) and m.get("role") in SYSTEM_ROLES]
    if not later:
        return fields                   # already in order

    return dict(fields, messages=messages[:lead] + [
        dict(m, role="user")
        if isinstance(m, dict) and m.get("role") in SYSTEM_ROLES else m
        for m in messages[lead:]])


def wants_stream(fields):
    """True when the client asked for a streamed reply."""
    return isinstance(fields, dict) and bool(fields.get("stream"))


# The level effort_map gives for no level: the template's default.
DEFAULT_EFFORT = "default"


def with_template_effort(fields, dialect, effort_map=()):
    """The fields with the API's effort field set as the template's
    reasoning_effort, the effort in effect, and the level the client asked
    for when effort_map changed it, else None. The fields are the ones it
    was given when nothing has to be set. The effort in effect is the
    level asked, the level effort_map gives, None for the template's
    default, or "none" where a client turned thinking off.

    On /v1/messages the field is output_config.effort. The router writes
    it into chat_template_kwargs, where prompt_cuts reads it. The server
    copies output_config.effort over that, and refuses a level the template
    does not know, so a level effort_map names replaces the field as well,
    written as it stands. Each pair applies once, to the level asked, and
    "default" is no level. Every other level goes on as it was asked: the
    engine maps it to a level of its model. A reasoning_effort the
    client set in chat_template_kwargs wins, unmapped. The template writes
    the effort into the first system line, so this runs before anything
    reads the prompt: prompt_cuts keys every cut on chat_template_kwargs.

    The other routes are openai_effort's. The dialect says which applies."""
    if not isinstance(fields, dict):
        return fields, None, None
    template = fields.get("chat_template_kwargs")
    template = dict(template) if isinstance(template, dict) else {}
    return dialect.effort(fields, template, effort_map)


def anthropic_effort(fields, template, effort_map):
    """with_template_effort for /v1/messages."""
    if "reasoning_effort" in template:
        return fields, in_effect(template.get("reasoning_effort")), None
    output = fields.get("output_config")
    asked = output.get("effort") if isinstance(output, dict) else None
    mapped = mapped_level(asked, effort_map)
    level = in_effect(mapped or asked)
    if level is None:
        if mapped:                         # a map to the default: send no level
            rest = {k: v for k, v in output.items() if k != "effort"}
            fields = {k: v for k, v in fields.items() if k != "output_config"}
            if rest:
                fields["output_config"] = rest
        return fields, None, asked_if_mapped(asked, mapped)
    template["reasoning_effort"] = level
    fields = dict(fields, chat_template_kwargs=template)
    if mapped:
        fields["output_config"] = {**output, "effort": mapped}
    return fields, level, asked_if_mapped(asked, mapped)


def openai_effort(fields, template, effort_map):
    """with_template_effort for the routes where the server reads a
    top-level reasoning_effort itself. It sets the template's from it, over
    any chat_template_kwargs, and "none" turns the thinking off
    (server-common.cpp). The router keys its cuts on chat_template_kwargs
    alone, so it moves the field there as the server will use it, and the
    cuts name the prompt the server renders."""
    asked = fields.get("reasoning_effort")
    if not isinstance(asked, str) or not asked:
        return fields, in_effect(template.get("reasoning_effort")), None
    fields = dict(fields)
    del fields["reasoning_effort"]
    template.pop("reasoning_effort", None)
    mapped = mapped_level(asked, effort_map)
    level = in_effect(mapped or asked)
    if level == "none":
        template["enable_thinking"] = False
    elif level:
        template["reasoning_effort"] = level
    if template:
        fields["chat_template_kwargs"] = template
    else:
        fields.pop("chat_template_kwargs", None)
    return fields, level, asked_if_mapped(asked, mapped)


def mapped_level(asked, effort_map):
    """The level effort_map gives a requested level, or None when it names
    no such level."""
    if not isinstance(asked, str):
        return None
    return dict(effort_map).get(asked)


def asked_if_mapped(asked, mapped):
    """The level asked, when the map gave the template another one."""
    return asked if mapped not in (None, asked) else None


def in_effect(level):
    """The effort a level comes to: the level itself, or None for no level
    or the default."""
    return level if isinstance(level, str) and level and level != DEFAULT_EFFORT else None


def tool_errors(messages):
    """How many tool results since the last reply say the tool failed, or
    None when there are no messages to read. A turn reports the results of
    the reply before it, so the errors of earlier turns are not counted
    again."""
    if not isinstance(messages, list):
        return None
    errors = 0
    for message in reversed(messages):
        if not isinstance(message, dict) or message.get("role") == "assistant":
            break
        content = message.get("content")
        for block in content if isinstance(content, list) else ():
            if (isinstance(block, dict) and block.get("type") == "tool_result"
                    and block.get("is_error") is True):
                errors += 1
    return errors


# The names llama.cpp reads a token limit from: n_predict and its aliases
# (server-schema.cpp), and max_output_tokens on /v1/responses.
TOKEN_LIMITS = ("n_predict", "max_completion_tokens", "max_tokens",
                "max_output_tokens")


def read_only(fields):
    """The same request, asking for zero tokens. A typed turn reads its
    state with it, and then asks its questions against the slot."""
    if not isinstance(fields, dict):
        return None
    fields = dict(fields)
    fields["stream"] = False          # the answer is thrown away
    fields["verbose"] = True          # so the reply names the slot it used
    fields.pop("stream_options", None)
    # Zero, not one. A generated token lands in the slot, and a restored slot
    # has no checkpoint to rewind to, so the next request re-reads everything.
    # Under every name the body uses: the server ranks them, and one left
    # standing can win over the zero.
    for name in TOKEN_LIMITS:
        if name in fields:
            fields[name] = 0
    if "n_predict" not in fields:
        fields["max_tokens"] = 0
    return fields
