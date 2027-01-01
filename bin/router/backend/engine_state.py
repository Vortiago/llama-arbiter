"""What an engine's /arbiter/state answer says, for the dashboard.

The answer has the card's state, the build, the last failure and the settings
of the last take. An engine without the route, and llama-server, answer
nothing. Pure: the Link asks, the Watch keeps the answer."""

from ..protocol.body import with_template_effort
from ..protocol.dialect import OPENAI

# Fields of the answer that change on every request, not with a take.
MOMENT = ("state", "last_failed")


def state_of(answer):
    """(the state word, the settings) of an answer, or (None, None) when
    there is no answer to read."""
    if not isinstance(answer, dict) or not isinstance(answer.get("state"), str):
        return None, None
    return answer["state"], {k: v for k, v in answer.items() if k not in MOMENT}


def effort_ends(effort, effort_map):
    """The engine's effort levels, its default, and the level each client
    level ends as: first the router's step (protocol/body.py, with the
    model's effort_map), then the engine's own map. None is a level the
    engine refuses. None for an engine that says no levels."""
    if not (isinstance(effort, dict) and isinstance(effort.get("levels"), list)
            and isinstance(effort.get("from"), dict)):
        return None
    engine = effort["from"]
    asked = list(engine) + [level for level, _ in effort_map if level not in engine]
    return {"levels": effort["levels"], "default": effort.get("default"),
            "ends": [[level, _end(effort, _sent(level, effort_map))] for level in asked]}


def _sent(level, effort_map):
    """The level the router sends for a client level on /v1/chat/completions:
    a level, "none" for thinking off, or None for no level."""
    fields, _, _ = with_template_effort({"reasoning_effort": level}, OPENAI, effort_map)
    template = fields.get("chat_template_kwargs") or {}
    if template.get("enable_thinking") is False:
        return "none"
    return template.get("reasoning_effort")


def _end(effort, sent):
    if sent is None:
        return effort.get("default")
    return effort["from"].get(sent, sent if sent in effort["levels"] else None)
