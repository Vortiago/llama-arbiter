"""Read the text log back: each request's messages, system prompt and
tools, rebuilt from the lines."""

import gzip, json

from .files import day_files
from .lines import PARTS


def lines_of(path):
    """The json lines of one day file. A line that does not parse is
    passed over."""
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rb") as f:
        for raw in f:
            try:
                line = json.loads(raw)
            except ValueError:
                continue
            if isinstance(line, dict):
                yield line


def turns(directory):
    """Every turn in the folder, oldest first, with its whole request.

    Each turn line comes back with `messages`, `system` and `tools` as the
    client sent them, images left out. A turn whose line before it is
    missing is passed over."""
    for path in day_files(directory):
        parts, messages = {}, {}
        for line in lines_of(path):
            kind = line.get("type")
            if kind in PARTS:
                parts[kind, line.get("hash")] = line.get(kind)
                continue
            if kind != "turn":
                continue
            after = line.get("after")
            if after is not None and after not in messages:
                continue
            base = messages[after][:line["keep"]] if after else []
            whole = base + line["messages"]
            messages[line["id"]] = whole
            yield dict(line, messages=whole,
                       **{part: parts.get((part, line.get(part)))
                          for part in PARTS})
