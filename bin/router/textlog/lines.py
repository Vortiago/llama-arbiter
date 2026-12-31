"""The lines one request becomes in a day's file.

A turn line keeps only the messages that are new since the conversation's
last line in the same file. `after` names that line, and `keep` says how
many of its messages come first. So a client that changes an earlier
message gets a line from the first message that differs. The system prompt
and the tools go in a line of their own, once a file, and a turn line names
them by hash. Each file stands alone: a new file starts every conversation
again.
"""

import hashlib, json, os

# What an image becomes. The type of the part stays.
IMAGE_NOTE = {"image": "left out"}
IMAGE_TYPES = {"image", "image_url", "input_image"}

# The parts kept once a file, by hash.
PARTS = ("system", "tools")


def digest(value):
    """A short hash of a json value."""
    text = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()[:16]


def without_images(value):
    """The value with each image part made a note."""
    if isinstance(value, list):
        return [without_images(item) for item in value]
    if not isinstance(value, dict):
        return value
    if value.get("type") in IMAGE_TYPES:
        return dict(IMAGE_NOTE, type=value["type"])
    return {key: without_images(item) for key, item in value.items()}


def kept_length(old, new):
    """How many messages the two lists share from the start."""
    n = 0
    for a, b in zip(old, new):
        if a != b:
            break
        n += 1
    return n


class Lines:
    """What one file holds so far: each conversation's last turn line, the
    hash of each message it had, and the parts written."""

    def __init__(self):
        self.convs = {}                    # conv -> (line id, hashes)
        self.parts = set()                 # (part, hash)

    def of(self, record):
        """The lines for one record, in the order they go in the file."""
        out, refs = [], {}
        for part in PARTS:
            value = record.get(part)
            if value is None:
                refs[part] = None
                continue
            refs[part] = digest(value)
            if (part, refs[part]) not in self.parts:
                self.parts.add((part, refs[part]))
                out.append({"type": part, "hash": refs[part], part: value})
        messages = record.get("messages") or []
        hashes = [digest(m) for m in messages]
        conv = record.get("conv")
        after, old = self.convs.get(conv, (None, [])) if conv else (None, [])
        keep = kept_length(old, hashes)
        line_id = os.urandom(6).hex()
        if conv:
            self.convs[conv] = (line_id, hashes)
        out.append({
            "type": "turn", "id": line_id, "time": round(record["time"], 3),
            "conv": conv, "model": record.get("model"),
            "build": record.get("build"), "effort": record.get("effort"),
            "path": record.get("path"), "after": after, "keep": keep,
            "messages": without_images(messages[keep:]),
            "system": refs["system"], "tools": refs["tools"],
            "answer": record.get("answer")})
        return out
