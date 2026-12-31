"""The maps a run leaves beside its copies: which conversation each copy is
of, and what the openings earned. The next start reads them back."""

import json
import os

CONVERSATIONS = "conversations.json"
# The name the map of conversations had before. A start that finds only
# this one reads it once and writes the new one.
OLD_CONVERSATIONS = "pins.json"
OPENINGS = "openings.json"


def read_conversations(slots):
    """The conversation rows the last run wrote, under `slots`."""
    path, old = slots / CONVERSATIONS, slots / OLD_CONVERSATIONS
    if path.exists() or not old.exists():
        return read_rows(path)
    rows = read_rows(old)
    if write_rows(path, rows):
        old.unlink(missing_ok=True)
    return rows


def read_rows(path):
    """The rows the last run wrote, or [] when there are none to trust."""
    try:
        kept = json.loads(path.read_bytes())
    except Exception:
        return []             # no file, or one we cannot trust
    return kept if isinstance(kept, list) else []


def write_rows(path, rows):
    """Write beside the file and rename over it, so half of one can never
    be read back. A half file reads as empty, and adopt then deletes every
    file it vouched for."""
    spare = path.with_suffix(".json.new")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Written and forced down before the rename, or the rename can
        # become durable while the bytes are not: an empty map is a
        # delete-everything order, and adopt would drop every copy on
        # disk. The rename alone only rules out reading half of one.
        with open(spare, "w") as handle:
            handle.write(json.dumps(rows, indent=1))
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(spare, path)
        return True
    except OSError as err:
        print(f"[router] could not write {path.name}: {err}", flush=True)
        spare.unlink(missing_ok=True)
        return False
