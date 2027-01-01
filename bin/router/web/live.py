"""The router's status in parts, for the dashboard's live stream.

A part goes out only when it changes. `now` changes each second that a slot
moves, so it is kept small. `turns` holds the turns of the Turns card's window,
and goes out when a turn moves."""

TURNS = ("recent_requests", "recent_files", "cache_choices", "turns_keep")
FILES = ("disk", "openings")
NAMES = ("now", "turns", "machine", "history", "caches", "settings")


def _without(row, *keys):
    return {k: v for k, v in row.items() if k not in keys}


def _files_of(row):
    """What one model keeps, without the disks' free space: that changes when
    the files do not."""
    kept = {k: row[k] for k in FILES if k in row}
    if "disk" in kept:
        kept["disk"] = _without(kept["disk"], "mounts")
    return kept


def _settings_of(row):
    """What one backend runs with: from its log, and the engine's own
    settings under `engine` when it says them."""
    config = dict(row.get("config") or {})
    if row.get("engine_settings"):
        config["engine"] = row["engine_settings"]
    return config


def parts_of(status):
    """The status as {part: its fields}. A field no part names is in `now`, so
    a new one reaches the dashboard."""
    models = status["models"]
    backends = status.get("backends") or []
    now = _without(status, *TURNS, *FILES, "machine", "history", "models", "backends")
    now["backends"] = [_without(be, "config", "engine_settings") for be in backends]
    flow = status.get("flow") or {}
    if flow:
        now["flow"] = {"live": flow.get("live") or []}
    now["models"] = [_without(m, *FILES) for m in models]
    caches = {"models": [dict(_files_of(m), name=m["name"]) for m in models]}
    mounts = {m["name"]: (m.get("disk") or {}).get("mounts") or [] for m in models}
    turns = {k: status[k] for k in TURNS if k in status}
    if flow:
        turns["flow_log"] = flow.get("log") or []
    return {"now": now,
            "turns": turns,
            "machine": dict(status.get("machine") or {}, mounts=mounts),
            "history": status.get("history") or {},
            "caches": caches,
            "settings": {be["name"]: _settings_of(be) for be in backends}}
