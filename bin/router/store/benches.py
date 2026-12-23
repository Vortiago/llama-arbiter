"""The bench runs that card holds made, for the dashboard's bench view.

A hold (run/exp/*/probe2.sh and its kind) stops the model on the card,
starts a test server on its own port and benches it there. Those requests
never reach the router, so the event log and the stats have none of them.
Each hold writes a folder RUN/exp/<experiment>/e2e/<run>/:

- run.log: what happened. `<config>: survived`, `<config>: CRASHED: why` or
  `<config>: did not come up: why` after a timestamp, and
  `<config> start: N MiB, M MiB` (card memory used, of the total).
- base.json: the command the configs change, {"args": [...], "env": {...}}.
- cfg-<config>.json: the command of one config, written just before it
  starts, so the files' times give the order the configs ran.
- gen-<config>.jsonl: one row per prompt, temperature and round, as
  tools/gen-bench.py writes it.

Only the first round of a gen bench counts. With the n-gram draft on, a
later round meets the same text again and drafts it from the cache: on
23 Dec 2026 that lifted Flash's edit prompt from 8.6 to 20.1 tok/s.
"""

import json, re
from pathlib import Path

# A flag, as opposed to a value such as -1.
FLAG = re.compile(r"^--?[A-Za-z]")
# One part of a gen step, as gen_<part>_ms. gen_wall_ms is the whole step.
PART = re.compile(r"^gen_([a-z]+)_ms$")


def read_runs(root, home=None):
    """Every run under root (RUN/exp), the newest first. Paths under home are
    shown from it: by default the folder that holds RUN, the checkout the
    hold scripts name their paths in."""
    home = Path(home or Path(root).parents[1])
    runs = [read_run(log.parent, f"{log.parts[-4]}/{log.parts[-2]}", home)
            for log in Path(root).glob("*/e2e/*/run.log")]
    return sorted(runs, key=lambda run: run["started"], reverse=True)


def read_run(folder, run_id, home):
    log = folder / "run.log"
    ended = log.stat().st_mtime
    base = read_json(folder / "base.json")
    text = log.read_text(errors="replace")
    configs = []
    for path in sorted(folder.glob("cfg-*.json"), key=lambda p: p.stat().st_mtime):
        command = read_json(path)
        if command is not None:
            name = path.stem[len("cfg-"):]
            configs.append(read_config(folder, name, command, base, text, home))
    started = (folder / "base.json").stat().st_mtime if base is not None else ended
    return {"id": run_id, "started": started, "ended": ended, "configs": configs}


def read_json(path):
    """The file's JSON, or None for a file that is missing or half written."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def read_config(folder, name, command, base, log, home):
    flags = flags_of(command["args"])
    model = flags.get("--alias") or Path(flags.get("--model") or flags.get("-m") or "?").name
    binary = Path(command["args"][0]).parent
    if binary.parts[-2:] == ("build", "bin"):
        binary = binary.parent.parent
    result, why = result_of(name, log)
    card = re.search(rf"^{re.escape(name)} start: (\d+) MiB", log, re.M)
    return {"name": name, "model": model, "build": shown(str(binary), home),
            "result": result, "why": why,
            "vram_mib": int(card.group(1)) if card else None,
            "changes": None if base is None else changes(command, base, home),
            "gen": gen_numbers(folder / f"gen-{name}.jsonl")}


def flags_of(args):
    """{flag: value} of a command's arguments after the program. A flag with
    no value has the value ""."""
    flags, words = {}, args[1:]
    for i, word in enumerate(words):
        if FLAG.match(word):
            following = words[i + 1] if i + 1 < len(words) else None
            flags[word] = following if following is not None and not FLAG.match(following) else ""
    return flags


def changes(command, base, home):
    """What a config's command changes from the base: flags and environment
    variables that it sets to another value, and those it leaves out."""
    flags, was = flags_of(command["args"]), flags_of(base["args"])
    env, had = command["env"], base["env"]
    said = [f"{flag} {shown(value, home)}".rstrip() for flag, value in flags.items()
            if was.get(flag) != value]
    said += [f"without {flag}" for flag in was if flag not in flags]
    said += [f"{key}={shown(value, home)}" for key, value in env.items() if had.get(key) != value]
    said += [f"without {key}" for key in had if key not in env]
    return said


def shown(value, home):
    """A value with the checkout's paths written from the checkout."""
    return value.replace(f"{home}/", "")


def result_of(name, log):
    """(result, why) of a config, from run.log. None for a config that has
    no result yet: one still running, or a hold that was stopped."""
    said = re.search(rf"^\[[^\]]*\] {re.escape(name)}: (survived|CRASHED: |did not come up: )(.*)$",
                     log, re.M)
    if not said:
        return None, None
    what, why = said.groups()
    return {"survived": "survived", "CRASHED: ": "crashed"}.get(what, "did not start"), why or None


def gen_numbers(path):
    """The first round of a config's gen bench, per temperature, or None
    with no gen bench."""
    try:
        text = path.read_text()
    except OSError:
        return None
    rows = []
    for line in text.splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass                       # a line the bench is still writing
    first = [r for r in rows if r.get("rep") == 0]
    if not first:
        return None
    largest = max(r["prompt_tokens"] for r in first)
    read = [r["prompt_tps"] for r in first if r["prompt_tokens"] == largest]
    temps = sorted({r["temp"] for r in first})
    return {"reps": 1 + max(r["rep"] for r in rows),
            "temps": [temp_numbers(t, [r for r in first if r["temp"] == t]) for t in temps],
            "prefill": {"tokens": largest, "tps": sum(read) / len(read)}}


def temp_numbers(temp, rows):
    steps = sum(r["gen_steps"] for r in rows)
    drafted = sum(r.get("draft_n") or 0 for r in rows)     # null with no draft
    parts = {}
    for r in rows:
        for key, ms in r.items():
            part = PART.match(key)
            if part and part.group(1) != "wall":
                parts[part.group(1)] = parts.get(part.group(1), 0) + ms
    return {"temp": temp,
            "tps": sum(r["gen_tps"] for r in rows) / len(rows),
            "ms_step": sum(r["gen_wall_ms"] for r in rows) / steps if steps else None,
            "tok_step": sum(r["predicted_n"] for r in rows) / steps if steps else None,
            "acceptance": (sum(r.get("draft_n_accepted") or 0 for r in rows) / drafted
                           if drafted else None),
            "parts": {part: ms / steps for part, ms in parts.items()} if steps else {},
            "prompts": [[r["prompt"], r["gen_tps"]] for r in rows]}
