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
23 Dec 2026 that lifted Flash's edit prompt from 8.6 to 20.1 tok/s. The
numbers of that round are gen-bench's own, so the page and gen-bench's
summary agree.
"""

import importlib.util, json, re
from pathlib import Path

# A flag, as opposed to a value such as -1.
FLAG = re.compile(r"^--?[A-Za-z]")
# What run.log says of a config after a timestamp, and the result it means.
RESULTS = {"survived": "survived", "CRASHED: ": "crashed", "did not come up: ": "did not start"}
RESULT = re.compile(rf"^\[[^\]]*\] (\S+): ({'|'.join(map(re.escape, RESULTS))})(.*)$", re.M)
# The card memory used when a config started.
CARD = re.compile(r"^(\S+) start: (\d+) MiB", re.M)

_spec = importlib.util.spec_from_file_location(
    "gen_bench", Path(__file__).resolve().parents[3] / "tools" / "gen-bench.py")
gen_bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen_bench)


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
    was = None if base is None else (flags_of(base["args"]), base["env"])
    said = said_in(log.read_text(errors="replace"))
    configs = []
    for path in sorted(folder.glob("cfg-*.json"), key=lambda p: p.stat().st_mtime):
        command = read_json(path)
        if command is not None:
            name = path.stem[len("cfg-"):]
            configs.append({"name": name, **read_config(command, was, home),
                            "result": None, "why": None, "vram_mib": None, **said.get(name, {}),
                            "gen": gen_numbers(folder / f"gen-{name}.jsonl")})
    started = (folder / "base.json").stat().st_mtime if base is not None else ended
    return {"id": run_id, "started": started, "ended": ended, "configs": configs}


def read_json(path):
    """The file's JSON, or None for a file that is missing or half written."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def said_in(log):
    """What run.log says of each config, by name: its result and why, and the
    card memory used when it started. The first line of each counts. A config
    with no result is still running, or its hold was stopped."""
    said = {}
    for line in CARD.finditer(log):
        said.setdefault(line[1], {}).setdefault("vram_mib", int(line[2]))
    for line in RESULT.finditer(log):
        config = said.setdefault(line[1], {})
        if "result" not in config:
            config.update(result=RESULTS[line[2]], why=line[3] or None)
    return said


def read_config(command, was, home):
    """A config's model and build, and what it changes from the base: was is
    the base's (flags, env), or None with no base."""
    flags = flags_of(command["args"])
    model = flags.get("--alias") or Path(flags.get("--model") or flags.get("-m") or "?").name
    return {"model": model, "build": shown(str(Path(command["args"][0]).parent), home),
            "changes": None if was is None else changes(flags, command["env"], *was, home)}


def flags_of(args):
    """{flag: value} of a command's arguments after the program. A flag with
    no value has the value ""."""
    flags, words = {}, args[1:]
    for i, word in enumerate(words):
        if FLAG.match(word):
            following = words[i + 1] if i + 1 < len(words) else None
            flags[word] = following if following is not None and not FLAG.match(following) else ""
    return flags


def changes(flags, env, was, had, home):
    """What a config changes from the base: flags and environment variables
    that it sets to another value, and those it leaves out."""
    said = [f"{flag} {shown(value, home)}".rstrip() for flag, value in flags.items()
            if was.get(flag) != value]
    said += [f"without {flag}" for flag in was if flag not in flags]
    said += [f"{key}={shown(value, home)}" for key, value in env.items() if had.get(key) != value]
    said += [f"without {key}" for key in had if key not in env]
    return said


def shown(value, home):
    """A value with the checkout's paths written from the checkout."""
    return value.replace(f"{home}/", "")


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
    temps = sorted({r["temp"] for r in first})
    return {"temps": [temp_numbers(t, [r for r in first if r["temp"] == t]) for t in temps],
            "prefill": {"tokens": largest, "tps": gen_bench.median(
                [r["prompt_tps"] for r in first if r["prompt_tokens"] == largest])}}


def temp_numbers(temp, rows):
    """gen-bench's step breakdown of one temperature, pooled over its prompts,
    and the share of drafted tokens accepted."""
    step = next(iter(gen_bench.breakdown(rows).values()), {})
    # Draft counts are null with no draft.
    drafted = {key: sum(r.get(key) or 0 for r in rows) for key in ("draft_n", "draft_n_accepted")}
    return {"temp": temp, "tps": step.get("tps"), "ms_step": step.get("ms_per_step"),
            "tok_step": step.get("tokens_per_step"),
            "acceptance": gen_bench.acceptance(drafted),
            "parts": {part: p["ms_per_step"] for part, p in step.get("parts", {}).items()},
            "prompts": [[r["prompt"], r["gen_tps"]] for r in rows]}
