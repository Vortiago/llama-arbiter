#!/usr/bin/env python3
"""Compare sessions by reasoning effort, read from the router's event log.

The effort is the one in effect for a turn, as the request event records
it: low, medium, none, a level EFFORT_MAP gives, or the template's default.
A turn the map changed is apart from one that asked for its level. For
each effort this prints the sessions, conversations and turns, the thinking and answer
tokens of a turn, the generate and wall time, the tool calls and tool
errors, and the share of turns whose thinking the server cut at a budget.

    python3 tools/effort-report.py [--dir run] [--outcomes outcomes.txt]
        [--since "2026-12-03 17:00"] [--until 2026-12-04]

--since and --until take a local date, with or without a time, and keep the
requests from the first up to the second. Use them when the server, its
layout or the clients changed: the log directory holds every earlier day,
and those turns would all count as the default effort.

The router does not know whether a task passed. --outcomes names a file of
lines "<session id> <outcome>", where the session id is the one the runner
gave `claude --session-id`. Claude Code sends it as
x-claude-code-session-id on every request, its subagents' included, and the
request event keeps it as `session`.

No dependencies: it reads the JSON lines the router writes.
"""
import argparse, json, os, pathlib, sys
from collections import Counter, defaultdict
from datetime import datetime

TIME_FORMATS = ("%Y-%m-%d %H:%M", "%Y-%m-%d")


def effort_of(row):
    """The effort a request event names, as a label, with the level asked
    when the router's effort map changed it."""
    label = f"effort {row.get('reasoning_effort') or 'default'}"
    asked = row.get("asked_effort")
    return f"{label}, asked {asked}" if asked else label


def read_requests(where):
    """Every request event in the logs of this directory."""
    rows = []
    for path in sorted(pathlib.Path(where).glob("cache-events-*.jsonl")):
        for line in path.read_text(errors="replace").splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict) and row.get("event") == "request":
                rows.append(row)
    return rows


def local_time(text):
    """The epoch seconds of a local date, with or without a time."""
    for layout in TIME_FORMATS:
        try:
            return datetime.strptime(text, layout).timestamp()
        except ValueError:
            continue
    raise ValueError(f"expected YYYY-MM-DD or 'YYYY-MM-DD HH:MM', got {text!r}")


def in_window(rows, since, until):
    """The requests from `since` up to `until`, each in epoch seconds or None
    for no bound. A bound drops a request that names no time."""
    if since is None and until is None:
        return rows
    return [row for row in rows
            if isinstance(row.get("ts"), (int, float))
            and (since is None or row["ts"] >= since)
            and (until is None or row["ts"] < until)]


def read_outcomes(path):
    """Session id -> outcome, from lines "<session id> <outcome>"."""
    outcomes = {}
    for line in pathlib.Path(path).read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2 and not parts[0].startswith("#"):
            outcomes[parts[0]] = parts[1]
    return outcomes


def mean(values):
    return sum(values) / len(values) if values else None


def numbers(turns, field):
    return [t[field] for t in turns if isinstance(t.get(field), (int, float))
            and not isinstance(t.get(field), bool)]


def fmt(value, digits=1):
    return "n/a" if value is None else f"{value:.{digits}f}"


def summarise(turns, outcomes):
    """The lines of one effort."""
    sessions = {t.get("session") for t in turns if t.get("session")}
    conversations = {t.get("conv") for t in turns}
    thinking = numbers(turns, "thinking_tokens")
    answers = [t["output_tokens"] - t["thinking_tokens"] for t in turns
               if isinstance(t.get("output_tokens"), int)
               and isinstance(t.get("thinking_tokens"), int)]
    cut = [t["budget_hit"] for t in turns
           if isinstance(t.get("budget_hit"), bool)]
    lines = [
        f"  sessions {len(sessions)}  conversations {len(conversations)}"
        f"  turns {len(turns)}",
        f"  thinking tokens a turn {fmt(mean(thinking))}"
        f"  answer tokens a turn {fmt(mean(answers))}",
        f"  generate s {fmt(sum(numbers(turns, 'gen_ms')) / 1000)}"
        f"  wall s {fmt(sum(numbers(turns, 'took')))}",
        f"  tool calls {sum(numbers(turns, 'tool_calls'))}"
        f"  tool errors {sum(numbers(turns, 'tool_errors'))}",
        "  turns cut at the budget "
        + (f"{100.0 * sum(cut) / len(cut):.1f}% of {len(cut)}" if cut
           else "n/a"),
    ]
    if outcomes:
        said = Counter(outcomes[s] for s in sessions if s in outcomes)
        lines.append("  outcomes " + (", ".join(
            f"{outcome} {count}" for outcome, count in sorted(said.items()))
            or "none known"))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.environ.get("CACHE_LOG_DIR")
                    or os.environ.get("RUN")
                    or str(pathlib.Path(__file__).resolve().parent.parent / "run"))
    ap.add_argument("--outcomes", help="lines of '<session id> <outcome>'")
    ap.add_argument("--since", type=local_time, metavar="TIME",
                    help="keep requests from this local time, 'YYYY-MM-DD HH:MM' or a date")
    ap.add_argument("--until", type=local_time, metavar="TIME",
                    help="keep requests before this local time")
    a = ap.parse_args()

    requests = in_window(read_requests(a.dir), a.since, a.until)
    if not requests:
        print(f"no request events in {a.dir} in that time")
        return 0
    outcomes = read_outcomes(a.outcomes) if a.outcomes else {}
    efforts = defaultdict(list)
    for row in requests:
        efforts[effort_of(row)].append(row)
    for effort, turns in sorted(efforts.items()):
        print(f"\n== {effort} ==")
        for line in summarise(turns, outcomes):
            print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
