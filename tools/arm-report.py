#!/usr/bin/env python3
"""Compare the arms of a reasoning test, read from the router's event log.

An arm is the reasoning budget and the reasoning effort a session set in
x-reasoning-budget and x-reasoning-effort. For each arm this prints the
sessions, conversations and turns, the thinking and answer tokens of a
turn, the generate and wall time, the tool calls and tool errors, and the
share of turns whose thinking the server cut at the budget.

    python3 tools/arm-report.py [--dir run] [--outcomes outcomes.txt]

A conversation that changed its arm between turns (`arm_changed`) is left
out: its turns ran in two arms. The router does not know whether a task
passed. --outcomes names a file of lines "<session id> <outcome>", where the
session id is the one the runner gave `claude --session-id`. Claude Code
sends it as x-claude-code-session-id on every request, its subagents'
included, and the request event keeps it as `session`.

No dependencies: it reads the JSON lines the router writes.
"""
import argparse, json, os, pathlib, sys
from collections import Counter, defaultdict


def arm_of(row):
    """The arm a request event names, as a label."""
    budget, effort = row.get("reasoning_budget"), row.get("reasoning_effort")
    if budget is None and effort is None:
        return "server default"
    return (f"budget {budget if budget is not None else '-'}"
            f"  effort {effort or '-'}")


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
    """The lines of one arm."""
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
    a = ap.parse_args()

    requests = read_requests(a.dir)
    if not requests:
        print(f"no request events in {a.dir}")
        return 0
    mixed = {r.get("conv") for r in requests if r.get("arm_changed")}
    outcomes = read_outcomes(a.outcomes) if a.outcomes else {}
    arms = defaultdict(list)
    for row in requests:
        if row.get("conv") not in mixed:
            arms[arm_of(row)].append(row)
    if mixed:
        print(f"left out {len(mixed)} conversation(s) that changed their arm")
    for arm, turns in sorted(arms.items()):
        print(f"\n== {arm} ==")
        for line in summarise(turns, outcomes):
            print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
