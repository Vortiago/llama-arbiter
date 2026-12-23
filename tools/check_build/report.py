"""The table of an out folder: one line for each model and check, then the result."""
import json
import shlex

from .steps import read
from .verdict import judge_scores, judge_speed, judge_tools

SETUP = "setup.json"
CHECKS = (("scores", ("scores-large", "scores-small"), lambda large, small: judge_scores({**large, **small})),
          ("tool calls", ("live-tools", "new-tools"), judge_tools),
          ("speed", ("live-speed", "new-speed"), judge_speed))
# The long quality tasks can say more about these two. They say nothing about speed.
QUALITY = ("scores", "tool calls")


def report(out):
    """(text, passed) of an out folder."""
    setup = json.loads((out / SETUP).read_text())
    rows, quality = [], []
    asked = [name for name in setup["rows"] if (out / name).is_dir()]
    for name in asked:
        for kind, steps, judge in CHECKS:
            outcomes = {step: read(out / name, step) for step in steps}
            lost = {step: o.get("error") or o.get("ended", "did not run") for step, o in outcomes.items()
                    if "result" not in o}
            if lost:
                mark = "FAIL" if any("error" in o for o in outcomes.values()) else "NOT RUN"
                rows.append((mark, name, kind, "; ".join(f"{step}: {why}" for step, why in lost.items())))
                continue
            checks = judge(*(o["result"] for o in outcomes.values()))
            rows += [("PASS" if check["ok"] else "FAIL", name, check["check"], check["why"]) for check in checks]
            if kind in QUALITY and name not in quality and not all(check["ok"] for check in checks):
                quality.append(name)
    wide = [max((len(row[k]) for row in rows), default=0) for k in range(3)]
    text = ["  ".join([*(cell.ljust(w) for cell, w in zip(row, wide)), row[3]]) for row in rows]

    marks = [mark for mark, *_ in rows]
    passed = bool(rows) and set(marks) == {"PASS"}
    failed, lost = marks.count("FAIL"), marks.count("NOT RUN")
    text += ["", f"PASS: all {len(rows)} checks" if passed else
             f"FAIL: {failed} of {len(rows)} checks failed, {lost} did not run"]
    if len(asked) < len(setup["rows"]):
        text.append(f"Not checked: {', '.join(name for name in setup['rows'] if name not in asked)}")
    if quality:
        text += ["", "The long quality tasks are needed for these models. Start the new build at this address first:"]
        text += ["  " + shlex.join(["python3", "tools/quality-bench.py", "run", "--url", setup["url"], "--model",
                                    setup["rows"][name]["model"], "--sets", "x2", "--runs", "1",
                                    "--out", str(out / name / "new-quality.jsonl")]) for name in quality]
    elif passed:
        text += ["The long quality tasks are not needed, unless a patch changes the sampling, the acceptance of "
                 "drafts or the chat template."]
    return "\n".join(text), passed
