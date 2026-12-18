"""The blind pairwise judge of the quality bench: packets for fresh judges,
and scores from their verdicts. No model is called here.

docs/QUALITY.md says what the judge rates and how.
"""
import json
import random
import re
from pathlib import Path

RUBRIC_DIR = Path(__file__).resolve().parent / "quality-tasks" / "rubrics"


def rubric(kind, rubric_dir=RUBRIC_DIR):
    path = Path(rubric_dir) / f"{kind}.md"
    if not path.exists():
        raise SystemExit(f"no rubric for kind {kind!r}: write {path}")
    return path.read_text()


NAMES = ("Qwen", "Alibaba", "Tongyi", "Mistral", "Nano", "NemoChonk", "Nemotron", "NVIDIA", "Bonsai",
         "PrismML", "OpenAI", "ChatGPT", "GPT", "Claude", "Anthropic", "Gemini", "DeepSeek", "Llama")
NAME_RE = re.compile(r"\b(" + "|".join(NAMES) + r")\b", re.I)
SELF_RE = re.compile(r"\b(as an ai|i am an ai|i'm an ai|(as|i am|i'm) an? (large )?language model|"
                     r"(i am|i'm) (" + "|".join(NAMES) + r")\b)", re.I)
FENCE_RE = re.compile(r"(```.*?```|`[^`\n]+`)", re.S)


def _prose(text):
    lines = []
    for line in re.sub(r"[ \t]+\n", "\n", text).split("\n"):
        if re.fullmatch(r"\s*([-*_])(\s*\1){2,}\s*", line):
            continue
        line = re.sub(r"^\s{0,3}#{1,6}\s+", "", line)
        line = re.sub(r"\*\*(.+?)\*\*|__(.+?)__", lambda m: m.group(1) or m.group(2), line)
        line = re.sub(r"^(\s*)[*+]\s+", r"\1- ", line)
        lines.append(line)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines))


def blind(text):
    """An answer with its thinking, self-references and model or vendor
    names (NAMES) taken out, and its prose formatting made plain: no
    heading markers, bold or rules, one bullet sign, no runs of blank
    lines. Code blocks keep their formatting."""
    text = re.sub(r"<think>.*?</think>", "", text.replace("\r\n", "\n"), flags=re.S)
    if "</think>" in text:
        text = text.split("</think>")[-1]
    text = "\n".join(line for line in text.split("\n") if not SELF_RE.search(line))
    text = NAME_RE.sub("[model]", text)
    parts = FENCE_RE.split(text)
    return "".join(p if i % 2 else _prose(p) for i, p in enumerate(parts)).strip()


DEFAULT_KINDS = ("feature", "bugfix", "refactor", "tests", "stories", "backlog", "spec", "notes", "tradeoff")
CRITERIA_RE = re.compile(r"^\s*(given|when|then|and|gitt|når|så|og)\b", re.I)


def weak(task):
    """The planted weak answer, made from the task by a fixed rule:
    a task with a `source` gets the source unchanged; stories lose every
    Given/When/Then/And line; any other kind keeps the first half of the
    reference's lines (of its sentences if it has one line), and a code
    block cut open is closed."""
    ref = task["reference"].strip()
    if "source" in task["scoring"]:
        return "```python\n" + task["scoring"]["source"].strip() + "\n```"
    lines = ref.split("\n")
    if task["kind"] == "stories":
        return "\n".join(x for x in lines if not CRITERIA_RE.match(x))
    if len(lines) == 1:
        units = re.split(r"(?<=[.!?])\s+", ref)
        return " ".join(units[:len(units) // 2])
    kept = lines[:len(lines) // 2]
    if sum(x.startswith("```") for x in kept) % 2:
        kept.append("```")
    return "\n".join(kept)


def labels(n):
    out = []
    for i in range(n):
        s = ""
        i += 1
        while i:
            i, r = divmod(i - 1, 26)
            s = chr(65 + r) + s
        out.append(s)
    return out


def answers(rows):
    """Per task id: {(model, effort JSON, rep): content}. The last row of a
    task run counts; a row with an error is left out."""
    last = {}
    for r in rows:
        last[(r["id"], r["model"], json.dumps(r.get("effort") or {}, sort_keys=True), r["rep"])] = r
    out = {}
    for (tid, model, effort, rep), r in last.items():
        if not r.get("error"):
            out.setdefault(tid, {})[(model, effort, rep)] = r.get("content") or ""
    return out


VERDICT = ('{"pair": "%s", "winner": "%s", "reason": "<one sentence>"}')


def packet_text(task, prompt, texts, pairs):
    first, second = pairs[0].split("-")
    out = [f"# Judge packet {task['id']}", "",
           "You judge answers to one task. The answers are anonymous. Read the task, the rubric and the "
           "answers. Then judge every pair in the list at the end, by the rubric.", "",
           "- A pair `X-Y` shows answer X first and answer Y second. The order means nothing: judge on quality only.",
           "- Judge each pair on its own.",
           "- Write one JSON line per pair, in the order of the list, and nothing else:", "",
           "      " + VERDICT % (pairs[0], first), "",
           f"  `winner` is one of the two labels of the pair, or `tie`. Here: `{first}`, `{second}` or `tie`.",
           f"- Write the lines to a file named `{task['id']}.jsonl`.", "",
           "## The task", "", "=== Task ===", prompt.strip(), "=== End of task ===", "",
           "## The rubric", "", rubric(task["kind"]).strip(), "", "## The answers", ""]
    for label, text in texts.items():
        out += [f"=== Answer {label} ===", text, f"=== End of answer {label} ===", ""]
    out += ["## The pairs", "", *pairs, ""]
    return "\n".join(out)


def pack(tasks, rows, out, seed=None, kinds=None, render=None):
    """One packet per task with answers in `rows` (out/packets/<id>.md) and
    the key to its labels (out/key.json). See docs/QUALITY.md."""
    kinds = set(kinds or DEFAULT_KINDS)
    if seed is None:
        seed = random.SystemRandom().randrange(2 ** 32)
    rng = random.Random(seed)
    by_task = answers(rows)
    chosen = [t for t in tasks if t["kind"] in kinds and by_task.get(t["id"])]
    missing = [t["id"] for t in chosen if "reference" not in t]
    if missing:
        raise SystemExit(f"no reference in task {', '.join(missing)}: add one before judging")
    out = Path(out)
    (out / "packets").mkdir(parents=True, exist_ok=True)
    key = {"seed": seed, "packets": {}}
    for t in chosen:
        entries = [({"model": m, "effort": json.loads(e), "rep": rep}, blind(c))
                   for (m, e, rep), c in sorted(by_task[t["id"]].items())]
        entries += [({"calibration": "reference"}, blind(t["reference"])), ({"calibration": "weak"}, blind(weak(t)))]
        rng.shuffle(entries)
        names = labels(len(entries))
        pairs = [f"{a}-{b}" for a in names for b in names if a != b]
        rng.shuffle(pairs)
        texts = {n: text for n, (_, text) in zip(names, entries)}
        (out / "packets" / f"{t['id']}.md").write_text(packet_text(t, render(t), texts, pairs))
        key["packets"][t["id"]] = {"set": t["set"], "category": t["category"], "kind": t["kind"],
                                   "labels": {n: who for n, (who, _) in zip(names, entries)},
                                   "lengths": {n: len(text) for n, text in texts.items()}, "pairs": pairs}
    (out / "key.json").write_text(json.dumps(key, indent=1, ensure_ascii=False) + "\n")
    return key


def check(packet, verdicts):
    """None if the verdicts judge every pair of the packet once, each with
    a winner from its pair or 'tie'; else what is wrong."""
    want = set(packet["pairs"])
    seen = set()
    for v in verdicts:
        pair = v.get("pair")
        if pair not in want:
            return f"pair {pair!r} is not in the packet"
        if pair in seen:
            return f"pair {pair} is judged twice"
        seen.add(pair)
        if v.get("winner") not in (*pair.split("-"), "tie"):
            return f"pair {pair}: winner {v.get('winner')!r} is not in the pair or 'tie'"
    if want - seen:
        return f"{len(want - seen)} pairs missing, e.g. {sorted(want - seen)[0]}"
    return None


def outcomes(verdicts):
    """{(X, Y) with X < Y: winner label, or None for a tie}. A label wins
    only if both orders say so."""
    said = {tuple(v["pair"].split("-")): v["winner"] for v in verdicts}
    out = {}
    for (a, b), w in said.items():
        if a < b:
            back = said.get((b, a))
            out[(a, b)] = w if w == back and w != "tie" else None
    return out


def bradley_terry(games, iterations=10000):
    """Strengths, mean 1, from [(a, b, winner or None)]. A tie is half a
    win for each. Hunter's MM steps."""
    wins, n = {}, {}
    for a, b, w in games:
        for x in (a, b):
            wins.setdefault(x, 0.0)
        if w is None:
            wins[a] += 0.5
            wins[b] += 0.5
        else:
            wins[w] += 1
        n[(a, b)] = n.get((a, b), 0) + 1
        n[(b, a)] = n.get((b, a), 0) + 1
    p = {x: 1.0 for x in wins}
    for _ in range(iterations):
        new = {}
        for x in p:
            d = sum(c / (p[x] + p[y]) for (a, y), c in n.items() if a == x and p[x] + p[y] > 0)
            new[x] = wins[x] / d if d else 0.0
        mean = sum(new.values()) / len(new)
        new = {x: v / mean for x, v in new.items()}
        done = max(abs(new[x] - p[x]) for x in p) < 1e-12
        p = new
        if done:
            break
    return p


def _ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def spearman(xs, ys):
    """Rank correlation with average ranks for ties; None if it is not defined."""
    if len(xs) < 3:
        return None
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sxx = sum((a - mx) ** 2 for a in rx)
    syy = sum((b - my) ** 2 for b in ry)
    return sxy / (sxx * syy) ** 0.5 if sxx and syy else None


def _read_verdicts(path):
    out = []
    for line in path.read_text().splitlines():
        if line.strip():
            out.append(json.loads(line))
    return out


def score(key, verdict_dir):
    """Scores from the verdicts in verdict_dir/<id>.jsonl, unblinded by the
    key. See docs/QUALITY.md for the rules."""
    verdict_dir = Path(verdict_dir)
    missing, invalid, dropped = [], {}, []
    games = []
    answer_rates = []
    for pid, packet in sorted(key["packets"].items()):
        path = verdict_dir / f"{pid}.jsonl"
        if not path.exists():
            missing.append(pid)
            continue
        try:
            vs = _read_verdicts(path)
        except (json.JSONDecodeError, AttributeError) as e:
            invalid[pid] = f"not JSON lines: {e}"
            continue
        if not all(isinstance(v, dict) for v in vs):
            invalid[pid] = "a line is not a JSON object"
            continue
        wrong = check(packet, vs)
        if wrong:
            invalid[pid] = wrong
            continue
        res = outcomes(vs)
        who = packet["labels"]
        cal = {who[k].get("calibration"): k for k in who if "calibration" in who[k]}
        if res.get(tuple(sorted((cal["reference"], cal["weak"])))) == cal["weak"]:
            dropped.append(pid)
            continue
        points = {k: [0.0, 0] for k in who if "model" in who[k]}
        for (a, b), w in res.items():
            if a in points and b in points:
                games.append((packet, who[a], who[b], who[w] if w else None))
                for x in (a, b):
                    points[x][0] += 1.0 if w == x else 0.5 if w is None else 0.0
                    points[x][1] += 1
        for k, (pts, n) in points.items():
            if n:
                answer_rates.append((packet, pts / n, packet["lengths"][k]))
    rows = []
    for level in ("model", "run"):
        def ident(c):
            e = json.dumps(c["effort"], sort_keys=True)
            return (c["model"], e) if level == "model" else (c["model"], e, c["rep"])
        for by in ("category", "kind"):
            groups = {}
            for packet, a, b, w in games:
                groups.setdefault((packet["set"], packet[by]), []).append((ident(a), ident(b), ident(w) if w else None))
            for (set_, group), gs in sorted(groups.items()):
                strength = bradley_terry(gs)
                for who_ in sorted(strength):
                    mine = [g for g in gs if who_ in g[:2]]
                    wins = sum(1 for g in mine if g[2] == who_)
                    ties = sum(1 for g in mine if g[2] is None)
                    rows.append({"level": level, "by": by, "set": set_, "group": group, "model": who_[0],
                                 "effort": json.loads(who_[1]), "rep": who_[2] if level == "run" else None,
                                 "comparisons": len(mine), "wins": wins, "ties": ties,
                                 "win_rate": (wins + 0.5 * ties) / len(mine), "bt": strength[who_]})
    bias = []
    for by in ("category", "kind"):
        groups = {}
        for packet, rate, length in answer_rates:
            groups.setdefault((packet["set"], packet[by]), []).append((rate, length))
        for (set_, group), xs in sorted(groups.items()):
            bias.append({"by": by, "set": set_, "group": group, "n": len(xs),
                         "spearman": spearman([x[0] for x in xs], [x[1] for x in xs])})
    return {"packets": len(key["packets"]), "judged": len(key["packets"]) - len(missing) - len(invalid) - len(dropped),
            "missing": missing, "invalid": invalid, "dropped": dropped, "rows": rows, "length_bias": bias}


def table(result):
    """The judge's scores as Markdown: per model and effort (runs pooled)
    and category, then the length bias."""
    out = [f"{result['judged']} of {result['packets']} packets judged. "
           f"{len(result['dropped'])} of {result['packets']} packets dropped by calibration"
           + (f" ({', '.join(result['dropped'])})" if result["dropped"] else "") + ".",
           f"Missing verdicts: {', '.join(result['missing']) or 'none'}."]
    for pid, why in sorted(result["invalid"].items()):
        out.append(f"Invalid verdicts for {pid}: {why}.")
    out += ["", "win %: (wins + half the ties) / comparisons with other answers, calibration answers left out. "
            "BT: Bradley-Terry strength, mean 1 within the group.", "",
            "| model | effort | set | category | win % | wins | ties | comparisons | BT |",
            "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for r in result["rows"]:
        if r["level"] == "model" and r["by"] == "category":
            out.append(f"| {r['model']} | {json.dumps(r['effort'])} | {r['set']} | {r['group']} | "
                       f"{100 * r['win_rate']:.1f} | {r['wins']} | {r['ties']} | {r['comparisons']} | {r['bt']:.2f} |")
    out += ["", "Length bias: Spearman correlation of an answer's win % in its packet and its length.", "",
            "| set | category | answers | spearman |", "|---|---|---:|---:|"]
    for b in result["length_bias"]:
        if b["by"] == "category":
            sp = "-" if b["spearman"] is None else f"{b['spearman']:+.2f}"
            out.append(f"| {b['set']} | {b['group']} | {b['n']} | {sp} |")
    return "\n".join(out) + "\n"


def report_cell(judge, line):
    """The judge's win % for one scorecard line: its model, set and group.
    Several efforts are joined by ' / '; none is '-'."""
    rates = [r["win_rate"] for r in judge["rows"]
             if r["level"] == "model" and r["by"] == line["by"] and r["set"] == line["set"]
             and r["group"] == line["group"] and r["model"] == line["model"]]
    return " / ".join(f"{100 * x:.1f}" for x in rates) if rates else "-"
