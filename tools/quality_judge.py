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
