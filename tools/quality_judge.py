"""The blind pairwise judge of the quality bench: packets for fresh judges,
and scores from their verdicts. No model is called here.

docs/QUALITY.md says what the judge rates and how.
"""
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
