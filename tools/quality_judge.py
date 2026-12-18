"""The blind pairwise judge of the quality bench: packets for fresh judges,
and scores from their verdicts. No model is called here.

docs/QUALITY.md says what the judge rates and how.
"""
from pathlib import Path

RUBRIC_DIR = Path(__file__).resolve().parent / "quality-tasks" / "rubrics"


def rubric(kind, rubric_dir=RUBRIC_DIR):
    path = Path(rubric_dir) / f"{kind}.md"
    if not path.exists():
        raise SystemExit(f"no rubric for kind {kind!r}: write {path}")
    return path.read_text()
