"""How fast is a build?

Two tasks of the quality bench, each without and with tools, and one prompt
of 32k tokens for the prefill. The requests are the ones that the router
would forward. With tools the server samples on the CPU, so both kinds count."""
import importlib.util
import sys
from pathlib import Path

from check_build.tool_calls import TOOLS, RequestFailed, chat, post

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "bin"))
from router.protocol.body import with_template_effort  # noqa: E402
from router.protocol.dialect import OPENAI  # noqa: E402
from router.settings import parse_effort_map  # noqa: E402

TASKS = ("c01", "q01")
SEED = 4242
MAX_TOKENS = 8192
# One file is too short for the prefill prompt.
TEXTS = ("long-read.md", "source-file.txt", "contend-read.md")
PREFILL_TOKENS = 32768
# Enough tokens for the one-time work of a new process, which the first long prompt starts.
WARM_TOKENS = 4096


def _task_prompts():
    spec = importlib.util.spec_from_file_location("quality_bench", ROOT / "tools" / "quality-bench.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    tasks = {t["id"]: t for t in bench.load_tasks()}
    return {tid: bench.render(tasks[tid]) for tid in TASKS}


def _timings(reply, needed, what):
    timings = reply.get("timings") or {}
    missing = [k for k in needed if not timings.get(k)]
    if missing:
        raise RequestFailed(f"{what}: the reply has no {', '.join(missing)} in its timings")
    return timings


def _task_row(url, body, task, tools):
    what = f"speed task {task} {'with' if tools else 'without'} tools"
    reply = chat(url, body, what)
    t = _timings(reply, ("prompt_n", "prompt_per_second", "predicted_n", "predicted_ms", "predicted_per_second",
                         "gen_steps"), what)
    return {"task": task, "tools": tools, "finish": reply["finish"], "wall": reply["wall"],
            "step_ms": round(t["predicted_ms"] / t["gen_steps"], 2), "gen_steps": t["gen_steps"],
            "gen_tps": t["predicted_per_second"], "predicted_n": t["predicted_n"],
            "draft_n": t.get("draft_n"), "draft_acc": t.get("draft_n_accepted"),
            "prompt_n": t["prompt_n"], "prompt_tps": t["prompt_per_second"], "timings": t}


def _read(url, tokens, n_predict, what):
    return post(url, "/completion", {"prompt": tokens, "n_predict": n_predict, "cache_prompt": False}, what)


def _prefill_row(url, tokens):
    """The keys of a task row. What a request that only reads cannot measure is None."""
    t = _timings(_read(url, tokens, 1, "prefill"), ("prompt_n", "prompt_per_second"), "prefill")
    return {"task": "prefill", "tools": False, "finish": None, "wall": None, "step_ms": None,
            "gen_steps": None, "gen_tps": None, "predicted_n": t.get("predicted_n"), "draft_n": None, "draft_acc": None,
            "prompt_n": t["prompt_n"], "prompt_tps": t["prompt_per_second"], "timings": t}


def run_speed(url, model, sampling, effort_map):
    """Four task rows and one prefill row. `sampling` goes into each task as it
    is. `effort_map` is the text of the rows file ("medium=high,..."), or None."""
    efforts = parse_effort_map(effort_map)
    prompts = _task_prompts()
    text = "\n\n".join((ROOT / "tools" / "bench-text" / name).read_text() for name in TEXTS)
    tokens = post(url, "/tokenize", {"content": text}, "tokenize the prefill text")["tokens"]
    _read(url, tokens[:WARM_TOKENS], 8, "warm-up")

    rows = []
    for tools in (False, True):
        for tid in TASKS:
            body = {"model": model, "messages": [{"role": "user", "content": prompts[tid]}], "max_tokens": MAX_TOKENS,
                    "seed": SEED, "cache_prompt": False, "reasoning_effort": "high", **sampling}
            if tools:
                body.update(tools=TOOLS, tool_choice="auto")
            body, _, _ = with_template_effort(body, OPENAI, efforts)
            rows.append(_task_row(url, body, tid, tools))
    rows.append(_prefill_row(url, tokens[:PREFILL_TOKENS]))
    return rows
