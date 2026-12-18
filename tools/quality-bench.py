#!/usr/bin/env python3
"""Model quality bench: send fixed tasks to an OpenAI-compatible endpoint,
score each reply by fixed rules, and write a scorecard.

    quality-bench.py run --url URL --model NAME --out FILE.jsonl
                         [--sets x2] [--runs 3] [--max-tokens 16384]
                         [--sampling JSON] [--only ID,ID]
    quality-bench.py report FILE.jsonl ... [--by category|kind]
                         [--build TEXT] [--settings TEXT]

docs/QUALITY.md says what the tasks measure and how each is scored.
"""
import argparse
import hashlib
import json
import statistics
import subprocess
import sys
import time
import tomllib
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quality_scorers as Q  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
TASK_DIR = Path(__file__).resolve().parent / "quality-tasks"

# Production sampling per model: bin/common.sh for the Qwen rows, the model
# card for Nano.
QWEN = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
SAMPLING = {
    "qwen3.8-flash-next-mtp": QWEN,
    "qwen4-35b-a3b-mtp": QWEN,
    "bonsai-2.5-27b-mtp": QWEN,
    "nano": {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.005},
}


def sampling_for(model, given):
    """The sampling to send: --sampling if given, else the model's row."""
    if given is not None:
        return json.loads(given)
    if model not in SAMPLING:
        raise SystemExit(f"no production sampling for {model!r}: give --sampling JSON")
    return dict(SAMPLING[model])


def load_tasks(task_dir=TASK_DIR, sets=None):
    tasks = []
    for p in sorted(Path(task_dir).glob("*/*.toml")):
        t = tomllib.loads(p.read_text())
        if sets is None or t["set"] in sets:
            tasks.append(t)
    return tasks


def sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def corpus_text(corpus, repo=ROOT):
    parts = []
    for path in corpus["files"]:
        r = subprocess.run(["git", "-C", str(repo), "cat-file", "blob", f"{corpus['commit']}:{path}"],
                           capture_output=True, text=True)
        if r.returncode:
            raise SystemExit(f"cannot read {path} at {corpus['commit']}: fetch that commit first "
                             f"(git fetch origin {corpus['commit']})")
        parts.append(f"=== FILE: {path} ===\n{r.stdout}\n")
    text = "".join(parts)
    if sha256(text) != corpus["sha256"]:
        raise SystemExit(f"corpus at {corpus['commit']} does not match its sha256")
    return text


def render(task, repo=ROOT):
    """The prompt as sent: {source} is the task's source, {corpus} the files
    of its corpus at the pinned commit."""
    p = task["prompt"]
    if "source" in task["scoring"]:
        p = p.replace("{source}", task["scoring"]["source"].strip())
    if "corpus" in task:
        p = p.replace("{corpus}", corpus_text(task["corpus"], repo))
    return p


def chat(url, model, prompt, sampling, max_tokens, timeout):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "stream": False, **sampling}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        r = json.load(resp)
    msg = r["choices"][0]["message"]
    usage = r.get("usage") or {}
    return {"content": msg.get("content") or "", "reasoning_len": len(msg.get("reasoning_content") or ""),
            "finish": r["choices"][0].get("finish_reason"), "wall_s": round(time.time() - t, 1),
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "usage": usage, "timings": r.get("timings")}


def done_runs(out):
    """(id, rep) pairs that have a row without an error."""
    done = set()
    if Path(out).exists():
        with open(out) as f:
            for line in f:
                r = json.loads(line)
                if not r.get("error"):
                    done.add((r["id"], r["rep"]))
    return done


def run(tasks, url, model, out, runs, max_tokens, sampling, timeout=7200):
    """Each task `runs` times, run by run. A row goes to `out` as soon as
    it is scored; task runs already there without an error are skipped."""
    if any(t["scoring"]["method"] in ("checks", "mutants") for t in tasks) and not Q.sandbox_works():
        raise SystemExit("the code sandbox does not work here (needs unshare with user namespaces)")
    done = done_runs(out)
    prompts = {}
    for rep in range(runs):
        for t in tasks:
            if (t["id"], rep) in done:
                continue
            if t["id"] not in prompts:
                prompts[t["id"]] = render(t)
            try:
                r = chat(url, model, prompts[t["id"]], sampling, max_tokens, timeout)
                score = Q.score(t["scoring"], r["content"])
            except Exception as e:
                r, score = {"content": "", "error": f"{type(e).__name__}: {e}"}, 0.0
            r.update({"id": t["id"], "set": t["set"], "category": t["category"], "kind": t["kind"],
                      "rep": rep, "model": model, "sampling": sampling, "max_tokens": max_tokens,
                      "score": score, "t": time.strftime("%F %T")})
            with open(out, "a") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"{t['id']} run {rep} score {score:.2f} {r.get('wall_s')}s finish={r.get('finish')} "
                  f"{r.get('error', '')}", flush=True)


def rescore(rows, tasks):
    """Rows scored again by the current rules, with set, category and kind
    from the task files. Rows of tasks that no longer exist are dropped."""
    out = []
    for r in rows:
        t = tasks.get(r["id"])
        if t is None:
            print(f"no task {r['id']}: row dropped", file=sys.stderr)
            continue
        score = r["score"] if r.get("error") else Q.score(t["scoring"], r.get("content") or "")
        out.append(dict(r, score=score, set=t["set"], category=t["category"], kind=t["kind"]))
    return out


def output_tokens(r):
    """Completion tokens, thinking included, of a row."""
    if r.get("completion_tokens") is not None:
        return r["completion_tokens"]
    return (r.get("usage") or {}).get("completion_tokens")


def p90(values):
    """Nearest rank."""
    v = sorted(values)
    return v[-(-9 * len(v) // 10) - 1]


def summarize(rows, by="category"):
    """One line per model, set and category (or kind). The last row of a
    task run counts. Rows with an error are counted, not scored. spread is
    the range of the per-run means, None with one run."""
    last = {}
    for r in rows:
        last[(r["model"], r["id"], r["rep"])] = r
    groups = {}
    for r in last.values():
        groups.setdefault((r["model"], r["set"], r[by]), []).append(r)
    lines = []
    for (model, set_, group), rs in sorted(groups.items()):
        ok = [r for r in rs if not r.get("error")]
        reps = sorted({r["rep"] for r in ok})
        per_run = [statistics.mean(r["score"] for r in ok if r["rep"] == k) for k in reps]
        wall = [r["wall_s"] for r in ok if r.get("wall_s") is not None]
        out = [x for x in map(output_tokens, ok) if x is not None]
        lines.append({"model": model, "set": set_, "group": group, "by": by,
                      "mean": statistics.mean(r["score"] for r in ok) if ok else None,
                      "spread": max(per_run) - min(per_run) if len(per_run) > 1 else None,
                      "runs": len(reps), "n": len(ok),
                      "cutoffs": sum(1 for r in ok if r.get("finish") == "length"),
                      "errors": len(rs) - len(ok),
                      "wall_median": statistics.median(wall) if wall else None, "wall_p90": p90(wall) if wall else None,
                      "out_median": statistics.median(out) if out else None, "out_p90": p90(out) if out else None,
                      "out_max": max(out) if out else None, "out_sum": sum(out) if out else None})
    return lines


def table(lines, build=None, settings=None):
    """The scorecard as Markdown."""
    out = []
    if build:
        out.append(f"Build: {build}")
    if settings:
        out.append(f"Settings: {settings}")
    by = lines[0]["by"] if lines else "category"
    out += ["", "wall s: seconds from request to the last token. It includes any wait for a swap or the "
            "queue: the router does not report that wait. out tok: completion tokens, thinking included.",
            "", f"| model | set | {by} | mean % | spread pp | runs | n | cut-offs | errors | wall s median | "
            "wall s p90 | out tok median | out tok p90 | out tok max | out tok sum |",
            "|---|---|---|" + "---:|" * 13]

    def pct(x):
        return "-" if x is None else f"{100 * x:.1f}"

    def num(x, fmt):
        return "-" if x is None else format(x, fmt)
    for x in lines:
        out.append(f"| {x['model']} | {x['set']} | {x['group']} | {pct(x['mean'])} | {pct(x['spread'])} | "
                   f"{x['runs']} | {x['n']} | {x['cutoffs']} | {x['errors']} | "
                   f"{num(x.get('wall_median'), '.1f')} | {num(x.get('wall_p90'), '.1f')} | "
                   f"{num(x.get('out_median'), '.0f')} | {num(x.get('out_p90'), '.0f')} | "
                   f"{num(x.get('out_max'), '.0f')} | {num(x.get('out_sum'), '.0f')} |")
    return "\n".join(out).lstrip("\n") + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="send the tasks and score the replies")
    r.add_argument("--url", required=True, help="the router (http://127.0.0.1:8090) or a test port")
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--sets", default="x2", help="comma separated: s1, h, x2")
    r.add_argument("--runs", type=int, default=3)
    r.add_argument("--max-tokens", type=int, default=16384)
    r.add_argument("--sampling", help='JSON, e.g. {"temperature": 0.6}; default: the model\'s production row')
    r.add_argument("--only", help="comma separated task ids")
    r.add_argument("--timeout", type=float, default=7200, help="seconds per request")
    rp = sub.add_parser("report", help="the scorecard of result files, scored again by the current rules")
    rp.add_argument("files", nargs="+")
    rp.add_argument("--by", choices=["category", "kind"], default="category")
    rp.add_argument("--build", help="the llama.cpp build the runs used")
    rp.add_argument("--settings", help="the settings the runs used")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        tasks = load_tasks(sets=set(a.sets.split(",")))
        if a.only:
            tasks = [t for t in tasks if t["id"] in set(a.only.split(","))]
        run(tasks, a.url, a.model, a.out, a.runs, a.max_tokens, sampling_for(a.model, a.sampling), a.timeout)
    else:
        if not Q.sandbox_works():
            raise SystemExit("the code sandbox does not work here (needs unshare with user namespaces)")
        rows = []
        for path in a.files:
            with open(path) as f:
                rows += [json.loads(line) for line in f]
        tasks = {t["id"]: t for t in load_tasks()}
        print(table(summarize(rescore(rows, tasks), a.by), a.build, a.settings), end="")


if __name__ == "__main__":
    main()
