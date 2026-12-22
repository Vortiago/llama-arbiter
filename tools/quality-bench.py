#!/usr/bin/env python3
"""Model quality bench: send fixed tasks to an OpenAI-compatible endpoint,
score each reply by fixed rules, and write a scorecard.

    quality-bench.py quant MODEL.gguf [--draft DRAFT.gguf] > quant.json
    quality-bench.py run --url URL --model NAME --out FILE.jsonl
                         [--sets x2] [--runs 3] [--max-tokens 32768]
                         [--sampling JSON] [--effort JSON] [--quant quant.json]
                         [--only ID,ID]
    quality-bench.py report FILE.jsonl ... [--by category|kind]
                         [--build TEXT] [--settings TEXT] [--judge judge.json]
    quality-bench.py judge-pack FILE.jsonl ... --out DIR [--set x2] [--seed N]
                         [--kinds KIND,KIND]
    quality-bench.py judge-score PACKET_DIR VERDICT_DIR [--out judge.json]

docs/QUALITY.md says what the tasks measure and how each is scored.
"""
import argparse
import hashlib
import json
import re
import statistics
import struct
import sys
import time
import tomllib
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quality_judge as J  # noqa: E402
import quality_scorers as Q  # noqa: E402

TASK_DIR = Path(__file__).resolve().parent / "quality-tasks"

# Production sampling per model: bin/common.sh for the Qwen rows, the model
# card for Nano.
# "nano" is the alias of the test servers, mistral5-nano-mtp the router's name.
QWEN = {"temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
NANO = {"temperature": 1.0, "top_p": 1.0, "top_k": 0, "min_p": 0.005}
SAMPLING = {
    "qwen3.8-flash-next-mtp": QWEN,
    "qwen4-35b-a3b-mtp": QWEN,
    "bonsai-2.5-27b-mtp": QWEN,
    "mistral5-nano-mtp": NANO,
    "nano": NANO,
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


def corpus_text(corpus, task_dir=TASK_DIR):
    """The corpus file, relative to the task dir, checked by its sha256."""
    path = Path(task_dir) / corpus["file"]
    text = path.read_bytes().decode()
    if sha256(text) != corpus["sha256"]:
        raise SystemExit(f"{path} does not match its sha256")
    return text


def render(task, task_dir=TASK_DIR):
    """The prompt as sent: {source} is the task's source, {corpus} the text
    of its corpus file."""
    p = task["prompt"]
    if "source" in task["scoring"]:
        p = p.replace("{source}", task["scoring"]["source"].strip())
    if "corpus" in task:
        p = p.replace("{corpus}", corpus_text(task["corpus"], task_dir))
    return p


def chat(url, model, prompt, sampling, max_tokens, timeout, effort=None):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens, "stream": False, **sampling, **(effort or {})}
    req = urllib.request.Request(url.rstrip("/") + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        r = json.load(resp)
        waits = router_wait(resp.headers)
    wall = time.time() - t
    msg = r["choices"][0]["message"]
    usage = r.get("usage") or {}
    timings = r.get("timings") or {}
    return {"content": msg.get("content") or "", "reasoning_len": len(msg.get("reasoning_content") or ""),
            "finish": r["choices"][0].get("finish_reason"), "wall_s": round(wall, 1),
            **waits,
            "model_s": None if waits["wait_ms"] is None else round(wall - waits["wait_ms"] / 1000, 1),
            "prompt_ms": timings.get("prompt_ms"), "predicted_ms": timings.get("predicted_ms"),
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "usage": usage, "timings": r.get("timings")}


def router_wait(headers):
    """queue_ms, swap_ms and wait_ms from the router's X-Router-*-Ms
    headers; None where a header is missing (no router in front)."""
    def ms(name):
        v = headers.get(f"X-Router-{name}-Ms")
        return int(v) if v is not None else None
    return {"queue_ms": ms("Queue"), "swap_ms": ms("Swap"), "wait_ms": ms("Wait")}


def done_runs(out):
    """(model, id, rep) of the rows without an error: the key `summarize`
    counts a task run by."""
    done = set()
    if Path(out).exists():
        with open(out) as f:
            for line in f:
                r = json.loads(line)
                if not r.get("error"):
                    done.add((r["model"], r["id"], r["rep"]))
    return done


def run(tasks, url, model, out, runs, max_tokens, sampling, timeout=7200, effort=None, quant=None):
    """Each task `runs` times, run by run. A row goes to `out` as soon as
    it is scored; task runs already there without an error are skipped.
    `effort` (reasoning_effort, chat_template_kwargs, ...) goes into every
    request as given. `quant` is only recorded."""
    if any(t["scoring"]["method"] in ("checks", "mutants") for t in tasks) and not Q.sandbox_works():
        raise SystemExit("the code sandbox does not work here (needs unshare with user namespaces)")
    done = done_runs(out)
    prompts = {}
    for rep in range(runs):
        for t in tasks:
            if (model, t["id"], rep) in done:
                continue
            if t["id"] not in prompts:
                prompts[t["id"]] = render(t)
            try:
                r = chat(url, model, prompts[t["id"]], sampling, max_tokens, timeout, effort)
            except Exception as e:
                r = {"content": "", "error": f"{type(e).__name__}: {e}"}
            score = 0.0
            if not r.get("error"):
                # A scorer that fails keeps the reply: `report` scores it again.
                try:
                    score = Q.score(t["scoring"], r["content"])
                except Exception as e:
                    r["score_error"] = f"{type(e).__name__}: {e}"
            r.update({"id": t["id"], "set": t["set"], "category": t["category"], "kind": t["kind"],
                      "rep": rep, "model": model, "sampling": sampling, "max_tokens": max_tokens,
                      "effort": effort or {}, "quant": quant,
                      "score": score, "t": time.strftime("%F %T")})
            with open(out, "a") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(f"{t['id']} run {rep} score {score:.2f} {r.get('wall_s')}s finish={r.get('finish')} "
                  f"{r.get('error') or r.get('score_error') or ''}", flush=True)


GGML_TYPES = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
              10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS",
              17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
              24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0",
              35: "TQ2_0", 39: "MXFP4", 40: "NVFP4", 41: "Q1_0", 42: "Q2_0", 43: "F8_E4M3", 143: "PTQ1_0"}
_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def gguf_header(path):
    """(key-values, [(name, dims, type id)]) of one GGUF file. Reads only
    the header; arrays other than short ones are skipped."""
    with open(path, "rb") as f:
        def take(fmt):
            return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))

        def string():
            return f.read(take("Q")[0]).decode("utf-8", "replace")

        def value(t):
            if t == 8:
                return string()
            if t == 9:
                et, n = take("IQ")
                vals = [value(et) for _ in range(n)]
                return vals if n <= 16 else None
            return take(_SCALAR[t])[0]
        if f.read(4) != b"GGUF":
            raise SystemExit(f"{path}: not a GGUF file")
        _, n_tensors, n_kv = take("IQQ")
        kv = {}
        for _ in range(n_kv):
            k = string()
            kv[k] = value(take("I")[0])
        tensors = []
        for _ in range(n_tensors):
            name = string()
            dims = take(f"{take('I')[0]}Q")
            typ, _ = take("IQ")
            tensors.append((name, dims, typ))
    return kv, tensors


def _group(name, block, first_mtp):
    if block is not None and first_mtp is not None and block >= first_mtp or "nextn" in name:
        return "mtp"
    if "_exps" in name:
        return "experts"
    if "_shexp" in name:
        return "shared_expert"
    if re.search(r"\.(attn_|ssm_)", name):
        return "attention"
    if name.startswith("token_embd"):
        return "embeddings"
    if name.startswith("output."):
        return "output"
    return "other"


def _share(counts):
    """The types of a group by their share of its elements. A type under
    0.5% is left out."""
    total = sum(counts.values())
    ranked = [(t, n) for t, n in sorted(counts.items(), key=lambda kv: -kv[1]) if n / total >= 0.005]
    if len(ranked) == 1:
        return ranked[0][0]
    return ", ".join(f"{t} {round(100 * n / total)}%" for t, n in ranked)


def gguf_quant(model, draft=None):
    """File, size and quant type per tensor group of a GGUF model (all its
    shards), from the header. A separate draft file is the mtp group.
    1-D tensors (norms, biases) are left out."""
    model = Path(model)
    m = re.match(r"(.*)-\d{5}-of-(\d{5})\.gguf$", model.name)
    shards = ([model.with_name(f"{m.group(1)}-{i:05d}-of-{m.group(2)}.gguf") for i in range(1, int(m.group(2)) + 1)]
              if m else [model])
    counts = {}
    arch_kv = {}
    files = [(p, False) for p in shards] + ([(Path(draft), True)] if draft else [])
    for path, is_draft in files:
        kv, tensors = gguf_header(path)
        if not is_draft and not arch_kv:
            arch_kv = kv
        arch = arch_kv.get("general.architecture")
        blocks = arch_kv.get(f"{arch}.block_count")
        nextn = arch_kv.get(f"{arch}.nextn_predict_layers") or 0
        first_mtp = blocks - nextn if blocks is not None and nextn else None
        for name, dims, typ in tensors:
            if len(dims) < 2:
                continue
            b = re.match(r"blk\.(\d+)\.", name)
            g = "mtp" if is_draft else _group(name, int(b.group(1)) if b else None, first_mtp)
            n = 1
            for x in dims:
                n *= x
            t = GGML_TYPES.get(typ, f"type{typ}")
            counts.setdefault(g, {}).setdefault(t, 0)
            counts[g][t] += n
    return {"file": model.name, "shards": len(shards), "draft": Path(draft).name if draft else None,
            "size_gb": sum(p.stat().st_size for p, _ in files) / 1e9,
            "groups": {g: _share(c) for g, c in counts.items()}}


QUANT_GROUPS = ("experts", "attention", "shared_expert", "embeddings", "mtp")


def model_settings(rows):
    """Per model: max_tokens, sampling, effort and quant as the rows give
    them; several values are joined by ' / ', none is '-'."""
    by = {}
    for r in rows:
        by.setdefault(r["model"], []).append(r)
    out = []
    for model, rs in sorted(by.items()):
        def values(key):
            seen = []
            for r in rs:
                v = r.get(key)
                if v is not None and v not in seen:
                    seen.append(v)
            return seen
        line = {"model": model}
        for key in ("max_tokens", "sampling", "effort"):
            vs = values(key)
            line[key] = " / ".join(v if isinstance(v, str) else json.dumps(v) for v in vs) if vs else "-"
        qs = values("quant")
        line["quant"] = qs[0] if len(qs) == 1 else ("-" if not qs else "mixed")
        out.append(line)
    return out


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


def task_seconds(r):
    """(seconds, from wall time) of a row: model_s when the router reported
    its wait, else wall_s, which includes any wait. None without either."""
    if r.get("model_s") is not None:
        return r["model_s"], False
    if r.get("wall_s") is not None:
        return r["wall_s"], True
    return None


def speed(rows):
    """(gen tok/s, draft acceptance) over rows with the server's timings,
    weighted by tokens; None where no row has them."""
    t = [r["timings"] for r in rows if r.get("timings")]
    n = sum(x.get("predicted_n") or 0 for x in t)
    ms = sum(x.get("predicted_ms") or 0 for x in t)
    dn = sum(x.get("draft_n") or 0 for x in t)
    da = sum(x.get("draft_n_accepted") or 0 for x in t)
    return (1000 * n / ms if ms else None), (da / dn if dn else None)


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
        times = [x for x in map(task_seconds, ok) if x is not None]
        secs = [x[0] for x in times]
        out = [x for x in map(output_tokens, ok) if x is not None]
        gen_tps, draft_acc = speed(ok)
        lines.append({"model": model, "set": set_, "group": group, "by": by,
                      "mean": statistics.mean(r["score"] for r in ok) if ok else None,
                      "spread": max(per_run) - min(per_run) if len(per_run) > 1 else None,
                      "runs": len(reps), "n": len(ok),
                      "cutoffs": sum(1 for r in ok if r.get("finish") == "length"),
                      "errors": len(rs) - len(ok),
                      "time_median": statistics.median(secs) if secs else None,
                      "time_p90": p90(secs) if secs else None,
                      "time_from_wall": sum(1 for x in times if x[1]),
                      "out_median": statistics.median(out) if out else None, "out_p90": p90(out) if out else None,
                      "out_max": max(out) if out else None, "out_sum": sum(out) if out else None,
                      "gen_tps": gen_tps, "draft_acc": draft_acc})
    return lines


def table(lines, build=None, settings=None, models=None, judge=None):
    """The scorecard as Markdown, with the settings of each model first.
    `judge` (judge-score's output) adds a judge win % column."""
    out = []
    if build:
        out.append(f"Build: {build}")
    if settings:
        out.append(f"Settings: {settings}")
    by = lines[0]["by"] if lines else "category"
    if models:
        out += ["", "| model | max_tokens | sampling | effort | quant file | GB | " + " | ".join(QUANT_GROUPS) + " |",
                "|---|---:|---|---|---|---:|" + "---|" * len(QUANT_GROUPS)]
        for m in models:
            q = m["quant"]
            if isinstance(q, dict):
                qcols = [q["file"], f"{q['size_gb']:.1f}"] + [q["groups"].get(g, "-") for g in QUANT_GROUPS]
            else:
                qcols = [q, "-"] + ["-"] * len(QUANT_GROUPS)
            out.append("| " + " | ".join([m["model"], str(m["max_tokens"]), m["sampling"], m["effort"], *qcols]) + " |")
    out += ["", "time s: seconds from request to the last token, less the router's wait for the queue and "
            "for swaps (X-Router-Wait-Ms). * marks a group where some rows have no wait: their time is "
            "wall time, which includes any wait. out tok: completion tokens, thinking included. "
            "gen tok/s: the server's generated tokens over its generation time, all rows pooled. "
            "draft acc %: accepted over drafted tokens.",
            *(["", "judge %: the blind pairwise judge's win % (judge-score), runs pooled."] if judge else []),
            "", f"| model | set | {by} | mean % | {'judge % | ' if judge else ''}spread pp | runs | n | cut-offs | errors | time s median | "
            "time s p90 | out tok median | out tok p90 | out tok max | out tok sum | gen tok/s | draft acc % |",
            "|---|---|---|" + "---:|" * (15 if judge else 14)]

    def pct(x):
        return "-" if x is None else f"{100 * x:.1f}"

    def num(x, fmt):
        return "-" if x is None else format(x, fmt)

    def secs(x, key):
        mark = "*" if x.get("time_from_wall") and x.get(key) is not None else ""
        return num(x.get(key), ".1f") + mark
    for x in lines:
        jcol = f"{J.report_cell(judge, x)} | " if judge else ""
        out.append(f"| {x['model']} | {x['set']} | {x['group']} | {pct(x['mean'])} | {jcol}{pct(x['spread'])} | "
                   f"{x['runs']} | {x['n']} | {x['cutoffs']} | {x['errors']} | "
                   f"{secs(x, 'time_median')} | {secs(x, 'time_p90')} | "
                   f"{num(x.get('out_median'), '.0f')} | {num(x.get('out_p90'), '.0f')} | "
                   f"{num(x.get('out_max'), '.0f')} | {num(x.get('out_sum'), '.0f')} | "
                   f"{num(x.get('gen_tps'), '.1f')} | {pct(x.get('draft_acc'))} |")
    return "\n".join(out).lstrip("\n") + "\n"


def read_rows(paths):
    rows = []
    for path in paths:
        with open(path) as f:
            rows += [json.loads(line) for line in f if line.strip()]
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="send the tasks and score the replies")
    r.add_argument("--url", required=True, help="the router (http://127.0.0.1:8090) or a test port")
    r.add_argument("--model", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--sets", default="x2", help="comma separated: s1, h, x2, top")
    r.add_argument("--runs", type=int, default=3)
    r.add_argument("--max-tokens", type=int, default=32768)
    r.add_argument("--sampling", help='JSON, e.g. {"temperature": 0.6}; default: the model\'s production row')
    r.add_argument("--effort", help='JSON added to every request as given, e.g. {"reasoning_effort": "high"} '
                   'or {"chat_template_kwargs": {"enable_thinking": false}}')
    r.add_argument("--quant", help="the JSON file `quant` wrote for the model, recorded in every row")
    r.add_argument("--only", help="comma separated task ids")
    r.add_argument("--timeout", type=float, default=7200, help="seconds per request")
    qp = sub.add_parser("quant", help="file, size and quant type per tensor group, from the GGUF header")
    qp.add_argument("model", help="the model GGUF (its first shard)")
    qp.add_argument("--draft", help="a separate MTP draft GGUF")
    rp = sub.add_parser("report", help="the scorecard of result files, scored again by the current rules")
    rp.add_argument("files", nargs="+")
    rp.add_argument("--by", choices=["category", "kind"], default="category")
    rp.add_argument("--build", help="the llama.cpp build the runs used")
    rp.add_argument("--settings", help="the settings the runs used")
    rp.add_argument("--judge", help="the JSON file of judge-score: adds a judge % column")
    js = sub.add_parser("judge-score", help="scores from the judges' verdicts, unblinded by the key")
    js.add_argument("packet_dir", help="the --out dir of judge-pack (holds key.json)")
    js.add_argument("verdict_dir", help="holds <task id>.jsonl per packet")
    js.add_argument("--out", help="the JSON scores; default PACKET_DIR/judge.json")
    jp = sub.add_parser("judge-pack", help="blind packets of answers for pairwise judges, and their key")
    jp.add_argument("files", nargs="+")
    jp.add_argument("--out", required=True, help="the dir for packets/ and key.json")
    jp.add_argument("--set", default="x2")
    jp.add_argument("--seed", type=int, help="for labels and pair order; default random, kept in the key")
    jp.add_argument("--kinds", help="comma separated; default: " + ",".join(J.DEFAULT_KINDS))
    a = ap.parse_args(argv)
    if a.cmd == "run":
        tasks = load_tasks(sets=set(a.sets.split(",")))
        if a.only:
            tasks = [t for t in tasks if t["id"] in set(a.only.split(","))]
        quant = json.loads(Path(a.quant).read_text()) if a.quant else None
        run(tasks, a.url, a.model, a.out, a.runs, a.max_tokens, sampling_for(a.model, a.sampling), a.timeout,
            json.loads(a.effort) if a.effort else None, quant)
    elif a.cmd == "judge-pack":
        key = J.pack(load_tasks(sets={a.set}), read_rows(a.files), a.out, a.seed,
                     a.kinds.split(",") if a.kinds else None, render)
        print(f"{len(key['packets'])} packets in {Path(a.out) / 'packets'}, key in {Path(a.out) / 'key.json'}, "
              f"seed {key['seed']}")
    elif a.cmd == "judge-score":
        result = J.score(json.loads((Path(a.packet_dir) / "key.json").read_text()), a.verdict_dir)
        Path(a.out or Path(a.packet_dir) / "judge.json").write_text(json.dumps(result, indent=1) + "\n")
        print(J.table(result), end="")
    elif a.cmd == "quant":
        print(json.dumps(gguf_quant(a.model, a.draft), indent=1))
    else:
        if not Q.sandbox_works():
            raise SystemExit("the code sandbox does not work here (needs unshare with user namespaces)")
        rows = read_rows(a.files)
        tasks = {t["id"]: t for t in load_tasks()}
        scored = rescore(rows, tasks)
        judge = json.loads(Path(a.judge).read_text()) if a.judge else None
        print(table(summarize(scored, a.by), a.build, a.settings, model_settings(scored), judge), end="")


if __name__ == "__main__":
    main()
