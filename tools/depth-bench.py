#!/usr/bin/env python3
"""Generate speed at long context: one backend, or two in an A/B.

For each depth (tokens already in the context) the tool reads one fixed
prefix of that size into a slot once per backend and saves the slot. Each rep
then restores the slot, sends the prefix plus a short fixed question, checks
that the backend read only the question, and writes n_predict tokens. One
JSON line per rep, then a summary: each generate step part in ms per step at
each depth, and how fast each part grows per 1000 tokens of context.

    python3 tools/depth-bench.py URL --slot-dir DIR --out run/exp/depth.jsonl
    python3 tools/depth-bench.py --a URL --b URL --slot-dir DIR --reps 3
    python3 tools/depth-bench.py --summarize run/exp/depth.jsonl

The backends must be test servers started with --slot-save-path DIR, never
the router's backends: the slot files land in DIR, and DIR may not be under
run/slots. The tool checks that each saved file is in DIR and stops if not.

The two builds of an A/B write different text, so tok/s alone mixes speed
with acceptance. Compare ms per step and the slopes. --temperature, --top-p,
--top-k and --min-p set those fields of the temp 1 requests, as in gen-bench;
the backend's own settings give the rest. The gen_* fields come from core/0043
(server step timings); a build without them gives tok/s only. No dependencies.
"""
import argparse, importlib.util, json, pathlib, sys, time

ROOT = pathlib.Path(__file__).resolve().parent.parent
# A copy of the router's source at one commit, so that a change to the router
# does not change the bench. The quality bench keeps it by its sha256.
TEXT = ROOT / "tools" / "quality-tasks" / "top" / "corpus" / "router-532a3c8e.txt"
_spec = importlib.util.spec_from_file_location("gen_bench", ROOT / "tools" / "gen-bench.py")
gen_bench = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen_bench)

PARTS = gen_bench.PARTS
TEMPS = gen_bench.TEMPS
post, n_tokens, head_tokens, ab_order = gen_bench.post, gen_bench.n_tokens, gen_bench.head_tokens, gen_bench.ab_order

# A restore leaves the last token or two of the prefix to read again at the
# boundary with the question. More than this is a re-read of the prefix.
SUFFIX_SLACK = 64

QUESTION = ("Which three functions in the material above would you test first, and why? "
            "Answer in about 300 words.")


# ---------------------------------------------------------------- math and guards

def fit(points):
    """Least squares line through (x, y) points: (slope, intercept, r2).
    (None, None, None) with fewer than two distinct x."""
    if len({x for x, _ in points}) < 2:
        return None, None, None
    n = len(points)
    mx = sum(x for x, _ in points) / n
    my = sum(y for _, y in points) / n
    sxx = sum((x - mx) ** 2 for x, _ in points)
    sxy = sum((x - mx) * (y - my) for x, y in points)
    slope = sxy / sxx
    intercept = my - slope * mx
    ss_tot = sum((y - my) ** 2 for _, y in points)
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in points)
    r2 = 1.0 - ss_res / ss_tot if ss_tot else 1.0
    return slope, intercept, r2


def suffix_only(prompt_n, suffix_n):
    """True if the backend read the question only, so the restore held."""
    return prompt_n is not None and prompt_n <= suffix_n + SUFFIX_SLACK


def kept(rows):
    """The reps that measured generation after a good restore."""
    return [r for r in rows if r.get("suffix_only")]


def by_depth(rows):
    """gen-bench's step breakdown per (label, temp, depth), from the kept reps."""
    out = {}
    for r in kept(rows):
        out.setdefault(r["depth"], []).append(r)
    res = {}
    for depth, rs in out.items():
        for (label, temp), b in gen_bench.breakdown(rs).items():
            res[(label, temp, depth)] = b
    return res


def slopes(rows):
    """Per (label, temp): for the whole step and each part, (slope in ms per
    step per 1000 tokens of context, intercept in ms, r2), fitted over the
    per-depth means."""
    bd = by_depth(rows)
    groups = {}
    for (label, temp, depth), b in bd.items():
        groups.setdefault((label, temp), []).append((depth, b))
    res = {}
    for key, points in groups.items():
        parts = {p for _, b in points for p in b["parts"]}
        s = {"step": fit([(d / 1000, b["ms_per_step"]) for d, b in points])}
        for p in parts:
            s[p] = fit([(d / 1000, b["parts"].get(p, {"ms_per_step": 0.0})["ms_per_step"]) for d, b in points])
        res[key] = s
    return res


def check_slot_dir(path):
    """The resolved slot directory, or exit if it is the router's."""
    path = pathlib.Path(path).resolve()
    router = (ROOT / "run" / "slots").resolve()
    if path == router or router in path.parents:
        sys.exit(f"--slot-dir {path} is under {router}: start a test server with its own --slot-save-path")
    return path


def slot_name(label, depth):
    return f"depth-bench-{label}-{depth}.bin"


# ---------------------------------------------------------------- summary

def print_summary(rows, file=sys.stdout):
    def f(v, spec):
        return "n/a" if v is None else format(v, spec)

    dropped = len(rows) - len(kept(rows))
    if dropped:
        print(f"\n{dropped} rep(s) read more than the question after the restore and are left out", file=file)
    bd = by_depth(rows)
    if not bd:
        print("\n(no kept rep with gen_* fields)", file=file)
        return
    print("\n== per depth (kept reps pooled): ms/step, tok/step, tok/s; then ms/step of each part", file=file)
    parts = [p for p in PARTS if any(p in b["parts"] for b in bd.values())]
    print(f"{'label':<6} {'temp':>4} {'depth':>6} {'ms/step':>8} {'tok/st':>6} {'tok/s':>6} "
          + " ".join(f"{p:>7}" for p in parts), file=file)
    for (label, temp, depth), b in sorted(bd.items()):
        cells = " ".join(f(b["parts"].get(p, {}).get("ms_per_step"), "7.2f") for p in parts)
        print(f"{label:<6} {temp:>4.1f} {depth:>6} {b['ms_per_step']:8.2f} {b['tokens_per_step']:6.2f}"
              f" {f(b['tps'], '6.2f')} {cells}", file=file)

    print("\n== growth: ms per step per 1000 tokens of context (r2)", file=file)
    for (label, temp), s in sorted(slopes(rows).items()):
        step = s["step"]
        line = f"{label:<6} {temp:>4.1f} step {f(step[0], '6.3f')} ({f(step[2], '.2f')})"
        for p in parts:
            if p in s and s[p][0] is not None and abs(s[p][0]) >= 0.005:
                line += f"  {p} {s[p][0]:.3f}"
        print(line, file=file)


# ---------------------------------------------------------------- requests

def build_prefix(url, text, depth, question):
    """The chat prompt for (text cut to about depth tokens, question), split at
    the question: the prefix to save, and the suffix that every rep adds."""
    doc = head_tokens(url, text, depth)
    marker = "\n\n" + question
    rendered = post(url, "/apply-template", {"messages": [
        {"role": "user", "content": "Here is a body of source code and notes.\n\n```\n" + doc + "\n```" + marker}]})["prompt"]
    cut = rendered.rindex(marker)
    return rendered[:cut], rendered[cut:]


def fill(url, slot, prefix, name, slot_dir):
    post(url, "/completion", {"prompt": prefix, "n_predict": 1, "cache_prompt": True, "id_slot": slot,
                              "temperature": 0.0}, timeout=3600)
    post(url, f"/slots/{slot}?action=save", {"filename": name}, timeout=3600)
    if not (slot_dir / name).exists():
        sys.exit(f"{url} did not save {name} into {slot_dir}: is its --slot-save-path {slot_dir}?")


def run_rep(url, slot, prefix, suffix, suffix_n, name, samp, seed, n_predict):
    t0 = time.monotonic()
    res = post(url, f"/slots/{slot}?action=restore", {"filename": name}, timeout=3600)
    restore_s = time.monotonic() - t0
    row = gen_bench.run_one_body(url, {"prompt": prefix + suffix, "n_predict": n_predict, "cache_prompt": True,
                                       "id_slot": slot, "seed": seed, "stream": False, **samp})
    row["restore_s"] = round(restore_s, 3)
    row["n_restored"] = res.get("n_restored")
    row["suffix_n"] = suffix_n
    row["suffix_only"] = suffix_only(row.get("prompt_tokens"), suffix_n)
    return row


def parser():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("url", nargs="?", help="one test backend, e.g. http://127.0.0.1:8097")
    ap.add_argument("--a", help="backend A of an A/B")
    ap.add_argument("--b", help="backend B of an A/B")
    ap.add_argument("--slot-dir", help="the backends' --slot-save-path (not run/slots)")
    ap.add_argument("--slot", type=int, default=0, help="slot id to use on each backend")
    ap.add_argument("--depths", default="4096,16384,32768,65536")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--temps", default="0,1", help="comma list of 0 and/or 1")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--n-predict", type=int, default=256)
    ap.add_argument("--text", nargs="+", default=[str(TEXT)],
                    help="files whose text, joined, fills the context (default: a frozen copy of the router's source)")
    ap.add_argument("--reuse", action="store_true", help="keep slot files already in --slot-dir")
    ap.add_argument("--out", help="JSONL to append rows to (default: run/exp/depth-bench-<time>.jsonl)")
    ap.add_argument("--summarize", metavar="JSONL", help="print the summary of a written file and exit")
    gen_bench.add_sampling_args(ap)
    return ap


def main():
    ap = parser()
    a = ap.parse_args()

    if a.summarize:
        rows = [json.loads(l) for l in pathlib.Path(a.summarize).read_text().splitlines() if l.strip()]
        print_summary(rows)
        return

    urls = {}
    if a.url:
        urls["a"] = a.url
    if a.a:
        urls["a"] = a.a
    if a.b:
        urls["b"] = a.b
    if not urls:
        ap.error("give a URL, or --a and --b")
    if not a.slot_dir:
        ap.error("--slot-dir is required: the test servers' --slot-save-path")
    slot_dir = check_slot_dir(a.slot_dir)
    temps = [float(t) for t in a.temps.split(",")]
    for t in temps:
        if t not in TEMPS:
            ap.error(f"temp {t}: only 0 and 1 are defined")
    overrides = gen_bench.sampling_overrides(a)
    depths = [int(d) for d in a.depths.split(",")]
    out = pathlib.Path(a.out or ROOT / "run/exp" / time.strftime("depth-bench-%Y%m%d-%H%M%S.jsonl"))
    out.parent.mkdir(parents=True, exist_ok=True)

    text = "\n".join(pathlib.Path(p).read_text(errors="replace") for p in a.text)
    first = next(iter(urls.values()))
    prompts = {}
    for depth in depths:
        prefix, suffix = build_prefix(first, text, depth, QUESTION)
        prompts[depth] = (prefix, suffix, n_tokens(first, suffix), n_tokens(first, prefix))
        print(f"depth {depth}: prefix {prompts[depth][3]} tokens, suffix {prompts[depth][2]}", file=sys.stderr)
    out.with_suffix(".prompts.json").write_text(json.dumps({d: p[:2] for d, p in prompts.items()}, indent=1))

    for label, url in urls.items():
        for depth in depths:
            name = slot_name(label, depth)
            if a.reuse and (slot_dir / name).exists():
                continue
            t0 = time.monotonic()
            fill(url, a.slot, prompts[depth][0], name, slot_dir)
            print(f"filled {label} depth {depth} in {time.monotonic() - t0:.0f} s", file=sys.stderr)

    rows = []
    with out.open("a") as fh:
        for rep in range(a.reps):
            for depth in depths:
                prefix, suffix, suffix_n, prefix_n = prompts[depth]
                for temp in temps:
                    for label in ab_order(list(urls), rep):
                        r = {"label": label, "url": urls[label], "depth": depth, "prefix_tokens": prefix_n,
                             "temp": temp, "rep": rep, "seed": a.seed, "time": time.time(),
                             "sampling": gen_bench.sampling(temp, overrides)}
                        r.update(run_rep(urls[label], a.slot, prefix, suffix, suffix_n, slot_name(label, depth),
                                         r["sampling"], a.seed, a.n_predict))
                        rows.append(r)
                        fh.write(json.dumps(r) + "\n")
                        fh.flush()
                        print(f"rep {rep} depth {depth} temp {temp:.0f} {label}: {r['gen_tps'] or 0:6.2f} tok/s"
                              f"  read {r['prompt_tokens']} tok{'' if r['suffix_only'] else '  (RE-READ: left out)'}",
                              file=sys.stderr)
    print(f"rows: {out}", file=sys.stderr)
    print_summary(rows)


if __name__ == "__main__":
    main()
