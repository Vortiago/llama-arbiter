#!/usr/bin/env python3
"""Speed and routing checks for every path the stack serves.

A release is verified path by path, each against its own baseline: generate
alone (tools/gen-bench.py), and the four checks here.

    python3 tools/path-bench.py contend --out run/exp/contend-X
        gpu0_0 generates (gen-bench) alone, then while every cpu reader reads
        tools/bench-text/contend-read.md cold. Rounds alternate nothing: each
        round is "alone, then under load".
    python3 tools/path-bench.py read --out run/exp/read-X --url http://127.0.0.1:8080
        cold reads of the first 3500 and 12000 tokens of
        tools/bench-text/long-read.md, n_predict 1, order alternated by round.
    python3 tools/path-bench.py route
        through the router: three /v1/systemone calls at once, a chat that must
        be read on a reader while gpu0_0 is busy, and one /v1/messages call.
    python3 tools/path-bench.py requests --build '11472 (0084821ea)' --since '2026-12-02 14:09'
        the router's request events of one build: read rate per reader, chat
        generate rate per server and reader load, /v1/systemone seconds.

contend and read talk to backends directly, so they hold run/exp/bench.lock
and drain the backends they use in the router for the whole run, then resume
them and erase the slots they wrote. Both refuse to start unless the router is
quiet. The first read after a backend starts pays page faults: drop round 1,
or run one round more than you count.

No dependencies.
"""
import argparse, collections, fcntl, glob, importlib.util, json, statistics, subprocess, sys, threading, time
import urllib.error, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location("gen_bench", ROOT / "tools" / "gen-bench.py")
_gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_gen)
n_tokens, head_tokens = _gen.n_tokens, _gen.head_tokens

TEXT = ROOT / "tools" / "bench-text"
LOCK = ROOT / "run" / "exp" / "bench.lock"


# ---------------------------------------------------------------- pure logic

def request_rows(files, build, since, until):
    """The router's request events of one build with since <= ts < until."""
    rows = []
    for name in files:
        with open(name) as f:
            for line in f:
                if '"request"' not in line:
                    continue
                d = json.loads(line)
                if d.get("event") == "request" and d.get("build") == build and since <= d["ts"] < until:
                    rows.append(d)
    return rows


def summarize_requests(rows):
    """Rates per path: reads of 1000+ new tokens, chat turns of 64+ tokens out."""
    out = {"read": collections.defaultdict(list), "generate": collections.defaultdict(list),
           "systemone": collections.defaultdict(list), "acceptance": []}
    for r in rows:
        n, ms = r.get("read_prompt_n") or 0, r.get("pre_ms") or 0
        if n >= 1000 and ms > 0:
            out["read"][r["backend"]].append(n * 1000 / ms)
        chat = r["path"] != "/v1/systemone"
        if chat and (r.get("gen_n") or 0) >= 64 and r.get("gen_ms"):
            out["generate"][(r.get("serving"), r.get("readers_on_node"))].append(r["gen_n"] * 1000 / r["gen_ms"])
        if chat and r.get("accept") is not None:
            out["acceptance"].append(r["accept"])
        if not chat and r.get("took") is not None:
            out["systemone"][r["backend"]].append(r["took"])
    return {k: dict(v) if isinstance(v, dict) else v for k, v in out.items()}


def read_rate(reply):
    """(tokens read, tok/s, cached tokens) from a /completion reply."""
    t = reply["timings"]
    return t["prompt_n"], t["prompt_n"] * 1000 / t["prompt_ms"], t["cache_n"]


def read_order(round_no, sizes):
    """Odd rounds read the sizes in the order given, even rounds in reverse."""
    return list(sizes) if round_no % 2 else list(reversed(sizes))


def quantiles(values):
    v = sorted(values)
    if not v:
        return "n=0"
    at = lambda q: v[min(len(v) - 1, int(q * len(v)))]
    return f"n={len(v):4d} p25={at(.25):7.1f} median={statistics.median(v):7.1f} p75={at(.75):7.1f}"


# ---------------------------------------------------------------- servers

def call(url, body=None, timeout=1800, headers=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data, {"Content-Type": "application/json", **(headers or {})})
    return json.load(urllib.request.urlopen(req, timeout=timeout))


def post_empty(url, timeout=900):
    req = urllib.request.Request(url, b"", method="POST")
    return urllib.request.urlopen(req, timeout=timeout).read().decode()


def router_state(router):
    return call(router + "/router/json", timeout=10)


def quiet(router):
    d = router_state(router)
    return not (len(d["flow"].get("live", [])) + d["waiting"] + d["waiting_to_generate"])


class Held:
    """The bench lock, and the named backends drained in the router, for one run."""

    def __init__(self, router, names):
        self.router, self.names = router, names

    def __enter__(self):
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        self.lock = open(LOCK, "w")
        fcntl.flock(self.lock, fcntl.LOCK_EX)
        if not quiet(self.router):
            raise SystemExit("the router is busy: not starting")
        for n in self.names:
            print("drain", n, post_empty(f"{self.router}/router/drain/{n}"), flush=True)
        return self

    def __exit__(self, *exc):
        for n in self.names:
            print("resume", n, post_empty(f"{self.router}/router/resume/{n}", timeout=60), flush=True)
        self.lock.close()


def names_of(router, urls):
    """Router names of the backends at these urls."""
    by_url = {b["url"].rstrip("/"): b["name"] for b in router_state(router)["backends"]}
    return [by_url[u.rstrip("/")] for u in urls]


def erase_slot(url):
    try:
        post_empty(url + "/slots/0?action=erase", timeout=30)
    except urllib.error.URLError as e:
        print("erase failed on", url, e, file=sys.stderr)


# ---------------------------------------------------------------- commands

def gen_bench(url, out, name):
    """One gen-bench pass: code and prose, 192 tokens, temperature 0."""
    with open(out / f"{name}.txt", "a") as log:
        subprocess.run([sys.executable, str(ROOT / "tools" / "gen-bench.py"), url, "--reps", "1",
                        "--temps", "0", "--prompts", "code,prose", "--n-predict", "192",
                        "--out", str(out / f"{name}.jsonl")], stdout=log, stderr=subprocess.STDOUT, check=True)


def cmd_contend(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    readers = a.readers.split(",")
    body = {"prompt": (TEXT / "contend-read.md").read_text(), "n_predict": 1, "cache_prompt": False,
            "id_slot": 0, "temperature": 1.0, "top_p": 0.95, "top_k": 20, "min_p": 0.0}
    with Held(a.router, names_of(a.router, [a.gen] + readers)):
        for r in range(1, a.rounds + 1):
            print(f"round {r} {time.strftime('%T')}", flush=True)
            gen_bench(a.gen, out, "alone")
            replies = {}
            def read(u):
                replies[u] = call(u + "/completion", body, timeout=1800)
            ts = [threading.Thread(target=read, args=(u,)) for u in readers]
            [t.start() for t in ts]
            time.sleep(5)
            gen_bench(a.gen, out, "load")
            [t.join() for t in ts]
            for u in readers:
                n, tps, cached = read_rate(replies[u])
                print(f"  reader {u}: {n} tokens, {tps:.2f} tok/s, cached {cached}", flush=True)
                with open(out / "reads.jsonl", "a") as f:
                    f.write(json.dumps({"round": r, "url": u, "prompt_n": n, "tps": tps, "cache_n": cached}) + "\n")
                erase_slot(u)
        erase_slot(a.gen)
    for name in ("alone", "load"):
        print(f"== gen-bench {name}")
        subprocess.run([sys.executable, str(ROOT / "tools" / "gen-bench.py"), "--summarize",
                        str(out / f"{name}.jsonl")])


def cmd_read(a):
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sizes = [int(s) for s in a.tokens.split(",")]
    text = (TEXT / "long-read.md").read_text()
    have = n_tokens(a.url, text)
    if have < max(sizes):
        raise SystemExit(f"the text holds {have} tokens, fewer than {max(sizes)}")
    prompts = {n: head_tokens(a.url, text, n) for n in sizes}
    with Held(a.router, names_of(a.router, [a.url])):
        for r in range(1, a.rounds + 1):
            for n in read_order(r, sizes):
                reply = call(a.url + "/completion", {"prompt": prompts[n], "n_predict": 1, "cache_prompt": False,
                                                     "id_slot": 0, "temperature": 0}, timeout=900)
                got, tps, cached = read_rate(reply)
                print(f"round {r} n={got} {tps:.1f} tok/s cached {cached}", flush=True)
                with open(out / "reads.jsonl", "a") as f:
                    f.write(json.dumps({"round": r, "url": a.url, "prompt_n": got, "tps": tps, "cache_n": cached}) + "\n")
                erase_slot(a.url)


def cmd_route(a):
    text = (TEXT / "long-read.md").read_text()
    tag = time.strftime("%H%M%S")  # every state new, so every read is cold
    results = {}

    def run(name, path, body):
        t = time.time()
        try:
            got = call(a.router + path, body, headers={"anthropic-version": "2023-06-01"})
        except urllib.error.HTTPError as e:
            got = {"http_error": e.code, "body": e.read().decode()[:300]}
        results[name] = got
        print(f"[{time.strftime('%T')}] {name} {time.time() - t:.1f}s {json.dumps(got)[:300]}", flush=True)

    def systemone(i):
        return {"state": f"run {tag}-{i}. " + text[i * 6000:i * 6000 + 5000], "questions": {"kind": {
            "type": "choice", "instructions": "What is this text mainly about?",
            "criteria": {"speed": "making software faster", "cooking": "food and recipes", "travel": "trips and places"}}}}

    print("== three /v1/systemone calls at once")
    ts = [threading.Thread(target=run, args=(f"systemone-{i}", "/v1/systemone", systemone(i))) for i in range(3)]
    [t.start() for t in ts]; [t.join() for t in ts]
    print("== a long chat, then a 3k-token chat that should be read on a reader")
    long_chat = threading.Thread(target=run, args=("chat-long", "/v1/chat/completions", {
        "messages": [{"role": "user", "content": f"[{tag}] Write a 900-word essay on lighthouses."}],
        "max_tokens": 1500, "temperature": 0}))
    long_chat.start(); time.sleep(8)
    run("chat-3k", "/v1/chat/completions", {
        "messages": [{"role": "user", "content": f"[{tag}] Summarize this in three bullet points:\n\n" + text[20000:32000]}],
        "max_tokens": 300, "temperature": 0})
    long_chat.join()
    print("== /v1/messages")
    run("messages", "/v1/messages", {"model": "local", "max_tokens": 200,
                                     "messages": [{"role": "user", "content": f"[{tag}] Reply with the word ready."}]})
    bad = [k for k, v in results.items() if "http_error" in v]
    print("route: errors in", bad) if bad else print("route: every call answered. The router log says where each ran.")
    return 1 if bad else 0


def cmd_requests(a):
    since = time.mktime(time.strptime(a.since, "%Y-%m-%d %H:%M"))
    until = time.mktime(time.strptime(a.until, "%Y-%m-%d %H:%M")) if a.until else 1e12
    files = sorted(glob.glob(str(Path(a.run) / "cache-events-*.jsonl")))
    rows = request_rows(files, a.build, since, until)
    s = summarize_requests(rows)
    print(f"{len(rows)} requests of build {a.build}")
    print("read tok/s, reads of 1000+ new tokens, by reader:")
    for k in sorted(s["read"]):
        print(f"  {k:8s} {quantiles(s['read'][k])}")
    print("chat generate tok/s, 64+ tokens out, by (server, readers on its node):")
    for k in sorted(s["generate"], key=str):
        print(f"  {str(k):22s} {quantiles(s['generate'][k])}")
    print("chat acceptance %:", quantiles(s["acceptance"]))
    print("/v1/systemone seconds a call, by reader:")
    for k in sorted(s["systemone"]):
        print(f"  {k:8s} {quantiles(s['systemone'][k])}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--router", default="http://127.0.0.1:8090")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("contend")
    c.add_argument("--out", required=True)
    c.add_argument("--gen", default="http://127.0.0.1:8080")
    c.add_argument("--readers", default="http://127.0.0.1:8081,http://127.0.0.1:8083")
    c.add_argument("--rounds", type=int, default=2)
    r = sub.add_parser("read")
    r.add_argument("--out", required=True)
    r.add_argument("--url", default="http://127.0.0.1:8080")
    r.add_argument("--tokens", default="3500,12000")
    r.add_argument("--rounds", type=int, default=3)
    sub.add_parser("route")
    q = sub.add_parser("requests")
    q.add_argument("--build", required=True)
    q.add_argument("--since", required=True, help="YYYY-MM-DD HH:MM, local time")
    q.add_argument("--until")
    q.add_argument("--run", default=str(ROOT / "run"))
    a = ap.parse_args()
    sys.exit({"contend": cmd_contend, "read": cmd_read, "route": cmd_route, "requests": cmd_requests}[a.cmd](a))


if __name__ == "__main__":
    main()
