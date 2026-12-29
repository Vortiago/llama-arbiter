#!/usr/bin/env python3
"""Replay a recorded agent conversation against one server, turn by turn.

Each turn sends the request body the client sent at that point: the full
history, with the recorded assistant turns and tool results. The server
generates the next assistant turn, and that reply is measured and thrown
away, so the bench model's own output never enters a later prompt.

    replay-bench.py list CAPTURE_DIR
        the conversations in a capture directory: turns and bytes each.
    replay-bench.py run --url URL --capture CAPTURE_DIR --conversation TAG \\
            --label X --round 1 --out turns.tsv [--max-new 1024] [--pid PID]
        replay one conversation, one row a turn appended to turns.tsv.
    replay-bench.py prime --url URL --capture CAPTURE_DIR --conversation TAG --save NAME
        read the first turn's prompt, generate nothing and save the slot, for
        a later `run --restore NAME --first-turn 2` that skips the cold read.
    replay-bench.py summary turns.tsv --x X --y Y
        a paired comparison of two labels on the same turns, and each label
        by context depth.

The capture is what the router's CAPTURE setting writes: one file a request,
named <time_ns>-<conversation>.json, holding the body the client posted.

The cache is kept the way the router keeps it within a turn: the body names
slot 0 with `cache_prompt`, so the server reuses the longest prefix the slot
already holds and reads only what is new. Run the server with one slot
(`--parallel 1`): a stock /v1/messages route does not read `id_slot`.
The router also saves and restores slots between turns. A replay holds one
conversation on one server, so it needs neither.

By default each body passes through the two changes the router makes before
a backend sees it: a late system message becomes a user message, and the
API's effort becomes the template's. `--as-sent` sends the body unchanged.

No dependencies beyond the router package in bin/.
"""
import argparse, contextlib, csv, http.client, json, math, re, statistics, subprocess, sys, time, urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bin"))

from router.protocol.body import hoist_system, with_template_effort
from router.protocol.dialect import ANTHROPIC

COLUMNS = ("label", "round", "session", "turn", "start", "end", "extends", "skipped", "prompt_tokens", "read_n",
           "cache_n", "reread", "read_ms", "read_tok_s", "gen_n", "gen_ms", "gen_tok_s", "steps", "ms_per_step",
           "draft_n", "accepted_n", "acceptance", "draft_per_step", "accepted_per_step", "thinking_n",
           "tool_call", "stop_reason", "ttft_s", "depth", "max_tokens", "rss_anon_mib", "slot_bytes", "flag")
CAPTURE_NAME = re.compile(r"^(\d+)-(.+)\.json$")
# A gain must be this large, and its standard error must not cross zero.
WIN_PCT = 5.0
# A turn that generates fewer tokens than this measures the start of a
# reply, not its speed.
MIN_GEN = 16
# A read this short measures the request overhead, not the read rate.
MIN_READ = 256
LOWER_BETTER = ("ms_per_step", "ttft_s", "rss_anon_mib")
METRICS = ("gen_tok_s", "ms_per_step", "accepted_per_step", "draft_per_step", "acceptance",
           "read_tok_s", "ttft_s", "rss_anon_mib")
DEPTH_BANDS = (16384, 32768, 65536, 131072)


# ---------------------------------------------------------------- the capture

def conversations(directory):
    """The capture files of each conversation, oldest first."""
    found = {}
    for path in Path(directory).iterdir():
        match = CAPTURE_NAME.match(path.name)
        if match:
            found.setdefault(match.group(2), []).append((int(match.group(1)), path))
    return {tag: [p for _, p in sorted(files)] for tag, files in found.items()}


def without_cache_marks(value):
    """The value with every `cache_control` removed. A client moves the mark
    to the newest message each turn, and the mark renders to nothing."""
    if isinstance(value, dict):
        return {k: without_cache_marks(v) for k, v in value.items() if k != "cache_control"}
    if isinstance(value, list):
        return [without_cache_marks(v) for v in value]
    return value


def as_blocks(content):
    """A message content as a list of blocks: a string is one text block."""
    return [{"type": "text", "text": content}] if isinstance(content, str) else content


def same_message(a, b):
    return a.get("role") == b.get("role") and \
        without_cache_marks(as_blocks(a.get("content"))) == without_cache_marks(as_blocks(b.get("content")))


def is_messages(body):
    """Whether a captured body is a messages request: the capture holds the
    bodies of every route under one tag."""
    return isinstance(body, dict) and isinstance(body.get("messages"), list)


def extends(before, body):
    """Whether body continues the thread of before: the same system prompt
    and tools, and more messages that open with the earlier ones. A side
    request under the same key does not, and its read starts over."""
    if without_cache_marks(before.get("system")) != without_cache_marks(body.get("system")):
        return False
    if without_cache_marks(before.get("tools")) != without_cache_marks(body.get("tools")):
        return False
    old, new = before.get("messages") or [], body.get("messages") or []
    return len(new) > len(old) and all(same_message(a, b) for a, b in zip(old, new))


def prepared(recorded, max_new, seed, slot, as_router):
    """The body to send for one recorded turn. Sampling and streaming stay as
    recorded. The slot, the cache, the seed and the cap are added."""
    body = dict(recorded)
    if as_router:
        body, _, _ = with_template_effort(hoist_system(body), ANTHROPIC)
    cap = body.get("max_tokens")
    if max_new is not None:
        cap = max_new if cap is None else min(cap, max_new)
    if cap is not None:
        body["max_tokens"] = cap
    body.update(id_slot=slot, cache_prompt=True, seed=seed)
    return body


# ---------------------------------------------------------------- the reply

def fold_stream(events):
    """The streamed events of one message as the reply a non-streamed call
    gives: its content blocks, stop reason, usage and timings."""
    reply = {"content": [], "usage": {}, "stop_reason": None}
    for event in events:
        kind = event.get("type")
        if kind == "message_start":
            reply["usage"].update((event.get("message") or {}).get("usage") or {})
        elif kind == "content_block_start":
            reply["content"].append(event.get("content_block") or {})
        elif kind == "message_delta":
            reply["stop_reason"] = (event.get("delta") or {}).get("stop_reason")
            reply["usage"].update(event.get("usage") or {})
        if event.get("timings"):
            reply["timings"] = event["timings"]
    return reply


def ratio(top, bottom, scale=1.0):
    """top / bottom, or None when either is missing or bottom is zero."""
    if top is None or not bottom:
        return None
    return scale * top / bottom


def turn_facts(reply):
    """What one reply says about its turn. A figure the server did not
    report stays None, never zero."""
    usage, timings = reply.get("usage") or {}, reply.get("timings") or {}
    read_n = timings.get("prompt_n", usage.get("input_tokens"))
    cache_n = timings.get("cache_n", usage.get("cache_read_input_tokens"))
    gen_n = timings.get("predicted_n", usage.get("output_tokens"))
    read_ms, gen_ms = timings.get("prompt_ms"), timings.get("predicted_ms")
    steps, draft_n = timings.get("gen_steps"), timings.get("draft_n")
    accepted_n = timings.get("draft_n_accepted")
    prompt_tokens = None if read_n is None else read_n + (cache_n or 0)
    tool_call = reply.get("stop_reason") == "tool_use" or \
        any(block.get("type") == "tool_use" for block in reply.get("content") or [])
    return {
        "prompt_tokens": prompt_tokens, "read_n": read_n, "cache_n": cache_n, "read_ms": read_ms,
        "read_tok_s": ratio(read_n, read_ms, 1000), "gen_n": gen_n, "gen_ms": gen_ms,
        "gen_tok_s": ratio(gen_n, gen_ms, 1000), "steps": steps, "ms_per_step": ratio(gen_ms, steps),
        "draft_n": draft_n, "accepted_n": accepted_n, "acceptance": ratio(accepted_n, draft_n),
        "draft_per_step": ratio(draft_n, steps), "accepted_per_step": ratio(accepted_n, steps),
        "thinking_n": (usage.get("output_tokens_details") or {}).get("thinking_tokens"),
        "tool_call": int(tool_call), "stop_reason": reply.get("stop_reason"),
        "depth": None if prompt_tokens is None else prompt_tokens + (gen_n or 0),
    }


# ---------------------------------------------------------------- the server

def connect(url, timeout):
    parts = urllib.parse.urlsplit(url)
    return http.client.HTTPConnection(parts.hostname, parts.port or 80, timeout=timeout)


@contextlib.contextmanager
def post(url, path, body, timeout):
    """One POST, open while the caller reads the response. A refusal raises
    with its text."""
    conn = connect(url, timeout)
    try:
        conn.request("POST", path, json.dumps(body).encode(), {"Content-Type": "application/json",
                                                               "anthropic-version": "2023-06-01"})
        response = conn.getresponse()
        if response.status != 200:
            raise RuntimeError(f"expected 200 from {path}, got {response.status}: {response.read()[:500]!r}")
        yield response
    finally:
        conn.close()


def sse_events(response):
    """The data object of each server-sent event, as it arrives."""
    for line in response:
        line = line.strip()
        if line.startswith(b"data:"):
            yield json.loads(line[5:])


def ask(url, body, timeout):
    """Send one turn. Returns the reply and the seconds to its first
    content, which only a stream can tell."""
    began = time.monotonic()
    with post(url, "/v1/messages", body, timeout) as response:
        if not body.get("stream"):
            return json.load(response), None
        events, first = [], None
        for event in sse_events(response):
            if first is None and event.get("type") == "content_block_delta":
                first = time.monotonic() - began
            events.append(event)
    return fold_stream(events), first


def rss_anon_mib(pid):
    """The anonymous resident memory of a process, from /proc, or None."""
    try:
        for line in open(f"/proc/{pid}/status"):
            if line.startswith("RssAnon:"):
                return int(line.split()[1]) / 1024
    except OSError:
        return None
    return None


def save_slot(url, slot, name, timeout):
    """Save the slot, and return the bytes the server says it wrote."""
    with post(url, f"/slots/{slot}?action=save", {"filename": name}, timeout) as response:
        return json.load(response).get("n_written")


def restore_slot(url, slot, name, timeout):
    """Load a saved state into the slot, and return the tokens it holds."""
    with post(url, f"/slots/{slot}?action=restore", {"filename": name}, timeout) as response:
        return json.load(response).get("n_restored")


def prime(url, path, slot, as_router, save_as, timeout=7200):
    """Read one recorded prompt into the slot, generate nothing, and save
    the slot. The slot then holds that prompt exactly, so the turn after it
    extends the state with no rewind, as after the router's read pass."""
    body = prepared(json.loads(Path(path).read_text()), None, 0, slot, as_router)
    body.update(max_tokens=0, stream=False)
    reply, _ = ask(url, body, timeout)
    return {**turn_facts(reply), "slot_bytes": save_slot(url, slot, save_as, timeout)}


def reread_of(row, before):
    """The tokens a turn read beyond what is new since the turn before: a
    cache the server could not use. None without both counts."""
    if before is None or row["read_n"] is None or row["prompt_tokens"] is None \
            or before["prompt_tokens"] is None:
        return None
    return max(0, row["read_n"] - (row["prompt_tokens"] - before["prompt_tokens"]))


def flag_of(command, start, end):
    """What a check command prints for this turn's window: empty when
    nothing else ran in it. The command gets the start and end epochs."""
    if not command:
        return ""
    done = subprocess.run([*command.split(), f"{start:.3f}", f"{end:.3f}"], capture_output=True, text=True)
    return done.stdout.strip() or ("" if done.returncode == 0 else f"check exited {done.returncode}")


def replay(url, paths, max_new, seed, slot, as_router, timeout=7200, pid=None, flag_cmd=None, save_as=None,
           restore=None, first_turn=1):
    """Replay the recorded turns in order, numbered from first_turn. Yields
    one row a turn. With restore, the slot loads that saved state first.
    With save_as, the slot is saved after the last turn, and its row holds
    the bytes written."""
    if restore:
        restore_slot(url, slot, restore, timeout)
    before, before_row, skipped = None, None, 0
    for turn, path in enumerate(paths, first_turn):
        recorded = json.loads(Path(path).read_text())
        # A side request would evict the thread from the slot, and the next
        # real turn would read its whole prompt again.
        if not is_messages(recorded) or (before is not None and not extends(before, recorded)):
            skipped += 1
            continue
        body = prepared(recorded, max_new, seed, slot, as_router)
        start = time.time()
        reply, ttft = ask(url, body, timeout)
        end = time.time()
        row = {"turn": turn, "start": round(start, 3), "end": round(end, 3),
               "extends": "" if before is None else int(extends(before, recorded)),
               "ttft_s": ttft, "max_tokens": body.get("max_tokens"),
               "rss_anon_mib": rss_anon_mib(pid) if pid else None,
               "flag": flag_of(flag_cmd, start, end), **turn_facts(reply)}
        row["reread"], row["skipped"], skipped = reread_of(row, before_row), skipped, 0
        if save_as and turn == first_turn + len(paths) - 1:
            row["slot_bytes"] = save_slot(url, slot, save_as, timeout)
        before, before_row = recorded, row
        yield row


# ---------------------------------------------------------------- rows

def cell(value):
    if value is None:
        return ""
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def append_rows(out, rows):
    """Append rows to a TSV, with the header when the file is new."""
    out = Path(out)
    new = not out.exists()
    with out.open("a", newline="") as fh:
        writer = csv.DictWriter(fh, COLUMNS, delimiter="\t", extrasaction="ignore")
        if new:
            writer.writeheader()
        for row in rows:
            writer.writerow({k: cell(row.get(k)) for k in COLUMNS})
            fh.flush()
            yield row


def num(value):
    return float(value) if value not in ("", None) else None


def usable(row):
    return not row.get("flag")


def paired_turns(rows, x, y, rnd):
    """The (session, turn) pairs that both labels ran in this round, with no
    flag on either side."""
    def turns(label):
        return {(r["session"], r["turn"]) for r in rows
                if r["label"] == label and r["round"] == rnd and usable(r)}
    return turns(x) & turns(y)


def summed(rows, metric):
    """One figure for a set of turns: rates are sums over sums, so a long
    reply weighs more than a short one. None when nothing counts."""
    def total(column, keep=lambda r: True):
        values = [num(r[column]) for r in rows if keep(r) and num(r[column]) is not None]
        return sum(values) if values else None
    generated = lambda r: (num(r["gen_n"]) or 0) >= MIN_GEN
    read = lambda r: (num(r["read_n"]) or 0) >= MIN_READ
    if metric == "gen_tok_s":
        return ratio(total("gen_n", generated), total("gen_ms", generated), 1000)
    if metric == "ms_per_step":
        return ratio(total("gen_ms", generated), total("steps", generated))
    if metric == "accepted_per_step":
        return ratio(total("accepted_n", generated), total("steps", generated))
    if metric == "draft_per_step":
        return ratio(total("draft_n", generated), total("steps", generated))
    if metric == "acceptance":
        return ratio(total("accepted_n", generated), total("draft_n", generated))
    if metric == "read_tok_s":
        return ratio(total("read_n", read), total("read_ms", read), 1000)
    values = [num(r[metric]) for r in rows if num(r[metric]) is not None]
    if metric == "rss_anon_mib":
        return max(values) if values else None
    return statistics.mean(values) if values else None


def compare(rows, x, y, metric):
    """x against y on one metric, round by round, on the turns both ran.
    A win is a mean difference of 5% or more whose standard error does not
    cross zero."""
    xs, ys, diffs = [], [], []
    for rnd in sorted({r["round"] for r in rows if r["label"] == x}, key=str):
        both = paired_turns(rows, x, y, rnd)
        pick = lambda label: [r for r in rows if r["label"] == label and r["round"] == rnd
                              and (r["session"], r["turn"]) in both]
        vx, vy = summed(pick(x), metric), summed(pick(y), metric)
        if vx is None or not vy:
            continue
        xs.append(vx)
        ys.append(vy)
        diffs.append(100 * (vx / vy - 1))
    if not diffs:
        return {"metric": metric, "n": 0}
    mean = statistics.mean(diffs)
    se = statistics.stdev(diffs) / math.sqrt(len(diffs)) if len(diffs) > 1 else float("nan")
    verdict = "no difference"
    if len(diffs) > 1 and abs(mean) - se > 0 and abs(mean) >= WIN_PCT:
        verdict = f"{x} wins" if (mean > 0) != (metric in LOWER_BETTER) else f"{y} wins"
    return {"metric": metric, "x": statistics.mean(xs), "y": statistics.mean(ys), "diff_pct": mean,
            "se_pct": se, "n": len(diffs), "verdict": verdict}


def band_name(low, high):
    k = lambda n: f"{n // 1024}k" if n else "0"
    return f"{k(low)}-{k(high)}" if high else f"{k(low)}+"


def by_depth(rows, label, edges=DEPTH_BANDS):
    """One label's turns in bands of context depth: rates by depth."""
    bounds = [0, *edges]
    bands = []
    for low, high in zip(bounds, [*edges, None]):
        inside = [r for r in rows if r["label"] == label and usable(r) and num(r["depth"]) is not None
                  and low <= num(r["depth"]) and (high is None or num(r["depth"]) < high)]
        if inside:
            bands.append({"band": band_name(low, high), "turns": len(inside),
                          **{m: summed(inside, m) for m in ("gen_tok_s", "ms_per_step", "accepted_per_step",
                                                            "acceptance", "read_tok_s")}})
    return bands


def load_rows(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh, delimiter="\t"))


# ---------------------------------------------------------------- commands

def shown(value, digits=3):
    return "" if value is None or (isinstance(value, float) and math.isnan(value)) else f"{value:.{digits}f}"


def cmd_list(a):
    for tag, paths in sorted(conversations(a.capture).items()):
        sizes = [p.stat().st_size for p in paths]
        print(f"{tag}\t{len(paths)} turns\t{sum(sizes) / 2**20:.1f} MiB\tlast {sizes[-1] / 2**10:.0f} KiB")


def conversation_paths(capture, tag):
    paths = conversations(capture).get(tag)
    if not paths:
        raise SystemExit(f"expected conversation {tag} in {capture}, found none")
    return paths


def cmd_run(a):
    paths = conversation_paths(a.capture, a.conversation)
    rows = replay(a.url, paths[a.first_turn - 1:a.last_turn or len(paths)], a.max_new, a.seed, a.slot,
                  not a.as_sent, a.timeout, a.pid, a.flag_cmd, a.save_slot, a.restore, a.first_turn)
    labelled = ({**row, "label": a.label, "round": a.round, "session": a.conversation} for row in rows)
    for row in append_rows(a.out, labelled):
        print(f"turn {row['turn']:>3} depth {cell(row['depth']):>7} read {cell(row['read_n']):>6} "
              f"cached {cell(row['cache_n']):>7} gen {cell(row['gen_n']):>5} "
              f"{shown(row['gen_tok_s'], 2):>6} tok/s accepted/step {shown(row['accepted_per_step'], 2):>5} "
              f"tool {row['tool_call']} slot {cell(row.get('slot_bytes'))} {row['flag']}", flush=True)


def cmd_prime(a):
    paths = conversation_paths(a.capture, a.conversation)
    got = prime(a.url, paths[a.turn - 1], a.slot, not a.as_sent, a.save, a.timeout)
    print(f"turn {a.turn} read {cell(got['read_n'])} cached {cell(got['cache_n'])} "
          f"in {shown(got['read_ms'], 0)} ms, saved {a.save}: {cell(got['slot_bytes'])} bytes", flush=True)


def cmd_summary(a):
    rows = load_rows(a.tsv)
    left_out = [r for r in rows if not usable(r)]
    print(f"{len(rows)} rows, {len(left_out)} flagged and left out")
    print(f"\n== {a.x} against {a.y}, round by round on the turns both ran")
    print(f"{'metric':<18} {'x':>10} {'y':>10} {'diff %':>8} {'SE %':>6} {'n':>2}  verdict")
    for metric in METRICS:
        c = compare(rows, a.x, a.y, metric)
        if c["n"]:
            print(f"{metric:<18} {shown(c['x']):>10} {shown(c['y']):>10} {c['diff_pct']:+8.2f} "
                  f"{shown(c['se_pct'], 2):>6} {c['n']:>2}  {c['verdict']}")
    for label in (a.x, a.y):
        print(f"\n== {label} by context depth")
        print(f"{'band':<10} {'turns':>5} {'gen tok/s':>9} {'ms/step':>8} {'acc/step':>8} {'accept':>7} {'read tok/s':>10}")
        for b in by_depth(rows, label):
            print(f"{b['band']:<10} {b['turns']:>5} {shown(b['gen_tok_s'], 2):>9} {shown(b['ms_per_step'], 1):>8} "
                  f"{shown(b['accepted_per_step'], 2):>8} {shown(b['acceptance'], 3):>7} {shown(b['read_tok_s'], 1):>10}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    ls = sub.add_parser("list", help="the conversations in a capture directory")
    ls.add_argument("capture", type=Path)
    run = sub.add_parser("run", help="replay one conversation against one server")
    run.add_argument("--url", required=True, help="the server, for example http://127.0.0.1:18400")
    run.add_argument("--capture", required=True, type=Path, help="the capture directory")
    run.add_argument("--conversation", required=True, help="the tag that `list` prints")
    run.add_argument("--label", required=True, help="the setting under test, for the summary")
    run.add_argument("--round", default="1")
    run.add_argument("--out", required=True, type=Path, help="the TSV to append the rows to")
    run.add_argument("--first-turn", type=int, default=1)
    run.add_argument("--last-turn", type=int, help="the last turn to replay, counted from 1")
    run.add_argument("--max-new", type=int, help="cap each reply here, under the recorded max_tokens")
    run.add_argument("--seed", type=int, default=1234)
    run.add_argument("--slot", type=int, default=0)
    run.add_argument("--as-sent", action="store_true", help="skip the changes the router makes to a body")
    run.add_argument("--timeout", type=float, default=7200.0, help="seconds one turn may take")
    run.add_argument("--pid", type=int, help="the server's process, for its resident memory after each turn")
    run.add_argument("--flag-cmd", help="a command run after each turn with its start and end epochs; "
                                        "what it prints flags the turn")
    run.add_argument("--save-slot", help="after the last turn, save the slot under this name; "
                                         "the row holds its size")
    run.add_argument("--restore", help="before the first turn, load the slot saved under this name by `prime`")
    pr = sub.add_parser("prime", help="read one turn's prompt, generate nothing, and save the slot")
    pr.add_argument("--url", required=True)
    pr.add_argument("--capture", required=True, type=Path)
    pr.add_argument("--conversation", required=True)
    pr.add_argument("--turn", type=int, default=1, help="the turn whose prompt to read, counted from 1")
    pr.add_argument("--save", required=True, help="the name to save the slot under")
    pr.add_argument("--slot", type=int, default=0)
    pr.add_argument("--as-sent", action="store_true", help="skip the changes the router makes to a body")
    pr.add_argument("--timeout", type=float, default=7200.0)
    sm = sub.add_parser("summary", help="compare two labels on the same turns")
    sm.add_argument("tsv", type=Path)
    sm.add_argument("--x", required=True)
    sm.add_argument("--y", required=True)
    a = ap.parse_args()
    {"list": cmd_list, "run": cmd_run, "prime": cmd_prime, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    main()
