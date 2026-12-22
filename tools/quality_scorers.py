"""The scoring rules of tools/quality-bench.py.

score(scoring, text) reads a task's [scoring] table and a reply, and returns
a score from 0 to 1. The rules are fixed before any run, and docs/QUALITY.md
says what each one gives.

Code from a reply runs only in run_sandboxed.
"""
import contextlib
import json
import os
import re
import resource
import secrets
import signal
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

# A user, network, mount, IPC and PID namespace. Every mount is read-only
# except the run's own directory.
_SANDBOX_SH = r'''
set -e
mount --bind "$1" "$1"
awk '{print $2}' /proc/self/mounts | while read -r m; do
  m=$(printf '%b' "$m")
  [ "$m" = "$1" ] && continue
  mount -o remount,bind,ro "$m" 2>/dev/null || true
done
cd "$1"
shift
exec "$@"
'''
_UNSHARE = ["unshare", "--user", "--map-root-user", "--net", "--mount", "--ipc",
            "--pid", "--fork", "--kill-child", "--mount-proc", "--"]
MEMORY = 4 << 30
FILE_SIZE = 64 << 20


def _limits(timeout):
    def apply():
        resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))
        resource.setrlimit(resource.RLIMIT_FSIZE, (FILE_SIZE, FILE_SIZE))
        resource.setrlimit(resource.RLIMIT_CPU, (timeout + 1, timeout + 1))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return apply


def run_sandboxed(runner, files, timeout=30):
    """Run the Python source `runner` with each of `files` (strings) written
    to a file and passed as an argument, in a fresh directory with no network
    and nothing else writable. The runner hands back its result with
    `_result(value)`. Return the last such value, or None if it fails, gives
    none, or runs past `timeout` s. What the code prints itself is never the
    result: each run marks its result lines with a new random tag."""
    mark = f"@@result-{secrets.token_hex(8)}@@ "
    runner = ("def _result(v):\n    import json, sys\n"
              f"    sys.stdout.write({mark!r} + json.dumps(v) + '\\n')\n"
              "    sys.stdout.flush()\n" + runner)
    with tempfile.TemporaryDirectory(prefix="quality-") as d:
        paths = []
        for i, content in enumerate([runner, *files]):
            p = os.path.join(d, f"f{i}.py")
            with open(p, "w") as f:
                f.write(content)
            paths.append(p)
        out_path = os.path.join(d, "stdout")
        cmd = [*_UNSHARE, "sh", "-c", _SANDBOX_SH, "sandbox", d, sys.executable, "-I", *paths]
        env = {"PATH": "/usr/bin:/bin", "HOME": d, "TMPDIR": d, "LANG": "C.UTF-8"}
        with open(out_path, "w") as out:
            p = subprocess.Popen(cmd, cwd=d, stdin=subprocess.DEVNULL, stdout=out,
                                 stderr=subprocess.DEVNULL, env=env, start_new_session=True,
                                 preexec_fn=_limits(timeout))
            try:
                p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                return None
            finally:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(p.pid, signal.SIGKILL)
                p.wait()
        with open(out_path, errors="replace") as f:
            found = [ln[len(mark):] for ln in f.read().splitlines() if ln.startswith(mark)]
        try:
            return json.loads(found[-1])
        except (ValueError, IndexError):
            return None


def sandbox_works():
    """Whether run_sandboxed can run code here. A bench run checks this
    first: a broken sandbox would score every code task 0."""
    return run_sandboxed("_result('ok')", []) == "ok"


# The Norwegian tag a reply may write in place of the English one.
NORWEGIAN_TAGS = {"ANSWER": "SVAR", "SELECTED": "VALGT", "CONFLICT": "KONFLIKT", "MISSING": "MANGLER"}


def tagged(text, tag):
    """The values of the lines `TAG: value`, in text order, for `tag` or its
    Norwegian tag. The tag starts its line. Case, markup around the tag
    (`**Answer:**`, `- ANSWER:`, `### ANSWER:`) and `*` or backticks around
    the value do not count."""
    alt = "|".join(re.escape(t) for t in (tag, NORWEGIAN_TAGS.get(tag)) if t)
    out = []
    for line in text.splitlines():
        m = re.match(rf"[\s*_`#>-]*(?:{alt})[*_`\s]*[:：]\s*(.+)", line, re.I)
        if m:
            out.append(m.group(1).strip("*` \t"))
    return out


def answer_line(text):
    """The value of the last ANSWER line, or None."""
    got = tagged(text, "ANSWER")
    return got[-1] if got else None


def _norm_answer(s):
    s = s.strip().strip("`*. ").lower().replace(" ", "").replace(",", "")
    if s[:1].isdigit():
        s = re.sub(r"(seconds|second|s)$", "", s)
    return s.rstrip("()")


def score_answer(sc, text):
    a = answer_line(text)
    if a is None:
        return 0.0
    return 1.0 if _norm_answer(a) in {_norm_answer(w) for w in sc["want"]} else 0.0


def _norm_code(s):
    s = s.strip().strip("`").strip()
    s = re.sub(r"^[+\-]\s*", "", s)
    return re.sub(r"\s+", " ", s).strip()


def score_review_line(sc, text):
    a = answer_line(text)
    if a is None:
        return 0.0
    return 1.0 if any(_norm_code(w) == _norm_code(a) for w in sc["want"]) else 0.0


def score_choice(sc, text):
    got = tagged(text, "ANSWER")
    return 1.0 if got and got[-1].upper()[:1] == sc["want"].upper() else 0.0


def code_block(text):
    """The longest fenced Python block of a reply, or None."""
    blocks = re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", text, re.S)
    return max(blocks, key=len) if blocks else None


PRELUDE = r'''
import ast, sys, types, json
def _raises(f, exc=Exception):
    try:
        f()
    except exc:
        return True
    except Exception:
        return False
    return False
def _msg(f):
    try:
        f()
    except Exception as e:
        return str(e)
    return None
def _eq(got, want):
    if isinstance(got, tuple):
        got = list(got)
    if isinstance(want, tuple):
        want = list(want)
    return got == want
def _same(f, g, argsets):
    for a in argsets:
        try:
            x = ("ok", f(*a))
        except Exception as e:
            x = ("err", type(e).__name__)
        try:
            y = ("ok", g(*a))
        except Exception as e:
            y = ("err", type(e).__name__)
        if x != y:
            return False
    return True
def _count_ifs(src):
    return sum(isinstance(n, (ast.If, ast.IfExp)) for n in ast.walk(ast.parse(src)))
def _func(src, name):
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.FunctionDef) and n.name == name:
            return n
def _calls(src, fname, callee):
    f = _func(src, fname)
    return f is not None and any(isinstance(n, ast.Call) and getattr(n.func, "id", None) == callee for n in ast.walk(f))
def _func_lines(src, name):
    f = _func(src, name)
    return 999 if f is None else f.end_lineno - f.lineno + 1
'''

# argv: prelude, setup, reply, original source, checks (JSON)
CHECK_RUNNER = r'''
import sys, json
exec(open(sys.argv[1]).read())
exec(open(sys.argv[2]).read())
_SRC = open(sys.argv[3]).read()
_orig = types.ModuleType("_orig")
exec(open(sys.argv[4]).read(), _orig.__dict__)
# The reply is imported, not run as a script: its `__main__` block stays out.
_ns = dict(globals(), __name__="solution")
exec(_SRC, _ns)
res = []
for chk in json.load(open(sys.argv[5])):
    try:
        res.append(bool(eval(chk, _ns)))
    except Exception:
        res.append(False)
_result(res)
'''


def score_checks(sc, text):
    src = code_block(text)
    if src is None:
        return 0.0
    res = run_sandboxed(CHECK_RUNNER, [PRELUDE, sc.get("setup", ""), src, sc.get("source", ""),
                                       json.dumps(sc["checks"])], sc.get("timeout", 30))
    if not (isinstance(res, list) and len(res) == len(sc["checks"])
            and all(isinstance(r, bool) for r in res)):
        return 0.0
    return sum(res) / len(res)


# argv: module under test, the reply's tests. Prints [tests, failures].
MUTANT_RUNNER = r'''
import sys, json
ns = {"__name__": "solution"}
exec(open(sys.argv[1]).read(), ns)
exec(open(sys.argv[2]).read(), ns)
fails = 0
n = 0
for k, v in list(ns.items()):
    if k.startswith("test") and callable(v):
        n += 1
        try:
            v()
        except Exception:
            fails += 1
_result([n, fails])
'''


def mutate(source, old, new):
    """source with the last `old` replaced: the code, not the docstring."""
    if old not in source:
        raise ValueError(f"mutant does not apply: {old!r}")
    i = source.rindex(old)
    return source[:i] + new + source[i + len(old):]


def score_mutants(sc, text):
    """The share of mutants the reply's tests kill, 8 mutants at a time. 0
    when the tests find nothing to run or fail on the correct source."""
    tests = code_block(text)
    if tests is None:
        return 0.0
    timeout = sc.get("timeout", 30)
    base = run_sandboxed(MUTANT_RUNNER, [sc["source"], tests], timeout)
    if not base or base[0] == 0 or base[1] != 0:
        return 0.0

    def killed(mutant):
        m = run_sandboxed(MUTANT_RUNNER, [mutate(sc["source"], *mutant), tests], timeout)
        return bool(m and m[1] > 0)
    with ThreadPoolExecutor(8) as ex:
        return sum(ex.map(killed, sc["mutants"])) / len(sc["mutants"])


def words(text):
    return re.findall(r"[A-Za-zÆØÅæøåéÉ0-9'’-]+", text)


def sentences(text):
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def body(text):
    """The reply without a code fence around it."""
    return re.sub(r"^```[a-z]*\n|```$", "", text.strip()).strip()


BOKMAL_WORDS = set("og i er det som på en ikke at for med til av har de vi jeg seg kan om var men så eller fra "
                   "nå når der hun han et den vil skal blir være også mer bare etter hvor hva".split())
ENGLISH_WORDS = {"the", "and", "is", "of", "to", "with", "this", "that"}


def norwegian(text):
    """Whether text reads as Norwegian: common Norwegian words are over 12%
    of all words, and at most one common English word."""
    w = [x.lower() for x in words(text)]
    if not w:
        return False
    hits = sum(1 for x in w if x in BOKMAL_WORDS)
    eng = sum(1 for x in w if x in ENGLISH_WORDS)
    return hits / len(w) > 0.12 and eng <= 1


def _lines(text):
    return [line.strip() for line in text.splitlines() if line.strip()]


def _answer_text(text):
    a = answer_line(text)
    return None if a is None else a.strip("`*. ").strip()


def _acrostic(t, letters):
    lines = _lines(t)
    if len(lines) != len(letters):
        return 0.0
    return sum(1 for line, c in zip(lines, letters) if line.lstrip("*_#- ").upper().startswith(c)) / len(letters)


def _answer_list(t, want):
    got = (_answer_text(t) or "").lower().replace(" ", "").split(",")
    return sum(1 for g, w in zip(got, want) if g.strip() == w) / len(want)


def _answer_words(t, want):
    got = set(re.findall(r"[a-zæøå]+", (_answer_text(t) or "").lower()))
    return sum(1 for alt in want if got & set(alt)) / len(want)


def _sentence_words(t, count, n):
    s = sentences(t)
    if len(s) != count:
        return 0.0
    return sum(1 for x in s if len(words(x)) == n) / count


def _marker_words(t, ws, lo=None, hi=None):
    k = sum(1 for x in words(t) if x.lower() in set(ws))
    return (lo is None or k >= lo) and (hi is None or k <= hi)


CHECKS = {
    "sentences": lambda t, c: len(sentences(t)) == c["n"],
    "lines": lambda t, c: len(_lines(t)) == c["n"],
    "paragraphs": lambda t, c: len([p for p in re.split(r"\n\s*\n", t) if p.strip()
                                    and not p.strip().startswith(tuple(c.get("ignore", [])))]) == c["n"],
    "min_words": lambda t, c: len(words(t)) >= c["n"],
    "max_words": lambda t, c: len(words(t)) <= c["n"],
    "contains": lambda t, c: c["text"] in t if c.get("case") else c["text"].lower() in t.lower(),
    "absent": lambda t, c: c["text"].lower() not in t.lower(),
    "count_min": lambda t, c: t.lower().count(c["text"].lower()) >= c["n"],
    "starts_with": lambda t, c: t.startswith(c["text"]),
    "ends_with": lambda t, c: t.rstrip().endswith(c["text"]),
    "norwegian": lambda t, c: norwegian(t),
    "marker_words": lambda t, c: _marker_words(t, c["words"], c.get("min"), c.get("max")),
    "acrostic": lambda t, c: _acrostic(t, c["letters"]),
    "pangram": lambda t, c: len({ch for ch in t.lower() if "a" <= ch <= "z"}) == 26,
    "answer_list": lambda t, c: _answer_list(t, c["want"]),
    "answer_words": lambda t, c: _answer_words(t, c["want"]),
    "sentence_words": lambda t, c: _sentence_words(t, c["count"], c["n"]),
    "sentence_max_words": lambda t, c: all(len(words(x)) <= c["n"] for x in sentences(t)),
    "sentence_starts": lambda t, c: len(sentences(t)) > c["index"]
                                    and sentences(t)[c["index"]].lstrip("«\"*").startswith(c["text"]),
    "bullets": lambda t, c: len(_lines(t)) == c["n"] and all(x.startswith("- ") for x in _lines(t)),
    "bullet_max_words": lambda t, c: all(len(words(x)) <= c["n"] for x in _lines(t)),
    "first_line_contains": lambda t, c: bool(_lines(t)) and c["text"].lower() in _lines(t)[0].lower(),
    "no_regex": lambda t, c: not re.search(c["pattern"], t.lower() if c.get("lower") else t),
}


def score_constraints(sc, text):
    """The mean of the constraints met; a constraint may give a share. A
    reply under min_words words scores 0."""
    t = body(text)
    if len(words(t)) < sc.get("min_words", 1):
        return 0.0
    parts = [float(CHECKS[c["check"]](t, c)) for c in sc["constraints"]]
    return sum(parts) / len(parts)


# A Given/When/Then/And line of a story, in English or Norwegian, after list markup.
CRITERIA_RE = re.compile(r"^[*\-\s]*(given|when|then|and|gitt|når|så|og)\b", re.I)


def score_stories(sc, text):
    """0.2 for the format (at least three story blocks, each with As/Given/
    When/Then), 0.6 for the share of requirements covered (any keyword of
    one), 0.2 when no acceptance line names a banned term."""
    if len(words(text)) < 20:
        return 0.0
    low = text.lower()
    blocks = re.split(r"(?im)^\s*[#*\-\d.\s]*(?:story|brukerhistorie)\b", text)[1:]
    gwt = [b for b in blocks if re.search(r"(?i)\b(as|som)\b", b) and re.search(r"(?i)\b(given|gitt)\b", b)
           and re.search(r"(?i)\b(when|når)\b", b) and re.search(r"(?i)\b(then|så)\b", b)]
    fmt = 1.0 if len(blocks) >= 3 and len(gwt) == len(blocks) else 0.0
    cov = sum(1 for r in sc["reqs"] if any(k in low for k in r)) / len(sc["reqs"])
    crit = [line.lower() for line in text.splitlines() if CRITERIA_RE.match(line.strip())]
    scope = 0.0 if any(b in c for c in crit for b in sc["banned"]) else 1.0
    return 0.2 * fmt + 0.6 * cov + 0.2 * scope


def _ids(value):
    return [x.upper() for x in re.findall(r"[A-Za-z]+\d*", value)]


def score_selected(sc, text):
    got = tagged(text, "SELECTED")
    return 1.0 if got and set(_ids(got[-1])) == set(sc["want"]) else 0.0


def score_order(sc, text):
    """1 for the exact order, else half the share of places right."""
    got = tagged(text, "ORDER")
    if not got:
        return 0.0
    g = _ids(got[-1])
    if g == sc["want"]:
        return 1.0
    return sum(1 for a, b in zip(g, sc["want"]) if a == b) / len(sc["want"]) * 0.5


def score_spec_f1(sc, text):
    """F1 of the planted issues found: conflicting pairs and requirements
    with information missing."""
    want = {("C",) + tuple(sorted(c)) for c in sc["conflicts"]} | {("M", m) for m in sc["missing"]}
    got = set()
    for v in tagged(text, "CONFLICT"):
        r = sorted(set(re.findall(r"R\d+", v.upper())))
        if len(r) == 2:
            got.add(("C",) + tuple(r))
    for v in tagged(text, "MISSING"):
        for r in set(re.findall(r"R\d+", v.upper())):
            got.add(("M", r))
    tp = len(got & want)
    if tp == 0:
        return 0.0
    p, r = tp / len(got), tp / len(want)
    return 2 * p * r / (p + r)


def score_notes(sc, text):
    """Half the share of `must` items covered, half the share of rules met:
    at most max_words words, no ticket IDs, no `must_not` term, and with
    `bokmal`, norwegian()."""
    t = text.strip()
    low = t.lower()
    w = words(t)
    if len(w) < 10:
        return 0.0
    parts = [len(w) <= sc["max_words"],
             not re.search(r"\b[A-Z]{2,}-\d+\b", t),
             all(x not in low for x in sc["must_not"])]
    if sc.get("bokmal"):
        parts.append(norwegian(t))
    cov = sum(1 for r in sc["must"] if any(k in low for k in r)) / len(sc["must"])
    return 0.5 * cov + 0.5 * sum(parts) / len(parts)


METHODS = {
    "answer": score_answer,
    "review_line": score_review_line,
    "choice": score_choice,
    "checks": score_checks,
    "mutants": score_mutants,
    "constraints": score_constraints,
    "stories": score_stories,
    "selected": score_selected,
    "order": score_order,
    "spec_f1": score_spec_f1,
    "notes": score_notes,
}


def score(scoring, text):
    """The score of reply `text` under a task's scoring table."""
    return float(METHODS[scoring["method"]](scoring, text or ""))
