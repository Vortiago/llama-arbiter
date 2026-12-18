"""The scoring rules of tools/quality-bench.py.

score(scoring, text) reads a task's [scoring] table and a reply, and returns
a score from 0 to 1. The rules are fixed before any run, and docs/QUALITY.md
says what each one gives.

Code from a reply runs only in run_sandboxed.
"""
import json
import os
import re
import resource
import signal
import subprocess
import sys
import tempfile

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
    and nothing else writable. Return the JSON value of the last line it
    prints, or None if it fails, prints none, or runs past `timeout` s."""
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
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
                return None
            finally:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
        try:
            with open(out_path, errors="replace") as f:
                lines = f.read().strip().splitlines()
            return json.loads(lines[-1])
        except (ValueError, IndexError):
            return None


def sandbox_works():
    """Whether run_sandboxed can run code here. A bench run checks this
    first: a broken sandbox would score every code task 0."""
    return run_sandboxed("import json\nprint(json.dumps('ok'))", []) == "ok"


def answer_line(text):
    """The text after the last `ANSWER:`, or None."""
    m = re.findall(r"ANSWER:\s*(.+)", text)
    return m[-1].strip() if m else None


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


def tagged(text, tags):
    """The values of lines `TAG: value` for any of `tags`, in text order.
    Case and leading markup do not count."""
    alt = "|".join(re.escape(t) for t in tags)
    out = []
    for line in text.splitlines():
        m = re.match(rf"^[*_`\-\s]*(?:{alt})\s*[:：]\s*(.+)$", line.strip(), re.I)
        if m:
            out.append(m.group(1).strip().strip("*`_ ."))
    return out


def score_choice(sc, text):
    got = tagged(text, ["ANSWER", "SVAR"])
    return 1.0 if got and got[-1].upper()[:1] == sc["want"].upper() else 0.0


METHODS = {
    "answer": score_answer,
    "review_line": score_review_line,
    "choice": score_choice,
}


def score(scoring, text):
    """The score of reply `text` under a task's scoring table."""
    return float(METHODS[scoring["method"]](scoring, text or ""))
