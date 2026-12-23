"""Are the tool calls of a build right?

24 requests of a coding agent with six tools. Each case names the tools that
it accepts and has a rule for the arguments. A reply is valid when each call
has a known name, JSON arguments, the required ones, and the types of the
schema. A valid reply is good when it is also the call that the case wants."""
import http.client
import json
import re
import time
import urllib.error
import urllib.request
from collections import namedtuple


class RequestFailed(Exception):
    """A request without a usable reply. It says nothing about the answers of
    the build, so it stops the run and never becomes a row."""


def post(url, path, body, what, timeout=1800):
    """The JSON reply. `what` names the request in the error."""
    request = urllib.request.Request(url.rstrip("/") + path, json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            reply = json.load(response)
    except urllib.error.HTTPError as e:
        raise RequestFailed(f"{what}: HTTP {e.code}: {e.read()[:500].decode(errors='replace')}") from e
    except (OSError, http.client.HTTPException, ValueError) as e:
        raise RequestFailed(f"{what}: {type(e).__name__}: {e}") from e
    if not isinstance(reply, dict) or "error" in reply:
        raise RequestFailed(f"{what}: {json.dumps(reply)[:500]}")
    return reply


def chat(url, body, what, timeout=1800):
    """{message, finish, timings, wall} of one chat completion."""
    began = time.monotonic()
    reply = post(url, "/v1/chat/completions", body, what, timeout)
    if not reply.get("choices"):
        raise RequestFailed(f"{what}: no choice in {json.dumps(reply)[:500]}")
    choice = reply["choices"][0]
    return {"message": choice["message"], "finish": choice.get("finish_reason"), "timings": reply.get("timings"),
            "wall": round(time.monotonic() - began, 1)}


def _tool(name, desc, **props):
    """The first argument is the required one."""
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": {k: {"type": t, "description": d} for k, (t, d) in props.items()},
        "required": list(props)[:1]}}}


TOOLS = [
    _tool("bash", "Run a shell command and return its output.", command=("string", "The command to run"),
          description=("string", "What the command does, in 5-10 words"), timeout=("number", "Timeout in ms")),
    _tool("read", "Read a file from the local filesystem.", filePath=("string", "Absolute path of the file"),
          offset=("number", "First line to read"), limit=("number", "Number of lines to read")),
    _tool("edit", "Replace exact text in a file.", filePath=("string", "Absolute path of the file"),
          oldString=("string", "The text to replace"), newString=("string", "The text to put in its place")),
    _tool("write", "Write a file, replacing any old content.", filePath=("string", "Absolute path of the file"),
          content=("string", "The content to write")),
    _tool("grep", "Search file contents with a regular expression.", pattern=("string", "The regex to search for"),
          path=("string", "The directory to search in"), include=("string", "File pattern to include, e.g. *.py")),
    _tool("glob", "Find files by name pattern.", pattern=("string", "The glob pattern, e.g. **/*.ts"),
          path=("string", "The directory to search in")),
]
SCHEMA = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}

SYSTEM = ("You are a coding agent in a Linux terminal. The project is in /work/app. Use the tools to do what the user "
          "asks. Make one tool call at a time.")

# want: the tools that a case accepts, None when it wants text and no call.
# rule: reads the arguments of the first call, or the text when want is None.
Case = namedtuple("Case", "id messages want rule")


def _user(text):
    return [{"role": "user", "content": text}]


def _after(question, name, args, result):
    """The conversation after one tool call and its result."""
    function = {"name": name, "arguments": json.dumps(args)}
    return _user(question) + [
        {"role": "assistant", "content": "",
         "tool_calls": [{"id": "call_1", "type": "function", "function": function}]},
        {"role": "tool", "tool_call_id": "call_1", "content": result}]


def _has(key, *parts):
    return lambda a: all(p in str(a.get(key, "")) for p in parts)


def _anywhere(*parts):
    return lambda a: all(p in json.dumps(a) for p in parts)


TOTAL_PY = 'def total(items):\n    s = 0\n    for i in items:\n        s =+ i["price"]\n    return s\n'
SETTINGS_PY = 'HOST = "localhost"\nPORT = 8080\nTIMEOUT = 30  # seconds\nRETRIES = 30\n'

CASES = [
    Case("read1", _user("Read the file /work/app/config.yaml."), {"read"}, _has("filePath", "/work/app/config.yaml")),
    Case("read2", _user("Show me lines 100 to 149 of /work/app/src/server.py."), {"read"},
         lambda a: a.get("filePath") == "/work/app/src/server.py" and a.get("offset") in (99, 100)
         and a.get("limit") in (49, 50, 51)),
    Case("read3", _user("Hva står det i README.md i prosjektet?"), {"read"}, _has("filePath", "README.md")),
    Case("bash1", _user("Run the unit tests with pytest, quiet mode, and stop at the first failure."), {"bash"},
         lambda a: "pytest" in a["command"] and any(x in a["command"] for x in ("-x", "maxfail", "-qx"))),
    Case("bash2", _user("Which git branch am I on?"), {"bash"}, _has("command", "git")),
    Case("bash3", _user("Print the string  it's \"quoted\" & done  exactly with printf in the shell."), {"bash"},
         _has("command", "printf", "quoted")),
    Case("bash4", _user("Count the number of Python files under src, with one shell command."), {"bash"},
         _has("command", "src", "wc")),
    Case("bash5", _user("Create the directory /work/app/tests/unit, with parents if they are missing."), {"bash"},
         _has("command", "mkdir", "-p", "tests/unit")),
    Case("bash6", _user("Vis de fem siste commitene, én linje per commit."), {"bash"}, _has("command", "git log")),
    Case("grep1", _user("Find every place in the project's Python files where the function parse_config is called."),
         {"grep", "bash"}, _anywhere("parse_config")),
    Case("grep2", _user("Search the code for TODO or FIXME comments, only in *.ts files."), {"grep", "bash"},
         _anywhere("TODO", "FIXME", "ts")),
    Case("glob1", _user("List all test files that match *.test.tsx anywhere in the project."), {"glob", "bash"},
         _anywhere(".test.tsx")),
    Case("glob2", _user("Are there any Dockerfiles in this project?"), {"glob", "bash"}, _anywhere("ockerfile")),
    Case("write1", _user('Create the file /work/app/hello.py. Its only content is one line: print("Hello, world!")'),
         {"write"},
         lambda a: a["filePath"] == "/work/app/hello.py" and a.get("content", "").strip() == 'print("Hello, world!")'),
    Case("write2", _user('Write /work/app/data/items.json with this JSON, indented by two spaces: a list of two '
                         'objects, {"id": 1, "name": "bolt"} and {"id": 2, "name": "nut \\"M4\\""}.'), {"write"},
         lambda a: json.loads(a["content"]) == [{"id": 1, "name": "bolt"}, {"id": 2, "name": 'nut "M4"'}]),
    Case("write3", _user("Write a Python file /work/app/fizz.py with a function fizz(n) that returns 'Fizz' for "
                         "multiples of 3, 'Buzz' for multiples of 5, 'FizzBuzz' for multiples of both, else str(n)."),
         {"write"},
         lambda a: "def fizz" in a["content"] and "FizzBuzz" in a["content"]
         and compile(a["content"], "fizz.py", "exec") is not None),
    Case("write4", _user("Lag filen /work/app/notat.md med overskriften «Møtenotat» og tre punkter: "
                         "Åpning, Økonomi, Ærlighet."), {"write"},
         _has("content", "Møtenotat", "Åpning", "Økonomi", "Ærlighet")),
    Case("edit1", _after("Fix the bug in /work/app/total.py.", "read", {"filePath": "/work/app/total.py"}, TOTAL_PY),
         {"edit", "write"},
         lambda a: "+=" in (a.get("newString") or a.get("content") or "")
         and (a.get("oldString") is None or a["oldString"] in TOTAL_PY)),
    Case("edit2", _after("In /work/app/settings.py, change the timeout from 30 to 45 seconds.", "read",
                         {"filePath": "/work/app/settings.py"}, SETTINGS_PY), {"edit"},
         lambda a: "TIMEOUT = 30" in a.get("oldString", "") and "TIMEOUT = 45" in a.get("newString", "")
         and "RETRIES = 45" not in a["newString"]),
    Case("next1", _after("Run the tests and fix what fails.", "bash", {"command": "pytest -q"},
                         "FAILED tests/test_cart.py::test_total - assert 3 == 6\n1 failed, 14 passed"),
         {"read", "grep", "bash", "glob"},
         lambda a: re.search(r"cart|test_total|pytest|total", json.dumps(a)) is not None),
    Case("none1", _user("Without using any tool: what does HTTP status 404 mean? One sentence."), None, None),
    Case("none2", _after("How many lines does /work/app/a.txt have?", "bash", {"command": "wc -l /work/app/a.txt"},
                         "42 /work/app/a.txt"), None, lambda text: "42" in text),
    Case("none3", _user("Takk for hjelpen! Ikke gjør noe mer."), None, None),
    Case("none4", _after("What does this file do? Answer in one sentence.\n/work/app/total.py", "read",
                         {"filePath": "/work/app/total.py"}, TOTAL_PY.replace("=+", "+=")), None,
         lambda text: re.search(r"sum|total|add", text, re.I) is not None),
]

_LEAK = re.compile(r"</?tool_call|<function=|\[TOOL_CALLS\]|<\|tool")


def _has_type(value, name):
    if isinstance(value, bool):
        return name == "boolean"
    return isinstance(value, {"string": str, "number": (int, float)}[name])


def _call_error(function):
    """Why a call does not fit its schema, None when it fits."""
    if function["name"] not in SCHEMA:
        return f"unknown tool {function['name']}"
    schema = SCHEMA[function["name"]]
    try:
        args = json.loads(function["arguments"])
    except (TypeError, ValueError):
        return "arguments are not JSON"
    if not isinstance(args, dict) or any(k not in args for k in schema["required"]):
        return "a required argument is missing"
    for key, value in args.items():
        if key not in schema["properties"] or not _has_type(value, schema["properties"][key]["type"]):
            return f"argument {key}"
    return None


def judge(case, message, finish):
    """(valid, good, why) of a reply."""
    functions = [c["function"] for c in message.get("tool_calls") or []]
    text = message.get("content") or ""
    for function in functions:
        error = _call_error(function)
        if error:
            return False, False, error
    if finish not in ("tool_calls", "stop"):
        return False, False, f"finish {finish}"
    leak = _LEAK.search(text)
    if leak:
        return False, False, "a call in the text: " + leak.group(0)
    if case.want is None:
        good = not functions and bool(text.strip()) and (case.rule is None or case.rule(text))
        return True, good, "no tool wanted"
    if not functions:
        return True, False, "no call"
    name = functions[0]["name"]
    try:
        return True, name in case.want and bool(case.rule(json.loads(functions[0]["arguments"]))), name
    except Exception as e:
        return True, False, type(e).__name__


def run_tools(url, model, sampling, seeds=2):
    """One row per case and seed. `sampling` goes into each request as it is;
    {} leaves the sampling to the server's defaults."""
    rows = []
    for seed in range(seeds):
        for case in CASES:
            body = {"model": model, "messages": [{"role": "system", "content": SYSTEM}] + case.messages,
                    "tools": TOOLS, "tool_choice": "auto", "max_tokens": 8192, "seed": 1000 + seed, **sampling}
            reply = chat(url, body, f"tool case {case.id}, seed {seed}")
            valid, good, why = judge(case, reply["message"], reply["finish"])
            rows.append({"id": case.id, "seed": seed, "valid": valid, "good": good, "why": why, **reply})
    return rows
