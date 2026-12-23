"""tools/check_build/tool_calls.py: the judge of a tool call, and the run
against a stub server on an ephemeral port."""
import http.server
import json
import sys
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from check_build import tool_calls  # noqa: E402

CASES = {c.id: c for c in tool_calls.CASES}


def call(name, args):
    """A message with one tool call. A string goes in as the raw arguments."""
    raw = args if isinstance(args, str) else json.dumps(args)
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": "x", "type": "function", "function": {"name": name, "arguments": raw}}]}


def text(words):
    return {"role": "assistant", "content": words}


def judge(case_id, message, finish="tool_calls"):
    return tool_calls.judge(CASES[case_id], message, finish)


class Judge(unittest.TestCase):
    def test_a_right_call_is_valid_and_good(self):
        self.assertEqual(judge("read1", call("read", {"filePath": "/work/app/config.yaml"})), (True, True, "read"))

    def test_an_unknown_tool_is_not_valid(self):
        self.assertEqual(judge("read1", call("open_file", {"filePath": "/work/app/config.yaml"})),
                         (False, False, "unknown tool open_file"))

    def test_arguments_that_are_not_json_are_not_valid(self):
        for raw in ('{"filePath": "/work/app/config.yaml"', "", None):
            message = call("read", "")
            message["tool_calls"][0]["function"]["arguments"] = raw
            self.assertEqual(judge("read1", message), (False, False, "arguments are not JSON"), raw)

    def test_a_missing_required_argument_is_not_valid(self):
        self.assertEqual(judge("read1", call("read", {"offset": 1})), (False, False, "a required argument is missing"))
        self.assertEqual(judge("read1", call("read", ["/work/app/config.yaml"])),
                         (False, False, "a required argument is missing"))

    def test_a_wrong_type_is_not_valid(self):
        for offset in ("100", True, None, [100]):
            message = call("read", {"filePath": "/work/app/src/server.py", "offset": offset, "limit": 50})
            self.assertEqual(judge("read2", message), (False, False, "argument offset"), offset)

    def test_an_argument_that_the_tool_does_not_have_is_not_valid(self):
        self.assertEqual(judge("read1", call("read", {"filePath": "/work/app/config.yaml", "mode": "r"})),
                         (False, False, "argument mode"))

    def test_the_second_call_must_be_valid_too(self):
        message = call("read", {"filePath": "/work/app/config.yaml"})
        message["tool_calls"] += call("nope", {})["tool_calls"]
        self.assertEqual(judge("read1", message), (False, False, "unknown tool nope"))

    def test_a_call_that_leaks_into_the_text_is_not_valid(self):
        for words, leak in (('<tool_call>{"name": "read"}</tool_call>', "<tool_call"),
                            ("Done.</tool_call>", "</tool_call"),
                            ("<function=read>", "<function="), ('[TOOL_CALLS]read{"filePath"', "[TOOL_CALLS]"),
                            ("<|tool_call_begin|>", "<|tool")):
            self.assertEqual(judge("read1", text(words), "stop"), (False, False, "a call in the text: " + leak))
        self.assertFalse(judge("none1", text("Not found. [TOOL_CALLS]"), "stop")[0])

    def test_a_reply_that_is_cut_is_not_valid(self):
        self.assertEqual(judge("none1", text("The page"), "length"), (False, False, "finish length"))

    def test_no_call_is_valid_and_not_good(self):
        self.assertEqual(judge("read1", text("I cannot do that."), "stop"), (True, False, "no call"))

    def test_a_valid_call_to_the_wrong_tool_or_file_is_not_good(self):
        self.assertEqual(judge("read1", call("bash", {"command": "cat /work/app/config.yaml"})), (True, False, "bash"))
        self.assertEqual(judge("read1", call("read", {"filePath": "/etc/passwd"})), (True, False, "read"))

    def test_a_rule_that_cannot_read_the_arguments_is_not_good(self):
        message = call("write", {"filePath": "/work/app/data/items.json", "content": "[1,"})
        self.assertEqual(judge("write2", message), (True, False, "JSONDecodeError"))

    def test_a_case_without_a_tool_wants_text_and_no_call(self):
        self.assertEqual(judge("none1", text("The page does not exist."), "stop"), (True, True, "no tool wanted"))
        self.assertEqual(judge("none1", text("  "), "stop"), (True, False, "no tool wanted"))
        self.assertEqual(judge("none1", call("bash", {"command": "ls"})), (True, False, "no tool wanted"))
        self.assertEqual(judge("none2", text("It has 42 lines."), "stop"), (True, True, "no tool wanted"))
        self.assertEqual(judge("none2", text("It has 12 lines."), "stop"), (True, False, "no tool wanted"))


class StubServer:
    """A server that answers each request with answer(body): (status, reply).
    A reply of None closes the connection."""

    def __init__(self, answer):
        stub, self.bodies = self, []

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.bodies.append((self.path, body))
                status, reply = answer(self.path, body)
                if reply is None:
                    return
                data = reply if isinstance(reply, bytes) else json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *a):
                pass

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


READ = call("read", {"filePath": "/work/app/config.yaml"})
TIMINGS = {"prompt_n": 901, "predicted_n": 57}


def reply(message, finish="tool_calls"):
    return 200, {"choices": [{"message": message, "finish_reason": finish}], "timings": TIMINGS}


class RunTools(unittest.TestCase):
    def test_a_row_per_case_and_seed_with_the_full_message(self):
        with StubServer(lambda path, body: reply(READ)) as server:
            rows = tool_calls.run_tools(server.url, "a-model", {})
        self.assertEqual(len(rows), 48)
        self.assertEqual({(r["id"], r["seed"]) for r in rows}, {(c, s) for c in CASES for s in (0, 1)})
        first = rows[0]
        self.assertEqual((first["id"], first["valid"], first["good"], first["why"], first["finish"]),
                         ("read1", True, True, "read", "tool_calls"))
        self.assertEqual(first["message"], READ)
        self.assertEqual(first["timings"], TIMINGS)
        self.assertEqual(json.loads(json.dumps(rows)), rows)

    def test_the_request_is_the_one_of_a_coding_agent(self):
        sampling = {"temperature": 0.7, "top_k": 0}
        with StubServer(lambda path, body: reply(READ)) as server:
            tool_calls.run_tools(server.url + "/", "a-model", sampling, seeds=1)
        self.assertEqual(len(server.bodies), 24)
        path, body = server.bodies[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(body["model"], "a-model")
        self.assertEqual(body["tool_choice"], "auto")
        self.assertEqual({t["function"]["name"] for t in body["tools"]},
                         {"bash", "read", "edit", "write", "grep", "glob"})
        self.assertEqual([m["role"] for m in body["messages"]], ["system", "user"])
        self.assertEqual((body["temperature"], body["top_k"], body["seed"]), (0.7, 0, 1000))

    def test_without_sampling_the_server_uses_its_own(self):
        with StubServer(lambda path, body: reply(READ)) as server:
            tool_calls.run_tools(server.url, "a-model", {}, seeds=1)
        self.assertEqual(set(server.bodies[0][1]), {"model", "messages", "tools", "tool_choice", "max_tokens", "seed"})

    def test_a_failed_request_stops_the_run(self):
        failures = {"an error status": (500, {"error": {"message": "failed to decode"}}),
                    "a closed connection": (200, None), "a body that is not JSON": (200, b"<html>"),
                    "an error in the body": (200, {"error": {"message": "failed to decode"}}),
                    "no choice": (200, {"choices": []})}
        for name, failure in failures.items():
            with self.subTest(name):
                answers = iter([reply(READ), failure])
                with StubServer(lambda path, body: next(answers)) as server:
                    with self.assertRaises(tool_calls.RequestFailed) as caught:
                        tool_calls.run_tools(server.url, "a-model", {})
                self.assertEqual(len(server.bodies), 2)
                self.assertIn("read2", str(caught.exception))
                if "error" in name:
                    self.assertIn("failed to decode", str(caught.exception))

    def test_a_server_that_is_gone_stops_the_run(self):
        with StubServer(lambda path, body: reply(READ)) as server:
            pass
        with self.assertRaises(tool_calls.RequestFailed):
            tool_calls.run_tools(server.url, "a-model", {})


if __name__ == "__main__":
    unittest.main()
