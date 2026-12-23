"""tools/check_build/speed.py: the requests it sends and the rows it makes,
against a stub server on an ephemeral port."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tests")]
from check_build import speed  # noqa: E402
from check_build.tool_calls import RequestFailed  # noqa: E402
from test_check_build_tool_calls import StubServer  # noqa: E402

# The timings that a server gave for c01 with tools.
TIMINGS = {"prompt_n": 688, "prompt_ms": 3019.284, "prompt_per_second": 227.8685940110304, "predicted_n": 482,
           "predicted_ms": 11864.593, "predicted_per_second": 40.54079225473642, "draft_n": 456,
           "draft_n_accepted": 303, "gen_steps": 178}
PREFILL_TIMINGS = {"prompt_n": 32768, "prompt_ms": 40000.0, "prompt_per_second": 819.2, "predicted_n": 1,
                   "predicted_ms": 0.001, "predicted_per_second": 1000000.0}
CHAT = "/v1/chat/completions"


def server(chat_timings=TIMINGS, text_tokens=40000, fail_at=None):
    """A stub of llama-server. `fail_at` is the number of the request that gets a 500."""
    seen = []

    def answer(path, body):
        seen.append(path)
        if len(seen) == fail_at:
            return 500, {"error": {"message": "failed to decode"}}
        if path == "/tokenize":
            return 200, {"tokens": list(range(text_tokens))}
        if path == "/completion":
            return 200, {"content": "a", "timings": PREFILL_TIMINGS}
        return 200, {"choices": [{"message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                     "timings": chat_timings}
    return StubServer(answer)


class RunSpeed(unittest.TestCase):
    def test_two_tasks_without_and_with_tools_then_the_prefill(self):
        with server() as stub:
            rows = speed.run_speed(stub.url, "a-model", {}, None)
        self.assertEqual([(r["task"], r["tools"]) for r in rows],
                         [("c01", False), ("q01", False), ("c01", True), ("q01", True), ("prefill", False)])
        self.assertEqual(json.loads(json.dumps(rows)), rows)
        self.assertEqual({frozenset(r) for r in rows}, {frozenset(rows[0])})

    def test_a_row_keeps_the_speed_of_each_part(self):
        with server() as stub:
            row = speed.run_speed(stub.url, "a-model", {}, None)[0]
        self.assertEqual([row[k] for k in ("step_ms", "gen_steps", "draft_n", "draft_acc", "predicted_n", "prompt_n")],
                         [66.66, 178, 456, 303, 482, 688])
        self.assertAlmostEqual(row["gen_tps"], 40.54, places=2)
        self.assertAlmostEqual(row["prompt_tps"], 227.87, places=2)
        self.assertEqual((row["finish"], row["timings"]), ("stop", TIMINGS))

    def test_the_tasks_are_sent_as_the_router_sends_them(self):
        with server() as stub:
            speed.run_speed(stub.url, "a-model", {"temperature": 0.7}, "medium=low,high=max")
        chats = [body for path, body in stub.bodies if path == CHAT]
        self.assertEqual(len(chats), 4)
        for body in chats:
            self.assertEqual([body[k] for k in ("model", "seed", "max_tokens", "cache_prompt", "temperature")],
                             ["a-model", 4242, 8192, False, 0.7])
            self.assertEqual(body["chat_template_kwargs"], {"reasoning_effort": "max"})
            self.assertNotIn("reasoning_effort", body)
        self.assertEqual(["tools" in body for body in chats], [False, False, True, True])
        self.assertEqual(chats[2]["tool_choice"], "auto")
        self.assertEqual(chats[0]["messages"], chats[2]["messages"])
        self.assertNotEqual(chats[0]["messages"], chats[1]["messages"])

    def test_the_prefill_reads_32k_tokens_and_has_no_step(self):
        with server() as stub:
            row = speed.run_speed(stub.url, "a-model", {}, None)[-1]
        path, body = stub.bodies[-1]
        self.assertEqual(path, "/completion")
        self.assertEqual((len(body["prompt"]), body["n_predict"], body["cache_prompt"]), (32768, 1, False))
        self.assertEqual((row["prompt_n"], row["prompt_tps"]), (32768, 819.2))
        self.assertEqual((row["step_ms"], row["gen_tps"], row["draft_n"], row["draft_acc"]), (None, None, None, None))

    def test_a_long_prompt_warms_the_server_before_the_first_task(self):
        with server() as stub:
            speed.run_speed(stub.url, "a-model", {}, None)
        self.assertEqual([path for path, _ in stub.bodies],
                         ["/tokenize", "/completion", CHAT, CHAT, CHAT, CHAT, "/completion"])
        warm = stub.bodies[1][1]
        self.assertEqual((len(warm["prompt"]), warm["cache_prompt"]), (4096, False))
        self.assertGreater(warm["n_predict"], 1)

    def test_a_failed_request_stops_the_run(self):
        for number, name in ((1, "tokenize"), (2, "warm"), (3, "c01"), (6, "q01"), (7, "prefill")):
            with self.subTest(name), server(fail_at=number) as stub:
                with self.assertRaisesRegex(RequestFailed, f"{name}.*failed to decode"):
                    speed.run_speed(stub.url, "a-model", {}, None)
                self.assertEqual(len(stub.bodies), number)

    def test_a_reply_without_step_timings_stops_the_run(self):
        no_steps, no_tokens = ({k: v for k, v in TIMINGS.items() if k != gone} for gone in ("gen_steps", "predicted_n"))
        for timings in (None, {}, no_steps, no_tokens, {**TIMINGS, "gen_steps": 0}):
            with self.subTest(timings), server(chat_timings=timings) as stub:
                with self.assertRaisesRegex(RequestFailed, "c01"):
                    speed.run_speed(stub.url, "a-model", {}, None)

    def test_the_text_is_long_enough_for_the_prefill(self):
        with server() as stub:
            speed.run_speed(stub.url, "a-model", {}, None)
        text = stub.bodies[0][1]["content"]
        self.assertGreater(len(text), 32768 * 4)
        self.assertIn((ROOT / "tools/bench-text/long-read.md").read_text(), text)


if __name__ == "__main__":
    unittest.main()
