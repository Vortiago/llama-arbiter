"""tools/replay-bench.py: the capture it reads, the body it sends, the row it
writes and the verdict it gives.

The replay cases run against tests/fake_backend.py. The rest give the tool
the bodies, replies or rows a run would see and check what it makes of them.
"""
import copy
import importlib.util
import json
import tempfile
import types
import unittest
from pathlib import Path

from fake_backend import FakeBackend

ROOT = Path(__file__).resolve().parent.parent
SPEC = importlib.util.spec_from_file_location("replay_bench", ROOT / "tools" / "replay-bench.py")
replay_bench = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay_bench)

TOOLS = [{"name": "read_file", "description": "Read a file.",
          "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}}}]
SYSTEM = [{"type": "text", "text": "You are a coding agent. " * 40}]


def session():
    """Three turns of an invented agent session: a question, a tool call and
    its result, a second tool call and its result."""
    history = [{"role": "user", "content": "Rename the helper in util.py and fix its callers."}]
    bodies = [{"model": "any", "max_tokens": 4096, "stream": True, "temperature": 1.0,
               "system": SYSTEM, "tools": TOOLS, "messages": copy.deepcopy(history)}]
    for n, path in enumerate(("util.py", "main.py")):
        history += [
            {"role": "assistant", "content": [
                {"type": "tool_use", "id": f"call_{n}", "name": "read_file", "input": {"path": path}}]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": f"call_{n}",
                 "content": f"def helper_{n}(x):\n    return x + {n}\n" * 30}]},
        ]
        bodies.append(dict(bodies[0], messages=copy.deepcopy(history)))
    return bodies


def write_capture(directory, bodies, tag="0a1b2c3d", first_ns=999_000):
    """The bodies as the router's CAPTURE writes them: one file a request,
    named for the time it came in and the conversation."""
    for n, body in enumerate(bodies):
        (Path(directory) / f"{first_ns + n * 1000}-{tag}.json").write_text(json.dumps(body))


class Conversations(unittest.TestCase):
    def test_groups_by_conversation_and_orders_by_time_as_a_number(self):
        with tempfile.TemporaryDirectory() as d:
            for name in ("1000-aaaa.json", "999-aaaa.json", "1500-bbbb_x1y2z3.json", "notes.txt"):
                (Path(d) / name).write_text("{}")
            found = replay_bench.conversations(Path(d))
            self.assertEqual(sorted(found), ["aaaa", "bbbb_x1y2z3"])
            self.assertEqual([p.name for p in found["aaaa"]], ["999-aaaa.json", "1000-aaaa.json"])


class Extends(unittest.TestCase):
    def test_a_body_that_adds_messages_extends_the_one_before(self):
        a, b, _ = session()
        self.assertTrue(replay_bench.extends(a, b))

    def test_a_moved_cache_mark_does_not_break_the_extension(self):
        a, b, _ = session()
        b = copy.deepcopy(b)
        b["messages"][0] = {"role": "user", "content": [
            {"type": "text", "text": a["messages"][0]["content"], "cache_control": {"type": "ephemeral"}}]}
        a = copy.deepcopy(a)
        a["messages"][0] = {"role": "user", "content": [{"type": "text", "text": a["messages"][0]["content"]}]}
        self.assertTrue(replay_bench.extends(a, b))

    def test_another_system_prompt_is_another_thread(self):
        a, b, _ = session()
        self.assertFalse(replay_bench.extends(a, dict(b, system="A short side request.")))

    def test_fewer_messages_is_another_thread(self):
        a, b, _ = session()
        self.assertFalse(replay_bench.extends(b, a))


class Prepared(unittest.TestCase):
    def test_adds_the_slot_the_cache_and_the_seed(self):
        body = replay_bench.prepared(session()[0], max_new=None, seed=7, slot=0, as_router=True)
        self.assertEqual((body["id_slot"], body["cache_prompt"], body["seed"]), (0, True, 7))

    def test_caps_generation_at_max_new(self):
        self.assertEqual(replay_bench.prepared(session()[0], 256, 1, 0, True)["max_tokens"], 256)

    def test_a_recorded_cap_under_max_new_stays(self):
        self.assertEqual(replay_bench.prepared(session()[0], 8192, 1, 0, True)["max_tokens"], 4096)

    def test_sampling_and_stream_stay_as_recorded(self):
        body = replay_bench.prepared(dict(session()[0], top_p=0.9), 256, 1, 0, True)
        self.assertEqual((body["temperature"], body["top_p"], body["stream"]), (1.0, 0.9, True))

    def test_a_late_system_message_becomes_a_user_message_as_the_router_sends_it(self):
        late = dict(session()[0], messages=session()[0]["messages"] + [{"role": "system", "content": "tokens left"}])
        self.assertEqual(replay_bench.prepared(late, 256, 1, 0, True)["messages"][-1]["role"], "user")
        self.assertEqual(replay_bench.prepared(late, 256, 1, 0, False)["messages"][-1]["role"], "system")

    def test_the_effort_lands_in_the_template_as_the_router_sends_it(self):
        body = dict(session()[0], output_config={"effort": "low"})
        sent = replay_bench.prepared(body, 256, 1, 0, True)
        self.assertEqual(sent["chat_template_kwargs"], {"reasoning_effort": "low"})


TIMINGS = {"prompt_n": 2000, "prompt_ms": 4000.0, "cache_n": 30000, "predicted_n": 300,
           "predicted_ms": 30000.0, "draft_n": 360, "draft_n_accepted": 180, "gen_steps": 120}


class Facts(unittest.TestCase):
    def reply(self, **over):
        base = {"content": [{"type": "thinking", "thinking": "..."}, {"type": "text", "text": "done"}],
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 2000, "cache_read_input_tokens": 30000, "output_tokens": 300,
                          "output_tokens_details": {"thinking_tokens": 120}},
                "timings": dict(TIMINGS)}
        base.update(over)
        return base

    def test_rates_and_steps_from_the_timings(self):
        row = replay_bench.turn_facts(self.reply())
        self.assertEqual((row["read_n"], row["cache_n"], row["prompt_tokens"]), (2000, 30000, 32000))
        self.assertAlmostEqual(row["read_tok_s"], 500.0)
        self.assertAlmostEqual(row["gen_tok_s"], 10.0)
        self.assertAlmostEqual(row["ms_per_step"], 250.0)
        self.assertAlmostEqual(row["accepted_per_step"], 1.5)
        self.assertAlmostEqual(row["draft_per_step"], 3.0)
        self.assertAlmostEqual(row["acceptance"], 0.5)
        self.assertEqual((row["thinking_n"], row["tool_call"], row["depth"]), (120, 0, 32300))

    def test_a_tool_use_block_is_a_tool_call(self):
        reply = self.reply(stop_reason="tool_use",
                           content=[{"type": "tool_use", "id": "c", "name": "read_file", "input": {}}])
        self.assertEqual(replay_bench.turn_facts(reply)["tool_call"], 1)

    def test_without_timings_the_counts_come_from_usage_and_the_rates_stay_empty(self):
        row = replay_bench.turn_facts(self.reply(timings=None))
        self.assertEqual((row["read_n"], row["cache_n"], row["gen_n"]), (2000, 30000, 300))
        self.assertIsNone(row["gen_tok_s"])
        self.assertIsNone(row["accepted_per_step"])

    def test_without_steps_the_step_figures_stay_empty(self):
        timings = {k: v for k, v in TIMINGS.items() if k != "gen_steps"}
        row = replay_bench.turn_facts(self.reply(timings=timings))
        self.assertIsNone(row["ms_per_step"])
        self.assertAlmostEqual(row["acceptance"], 0.5)


class Stream(unittest.TestCase):
    def test_the_events_fold_into_one_reply(self):
        events = [
            {"type": "message_start", "message": {"usage": {"input_tokens": 50, "cache_read_input_tokens": 10,
                                                            "output_tokens": 0}}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "name": "read_file"}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "{}"}},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"},
             "usage": {"output_tokens": 12, "output_tokens_details": {"thinking_tokens": 4}},
             "timings": dict(TIMINGS)},
            {"type": "message_stop"},
        ]
        reply = replay_bench.fold_stream(events)
        self.assertEqual(reply["stop_reason"], "tool_use")
        self.assertEqual(reply["usage"]["input_tokens"], 50)
        self.assertEqual(reply["usage"]["output_tokens"], 12)
        self.assertEqual(reply["timings"]["gen_steps"], 120)
        self.assertEqual(replay_bench.turn_facts(reply)["tool_call"], 1)


class Replay(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name) / "capture"
        self.dir.mkdir()
        write_capture(self.dir, session())
        # The fake writes a saved slot where its store says.
        self.be = FakeBackend(busy_ms=0, store=types.SimpleNamespace(slots=Path(tmp.name)))
        self.addCleanup(self.be.stop)

    def replay(self, **over):
        args = dict(url=self.be.url, paths=replay_bench.conversations(self.dir)["0a1b2c3d"],
                    max_new=64, seed=11, slot=0, as_router=True)
        args.update(over)
        return list(replay_bench.replay(**args))

    def test_each_turn_sends_the_recorded_body_with_only_the_added_keys(self):
        self.replay()
        added = {"id_slot", "cache_prompt", "seed", "max_tokens"}
        sent = [chat["body"] for chat in self.be.answers]
        self.assertEqual(len(sent), 3)
        for recorded, body in zip(session(), sent):
            self.assertEqual({k: v for k, v in body.items() if k not in added},
                             {k: v for k, v in recorded.items() if k not in added})
            self.assertEqual(body["max_tokens"], 64)

    def test_a_later_turn_reads_only_what_is_new(self):
        rows = self.replay()
        self.assertEqual(rows[0]["cache_n"], 0)
        for before, after in zip(rows, rows[1:]):
            self.assertGreater(after["cache_n"], 0)
            self.assertLess(after["read_n"], after["prompt_tokens"] - before["prompt_tokens"] + 8)

    def test_the_last_row_holds_the_size_of_the_saved_slot(self):
        rows = self.replay(save_as="replay-test.bin")
        self.assertEqual([r.get("slot_bytes") for r in rows], [None, None, self.be.save_bytes])

    def test_a_side_request_is_skipped_and_counted(self):
        a, b, c = session()
        write_capture(self.dir, [a, dict(b, system="A short side request."), {"model": "any"}, c],
                      tag="5e6f7a8b")
        rows = self.replay(paths=replay_bench.conversations(self.dir)["5e6f7a8b"])
        self.assertEqual([r["turn"] for r in rows], [1, 4])
        self.assertEqual([r["skipped"] for r in rows], [0, 2])
        self.assertEqual(len(self.be.answers), 2)

    def test_a_later_turn_rereads_nothing_the_turn_before_held(self):
        rows = self.replay()
        self.assertEqual([r["reread"] for r in rows], [None, 0, 0])

    def test_a_restored_slot_comes_back_before_the_first_turn(self):
        primed = replay_bench.prime(self.be.url, replay_bench.conversations(self.dir)["0a1b2c3d"][0],
                                    slot=0, as_router=True, save_as="prime.bin")
        self.assertEqual(self.be.answers[-1]["body"]["max_tokens"], 0)
        self.assertEqual(self.be.saves, ["prime.bin"])
        self.assertGreater(primed["read_n"], 0)
        paths = replay_bench.conversations(self.dir)["0a1b2c3d"][1:]
        rows = self.replay(paths=paths, restore="prime.bin", first_turn=2)
        self.assertEqual(self.be.restores[-1:], ["prime.bin"])
        self.assertEqual(rows[0]["turn"], 2)
        self.assertGreater(rows[0]["cache_n"], 0)

    def test_rows_number_the_turns_and_mark_each_extension(self):
        rows = self.replay()
        self.assertEqual([r["turn"] for r in rows], [1, 2, 3])
        self.assertEqual([r["extends"] for r in rows], ["", 1, 1])


def rows(label, rnd, gen_tok_s, turns=(1, 2), flag=""):
    """Rows of one round of one label: each turn generates 100 tokens."""
    return [{"label": label, "round": str(rnd), "session": "s", "turn": str(t), "flag": flag,
             "extends": "1", "gen_n": "100", "gen_ms": str(100_000 / gen_tok_s), "steps": "40",
             "accepted_n": "60", "draft_n": "120", "read_n": "", "read_ms": "", "ttft_s": "1.0",
             "rss_anon_mib": "", "depth": "1000"} for t in turns]


class Compare(unittest.TestCase):
    def test_a_clear_gain_of_more_than_5_percent_wins(self):
        table = rows("x", 1, 11.0) + rows("y", 1, 10.0) + rows("x", 2, 11.2) + rows("y", 2, 10.0) \
            + rows("x", 3, 10.8) + rows("y", 3, 10.0)
        got = replay_bench.compare(table, "x", "y", "gen_tok_s")
        self.assertAlmostEqual(got["diff_pct"], 10.0, places=6)
        self.assertEqual((got["n"], got["verdict"]), (3, "x wins"))

    def test_a_lower_time_per_step_is_the_win(self):
        table = rows("x", 1, 10.0) + rows("y", 1, 11.0) + rows("x", 2, 10.0) + rows("y", 2, 11.0)
        self.assertEqual(replay_bench.compare(table, "x", "y", "ms_per_step")["verdict"], "y wins")

    def test_one_round_gives_no_verdict(self):
        table = rows("x", 1, 20.0) + rows("y", 1, 10.0)
        self.assertEqual(replay_bench.compare(table, "x", "y", "gen_tok_s")["verdict"], "no difference")

    def test_a_flagged_turn_leaves_its_pair_out(self):
        table = rows("x", 1, 10.0, turns=(1,)) + rows("x", 1, 99.0, turns=(2,), flag="busy") \
            + rows("y", 1, 10.0)
        self.assertAlmostEqual(replay_bench.compare(table, "x", "y", "gen_tok_s")["x"], 10.0)

    def test_a_turn_one_side_lacks_is_left_out(self):
        table = rows("x", 1, 10.0, turns=(1, 2, 3)) + rows("y", 1, 10.0, turns=(1, 2))
        self.assertEqual(replay_bench.paired_turns(table, "x", "y", "1"), {("s", "1"), ("s", "2")})


class ByDepth(unittest.TestCase):
    def test_turns_fall_in_the_band_of_their_depth(self):
        table = [dict(r, depth=d) for r, d in zip(rows("x", 1, 10.0, turns=(1, 2, 3)), ("500", "20000", "70000"))]
        bands = replay_bench.by_depth(table, "x", (16384, 65536))
        self.assertEqual([b["turns"] for b in bands], [1, 1, 1])
        self.assertEqual([b["band"] for b in bands], ["0-16k", "16k-64k", "64k+"])


if __name__ == "__main__":
    unittest.main()
