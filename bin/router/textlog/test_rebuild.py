"""Every request is rebuilt exactly from the lines of the text log."""

import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path

from router.textlog import TextLog, turns
from router.textlog.lines import IMAGE_NOTE

DAY = time.mktime((2026, 12, 30, 12, 0, 0, 0, 0, -1))
NEXT_DAY = DAY + 86400
ANSWER = {"content": "ok", "reasoning": "", "tool_calls": [],
          "finish": "stop", "cut": None}
TOOLS = [{"type": "function", "function": {"name": "read",
                                           "parameters": {"type": "object"}}}]


def record(messages, conv="c1", at=DAY, tools=None, system=None):
    return {"time": at, "conv": conv, "model": "m", "build": "b1",
            "effort": "high", "path": "/v1/chat/completions",
            "messages": messages, "system": system, "tools": tools,
            "answer": ANSWER}


def user(text):
    return {"role": "user", "content": text}


def assistant(text):
    return {"role": "assistant", "content": text,
            "reasoning_content": "why " + text}


def tool_turn(n):
    return [{"role": "assistant", "content": None, "tool_calls": [
                {"id": f"t{n}", "type": "function",
                 "function": {"name": "read", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": f"t{n}", "content": f"file {n}"}]


class Rebuild(unittest.TestCase):

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="textlog-"))
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.log = TextLog(self.dir)

    def write(self, *records):
        for one in records:
            self.log.keep(one)
        self.assertTrue(self.log.flush(10))

    def lines(self):
        return [json.loads(line) for path in sorted(self.dir.iterdir())
                for line in path.read_text().splitlines() if line]

    def test_a_growing_conversation_keeps_only_the_new_messages(self):
        first = [{"role": "system", "content": "Be brief."}, user("hi")]
        second = first + [assistant("hello")] + tool_turn(1) + [user("more")]
        self.write(record(first, tools=TOOLS), record(second, tools=TOOLS))
        kept = [line for line in self.lines() if line["type"] == "turn"]
        self.assertEqual([len(line["messages"]) for line in kept], [2, 4])
        self.assertEqual(kept[1]["after"], kept[0]["id"])
        self.assertEqual(kept[1]["keep"], 2)
        self.assertEqual([t["messages"] for t in turns(self.dir)],
                         [first, second])
        self.assertEqual([t["tools"] for t in turns(self.dir)], [TOOLS, TOOLS])

    def test_the_tools_are_written_once_a_file(self):
        convs = [record([user(f"q{n}")], conv=f"c{n}", tools=TOOLS)
                 for n in range(3)]
        self.write(*convs)
        self.assertEqual(
            [line["type"] for line in self.lines()],
            ["tools", "turn", "turn", "turn"])

    def test_a_changed_earlier_message_is_kept_from_where_it_differs(self):
        long = [user("one"), assistant("two"), user("three"),
                assistant("four"), user("five")]
        compacted = [user("one"), assistant("a summary"), user("five again")]
        edited = compacted[:1] + [assistant("a summary, edited")]
        self.write(record(long), record(compacted), record(edited))
        kept = [line for line in self.lines() if line["type"] == "turn"]
        self.assertEqual([line["keep"] for line in kept], [0, 1, 1])
        self.assertEqual([line["after"] for line in kept],
                         [None, kept[0]["id"], kept[1]["id"]])
        self.assertEqual([t["messages"] for t in turns(self.dir)],
                         [long, compacted, edited])

    def test_an_anthropic_system_prompt_is_rebuilt(self):
        system = [{"type": "text", "text": "You are a coding agent."}]
        messages = [{"role": "user", "content": [
            {"type": "text", "text": "fix it"}]}]
        self.write(record(messages, system=system),
                   record(messages + [{"role": "assistant", "content": [
                       {"type": "tool_use", "id": "x", "name": "Bash",
                        "input": {"command": "ls"}}]}], system=system))
        self.assertEqual([t["system"] for t in turns(self.dir)],
                         [system, system])
        self.assertEqual(
            [line["type"] for line in self.lines()],
            ["system", "turn", "turn"])

    def test_an_image_is_only_a_note(self):
        picture = "iVBORw0KGgo" * 50
        messages = [{"role": "user", "content": [
            {"type": "text", "text": "what is this"},
            {"type": "image_url",
             "image_url": {"url": f"data:image/png;base64,{picture}"}},
            {"type": "image", "source": {"type": "base64",
                                         "media_type": "image/png",
                                         "data": picture}}]}]
        self.write(record(messages))
        text = "".join(p.read_text() for p in self.dir.iterdir())
        self.assertNotIn(picture, text)
        content = next(turns(self.dir))["messages"][0]["content"]
        self.assertEqual(content[1:], [dict(IMAGE_NOTE, type="image_url"),
                                       dict(IMAGE_NOTE, type="image")])

    def test_each_day_file_stands_alone(self):
        first = [user("hi")]
        second = first + [assistant("hello"), user("next")]
        self.write(record(first, tools=TOOLS),
                   record(second, at=NEXT_DAY, tools=TOOLS))
        names = sorted(p.name for p in self.dir.iterdir())
        self.assertEqual(names, ["texts-20261230.jsonl.gz",
                                 "texts-20261231.jsonl"])
        today = [json.loads(line) for line in
                 (self.dir / names[1]).read_text().splitlines()]
        self.assertEqual([line["type"] for line in today], ["tools", "turn"])
        self.assertIsNone(today[1]["after"])
        self.assertEqual([t["messages"] for t in turns(self.dir)],
                         [first, second])

    def test_a_request_with_no_conversation_stands_alone(self):
        self.write(record([user("a")], conv=None),
                   record([user("a"), assistant("b"), user("c")], conv=None))
        kept = [line for line in self.lines() if line["type"] == "turn"]
        self.assertEqual([line["after"] for line in kept], [None, None])


if __name__ == "__main__":
    unittest.main()
