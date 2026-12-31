"""The answer, built from what the router relays to the client."""

import json
import unittest

from router.protocol.dialect import ANTHROPIC, OPENAI
from router.textlog.answer import reader_for


def oai_frames(*chunks):
    return b"".join(b"data: " + json.dumps(c).encode() + b"\n\n"
                    for c in chunks) + b"data: [DONE]\n\n"


def delta(finish=None, **fields):
    return {"choices": [{"index": 0, "delta": fields, "finish_reason": finish}]}


def anthropic_frames(*events):
    return b"".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode()
                    for e in events)


def block_start(index, block):
    return {"type": "content_block_start", "index": index,
            "content_block": block}


def block_delta(index, **delta):
    return {"type": "content_block_delta", "index": index, "delta": delta}


def closing(stop):
    return {"type": "message_delta", "delta": {"stop_reason": stop},
            "usage": {"output_tokens": 9}}


class AnOpenAIStream(unittest.TestCase):

    STREAM = oai_frames(
        delta(role="assistant", content=""),
        delta(reasoning_content="Think "),
        delta(reasoning_content="first."),
        delta(content="Hello"),
        delta(content=" there."),
        delta(tool_calls=[{"index": 0, "id": "call_1", "type": "function",
                           "function": {"name": "read", "arguments": ""}}]),
        delta(tool_calls=[{"index": 0, "function": {"arguments": '{"pa'}}]),
        delta(tool_calls=[{"index": 0, "function": {"arguments": 'th": "a"}'}}]),
        delta(finish="tool_calls"),
        {"choices": [], "usage": {"prompt_tokens": 3}})

    def test_gives_the_whole_answer(self):
        reader = reader_for(OPENAI)
        reader.feed(self.STREAM)
        self.assertEqual(reader.answer(), {
            "content": "Hello there.", "reasoning": "Think first.",
            "tool_calls": [{"id": "call_1", "name": "read",
                            "arguments": '{"path": "a"}'}],
            "finish": "tool_calls", "cut": None})

    def test_pieces_that_split_an_event_give_the_same_answer(self):
        whole = reader_for(OPENAI)
        whole.feed(self.STREAM)
        split = reader_for(OPENAI)
        for i in range(0, len(self.STREAM), 7):
            split.feed(self.STREAM[i:i + 7])
        self.assertEqual(split.answer(), whole.answer())

    def test_a_length_stop_is_marked_cut(self):
        reader = reader_for(OPENAI)
        reader.feed(oai_frames(delta(content="Hel"), delta(finish="length")))
        self.assertEqual(reader.answer()["cut"], "length")

    def test_a_stream_with_no_finish_is_marked_error(self):
        reader = reader_for(OPENAI)
        reader.feed(oai_frames(delta(content="Hel")))
        self.assertEqual(reader.answer()["cut"], "error")

    def test_an_error_in_the_stream_is_marked_error(self):
        reader = reader_for(OPENAI)
        reader.feed(oai_frames(delta(content="Hel"),
                               {"error": {"message": "gone"}}))
        self.assertEqual(reader.answer()["cut"], "error")

    def test_a_client_that_left_is_marked_so(self):
        reader = reader_for(OPENAI)
        reader.feed(oai_frames(delta(content="Hel"), delta(finish="stop")))
        self.assertEqual(reader.answer(left=True)["cut"], "client_left")


class OddIndexes(unittest.TestCase):

    def test_tool_calls_with_mixed_indexes_do_not_raise(self):
        reader = reader_for(OPENAI)
        reader.feed(oai_frames(
            delta(tool_calls=[{"index": 0, "id": "a", "function": {"name": "x"}}]),
            delta(tool_calls=[{"index": None, "id": "b", "function": {"name": "y"}}]),
            delta(finish="tool_calls")))
        self.assertEqual(len(reader.answer()["tool_calls"]), 2)


class AnOpenAIWholeReply(unittest.TestCase):

    def test_gives_the_whole_answer(self):
        reader = reader_for(OPENAI)
        reader.whole(json.dumps({"choices": [{
            "index": 0, "finish_reason": "stop",
            "message": {"role": "assistant", "content": "Hi.",
                        "reasoning_content": "Short.",
                        "tool_calls": [{"id": "c", "type": "function",
                                        "function": {"name": "ls",
                                                     "arguments": "{}"}}]}}]
        }).encode())
        self.assertEqual(reader.answer(), {
            "content": "Hi.", "reasoning": "Short.",
            "tool_calls": [{"id": "c", "name": "ls", "arguments": "{}"}],
            "finish": "stop", "cut": None})

    def test_an_error_body_is_marked_error(self):
        reader = reader_for(OPENAI)
        reader.whole(b'{"error": {"message": "no slot"}}')
        self.assertEqual(reader.answer()["cut"], "error")


class AnAnthropicStream(unittest.TestCase):

    def test_gives_the_whole_answer(self):
        reader = reader_for(ANTHROPIC)
        reader.feed(anthropic_frames(
            block_start(0, {"type": "thinking", "thinking": ""}),
            block_delta(0, type="thinking_delta", thinking="Plan "),
            block_delta(0, type="thinking_delta", thinking="it."),
            block_delta(0, type="signature_delta", signature="x"),
            block_start(1, {"type": "text", "text": ""}),
            block_delta(1, type="text_delta", text="Done"),
            block_start(2, {"type": "tool_use", "id": "toolu_1",
                            "name": "Bash", "input": {}}),
            block_delta(2, type="input_json_delta", partial_json='{"c": '),
            block_delta(2, type="input_json_delta", partial_json='"ls"}'),
            closing("tool_use"),
            {"type": "message_stop"}))
        self.assertEqual(reader.answer(), {
            "content": "Done", "reasoning": "Plan it.",
            "tool_calls": [{"id": "toolu_1", "name": "Bash",
                            "arguments": '{"c": "ls"}'}],
            "finish": "tool_use", "cut": None})

    def test_max_tokens_is_marked_cut(self):
        reader = reader_for(ANTHROPIC)
        reader.feed(anthropic_frames(closing("max_tokens")))
        self.assertEqual(reader.answer()["cut"], "length")

    def test_an_error_event_is_marked_error(self):
        reader = reader_for(ANTHROPIC)
        reader.feed(anthropic_frames(
            {"type": "error", "error": {"type": "api_error", "message": "x"}}))
        self.assertEqual(reader.answer()["cut"], "error")


class AnAnthropicWholeReply(unittest.TestCase):

    def test_gives_the_whole_answer(self):
        reader = reader_for(ANTHROPIC)
        reader.whole(json.dumps({
            "type": "message", "stop_reason": "end_turn",
            "content": [{"type": "thinking", "thinking": "Hm."},
                        {"type": "text", "text": "Yes."},
                        {"type": "tool_use", "id": "t", "name": "Read",
                         "input": {"file": "a"}}]}).encode())
        self.assertEqual(reader.answer(), {
            "content": "Yes.", "reasoning": "Hm.",
            "tool_calls": [{"id": "t", "name": "Read",
                            "arguments": '{"file": "a"}'}],
            "finish": "end_turn", "cut": None})


class Junk(unittest.TestCase):
    """The reader sits in the relay. Nothing it is fed may raise."""

    def test_junk_never_raises(self):
        for dialect in (OPENAI, ANTHROPIC):
            reader = reader_for(dialect)
            reader.feed(b"data: [1, 2]\n\ndata: {nope\n\nevent: x\ndata: 3\n\n")
            reader.feed(b'data: {"choices": "x"}\n\n')
            reader.feed(b'event: content_block_delta\ndata: {"delta": 5}\n\n')
            reader.whole(b"[]")
            reader.whole(b'{"choices": [7], "content": [8]}')
            self.assertEqual(reader.answer()["cut"], "error")


if __name__ == "__main__":
    unittest.main()
