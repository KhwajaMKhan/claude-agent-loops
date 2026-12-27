import json
import unittest

from chat_agent.streaming import MessageAssembler, encode_sse, iter_sse, parse_anthropic_stream, parse_sse_text


class SseTests(unittest.TestCase):
    def test_encode_round_trip(self):
        event = {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "héllo\nworld"}}
        frame = encode_sse(event, 7).decode("utf-8")
        self.assertTrue(frame.startswith("id: 7\nevent: content_block_delta\n"))
        self.assertTrue(frame.endswith("\n\n"))
        self.assertEqual(parse_sse_text(frame), [event])

    def test_multiline_data_and_comments(self):
        stream = [": keep-alive\n", "event: custom\n", "data: {\"a\":\n", "data: 1}\n", "\n"]
        self.assertEqual(list(iter_sse(stream)), [("custom", '{"a":\n1}')])

    def test_parse_anthropic_stream_bytes(self):
        raw = (
            b"event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\"}}\n\n"
            b"event: ping\ndata: {\"type\": \"ping\"}\n\n"
            b"event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
        )
        events = list(parse_anthropic_stream(raw.splitlines(keepends=True)))
        self.assertEqual([e["type"] for e in events], ["message_start", "ping", "message_stop"])

    def test_invalid_json_becomes_error(self):
        events = list(parse_anthropic_stream(["event: x\n", "data: {not json\n", "\n"]))
        self.assertEqual(events[0]["type"], "error")


class AssemblerTests(unittest.TestCase):
    def test_assembles_text_and_tool_input(self):
        assembler = MessageAssembler()
        events = [
            {"type": "message_start", "message": {"id": "msg_1"}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Look"}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "ing up."}},
            {"type": "content_block_stop", "index": 0},
            {"type": "content_block_start", "index": 1, "content_block": {"type": "tool_use", "id": "toolu_1", "name": "lookup_project_status", "input": {}}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "{\"project_id\": "}},
            {"type": "content_block_delta", "index": 1, "delta": {"type": "input_json_delta", "partial_json": "\"MEG-2026-0042\"}"}},
            {"type": "content_block_stop", "index": 1},
            {"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "toolu_2", "name": "calculator", "input": {}}},
            {"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": json.dumps({"expression": "2+2"})}},
            {"type": "content_block_stop", "index": 2},
            {"type": "message_delta", "delta": {"stop_reason": "tool_use"}},
            {"type": "message_stop"},
        ]
        for event in events:
            assembler.feed(event)
        self.assertEqual(assembler.text(), "Looking up.")
        self.assertEqual(assembler.stop_reason, "tool_use")
        uses = assembler.tool_uses()
        self.assertEqual([u["name"] for u in uses], ["lookup_project_status", "calculator"])
        self.assertEqual(uses[0]["input"], {"project_id": "MEG-2026-0042"})
        self.assertNotIn("_partial_json", assembler.content()[1])

    def test_invalid_tool_json_defaults_to_empty(self):
        assembler = MessageAssembler()
        assembler.feed({"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "t", "name": "calculator", "input": {}}})
        assembler.feed({"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": "{bad"}})
        assembler.feed({"type": "content_block_stop", "index": 0})
        self.assertEqual(assembler.tool_uses()[0]["input"], {})


if __name__ == "__main__":
    unittest.main()
