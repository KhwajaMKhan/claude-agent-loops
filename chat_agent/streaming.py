"""Server-Sent Events encoding and parsing, plus assembly of streamed content blocks."""

import json
from typing import Any, Dict, Iterable, Iterator, List, Optional, Tuple


def encode_sse(event: Dict[str, Any], event_id: Optional[int] = None) -> bytes:
    """Encode one event as an SSE frame. The event name is the event's type field."""
    name = str(event.get("type", "message"))
    lines = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    lines.append(f"event: {name}")
    payload = json.dumps(event, ensure_ascii=False)
    for line in payload.split("\n"):
        lines.append(f"data: {line}")
    return ("\n".join(lines) + "\n\n").encode("utf-8")


def iter_sse(lines: Iterable[Any]) -> Iterator[Tuple[str, str]]:
    """Parse an SSE byte or text stream into (event_name, data) pairs."""
    event_name = "message"
    data_lines: List[str] = []
    for raw in lines:
        line = raw.decode("utf-8") if isinstance(raw, (bytes, bytearray)) else str(raw)
        line = line.rstrip("\r\n")
        if line == "":
            if data_lines:
                yield event_name, "\n".join(data_lines)
            event_name, data_lines = "message", []
            continue
        if line.startswith(":"):
            continue
        field, _, value = line.partition(":")
        if value.startswith(" "):
            value = value[1:]
        if field == "event":
            event_name = value
        elif field == "data":
            data_lines.append(value)
    if data_lines:
        yield event_name, "\n".join(data_lines)


def parse_sse_text(text: str) -> List[Dict[str, Any]]:
    """Parse SSE text into JSON event objects, skipping frames that are not JSON."""
    events = []
    for name, data in iter_sse(text.splitlines()):
        try:
            obj = json.loads(data)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            obj.setdefault("type", name)
            events.append(obj)
    return events


def parse_anthropic_stream(lines: Iterable[Any]) -> Iterator[Dict[str, Any]]:
    """Yield event dictionaries from an Anthropic Messages API streaming response."""
    for name, data in iter_sse(lines):
        try:
            obj = json.loads(data)
        except json.JSONDecodeError:
            yield {"type": "error", "error": {"type": "parse_error", "message": "Received a stream frame that was not valid JSON."}}
            continue
        if isinstance(obj, dict):
            obj.setdefault("type", name)
            yield obj


class MessageAssembler:
    """Rebuilds content blocks from streamed events so the agent loop can act on tool calls."""

    def __init__(self):
        self.blocks: Dict[int, Dict[str, Any]] = {}
        self.stop_reason: Optional[str] = None
        self.message_id: Optional[str] = None
        self.errors: List[Dict[str, Any]] = []

    def feed(self, event: Dict[str, Any]) -> None:
        etype = event.get("type")
        if etype == "message_start":
            self.message_id = (event.get("message") or {}).get("id")
        elif etype == "content_block_start":
            block = dict(event.get("content_block") or {})
            block["_partial_json"] = ""
            self.blocks[int(event.get("index", len(self.blocks)))] = block
        elif etype == "content_block_delta":
            index = int(event.get("index", 0))
            block = self.blocks.setdefault(index, {"type": "text", "text": "", "_partial_json": ""})
            delta = event.get("delta") or {}
            dtype = delta.get("type")
            if dtype == "text_delta":
                block["text"] = block.get("text", "") + delta.get("text", "")
            elif dtype == "input_json_delta":
                block["_partial_json"] = block.get("_partial_json", "") + delta.get("partial_json", "")
            elif dtype == "thinking_delta":
                block["thinking"] = block.get("thinking", "") + delta.get("thinking", "")
            elif dtype == "signature_delta":
                block["signature"] = block.get("signature", "") + delta.get("signature", "")
            elif dtype == "citations_delta":
                block.setdefault("citations", []).append(delta.get("citation"))
        elif etype == "content_block_stop":
            index = int(event.get("index", 0))
            block = self.blocks.get(index)
            if block is not None and block.get("type") in ("tool_use", "server_tool_use"):
                partial = block.get("_partial_json", "")
                if partial.strip():
                    try:
                        block["input"] = json.loads(partial)
                    except json.JSONDecodeError:
                        block["input"] = {}
                        block["_input_error"] = "Tool input was not valid JSON."
                elif "input" not in block:
                    block["input"] = {}
        elif etype == "message_delta":
            reason = (event.get("delta") or {}).get("stop_reason")
            if reason:
                self.stop_reason = reason
        elif etype == "error":
            self.errors.append(event.get("error") or {"message": "Unknown stream error"})

    def content(self) -> List[Dict[str, Any]]:
        result = []
        for index in sorted(self.blocks):
            block = {k: v for k, v in self.blocks[index].items() if not k.startswith("_")}
            result.append(block)
        return result

    def tool_uses(self) -> List[Dict[str, Any]]:
        return [b for b in self.content() if b.get("type") == "tool_use"]

    def text(self) -> str:
        return "".join(b.get("text", "") for b in self.content() if b.get("type") == "text")
