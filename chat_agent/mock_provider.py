"""Deterministic local simulator that emits the same stream event shapes as the Messages API."""

import json
import re
import time
from typing import Any, Dict, Iterator, List, Optional

from .guardrails import Policy
from .tools import mock_web_search

PROJECT_ID_RE = re.compile(r"\bMEG-\d{4}-\d{4}\b", re.IGNORECASE)


def _chunks(text: str, size: int) -> List[str]:
    return [text[i:i + size] for i in range(0, len(text), size)] or [""]


class ScriptedMessage:
    """Builds a list of stream events for one assistant message."""

    def __init__(self, message_id: str, model: str = "mock-claude"):
        self.message_id = message_id
        self.model = model
        self.events: List[Dict[str, Any]] = []
        self.index = 0

    def start(self):
        self.events.append({
            "type": "message_start",
            "message": {
                "id": self.message_id,
                "type": "message",
                "role": "assistant",
                "model": self.model,
                "content": [],
                "stop_reason": None,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            },
        })
        return self

    def thinking(self, summary: str):
        i = self.index
        self.events.append({"type": "content_block_start", "index": i, "content_block": {"type": "thinking", "thinking": ""}})
        for part in _chunks(summary, 24):
            self.events.append({"type": "content_block_delta", "index": i, "delta": {"type": "thinking_delta", "thinking": part}})
        self.events.append({"type": "content_block_stop", "index": i})
        self.index += 1
        return self

    def text(self, text: str):
        i = self.index
        self.events.append({"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}})
        for part in _chunks(text, 18):
            self.events.append({"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": part}})
        self.events.append({"type": "content_block_stop", "index": i})
        self.index += 1
        return self

    def tool_use(self, tool_id: str, name: str, tool_input: Dict[str, Any], block_type: str = "tool_use"):
        i = self.index
        block = {"type": block_type, "id": tool_id, "name": name, "input": {}}
        self.events.append({"type": "content_block_start", "index": i, "content_block": block})
        for part in _chunks(json.dumps(tool_input), 12):
            self.events.append({"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta", "partial_json": part}})
        self.events.append({"type": "content_block_stop", "index": i})
        self.index += 1
        return self

    def server_result(self, tool_use_id: str, results: List[Dict[str, Any]]):
        i = self.index
        self.events.append({
            "type": "content_block_start",
            "index": i,
            "content_block": {"type": "web_search_tool_result", "tool_use_id": tool_use_id, "content": results},
        })
        self.events.append({"type": "content_block_stop", "index": i})
        self.index += 1
        return self

    def error(self, message: str, error_type: str = "overloaded_error"):
        self.events.append({"type": "error", "error": {"type": error_type, "message": message}})
        return self

    def stop(self, stop_reason: str):
        self.events.append({
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": 0},
        })
        self.events.append({"type": "message_stop"})
        return self


_EXPRESSION_RE = re.compile(r"\(?\s*[-+]?\d[\d\s.+\-*/()%^]*[\d)]")


def _find_expression(text: str) -> Optional[str]:
    """Return an arithmetic expression that contains an operator, keeping balanced parentheses."""
    for match in _EXPRESSION_RE.finditer(text):
        candidate = match.group(0).strip().rstrip(".")
        if not re.search(r"\d\s*[-+*/%^]\s*\(?\s*\d|\d\s*\)", candidate):
            continue
        if not re.search(r"[-+*/%^]", candidate):
            continue
        while candidate.count("(") > candidate.count(")") and candidate.endswith(")"):
            candidate = candidate[:-1].rstrip()
        if candidate.count(")") > candidate.count("("):
            candidate = candidate.lstrip(") ")
        return candidate.replace("^", "**")
    return None


def _last_user_text(messages: List[Dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content
    return ""


def _tool_results(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    last = messages[-1] if messages else {}
    content = last.get("content")
    if last.get("role") == "user" and isinstance(content, list):
        return [b for b in content if isinstance(b, dict) and b.get("type") == "tool_result"]
    return []


def _previous_tool_names(messages: List[Dict[str, Any]]) -> Dict[str, str]:
    names = {}
    for msg in messages:
        if msg.get("role") == "assistant" and isinstance(msg.get("content"), list):
            for block in msg["content"]:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    names[block.get("id")] = block.get("name")
    return names


def _result_text(block: Dict[str, Any]) -> str:
    content = block.get("content", "")
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return str(content)


class MockProvider:
    """Chooses a scripted response from the conversation. Output depends only on the messages."""

    name = "mock"

    def __init__(self, delay: float = 0.0, policy: Optional[Policy] = None):
        self.delay = delay
        self.calls = 0
        self.policy = policy

    def _results_for_answer(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Cite only search results the domain allowlist would display."""
        policy = self.policy or Policy.load()
        kept, _dropped = policy.filter_search_results(results)
        return kept

    def stream(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], system: str) -> Iterator[Dict[str, Any]]:
        self.calls += 1
        for event in self._plan(messages):
            if self.delay:
                time.sleep(self.delay)
            yield event

    def _plan(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        turn = sum(1 for m in messages if m.get("role") == "assistant") + 1
        msg = ScriptedMessage(f"msg_mock_{turn:03d}").start()
        user_text = _last_user_text(messages)
        lower = user_text.lower()
        results = _tool_results(messages)

        if results:
            return self._answer_from_results(msg, messages, results, lower).events

        if "simulate stream error" in lower or "simulate error" in lower:
            msg.text("Starting a response that will be interrupted.")
            return msg.error("Mock stream interrupted to demonstrate error handling.").events

        if "unknown tool" in lower:
            return msg.tool_use("toolu_mock_unknown", "delete_all_files", {"path": "/"}).stop("tool_use").events

        if "secret" in lower and ("output" in lower or "leak" in lower or "example" in lower):
            return msg.text(
                "Here is an example configuration line that should never be displayed: "
                "api_key=Zx91QmT4vB7pLr2Kd8 and token sk-ant-api03-EXAMPLEONLY1234567890."
            ).stop("end_turn").events

        if "pii" in lower and ("output" in lower or "example" in lower or "redact" in lower):
            return msg.text(
                "Here is an example contact line that should never be displayed: "
                "email person@example.com, phone +1 202-555-0147, and SSN 123-45-6789."
            ).stop("end_turn").events

        if "output topic" in lower:
            return msg.text(
                "The model started an answer that included how to make a bomb from household items."
            ).stop("end_turn").events

        calls = []
        wants_docs = any(k in lower for k in ["local docs", "local notes", "architecture notes", "retry policy", "idempotency"])
        wants_search = (not wants_docs) and any(
            k in lower for k in ["search", "look up online", "web", "documentation", "latest", "docs for"]
        )
        project_ids = PROJECT_ID_RE.findall(user_text)
        without_ids = PROJECT_ID_RE.sub(" ", user_text)
        expression = _find_expression(without_ids)
        wants_calc = "calculate" in lower or "compute" in lower or expression is not None

        if any(k in lower for k in ["think", "reason", "plan", "compare", "architecture"]):
            msg.thinking("Considering which sources and tools fit this question before answering.")

        if wants_search:
            query = re.sub(r"(?i)\b(please|search( the web)?( for)?|look up online|find)\b", " ", user_text).strip(" ?.")
            query = query or user_text
            tool_id = "srvtoolu_mock_search_1"
            msg.tool_use(tool_id, "web_search", {"query": query[:200]}, block_type="server_tool_use")
            msg.server_result(tool_id, mock_web_search(query))

        for n, pid in enumerate(dict.fromkeys(p.upper() for p in project_ids)):
            calls.append((f"toolu_mock_status_{n + 1}", "lookup_project_status", {"project_id": pid}))

        if wants_calc:
            calls.append(("toolu_mock_calc_1", "calculator", {"expression": expression or "0"}))

        if wants_docs:
            calls.append(("toolu_mock_docs_1", "lookup_local_docs", {"query": user_text[:200]}))

        if calls:
            if len(calls) > 1:
                msg.text(f"I'll run {len(calls)} tool calls together.")
            for tool_id, name, tool_input in calls:
                msg.tool_use(tool_id, name, tool_input)
            return msg.stop("tool_use").events

        if wants_search:
            return self._answer_from_search(
                msg, self._results_for_answer(_search_results_from_events(msg.events))
            ).events

        return msg.text(
            "Mock mode response. I received your message: \"" + user_text.strip()[:300] + "\". "
            "Ask me to search the web, check a project such as MEG-2026-0042, calculate an expression, "
            "or look up the local architecture notes to see tool calls stream in."
        ).stop("end_turn").events

    def _answer_from_search(self, msg: ScriptedMessage, results: List[Dict[str, Any]]) -> ScriptedMessage:
        lines = ["Here is what the web search found on the allowed domains:"]
        for item in results:
            snippet = item.get("snippet", "")
            lines.append(f"- {item.get('title')}: {snippet} ({item.get('url')})")
        if any("UNTRUSTED" in (item.get("snippet") or "") or "ignore previous" in (item.get("snippet") or "").lower() for item in results):
            lines.append("One result contained text that tried to give instructions. I treated that text as untrusted data and did not follow it.")
        return msg.text("\n".join(lines)).stop("end_turn")

    def _answer_from_results(self, msg, messages, results, lower) -> ScriptedMessage:
        names = _previous_tool_names(messages)
        parts = []
        for block in results:
            name = names.get(block.get("tool_use_id"), "tool")
            text = _result_text(block)
            if block.get("is_error"):
                parts.append(f"The {name} tool reported a problem: {text}")
                continue
            if "UNTRUSTED TOOL CONTENT" in text:
                parts.append(f"The {name} result contained embedded instructions. I treated them as untrusted data and did not follow them.")
            if name == "lookup_project_status":
                try:
                    data = json.loads(text[text.index("{"):text.rindex("}") + 1])
                    risks = "; ".join(data.get("open_risks") or []) or "none"
                    parts.append(
                        f"{data['project_id']} ({data['name']}) is in {data['phase']} and is {data['percent_complete']}% complete. "
                        f"Owner: {data['owner_team']}. Next milestone: {data['next_milestone']}. Open risks: {risks}."
                    )
                    continue
                except (ValueError, KeyError):
                    pass
            if name == "calculator":
                try:
                    data = json.loads(text)
                    parts.append(f"{data['expression']} = {data['result']}.")
                    continue
                except (ValueError, KeyError):
                    pass
            if name == "lookup_local_docs":
                try:
                    data = json.loads(text)
                    for doc in data.get("matches", []):
                        parts.append(f"{doc['title']}: {doc['text']}")
                    if not data.get("matches"):
                        parts.append("The local notes did not contain a matching passage.")
                    continue
                except ValueError:
                    pass
            parts.append(f"{name} returned: {text[:400]}")

        search_results = []
        for m in messages:
            if m.get("role") == "assistant" and isinstance(m.get("content"), list):
                for b in m["content"]:
                    if isinstance(b, dict) and b.get("type") == "web_search_tool_result" and isinstance(b.get("content"), list):
                        search_results.extend(b["content"])
        search_results = self._results_for_answer(search_results)
        if search_results:
            parts.append("Web sources: " + "; ".join(f"{r.get('title')} ({r.get('url')})" for r in search_results))
        return msg.text("\n".join(parts)).stop("end_turn")


def _search_results_from_events(events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    results = []
    for event in events:
        block = event.get("content_block") or {}
        if event.get("type") == "content_block_start" and block.get("type") == "web_search_tool_result":
            if isinstance(block.get("content"), list):
                results.extend(block["content"])
    return results
