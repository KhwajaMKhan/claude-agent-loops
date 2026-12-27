"""Live provider that streams from the Anthropic Messages API over HTTPS using urllib."""

import json
import urllib.error
import urllib.request
from typing import Any, Dict, Iterator, List

from . import config
from .guardrails import Policy
from .streaming import parse_anthropic_stream
from .tools import WEB_SEARCH_DESCRIPTION


class LiveModeUnavailable(Exception):
    pass


MISSING_KEY_MESSAGE = (
    "Manual mode needs an Anthropic API key, and ANTHROPIC_API_KEY is not set in the server environment. "
    "Set ANTHROPIC_API_KEY and restart the server, or switch to mock mode, which runs without a key."
)


def build_tools(policy: Policy, client_tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    tools: List[Dict[str, Any]] = []
    if policy.tool_allowed("web_search"):
        tools.append({
            "type": config.web_search_tool_type(),
            "name": "web_search",
            "max_uses": policy.web_search_max_uses,
            "allowed_domains": list(policy.allowed_domains),
        })
    tools.extend(client_tools)
    return tools


def build_request_body(messages, tools, system) -> Dict[str, Any]:
    return {
        "model": config.model_name(),
        "max_tokens": 2048,
        "stream": True,
        "system": system,
        "messages": messages,
        "tools": tools,
    }


class LiveProvider:
    name = "live"

    def __init__(self, policy: Policy, timeout: float = 120.0, url: str = config.ANTHROPIC_MESSAGES_URL):
        self.policy = policy
        self.timeout = timeout
        self.url = url
        self.calls = 0

    def stream(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], system: str) -> Iterator[Dict[str, Any]]:
        key = config.api_key()
        if not key:
            yield {"type": "error", "error": {"type": "missing_api_key", "message": MISSING_KEY_MESSAGE}}
            return
        self.calls += 1
        body = json.dumps(build_request_body(messages, build_tools(self.policy, tools), system)).encode("utf-8")
        request = urllib.request.Request(
            self.url,
            data=body,
            method="POST",
            headers={
                "content-type": "application/json",
                "accept": "text/event-stream",
                "x-api-key": key,
                "anthropic-version": config.ANTHROPIC_VERSION,
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                for event in parse_anthropic_stream(response):
                    yield self._sanitize(event, key)
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                payload = json.loads(exc.read().decode("utf-8"))
                detail = (payload.get("error") or {}).get("message", "")
            except Exception:
                detail = ""
            message = f"The Anthropic API returned HTTP {exc.code}."
            if detail:
                message += " " + detail
            yield {"type": "error", "error": {"type": "api_error", "message": config.redact_secret(message, key)}}
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            yield {
                "type": "error",
                "error": {
                    "type": "connection_error",
                    "message": config.redact_secret(
                        f"Could not reach the Anthropic API ({reason}). Check the network connection or use mock mode.",
                        key,
                    ),
                },
            }

    @staticmethod
    def _sanitize(event: Dict[str, Any], key: str) -> Dict[str, Any]:
        if event.get("type") == "error":
            text = json.dumps(event)
            if key and key in text:
                return json.loads(text.replace(key, "[REDACTED]"))
        return event


__all__ = ["LiveProvider", "LiveModeUnavailable", "MISSING_KEY_MESSAGE", "build_tools", "WEB_SEARCH_DESCRIPTION"]
