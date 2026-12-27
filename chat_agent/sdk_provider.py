"""Manual Messages API client that uses the Anthropic Python SDK.

The agent still owns the tool loop. This provider only streams one model turn.
"""

import json
from typing import Any, Dict, Iterator, List

from . import config
from .guardrails import Policy
from .live_provider import MISSING_KEY_MESSAGE, build_request_body, build_tools
from .runtimes import manual_install_hint

MISSING_SDK_MESSAGE = (
    "Manual mode needs the Anthropic Python SDK. "
    + "Install it, then restart the server. Mock mode still runs without that package."
)


def _event_dict(event: Any) -> Dict[str, Any]:
    if isinstance(event, dict):
        return event
    if hasattr(event, "model_dump"):
        try:
            data = event.model_dump(mode="json")
        except TypeError:
            data = event.model_dump()
        if isinstance(data, dict):
            return data
    if hasattr(event, "to_dict"):
        data = event.to_dict()
        if isinstance(data, dict):
            return data
    event_type = getattr(event, "type", None)
    if event_type:
        payload = {"type": event_type}
        for name in ("index", "message", "content_block", "delta", "usage", "error"):
            if hasattr(event, name):
                value = getattr(event, name)
                if hasattr(value, "model_dump"):
                    try:
                        value = value.model_dump(mode="json")
                    except TypeError:
                        value = value.model_dump()
                payload[name] = value
        return payload
    return {"type": "error", "error": {"type": "api_error", "message": "The SDK returned an unexpected stream event."}}


def _sanitize(event: Dict[str, Any], key: str) -> Dict[str, Any]:
    text = json.dumps(event)
    if key and key in text:
        return json.loads(text.replace(key, "[REDACTED]"))
    return event


class SdkManualProvider:
    """Streams one Messages API turn through the Anthropic Python SDK."""

    name = "manual"

    def __init__(self, policy: Policy, timeout: float = 120.0):
        self.policy = policy
        self.timeout = timeout
        self.calls = 0

    def stream(self, messages: List[Dict[str, Any]], tools: List[Dict[str, Any]], system: str) -> Iterator[Dict[str, Any]]:
        key = config.api_key()
        if not key:
            yield {"type": "error", "error": {"type": "missing_api_key", "message": MISSING_KEY_MESSAGE}}
            return
        try:
            from anthropic import Anthropic
        except ImportError:
            yield {
                "type": "error",
                "error": {
                    "type": "missing_dependency",
                    "message": MISSING_SDK_MESSAGE + " " + manual_install_hint(),
                },
            }
            return

        self.calls += 1
        body = build_request_body(messages, build_tools(self.policy, tools), system)
        try:
            client = Anthropic(api_key=key, timeout=self.timeout)
            stream = client.messages.create(
                model=body["model"],
                max_tokens=body["max_tokens"],
                system=body["system"],
                messages=body["messages"],
                tools=body["tools"],
                stream=True,
            )
            for event in stream:
                yield _sanitize(_event_dict(event), key)
        except Exception as exc:
            detail = config.redact_secret(str(exc), key)
            message = (
                f"The Anthropic Messages API request failed ({type(exc).__name__}). "
                "Check the key, model, and network, or use mock mode."
            )
            if detail and key not in detail:
                message += " " + detail[:300]
            yield {"type": "error", "error": {"type": "api_error", "message": message}}
