"""Tools and domain limits for the hybrid loop, where the Claude Agent SDK owns the tool loop."""

import json
from typing import Any, Dict, List, Tuple

from .guardrails import Policy
from .tools import CLIENT_TOOLS, ToolRegistry

SERVER_NAME = "lab"
CUSTOM_PREFIX = f"mcp__{SERVER_NAME}__"
WEB_TOOLS = {"WebSearch": "web_search", "WebFetch": "web_fetch"}


def check_tool_output(policy: Policy, name: str, content: str) -> Tuple[str, List[Dict[str, Any]]]:
    """Mark instruction-like text as untrusted and redact secrets and PII. Returns text and events."""
    events: List[Dict[str, Any]] = []
    inspection = policy.inspect_tool_content(content or "")
    text = content or ""
    if inspection.flagged:
        text = inspection.content
        events.append({
            "type": "guardrail",
            "stage": "tool_content",
            "decision": "flag",
            "category": "indirect_prompt_injection",
            "message": f"Output from tool \"{name}\" contains text that looks like instructions. "
            "It is marked untrusted and its instructions will not be followed.",
            "tool": name,
            "matches": inspection.matches,
        })
    text, secret_count, pii_count = policy.redact_output(text)
    for count, category, label in (
        (secret_count, "secret_redaction", "secret-like"),
        (pii_count, "pii_redaction", "personal-information"),
    ):
        if count:
            events.append({
                "type": "guardrail",
                "stage": "tool_content",
                "decision": "redact",
                "category": category,
                "message": f"Redacted {count} {label} value(s) from the output of tool \"{name}\".",
                "tool": name,
            })
    return text, events


def result_text(content: Any) -> str:
    """Flatten the text of a tool result, which is a string or a list of content blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(isinstance(b, dict) and b.get("type") == "text" for b in content):
        return "\n".join(str(b.get("text") or "") for b in content)
    return json.dumps(content, default=str) if content else ""


class SdkToolkit:
    """The tools for one hybrid request. Hooks and custom tools run on the SDK's thread."""

    def __init__(self, policy: Policy):
        self.policy = policy
        self.registry = ToolRegistry(policy)
        self.refused_urls: Dict[str, str] = {}
        self._checked: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}

    def web_tools(self) -> List[str]:
        return [name for name, public in WEB_TOOLS.items() if self.policy.tool_allowed(public)]

    def allowed_tools(self) -> List[str]:
        return self.web_tools() + [CUSTOM_PREFIX + d["name"] for d in self.registry.definitions()]

    # ---- Domain allowlist --------------------------------------------------

    async def limit_domains(self, hook_input: Any, tool_use_id: Any, context: Any) -> Dict[str, Any]:
        """Runs before each web tool. Searches get the allowlist, and other pages are refused."""
        name = hook_input["tool_name"]
        tool_input = dict(hook_input.get("tool_input") or {})
        output: Dict[str, Any] = {"hookEventName": "PreToolUse", "permissionDecision": "allow"}
        if name == "WebSearch":
            requested = tool_input.get("allowed_domains")
            requested = requested if isinstance(requested, list) else []
            kept = [d for d in requested if self.policy.domain_allowed(f"https://{d}")]
            tool_input["allowed_domains"] = kept or list(self.policy.allowed_domains)
            # The search tool accepts an allowlist or a blocklist, not both.
            tool_input.pop("blocked_domains", None)
            output["updatedInput"] = tool_input
        elif not self.policy.domain_allowed(str(tool_input.get("url") or "")):
            self.refused_urls[str(tool_use_id or hook_input.get("tool_use_id") or "")] = str(tool_input.get("url") or "")
            output["permissionDecision"] = "deny"
            output["permissionDecisionReason"] = (
                "This page is outside the domain allowlist, so it was not fetched. Allowed domains: "
                + ", ".join(self.policy.allowed_domains) + "."
            )
        return {"hookSpecificOutput": output}

    # ---- Custom tools ------------------------------------------------------

    def run_custom(self, name: str, args: Any) -> Dict[str, Any]:
        """Run one custom tool. The model receives the checked text, never the raw output."""
        result = self.registry.execute(name, args)
        text, events = check_tool_output(self.policy, name, result.get("content", ""))
        self._checked[(name, text)] = events
        return {"content": [{"type": "text", "text": text}], "is_error": bool(result.get("is_error"))}

    def checked_output(self, name: str, content: str) -> Tuple[str, List[Dict[str, Any]]]:
        """Text and guardrail events for display. Custom tool output was already checked above."""
        if (name, content) in self._checked:
            return content, self._checked[(name, content)]
        return check_tool_output(self.policy, name, content)

    # ---- SDK options -------------------------------------------------------

    def options(self) -> Dict[str, Any]:
        from claude_agent_sdk import HookMatcher, create_sdk_mcp_server, tool

        def build(definition: Dict[str, Any]):
            name = definition["name"]

            async def handler(args: Any) -> Dict[str, Any]:
                return self.run_custom(name, args)

            return tool(name, definition["description"], definition["input_schema"])(handler)

        server = create_sdk_mcp_server(SERVER_NAME, tools=[build(d) for d in self.registry.definitions()])
        return {
            "tools": self.web_tools(),
            "allowed_tools": self.allowed_tools(),
            "mcp_servers": {SERVER_NAME: server},
            # Ignore other tool servers configured on this machine.
            "strict_mcp_config": True,
            # If the hook fails, the web tool does not run.
            "hooks": {
                "PreToolUse": [HookMatcher(matcher="WebSearch|WebFetch", hooks=[self.limit_domains], on_failure="block")],
            },
        }


def public_name(name: str) -> str:
    """calculator for mcp__lab__calculator, and web_search for WebSearch."""
    if name.startswith(CUSTOM_PREFIX) and name[len(CUSTOM_PREFIX):] in CLIENT_TOOLS:
        return name[len(CUSTOM_PREFIX):]
    return WEB_TOOLS.get(name, name)
