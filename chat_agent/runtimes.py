"""Runtime names, availability checks, and user-facing unavailable messages."""

import importlib.util
import sys
from typing import Dict

from . import config

MOCK = "mock"
MANUAL = "manual"
AGENT_SDK = "agent_sdk"
MANAGED_AGENTS = "managed_agents"
RUNTIME_ORDER = (MOCK, MANUAL, AGENT_SDK, MANAGED_AGENTS)
HOSTED_RUNTIMES = (AGENT_SDK, MANAGED_AGENTS)

ALIASES = {
    "mock": MOCK,
    "live": MANUAL,
    "manual": MANUAL,
    "agent_sdk": AGENT_SDK,
    "managed_agents": MANAGED_AGENTS,
}

LABELS = {
    MOCK: "Mock",
    MANUAL: "Manual Messages API",
    AGENT_SDK: "Claude Agent SDK",
    MANAGED_AGENTS: "Managed Agents",
}


def normalize_mode(mode: str) -> str:
    return ALIASES.get((mode or "").strip().lower(), MOCK)


def requested_mode_known(mode: str) -> bool:
    return (mode or "").strip().lower() in ALIASES


def _installed(module_name: str) -> bool:
    return importlib.util.find_spec(module_name) is not None


def python_version():
    return sys.version_info


def hosted_python_ok() -> bool:
    return python_version() >= (3, 10)


def _py_label() -> str:
    info = python_version()
    return f"{info.major}.{info.minor}"


def manual_install_hint() -> str:
    if python_version() < (3, 10):
        return "On Python 3.9, install anthropic==0.125.0. Newer Anthropic SDK releases need Python 3.10 or later."
    return "Install the Anthropic Python SDK with pip install anthropic."


def runtime_status() -> Dict[str, Dict[str, object]]:
    key = config.has_api_key()
    anthropic_ok = _installed("anthropic")
    agent_sdk_ok = _installed("claude_agent_sdk")
    py_ok = hosted_python_ok()
    py = _py_label()

    manual_reason = ""
    if not key:
        manual_reason = "The Anthropic API key is not set."
    elif not anthropic_ok:
        manual_reason = "The anthropic package is not installed. " + manual_install_hint()

    agent_reason = ""
    if not py_ok:
        agent_reason = f"Claude Agent SDK needs Python 3.10 or later. This server is running Python {py}."
    elif not key:
        agent_reason = "The Anthropic API key is not set."
    elif not agent_sdk_ok:
        agent_reason = "The claude-agent-sdk package is not installed."

    managed_reason = ""
    if not py_ok:
        managed_reason = f"Managed Agents needs Python 3.10 or later. This server is running Python {py}."
    elif not key:
        managed_reason = "The Anthropic API key is not set."
    elif not anthropic_ok:
        managed_reason = "The anthropic package is not installed."

    return {
        MOCK: {"available": True, "reason": "", "label": LABELS[MOCK]},
        MANUAL: {"available": bool(key and anthropic_ok), "reason": manual_reason, "label": LABELS[MANUAL]},
        AGENT_SDK: {"available": bool(py_ok and key and agent_sdk_ok), "reason": agent_reason, "label": LABELS[AGENT_SDK]},
        MANAGED_AGENTS: {
            "available": bool(py_ok and key and anthropic_ok),
            "reason": managed_reason,
            "label": LABELS[MANAGED_AGENTS],
        },
    }


def unavailable_message(mode: str) -> str:
    status = runtime_status().get(mode) or {}
    reason = status.get("reason") or "This runtime is unavailable."
    label = LABELS.get(mode, mode)
    return (
        f"{label} is unavailable. {reason} "
        "Switch to mock mode, which runs without a key, or fix the missing requirement and restart the server."
    )
