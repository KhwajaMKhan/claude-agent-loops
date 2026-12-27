"""Runtime configuration read from environment variables. Secret values are never logged."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
POLICY_PATH = Path(os.environ.get("GUARDRAILS_POLICY", str(ROOT / "guardrails" / "policy.json")))

DEFAULT_MODEL = "claude-sonnet-5-5"
DEFAULT_WEB_SEARCH_TOOL_TYPE = "web_search_20260209"
ANTHROPIC_MESSAGES_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"


def api_key():
    """Return the API key from the process environment, or None. Callers must not print it."""
    value = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    return value or None


def has_api_key():
    return api_key() is not None


def default_mode():
    """Mock is the default. Other runtimes are used only when requested explicitly."""
    from .runtimes import ALIASES, normalize_mode

    mode = os.environ.get("CHAT_MODE", "mock").strip().lower()
    return normalize_mode(mode) if mode in ALIASES else "mock"


def model_name():
    return os.environ.get("ANTHROPIC_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL


def web_search_tool_type():
    return (
        os.environ.get("WEB_SEARCH_TOOL_TYPE", DEFAULT_WEB_SEARCH_TOOL_TYPE).strip()
        or DEFAULT_WEB_SEARCH_TOOL_TYPE
    )


def stream_delay():
    try:
        return max(0.0, float(os.environ.get("MOCK_STREAM_DELAY", "0.04")))
    except ValueError:
        return 0.04


def redact_secret(text, secret=None):
    """Remove a secret value from text that may be shown to users or written to logs."""
    if not text:
        return text
    secret = secret if secret is not None else api_key()
    if secret and secret in text:
        text = text.replace(secret, "[REDACTED]")
    return text
