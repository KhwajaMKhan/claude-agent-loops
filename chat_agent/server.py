"""Local HTTP server: serves the chat UI and streams agent events over Server-Sent Events."""

import argparse
import json
import mimetypes
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlparse

from . import __version__, config
from .agent import Agent
from .guardrails import Policy
from .runtimes import requested_mode_known, runtime_status
from .streaming import encode_sse
from .tool_record import clean_tools

STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_BODY_BYTES = 64 * 1024

_runs: Dict[str, threading.Event] = {}
_runs_lock = threading.Lock()


class ChatHandler(BaseHTTPRequestHandler):
    server_version = "AIAgentLoops/" + __version__
    protocol_version = "HTTP/1.1"
    policy: Policy = None  # type: ignore[assignment]

    def log_message(self, fmt: str, *args: Any) -> None:
        # Request lines only; headers (which could carry credentials) are never logged.
        print(f"[{self.log_date_time_string()}] {config.redact_secret(fmt % args)}")

    # ---- helpers -------------------------------------------------------

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_static(self, name: str) -> None:
        path = (STATIC_DIR / name).resolve()
        if STATIC_DIR not in path.parents or not path.is_file():
            self._send_json(404, {"error": "Not found"})
            return
        body = path.read_bytes()
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript",):
            ctype += "; charset=utf-8"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; script-src 'self'; style-src 'self'; connect-src 'self'; img-src 'self' data:; frame-ancestors 'none'",
        )
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> Optional[Dict[str, Any]]:
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return None
        if length <= 0 or length > MAX_BODY_BYTES:
            return None
        try:
            data = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return None
        return data if isinstance(data, dict) else None

    def _resolve_mode(self, requested: Optional[str]) -> str:
        if requested_mode_known(requested or ""):
            from .runtimes import normalize_mode
            return normalize_mode(requested or "")
        return config.default_mode()

    # ---- routes --------------------------------------------------------

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        if path in ("/", "/index.html"):
            self._send_static("index.html")
        elif path.startswith("/static/"):
            self._send_static(path[len("/static/"):])
        elif path == "/health":
            runtimes = runtime_status()
            self._send_json(200, {
                "status": "ok" if not getattr(self.policy, "fail_closed", False) else "degraded",
                "version": __version__,
                "default_mode": config.default_mode(),
                "live_mode_available": bool(runtimes["manual"]["available"]),
                "runtimes": runtimes,
                "policy_loaded": not getattr(self.policy, "fail_closed", False),
            })
        elif path == "/api/config":
            runtimes = runtime_status()
            self._send_json(200, {
                "default_mode": config.default_mode(),
                "live_mode_available": bool(runtimes["manual"]["available"]),
                "runtimes": runtimes,
                "model": config.model_name(),
                "web_search_tool_type": config.web_search_tool_type(),
                "allowed_tools": sorted(self.policy.allowed_tools),
                "allowed_domains": self.policy.allowed_domains,
                "policy_loaded": not getattr(self.policy, "fail_closed", False),
            })
        elif path == "/api/chat/stream":
            query = parse_qs(parsed.query)
            message = (query.get("message") or [""])[0]
            mode = self._resolve_mode((query.get("mode") or [None])[0])
            run_id = (query.get("run_id") or [None])[0]
            self._stream(message, mode, run_id, None)
        else:
            self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/chat/stream":
            data = self._read_json()
            if data is None:
                self._send_json(400, {"error": "Send a JSON body such as {\"message\": \"Hello\"}."})
                return
            message = data.get("message", "")
            if not isinstance(message, str):
                self._send_json(400, {"error": "The message field must be a string."})
                return
            history = data.get("history") if isinstance(data.get("history"), list) else None
            self._stream(message, self._resolve_mode(data.get("mode")), data.get("run_id"), history)
        elif path == "/api/chat/stop":
            data = self._read_json() or {}
            run_id = str(data.get("run_id", ""))
            with _runs_lock:
                event = _runs.get(run_id)
            if event is not None:
                event.set()
                self._send_json(200, {"stopped": True, "run_id": run_id})
            else:
                self._send_json(404, {"stopped": False, "message": "No active run with that ID."})
        else:
            self._send_json(404, {"error": "Not found"})

    def _stream(self, message: str, mode: str, run_id: Optional[str], history) -> None:
        run_id = str(run_id or uuid.uuid4().hex)[:64]
        cancel = threading.Event()
        with _runs_lock:
            _runs[run_id] = cancel

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-store")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.close_connection = True

        agent = Agent(policy=self.policy, mode=mode)
        counter = 0

        def write(event: Dict[str, Any]) -> bool:
            nonlocal counter
            counter += 1
            try:
                self.wfile.write(encode_sse(event, counter))
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                cancel.set()
                return False

        try:
            if not write({"type": "stream_open", "run_id": run_id, "mode": mode}):
                return
            safe_history = self._clean_history(history)
            for event in agent.run(message, history=safe_history, cancel=cancel):
                if not write(event):
                    break
        except Exception as exc:  # keep the stream well-formed on unexpected failures
            write({"type": "error", "error": {"type": "server_error", "message": f"The server hit an unexpected problem ({type(exc).__name__}). Try again."}})
            write({"type": "done", "state": "error", "reason": "server_error"})
        finally:
            with _runs_lock:
                _runs.pop(run_id, None)

    @staticmethod
    def _clean_history(history):
        if not history:
            return None
        cleaned = []
        for item in history[-20:]:
            if not isinstance(item, dict) or item.get("role") not in ("user", "assistant"):
                continue
            content = item.get("content")
            if isinstance(content, str) and content.strip():
                entry = {"role": item["role"], "content": content[:8000]}
                tools = clean_tools(item.get("tools")) if item["role"] == "assistant" else []
                if tools:
                    entry["tools"] = tools
                cleaned.append(entry)
        # History must alternate and start with a user message.
        result = []
        for item in cleaned:
            expected = "user" if len(result) % 2 == 0 else "assistant"
            if item["role"] == expected:
                result.append(item)
        if result and result[-1]["role"] == "user":
            result.pop()
        return result


def create_server(host: str = "127.0.0.1", port: int = 8000, policy: Optional[Policy] = None) -> ThreadingHTTPServer:
    loaded = policy if policy is not None else Policy.load_or_fail_closed()
    handler = type("BoundChatHandler", (ChatHandler,), {"policy": loaded})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    server.policy = loaded  # type: ignore[attr-defined]
    return server


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Run AI Agent Loops locally.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=int(__import__("os").environ.get("PORT", "8000")))
    args = parser.parse_args(argv)
    server = create_server(args.host, args.port)
    host, port = server.server_address[:2]
    mode = config.default_mode()
    print(f"AI Agent Loops running at http://{host}:{port}/")
    runtimes = runtime_status()
    available = ", ".join(name for name, info in runtimes.items() if info.get("available"))
    print(f"Default mode: {mode}. Available runtimes: {available}.")
    if getattr(server, "policy", None) is not None and server.policy.fail_closed:  # type: ignore[attr-defined]
        print("Guardrail policy could not be loaded. Requests will be blocked and the model will not be called.")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
