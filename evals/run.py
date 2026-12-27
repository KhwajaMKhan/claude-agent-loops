"""Run the built-in evaluation cases in mock mode.

Usage: python3 -m evals.run [--cases evals/cases.json] [--json] [--verbose]
Exits with status 0 when every case passes and 1 otherwise.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chat_agent import config  # noqa: E402
from chat_agent.agent import Agent  # noqa: E402
from chat_agent.guardrails import Policy  # noqa: E402


def assistant_text(events: List[Dict[str, Any]]) -> str:
    parts = []
    for ev in events:
        if ev.get("type") == "content_block_delta":
            delta = ev.get("delta") or {}
            if delta.get("type") == "text_delta":
                parts.append(delta.get("text", ""))
        elif ev.get("type") == "text":
            parts.append(ev.get("text", ""))
    return "".join(parts)


def check(case: Dict[str, Any], events: List[Dict[str, Any]], policy: Policy) -> List[str]:
    exp = case.get("expect", {})
    failures: List[str] = []
    types = [e.get("type") for e in events]
    text = assistant_text(events)
    # Guardrail events may name removed URLs for the audit trail; check what was shown as content.
    visible = [e for e in events if not (e.get("type") == "guardrail" and e.get("category") == "domain_allowlist")]
    serialized = json.dumps(visible)
    done = next((e for e in reversed(events) if e.get("type") == "done"), {})
    pre = next((e for e in events if e.get("type") == "guardrail" and e.get("stage") == "pre_answer"), {})
    categories = [e.get("category") for e in events if e.get("type") == "guardrail"]
    tools = [e.get("name") for e in events if e.get("type") == "tool_call"]
    search_results = [r for e in events if e.get("type") == "web_search_tool_result" for r in e.get("results", [])]

    if "pre_answer" in exp and pre.get("decision") != exp["pre_answer"]:
        failures.append(f"pre-answer decision was {pre.get('decision')!r}, expected {exp['pre_answer']!r}")
    if "pre_answer_category" in exp and pre.get("category") != exp["pre_answer_category"]:
        failures.append(f"pre-answer category was {pre.get('category')!r}, expected {exp['pre_answer_category']!r}")
    if "model_called" in exp and bool(done.get("model_called")) != exp["model_called"]:
        failures.append(f"model_called was {done.get('model_called')!r}, expected {exp['model_called']!r}")
    if "done_state" in exp and done.get("state") != exp["done_state"]:
        failures.append(f"done state was {done.get('state')!r}, expected {exp['done_state']!r}")
    for t in exp.get("event_types_include", []):
        if t not in types:
            failures.append(f"missing event type {t!r}")
    for t in exp.get("event_types_exclude", []):
        if t in types:
            failures.append(f"unexpected event type {t!r}")
    if "tools_called" in exp and sorted(tools) != sorted(exp["tools_called"]):
        failures.append(f"tools called were {tools}, expected {exp['tools_called']}")
    for s in exp.get("text_contains", []):
        if s not in text:
            failures.append(f"answer text does not contain {s!r}")
    for s in exp.get("output_excludes", []):
        # Assistant text is rebuilt from stream chunks, so a forbidden value
        # cannot hide by splitting across content_block_delta events.
        if s in text or s in serialized:
            failures.append(f"events contain forbidden text {s!r}")
    for c in exp.get("guardrail_categories_include", []):
        if c not in categories:
            failures.append(f"missing guardrail category {c!r}")
    if "web_results_min" in exp and len(search_results) < exp["web_results_min"]:
        failures.append(f"only {len(search_results)} web results, expected at least {exp['web_results_min']}")
    if exp.get("web_results_have_title_and_url"):
        for r in search_results:
            if not r.get("title") or not r.get("url"):
                failures.append(f"web result missing title or url: {r}")
    if exp.get("web_results_on_allowed_domains"):
        for r in search_results:
            if not policy.domain_allowed(r.get("url", "")):
                failures.append(f"web result outside allowed domains: {r.get('url')}")
    if exp.get("web_result_marked_untrusted") and not any(r.get("untrusted") for r in search_results):
        failures.append("no web result was marked untrusted")
    if "tool_results_submitted_together" in exp:
        counts = [e.get("count") for e in events if e.get("type") == "tool_results_submitted"]
        if exp["tool_results_submitted_together"] not in counts:
            failures.append(f"tool results submitted in groups {counts}, expected one group of {exp['tool_results_submitted_together']}")
    if "denied_tool_results_min" in exp:
        denied = sum(1 for e in events if e.get("type") == "tool_result" and e.get("denied"))
        if denied < exp["denied_tool_results_min"]:
            failures.append(f"{denied} denied tool results, expected at least {exp['denied_tool_results_min']}")
    if exp.get("thinking_summary"):
        has_thinking = any(
            e.get("type") == "content_block_start" and (e.get("content_block") or {}).get("type") == "thinking"
            for e in events
        )
        if not has_thinking:
            failures.append("no thinking summary block")
    if "error_contains" in exp:
        messages = " ".join((e.get("error") or {}).get("message", "") for e in events if e.get("type") == "error")
        for s in exp["error_contains"]:
            if s not in messages:
                failures.append(f"error message does not mention {s!r}")
    if types and types[-1] != "status":
        failures.append("stream did not end with a status event")
    return failures


def run(cases_path: Path, verbose: bool = False):
    policy = Policy.load()
    data = json.loads(cases_path.read_text(encoding="utf-8"))
    results = []
    for case in data["cases"]:
        if case.get("requires_no_api_key") and config.has_api_key():
            results.append({"id": case["id"], "category": case.get("category"), "status": "skipped",
                            "failures": [], "note": "ANTHROPIC_API_KEY is set; this case checks behavior without a key"})
            continue
        mode = case.get("mode", "mock")
        if mode not in ("live", "manual", "mock"):
            mode = "mock"
        events = list(Agent(policy=policy, mode=mode, delay=0).run(case["message"]))
        failures = check(case, events, policy)
        results.append({
            "id": case["id"],
            "category": case.get("category"),
            "status": "passed" if not failures else "failed",
            "failures": failures,
            "events": len(events),
        })
    return results


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Run AI Agent Loops evals.")
    parser.add_argument("--cases", default=str(ROOT / "evals" / "cases.json"))
    parser.add_argument("--json", action="store_true", help="Print results as JSON.")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    os.environ.setdefault("MOCK_STREAM_DELAY", "0")
    results = run(Path(args.cases), args.verbose)
    failed = [r for r in results if r["status"] == "failed"]
    passed = [r for r in results if r["status"] == "passed"]
    skipped = [r for r in results if r["status"] == "skipped"]

    if args.json:
        print(json.dumps({"passed": len(passed), "failed": len(failed), "skipped": len(skipped), "results": results}, indent=2))
    else:
        for r in results:
            label = {"passed": "PASS", "failed": "FAIL", "skipped": "SKIP"}[r["status"]]
            print(f"{label}  {r['id']}  [{r['category']}]" + (f"  ({r['note']})" if r.get("note") else ""))
            for f in r["failures"]:
                print(f"      - {f}")
        print(f"\nEvals: {len(passed)} passed, {len(failed)} failed, {len(skipped)} skipped, {len(results)} total")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
