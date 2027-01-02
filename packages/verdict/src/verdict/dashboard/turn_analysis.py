"""On-demand, evidence-linked review of one captured agent turn."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from verdict.analysis import recorded_event_issue

MAX_TURN_ANALYSIS_EVENTS = 100
MAX_TURN_ANALYSIS_ACTIONS = 20
MAX_TURN_ANALYSIS_SIGNALS = 20

_ACTION_LABELS = {
    "tool_call": "Called a tool",
    "command": "Ran a command",
    "subagent": "Delegated work",
    "retry": "Retried an operation",
}
_FAILURE_LABELS = {
    "tool_result": ("tool_error", "Tool result reported an error"),
    "command": ("command_failed", "Command reported failure"),
    "test_result": ("test_failed", "Test execution reported failure"),
    "outcome": ("outcome_failed", "Recorded outcome reported failure"),
}


def analyze_turn_events(
    *, run_id: str, turn_id: str, rows: Iterable[Mapping[str, Any]],
    available: int | None, request_state: str, response_state: str, producer_count: int = 1,
    source_partial_from_run: bool = False, signal_offset: int = 0,
) -> dict[str, Any]:
    """Describe observations only; source histories cannot reveal hidden intent."""
    if signal_offset < 0:
        raise ValueError("invalid signal offset")
    events = []
    signals = []
    signal_count = 0
    revisions = {}
    source_partial = source_partial_from_run
    scanned = 0
    for scanned, event in enumerate(rows, start=1):
        if scanned <= MAX_TURN_ANALYSIS_EVENTS:
            events.append(event)
        if event["provenance"] == "verdict:capture_limit":
            source_partial = True
        kind = event["event_type"]
        issue = recorded_event_issue(kind, event["status"], event["attributes"]) is not None
        if issue:
            signal_count += 1
        on_page = issue and signal_offset < signal_count <= signal_offset + MAX_TURN_ANALYSIS_SIGNALS
        if on_page:
            code, label = _FAILURE_LABELS[kind]
            exit_code = event["attributes"].get("exit_code")
            if kind == "command" and type(exit_code) is int and exit_code != 0:
                label = f"Command exited with code {exit_code}"
            signals.append({"eventId": event["event_id"], "code": code, "label": label})
        if (scanned <= MAX_TURN_ANALYSIS_EVENTS or on_page) and event.get("first_seen_revision"):
            revisions[event["event_id"]] = event["first_seen_revision"]
    if signal_offset and signal_offset >= signal_count:
        raise ValueError("invalid signal offset")

    results_by_call_id: dict[str, list[str]] = {}
    calls_by_call_id: dict[str, int] = {}
    for event in events:
        attributes = event["attributes"]
        call_id = attributes.get("call_id")
        if not isinstance(call_id, str) or not call_id or "<" in call_id:
            continue
        if event["event_type"] == "tool_result":
            results_by_call_id.setdefault(call_id, []).append(event["event_id"])
        elif event["event_type"] == "tool_call":
            calls_by_call_id[call_id] = calls_by_call_id.get(call_id, 0) + 1

    actions = []
    action_count = 0
    for event in events:
        kind = event["event_type"]
        attributes = event["attributes"]
        if kind in _ACTION_LABELS:
            action_count += 1
            if len(actions) < MAX_TURN_ANALYSIS_ACTIONS:
                action = {"eventId": event["event_id"], "kind": kind,
                          "label": _ACTION_LABELS[kind]}
                if kind == "tool_call":
                    name = attributes.get("tool_name")
                    server = attributes.get("mcp_server")
                    if server and attributes.get("tool_origin") == "mcp":
                        name = f"{server}.{name}"
                    if isinstance(name, str) and name:
                        action["label"] = f"Called {name[:80]}"
                    call_id = attributes.get("call_id")
                    if (isinstance(call_id, str) and "<" not in call_id
                            and calls_by_call_id.get(call_id) == 1
                            and len(results_by_call_id.get(call_id, ())) == 1):
                        action["resultEventId"] = results_by_call_id[call_id][0]
                actions.append(action)

    if available is None:
        available = scanned
    complete = available <= len(events) and not source_partial
    last_test = next((event for event in reversed(events)
                      if event["event_type"] == "test_result"), None)
    decision_review = []
    if (complete and producer_count <= 1 and response_state == "present"
            and last_test is not None):
        test_attributes = last_test["attributes"]
        failed = test_attributes.get("failed")
        if last_test["status"] == "failed" or (type(failed) is int and failed > 0):
            decision_review.append({
                "eventId": last_test["event_id"],
                "label": "The last recorded test in this turn failed. A final response is "
                         "captured, but no later passing test is recorded.",
            })

    return {
        "runId": run_id,
        "turnId": turn_id,
        "requestState": request_state,
        "responseState": response_state,
        "eventCoverage": {
            "shown": len(events), "available": available,
            "complete": complete,
            "sourcePartial": source_partial,
            "multipleProducers": producer_count > 1,
        },
        "actions": actions,
        "actionsTruncated": action_count > len(actions),
        "eventRevisions": revisions,
        "signalCount": signal_count,
        "signalOffset": signal_offset,
        "signalPageSize": MAX_TURN_ANALYSIS_SIGNALS,
        "reviewSignals": signals,
        "signalsTruncated": signal_count > len(signals),
        "decisionReview": decision_review,
    }
