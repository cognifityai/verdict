"""Deterministic trace metrics: definitions, versioning and re-bootstrap."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest
from verdict.monitor_inputs import advance_monitor
from verdict.monitoring import (
    METRIC_CONTRACT_VERSION,
    MonitorPolicy,
    MonitorRebootstrapRequired,
    compare_manifest,
    monitor_requires_rebootstrap,
    monitor_snapshot_from_json,
    monitor_snapshot_to_json,
    plan_historical_manifest,
    plan_prospective_manifest,
    trace_monitor_units,
)
from verdict.schema import Trace
from verdict.storage import InMemoryStorage
from verdict.trace_facts import RESPONSE_TOOL_CALLS_TAG, response_is_blank

NOW = datetime(2026, 9, 1, tzinfo=timezone.utc)
CALLS = RESPONSE_TOOL_CALLS_TAG


@pytest.mark.parametrize(
    ("response", "tags", "finish_reason", "expected"),
    [
        ("Here is the answer.", {}, None, False),
        ("", {CALLS: "2"}, "completed", False),
        ("", {}, "tool_calls", False),
        ("", {}, "tool_use", False),
        ("", {}, "tool_call", False),
        # A recorded zero count plus a completed response settles the question.
        ("", {CALLS: "0"}, "completed", True),
        ("  \n", {CALLS: "0"}, None, None),
        ("", {CALLS: "0"}, "queued", None),
        ("", {CALLS: "0"}, "in_progress", None),
        ("", {CALLS: "0"}, "max_output_tokens", None),
        ("", {CALLS: "0"}, "content_filter", None),
        ("", {CALLS: "0", "verdict.stream_completion": "partial"}, "end_turn", None),
        ("", {CALLS: "0", "verdict.stream_completion": "complete"}, "end_turn", True),
        ("Observed text", {CALLS: "0", "verdict.stream_completion": "partial"}, None, False),
        ("", {CALLS: "1", "verdict.stream_completion": "partial"}, None, False),
        # A provider stop reason does too.
        ("", {}, "stop", True),
        ("", {}, "end_turn", True),
        # A reply cut off at its output limit is not decidable, even with a
        # recorded zero count; any text it did produce is still an answer.
        ("", {}, "length", None),
        ("", {}, "max_tokens", None),
        ("", {}, "FinishReason.MAX_TOKENS", None),
        ("", {CALLS: "0"}, "incomplete", None),
        ("Partial answer", {CALLS: "0"}, "incomplete", False),
        # Without either, a tool call cannot be ruled out.
        ("", {}, "completed", None),
        ("", {}, None, None),
        ("", {CALLS: "not-a-count"}, "completed", None),
        # Unicode digits pass str.isdigit() but are not counts; neither is an
        # absurdly long digit run.
        ("", {CALLS: "\u00b2"}, "completed", None),
        ("", {CALLS: "\u0663"}, "completed", None),
        ("", {CALLS: "9" * 5000}, "completed", None),
        (None, {CALLS: "0"}, "stop", None),
    ],
)
def test_blank_reply_classification(response, tags, finish_reason, expected) -> None:
    assert response_is_blank(
        response=response, tags=tags, finish_reason=finish_reason,
    ) is expected


def _trace(index: int, **fields) -> Trace:
    started = NOW + timedelta(minutes=index)
    return Trace(trace_id=f"t-{index:03d}", started_at=started, ended_at=started,
                 provider="openai", request_model="gpt-5-mini", **fields)


def test_failed_calls_measure_no_response_metric() -> None:
    [unit] = trace_monitor_units([
        _trace(0, error="rate_limit (HTTP 429)", response_redacted="I can't help: limit hit",
               tags={CALLS: "0"}),
    ])
    assert unit.metrics == {"provider_error": True}


def _policy() -> MonitorPolicy:
    return MonitorPolicy("contract", "tenant:application:trace", reference_ratio=0.5,
                         minimum_reference=30, minimum_current=30)


def test_capture_upgrade_mid_store_is_not_reported_as_drift() -> None:
    """Adversarial: a tool-calling app captured before and after tool-call counting.

    Every reply is a tool call. Older Responses traces have no count and a
    status-only finish reason; newer ones record their calls. Treating the
    older empty replies as blank would report a fall in blank replies that
    is only a capture change.
    """
    traces = [
        _trace(index, response_redacted="", finish_reason="completed")
        for index in range(60)
    ] + [
        _trace(index, response_redacted="", finish_reason="completed", tags={CALLS: "1"})
        for index in range(60, 120)
    ]
    units = trace_monitor_units(traces)
    policy = _policy()
    manifest = plan_historical_manifest(units, policy, cutoff=NOW + timedelta(days=1))
    comparison = compare_manifest(units, manifest, policy)

    assert not any(metric.alert for metric in comparison.metrics)
    blank = [metric for metric in comparison.metrics if metric.metric == "response_empty"]
    assert all(metric.reference_n == 0 for metric in blank)


def test_real_blank_replies_still_alert() -> None:
    traces = [
        _trace(index, response_redacted="Done.", tags={CALLS: "0"}, finish_reason="stop")
        for index in range(60)
    ] + [
        _trace(index, response_redacted="", tags={CALLS: "0"}, finish_reason="stop")
        for index in range(60, 120)
    ]
    units = trace_monitor_units(traces)
    policy = _policy()
    manifest = plan_historical_manifest(units, policy, cutoff=NOW + timedelta(days=1))
    comparison = compare_manifest(units, manifest, policy)

    [blank] = [metric for metric in comparison.metrics if metric.metric == "response_empty"]
    assert (blank.reference_value, blank.current_value, blank.alert) == (0.0, 1.0, True)


def _snapshot():
    traces = [_trace(index, response_redacted="ok", tags={CALLS: "0"}) for index in range(80)]
    units = trace_monitor_units(traces)
    policy = _policy()
    manifest = plan_historical_manifest(units, policy, cutoff=NOW + timedelta(days=1))
    return policy, manifest, compare_manifest(units, manifest, policy)


def test_new_manifests_carry_the_current_contract_through_json() -> None:
    policy, manifest, comparison = _snapshot()
    assert manifest.metric_contract_version == METRIC_CONTRACT_VERSION
    restored, _ = monitor_snapshot_from_json(monitor_snapshot_to_json(manifest, comparison))
    assert restored.metric_contract_version == METRIC_CONTRACT_VERSION
    assert monitor_requires_rebootstrap(policy, restored) is False


@pytest.mark.parametrize("version", [0, 1, 2])
def test_earlier_metric_contracts_remain_readable_and_require_rebootstrap(version) -> None:
    policy, manifest, comparison = _snapshot()
    payload = json.loads(monitor_snapshot_to_json(manifest, comparison))
    if version == 0:
        del payload["manifest"]["metric_contract_version"]
    else:
        payload["manifest"]["metric_contract_version"] = version
    legacy, _ = monitor_snapshot_from_json(json.dumps(payload))

    assert legacy.metric_contract_version == version
    assert monitor_requires_rebootstrap(policy, legacy) is True


@pytest.mark.parametrize("version", [0, 1, 2])
def test_worker_refuses_to_advance_a_legacy_reference(version) -> None:
    policy, manifest, comparison = _snapshot()
    legacy = replace(manifest, metric_contract_version=version)
    storage = InMemoryStorage()
    storage.save_monitor_candidate(policy, legacy, comparison)
    storage.activate_monitor_policy(
        policy.scope_key, policy.policy_id, expected_active_policy_id=None,
    )

    with pytest.raises(MonitorRebootstrapRequired):
        advance_monitor(storage, policy, tenant_id="tenant")


def test_unknown_contract_version_is_rejected() -> None:
    _policy_value, manifest, _comparison = _snapshot()
    with pytest.raises(ValueError, match="metric contract version"):
        replace(manifest, metric_contract_version=METRIC_CONTRACT_VERSION + 1)


@pytest.mark.parametrize("version", [0, 1, 2])
def test_direct_planner_refuses_to_extend_a_legacy_reference(version) -> None:
    """A successor must not pair an earlier reference with current measurements."""
    policy, manifest, _comparison = _snapshot()
    legacy = replace(manifest, metric_contract_version=version)
    traces = [_trace(index, response_redacted="ok", tags={CALLS: "0"}) for index in range(80, 120)]
    with pytest.raises(ValueError, match="re-bootstrap"):
        plan_prospective_manifest(legacy, trace_monitor_units(traces), policy)


def test_preview_tolerates_a_malformed_tool_call_count_tag(tmp_path) -> None:
    """Real API path: a stored tag the SDK never writes must not break preview."""
    import asyncio

    import httpx
    from verdict.dashboard.app import create_app
    from verdict.storage import SQLiteStorage

    database = tmp_path / "traces.db"
    storage = SQLiteStorage(str(database))
    try:
        for index in range(80):
            storage.insert_trace(replace(_trace(index, response_redacted="", finish_reason="completed",
                                              tags={CALLS: "²" if index % 2 else "0"}),
                                       tenant_id="tenant-a"))
    finally:
        storage.close()

    async def preview():
        app = create_app(storage=f"sqlite:///{database}", tenant_id="tenant-a")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://testserver") as client:
            token = (await client.get("/api/setup/token")).json()["setupToken"]
            return await client.post("/api/monitor/preview", headers={"X-Verdict-Setup": token}, json={
                "analysisUnit": "trace", "windowMode": "count", "referenceRatio": 0.5,
                "groupingMode": "none", "minimumReference": 30, "minimumCurrent": 30,
            })

    response = asyncio.run(preview())
    assert response.status_code == 200, response.text


@pytest.mark.parametrize("reason,stream", [
    (None, None), ("unknown", None), ("failed", None), ("cancelled", None),
    ("canceled", None), ("queued", None), ("in_progress", None), ("pause_turn", None),
    ("incomplete", None), ("max_output_tokens", None), ("length", None),
    ("FinishReason.MAX_TOKENS", None), ("content_filter", None), ("timed_out", None),
    ("stop", "partial"), ("end_turn", "error"), ("completed", "aborted"),
])
@pytest.mark.parametrize("response,count", [("", "0"), ("I can't help with this", "0"), ("", "1")])
def test_without_terminal_evidence_only_operational_metrics_remain(reason, stream, response, count):
    tags = {CALLS: count}
    if stream:
        tags["verdict.stream_completion"] = stream
    [unit] = trace_monitor_units([_trace(0, response_redacted=response,
                                        finish_reason=reason, tags=tags)])
    assert unit.metrics == {"provider_error": False}


@pytest.mark.parametrize("reason,response,count,blank", [
    ("stop", " ", "0", True), ("end_turn", "yes", "0", False),
    ("stop_sequence", "yes", "0", False), ("completed", "", "1", False),
    ("FinishReason.STOP", "text", "0", False), ("tool_use", "", "1", False),
    ("refusal", "I can't help with that.", "0", False),
])
def test_terminal_content_has_known_denominators(reason, response, count, blank):
    [unit] = trace_monitor_units([_trace(0, response_redacted=response, finish_reason=reason,
                                        tags={CALLS: count, "verdict.stream_completion": "complete"})])
    assert unit.metrics["response_empty"] is blank
    assert "refusal_signature" in unit.metrics
