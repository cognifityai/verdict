"""Semantic evidence currency through native evaluation and real adapters."""

import os
import threading
from contextlib import ExitStack
from dataclasses import replace
from datetime import datetime, timezone

import pytest
from _postgres_test_safety import isolated_test_dsn, validate_test_dsn
from verdict.dashboard.evaluator_lab import execute_evaluation, preview_evaluation
from verdict.schema import Judgment, Trace
from verdict.storage import BufferedStorage, InMemoryStorage, PostgresStorage, SQLiteStorage
from verdict.trace_facts import trace_evaluation_fingerprint
from verdict_eval.providers import CompletionResponse


@pytest.fixture(params=["memory", "sqlite", "postgres", "buffered-sqlite"])
def store(request, tmp_path):
    with ExitStack() as stack:
        if request.param == "postgres":
            dsn, reason = validate_test_dsn(
                os.environ.get("VERDICT_TEST_POSTGRES_DSN"), allow_any_database=False,
            )
            if dsn is None:
                pytest.skip(reason)
            adapter = PostgresStorage(stack.enter_context(isolated_test_dsn(dsn)))
        elif request.param == "memory":
            adapter = InMemoryStorage()
        else:
            adapter = SQLiteStorage(str(tmp_path / "currency.db"))
            if request.param == "buffered-sqlite":
                adapter = BufferedStorage(adapter)
        stack.callback(adapter.close)
        yield adapter


def trace():
    return Trace(trace_id="answer", tenant_id="tenant-a", cluster_id="group",
                 started_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
                 ended_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
                 prompt_redacted="Name one geometric shape.", response_redacted="Triangle.")


CONFIG = {"provider": "openai", "model": "gpt-4o-mini", "maxCalls": "all",
          "maxOutputTokens": 64, "rubric": {"name": "shape", "version": "1",
          "dimensions": [{"name": "format", "description": "Names exactly one shape."}]}}


class Provider:
    name = "openai"
    base_url = "https://api.openai.com/v1"

    def __init__(self, during_call=lambda: None):
        self.calls = 0
        self.during_call = during_call

    def temperature_supported(self, model):
        return True

    def complete(self, request):
        self.calls += 1
        self.during_call()
        return CompletionResponse(text='{"format":{"verdict":"PASS","reason":"One shape."}}')


def evaluate(store, *, provider=None, tenant="tenant-a", config=CONFIG):
    plan = preview_evaluation(store, tenant_id=tenant, config=config)
    return execute_evaluation(
        store, tenant_id=tenant,
        config={**config, "planFingerprint": plan["planFingerprint"],
                "plannedTraces": plan["plannedTraces"]},
        confirm_external_egress=True, provider=provider or Provider(),
    )


@pytest.mark.parametrize("change", [
    {"response_redacted": "Circle."}, {"prompt_redacted": "Name a four-sided shape."},
    {"error": "Provider failure."}, {"ended_at": None},
])
def test_changed_semantic_evidence_is_excluded_from_every_current_reader(store, change):
    original = trace()
    store.insert_trace(original)
    result = evaluate(store)
    [judgment] = store.list_judgments_for_trace(original.trace_id)
    store.insert_trace(replace(original, **change))
    assert store.list_judgments_for_trace(original.trace_id) == []
    assert not store.has_completed_judgment(original.trace_id, result["evaluatorFingerprint"])
    assert store.list_latest_judgments_for_evaluator("tenant-a", result["evaluatorFingerprint"]) == []
    assert store.list_judgments_for_cluster("group") == []
    history = store.list_judgments_for_trace(original.trace_id, include_stale=True)
    assert [row.judgment_id for row in history] == [judgment.judgment_id]


def test_metadata_changes_keep_current_and_restored_content_reuses_history(store):
    original = trace()
    store.insert_trace(original)
    first = evaluate(store)
    [judgment] = store.list_judgments_for_trace(original.trace_id)
    store.insert_trace(replace(original, input_tokens=123, latency_ms=99, cost_usd=0.1))
    assert store.get_trace(original.trace_id).input_tokens == 123
    assert store.list_judgments_for_trace(original.trace_id)[0].judgment_id == judgment.judgment_id
    assert preview_evaluation(store, tenant_id="tenant-a", config=CONFIG)["plannedCalls"] == 0
    store.insert_trace(replace(original, response_redacted="Circle."))
    assert preview_evaluation(store, tenant_id="tenant-a", config=CONFIG)["plannedCalls"] == 1
    store.insert_trace(original)
    assert store.has_completed_judgment(original.trace_id, first["evaluatorFingerprint"])


def test_legacy_result_without_evidence_identity_cannot_suppress_evaluation(store):
    original = trace()
    store.insert_trace(original)
    plan = preview_evaluation(store, tenant_id="tenant-a", config=CONFIG)
    store.insert_judgment(Judgment(trace_id=original.trace_id,
                                  evaluator_fingerprint="a" * 64))
    assert store.list_judgments_for_trace(original.trace_id) == []
    assert preview_evaluation(store, tenant_id="tenant-a", config=CONFIG)["plannedCalls"] == plan["plannedCalls"]


def test_result_keeps_original_evidence_when_changed_during_provider_call(store):
    original = trace()
    store.insert_trace(original)
    provider = Provider(lambda: store.insert_trace(replace(original, response_redacted="Circle.")))
    evaluate(store, provider=provider)
    assert provider.calls == 1
    assert store.list_judgments_for_trace(original.trace_id) == []
    assert len(store.list_judgments_for_trace(original.trace_id, include_stale=True)) == 1
    assert preview_evaluation(store, tenant_id="tenant-a", config=CONFIG)["plannedCalls"] == 1


def test_deleted_and_recreated_trace_does_not_adopt_another_tenants_result(store):
    original = trace()
    store.insert_trace(original)

    def replace_owner():
        store.delete_trace(original.trace_id)
        store.insert_trace(replace(original, tenant_id="tenant-b"))

    evaluate(store, provider=Provider(replace_owner))
    assert store.list_judgments_for_trace(original.trace_id) == []
    assert store.list_judgments_for_trace(original.trace_id, include_stale=True) == []
    assert preview_evaluation(store, tenant_id="tenant-b", config=CONFIG)["plannedCalls"] == 1


def test_storage_read_and_write_values_do_not_alias_current_evidence(store):
    original = trace()
    store.insert_trace(original)
    original.response_redacted = "Mutation after acceptance."
    assert store.get_trace("answer").response_redacted == "Triangle."
    selected = store.get_trace("answer")
    selected.response_redacted = "Mutation through a read."
    store.list_traces()[0].prompt_redacted = "Mutation through a listing."
    assert store.get_trace("answer").response_redacted == "Triangle."
    assert store.get_trace("answer").prompt_redacted == "Name one geometric shape."


def test_buffer_owns_the_trace_snapshot_before_delayed_persistence():
    entered, release = threading.Event(), threading.Event()

    class DelayedStorage(InMemoryStorage):
        def insert_trace(self, record):
            entered.set()
            assert release.wait(timeout=5)
            super().insert_trace(record)

    buffered = BufferedStorage(DelayedStorage())
    try:
        original = trace()
        buffered.insert_trace(original)
        assert entered.wait(timeout=5)
        original.response_redacted = "Mutation while the write is blocked."
        release.set()
        assert buffered.get_trace("answer").response_redacted == "Triangle."
    finally:
        release.set()
        buffered.close()


def test_failed_buffered_judgment_is_not_reported_as_durable_completion():
    class FailingStorage(InMemoryStorage):
        def insert_judgment(self, record):
            raise OSError("Synthetic persistence failure")

    buffered = BufferedStorage(FailingStorage())
    try:
        buffered.insert_trace(trace())
        provider = Provider()
        result = evaluate(buffered, provider=provider)
        assert result["completed"] == 0
        assert result["errors"] == 1
        assert provider.calls == 1
        assert buffered.list_judgments_for_trace("answer") == []
        assert buffered.write_errors == 1
    finally:
        buffered.close()


def test_trace_deleted_during_judging_is_reported_stale_without_another_write(store):
    original = trace()
    store.insert_trace(original)
    provider = Provider(lambda: store.delete_trace(original.trace_id))
    result = evaluate(store, provider=provider)
    assert result["completed"] == 0
    assert result["stale"] == 1
    assert provider.calls == 1
    assert store.list_judgments_for_trace(original.trace_id, include_stale=True) == []


def test_reopening_backfills_multiple_batches_without_rebinding_judgments(store):
    if not isinstance(store, (SQLiteStorage, PostgresStorage)):
        pytest.skip("Database startup backfill applies to persistent adapters")
    ids = ["", "日本語"] + [f"batch-{index:04}" for index in range(260)]
    for trace_id in reversed(ids):
        record = replace(trace(), trace_id=trace_id)
        store.insert_trace(record)
        store.insert_judgment(Judgment(
            trace_id=trace_id, evaluator_fingerprint="a" * 64,
            evaluated_trace_fingerprint=trace_evaluation_fingerprint(record),
        ))
    if isinstance(store, SQLiteStorage):
        location = store._conn.execute("PRAGMA database_list").fetchone()[2]
        store._conn.execute("UPDATE traces SET evaluation_fingerprint=NULL")
    else:
        with store._pool.connection() as conn:
            conn.execute("UPDATE traces SET evaluation_fingerprint=NULL")
        location = store._dsn
    assert store.list_judgments_for_cluster("group", limit=1000) == []
    store.close()
    reopened = type(store)(location)
    try:
        assert {row.trace_id for row in reopened.list_judgments_for_cluster("group", limit=1000)} == set(ids)
        assert len(reopened.list_judgments_for_trace("batch-0259", include_stale=True)) == 1
    finally:
        reopened.close()


@pytest.mark.parametrize("during_call", [True, False])
def test_incomplete_status_hides_current_score_without_rewriting_history(store, during_call):
    original = replace(trace(), finish_reason="stop")
    store.insert_trace(original)

    def suspend():
        store.insert_trace(replace(original, finish_reason="in_progress"))

    provider = Provider(suspend if during_call else lambda: None)
    result = evaluate(store, provider=provider)
    if during_call:
        assert result["stale"] == 1 and result["completed"] == 0
    else:
        assert result["completed"] == 1
        suspend()
    assert provider.calls == 1
    assert store.list_judgments_for_trace("answer") == []
    [historical] = store.list_judgments_for_trace("answer", include_stale=True)
    assert store.list_judgments_for_cluster("group", limit=10) == []
    assert not store.has_completed_judgment("answer", result["evaluatorFingerprint"])
    plan = preview_evaluation(store, tenant_id="tenant-a", config=CONFIG)
    assert plan["plannedCalls"] == plan["eligible"] == 0
    store.insert_trace(original)
    assert store.list_judgments_for_trace("answer") == [historical]
    assert preview_evaluation(store, tenant_id="tenant-a", config=CONFIG)["alreadyJudged"] == 1


@pytest.mark.parametrize("finish,tags", [
    ("stop", {"verdict.stream_completion": "partial"}),
    (None, {"verdict.response_tool_calls": "0"}), ("length", {}), ("unknown", {}),
])
def test_an_explicitly_unfinished_capture_cannot_admit_a_saved_score(store, finish, tags):
    row = replace(trace(), finish_reason=finish, tags=tags)
    store.insert_trace(row)
    store.insert_judgment(Judgment(trace_id=row.trace_id,
                                  evaluated_trace_fingerprint=trace_evaluation_fingerprint(row)))
    assert len(store.list_judgments_for_trace("answer", include_stale=True)) == 1
    assert store.list_judgments_for_trace("answer") == []
    assert preview_evaluation(store, tenant_id="tenant-a", config=CONFIG)["eligible"] == 0


def test_dashboard_rejects_pre_completion_view_until_explicit_open(tmp_path):
    import sqlite3

    from verdict.dashboard.app import build_bundle

    path = tmp_path / "view.db"
    store = SQLiteStorage(str(path))
    store.insert_trace(replace(trace(), finish_reason="stop"))
    assert evaluate(store)["completed"] == 1
    store.close()
    with sqlite3.connect(path) as connection:
        connection.execute("DROP VIEW current_judgments")
        connection.execute("CREATE VIEW current_judgments AS SELECT j.* FROM judgments j "
                           "JOIN traces t ON t.trace_id=j.trace_id "
                           "WHERE j.local_recent_evidence_fingerprint=t.evaluation_fingerprint")
    assert build_bundle(path, registry_tenant="tenant-a")["meta"]["totalJudged"] == 0
    SQLiteStorage(str(path)).close()
    assert build_bundle(path, registry_tenant="tenant-a")["meta"]["totalJudged"] == 1


@pytest.mark.parametrize("marker", ["partial", "error", None])
def test_same_call_updates_completion_without_replacing_routing_or_history(store, marker):
    stream = "verdict.stream_completion"
    tools = "verdict.response_tool_calls"
    routing = {"verdict.workload": "application", "verdict.intent_key": "original", "color": "blue"}
    original = replace(trace(), finish_reason="stop", tags={**routing, tools: "0", stream: "complete"})
    store.insert_trace(original)
    assert evaluate(store)["completed"] == 1
    [saved] = store.list_judgments_for_trace("answer")
    store.insert_trace(replace(original, tags={stream: marker, "color": "red",
                                              "verdict.workload": "judge", "other": "ignored"}))
    assert store.list_judgments_for_trace("answer") == []
    assert store.list_judgments_for_trace("answer", include_stale=True) == [saved]
    assert preview_evaluation(store, tenant_id="tenant-a", config=CONFIG)["eligible"] == 0

    # A disjoint tool correction or a metadata-only update cannot clear this veto.
    store.insert_trace(replace(original, tags={tools: "1"}))
    store.insert_trace(replace(original, tags={}, latency_ms=42))
    assert store.list_judgments_for_trace("answer") == []
    assert store.get_trace("answer").tags == {
        **routing, tools: "1", stream: marker if marker is not None else "unknown",
    }
    store.insert_trace(replace(original, tags={stream: "complete"}))
    assert store.get_trace("answer").tags == {**routing, tools: "1", stream: "complete"}
    assert store.list_judgments_for_trace("answer") == [saved]


def test_marker_added_during_evaluation_cannot_publish_a_current_score(store):
    original = replace(trace(), finish_reason="stop")
    store.insert_trace(original)
    provider = Provider(lambda: store.insert_trace(
        replace(original, tags={"verdict.stream_completion": "partial"})
    ))
    result = evaluate(store, provider=provider)
    assert provider.calls == 1
    assert result["stale"] == 1 and result["completed"] == 0
    assert store.list_judgments_for_trace("answer") == []


def test_same_call_tool_count_changes_the_stored_blank_fact(store):
    from verdict.trace_facts import response_is_blank

    key = "verdict.response_tool_calls"
    original = replace(trace(), response_redacted="", finish_reason="completed")
    store.insert_trace(replace(original, tags={key: "0"}))
    for count, expected in (("1", False), ("0", True), (None, None)):
        store.insert_trace(replace(original, tags={key: count}))
        row = store.get_trace("answer")
        assert response_is_blank(response=row.response_redacted, tags=row.tags,
                                 finish_reason=row.finish_reason) is expected


def test_oversized_tag_set_cannot_erase_an_explicit_stream_veto(store):
    status = "verdict.stream_completion"
    calls = "verdict.response_tool_calls"
    original = replace(trace(), finish_reason="stop", tags={status: "complete", "color": "green"})
    store.insert_trace(original)
    assert evaluate(store)["completed"] == 1
    store.insert_trace(replace(original, tags={
        status: "partial", calls: "1", "extra": "x" * 1_000_001,
    }))
    assert store.list_judgments_for_trace("answer") == []
    assert store.get_trace("answer").tags == {status: "partial", calls: "1", "color": "green"}
    assert len(store.list_judgments_for_trace("answer", include_stale=True)) == 1


@pytest.mark.parametrize("mode", ["redact", "hash"])
def test_oversized_tag_fallback_never_copies_arbitrary_marker_text(mode):
    from verdict.redaction import sanitize_trace

    status = "verdict.stream_completion"
    calls = "verdict.response_tool_calls"
    tags = {status: "private-synthetic-marker", calls: "not-a-count", "extra": "x" * 1_000_001}
    item = sanitize_trace(replace(trace(), tags=tags), mode=mode, secret="synthetic")
    assert item.tags == {
        "verdict.redaction_status": "<REDACTED>", status: "unknown", calls: "unknown",
    }
    before = dict(item.tags)
    assert sanitize_trace(item).tags == before


@pytest.mark.parametrize("state,count", [("complete", "0"), ("partial", "2"), ("error", "1")])
def test_tag_node_limit_keeps_only_bounded_response_facts(state, count):
    from verdict.redaction import sanitize_trace

    markers = {"verdict.stream_completion": state, "verdict.response_tool_calls": count}
    tags = {**markers, **{str(i): "other" for i in range(10_001)}}
    item = sanitize_trace(replace(trace(), tags=tags))
    assert item.tags == {**markers, "verdict.redaction_status": "<REDACTED>"}
    before = dict(item.tags)
    assert sanitize_trace(item).tags == before
