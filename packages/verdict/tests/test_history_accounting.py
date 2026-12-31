"""Admission, replay and final usage at the local capture boundary."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
from contextlib import ExitStack

import pytest
import zstandard
from _postgres_test_safety import isolated_test_dsn, validate_test_dsn
from verdict.dashboard.app import build_agent_run_detail
from verdict.storage import InMemoryStorage, SQLiteStorage
from verdict.telemetry import local_agents as local


def _encode(rows):
    return b"".join(json.dumps(r).encode() + b"\n" for r in rows)


def _row(kind, seconds, **values):
    return {"type": kind, "timestamp": f"2026-01-01T00:00:{seconds:02d}Z", **values}


def _request(i):
    return _row("user", i, sessionId="s", uuid=f"u{i}", message={"content": "sort records"})


def _answer(i, count, *, stop=None, response="a", **extra):
    return _row("assistant", i, sessionId="s", uuid=f"r{i}", requestId="req-" + response,
                message={"id": response, "model": "experimental", "stop_reason": stop,
                         "content": [{"type": "text", "text": "ok"}],
                         "usage": {"input_tokens": 7, "cache_read_input_tokens": 5,
                                   "cache_creation_input_tokens": 1, "output_tokens": count}},
                **extra)


@pytest.mark.parametrize("compressed", [False, True])
def test_codex_reads_later_turn_across_large_decoded_history(tmp_path, compressed):
    path = tmp_path / ("sample.jsonl.zst" if compressed else "sample.jsonl")
    start = _encode([_row("session_meta", 0, payload={"id": "root"}),
                     _row("event_msg", 1, payload={"type": "task_started", "turn_id": "one"})])
    end = _encode([_row("event_msg", 2, payload={"type": "task_complete", "turn_id": "one"}),
                   _row("event_msg", 3, payload={"type": "task_started", "turn_id": "two"}),
                   _row("event_msg", 4, payload={"type": "token_count", "info": {
                       "last_token_usage": {"total_tokens": 8},
                       "total_token_usage": {"total_tokens": 8}}}),
                   _row("event_msg", 5, payload={"type": "token_count", "info": {
                       "last_token_usage": {"total_tokens": 6},
                       "total_token_usage": {"total_tokens": 14}}}),
                   _row("event_msg", 6, payload={"type": "task_complete", "turn_id": "two"})])
    encode = zstandard.ZstdCompressor().compress if compressed else lambda data: data
    block = encode(_encode([{"type": "ignored", "data": "x" * (1024 * 1024)}]))
    digest = hashlib.sha256()
    with path.open("wb") as handle:
        for chunk in (encode(start), *itertools.repeat(block, 128), encode(end)):
            digest.update(chunk)
            handle.write(chunk)
    store = SQLiteStorage(str(tmp_path / "store.db"))
    try:
        result = local.capture_local_agents(store, tenant_id="alpha", codex_root=tmp_path)
        assert result.stored == 1 and result.source_partial_files == 0
        [run] = store.list_agent_run_bundles("alpha")
        assert [t.status.value for t in run.turns] == ["completed", "completed"]
        assert run.turns[1].total_tokens == 6
        _, revision = store.get_agent_capture_snapshot("alpha", run.run.run_id)
        assert revision.full_sha256 == revision.complete_prefix_sha256 == digest.hexdigest()
        assert not store.list_agent_run_bundles("beta")
    finally:
        store.close()


def test_replayed_records_do_not_close_a_new_turn_or_duplicate_tools(tmp_path):
    first = _answer(1, 11, stop="end_turn")
    first["message"]["content"].append({"type": "tool_use", "name": "lookup", "id": "c"})
    result = _row("user", 2, sessionId="s", uuid="result", message={"content": [
        {"type": "tool_result", "tool_use_id": "c", "content": "value"}]})
    last = _answer(5, 17, stop="end_turn", response="retry")
    path = tmp_path / "sample.jsonl"
    path.write_bytes(_encode([_request(0), first, result, _request(3),
                               {**first, "parentUuid": "u3"}, result, last]))
    db = str(tmp_path / "runs.db")
    store = SQLiteStorage(db)
    try:
        for _ in range(2):
            assert local.capture_local_agents(store, tenant_id="a", claude_root=tmp_path).stored == 1
        [bundle] = store.list_agent_run_bundles("a")
        assert [[e.event_type.value for e in bundle.events if e.turn_id == turn.turn_id]
                for turn in bundle.turns] == [["model_call", "tool_call", "tool_result"], ["model_call"]]
        assert len(store.list_traces(tenant_id="a")) == 2
        assert bundle.turns[1].ended_at.second == 5
        detail = build_agent_run_detail(db, tenant="a", run_id=bundle.run.run_id)
        assert [t["tokenUsage"]["totalTokens"] for t in detail["turns"]] == [24, 30]
    finally:
        store.close()


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def store(request, tmp_path):
    with ExitStack() as stack:
        if request.param == "postgres":
            from verdict.storage import PostgresStorage

            dsn, reason = validate_test_dsn(os.getenv("VERDICT_TEST_POSTGRES_DSN"),
                                           allow_any_database=False)
            if not dsn:
                pytest.skip(reason)
            storage = PostgresStorage(stack.enter_context(isolated_test_dsn(dsn)))
        elif request.param == "memory":
            storage = InMemoryStorage()
        else:
            storage = SQLiteStorage(str(tmp_path / "store.db"))
        stack.callback(storage.close)
        yield storage


def test_response_growth_survives_live_append_and_rescan(store, tmp_path):
    path = tmp_path / "sample.jsonl"
    rows = [_request(0), _answer(1, 4), _answer(2, 9), _answer(3, 16, stop="end_turn")]
    for row in rows:
        row.update(agentId="worker", isSidechain=True)
    for length in [2, 4, 4]:
        path.write_bytes(_encode(rows[:length]))
        summary = local.capture_local_agents(store, tenant_id="a", claude_root=tmp_path)
        assert summary.stored == 1, summary.as_dict()
    [bundle] = store.list_agent_run_bundles("a")
    [event] = bundle.events
    [trace] = store.list_traces(tenant_id="a")
    assert trace.output_tokens == event.attributes["output_tokens"] == 16
    assert bundle.turns[0].total_tokens == 29
    assert trace.finish_reason == event.attributes["finish_reason"] == "end_turn"


def test_response_order_never_selects_a_largest_conflicting_value(tmp_path):
    path = tmp_path / "sample.jsonl"
    rows = [_answer(1, 4), _answer(2, 9), _answer(3, 16, stop="end_turn")]
    for index, order in enumerate(itertools.permutations(rows)):
        path.write_bytes(_encode([_request(0), *order]))
        store = InMemoryStorage()
        assert local.capture_local_agents(store, tenant_id="a", claude_root=tmp_path).stored == 1
        [bundle] = store.list_agent_run_bundles("a")
        [trace] = store.list_traces(tenant_id="a")
        assert trace.output_tokens == (16 if index == 0 else None)
        assert bundle.turns[0].total_tokens == (29 if index == 0 else None)


@pytest.mark.parametrize("case", [
    "model", "request", "foreign", "error", "decrease", "closed", "unfinished", "cache",
    "missing-request", "bad-output", "earlier", "duplicate-key", "unknown-stop",
])
def test_ambiguous_output_growth_fails_closed(tmp_path, case):
    a, b = _answer(1, 4), _answer(2, 8, stop="end_turn")
    if case == "model":
        b["message"]["model"] = "other"
    elif case == "request":
        b["requestId"] = "other"
    elif case == "foreign":
        b["sessionId"] = "other"
    elif case == "error":
        a["isApiErrorMessage"] = True
    elif case == "decrease":
        a["message"]["usage"]["output_tokens"] = 19
    elif case == "closed":
        a["message"]["stop_reason"] = "tool_use"
    elif case == "unfinished":
        b["message"]["stop_reason"] = None
    elif case == "cache":
        a["message"]["usage"]["cache_read_input_tokens"] = 0
    elif case == "missing-request":
        a.pop("requestId")
    elif case == "bad-output":
        a["message"]["usage"]["output_tokens"] = True
    elif case == "earlier":
        b["timestamp"] = _request(0)["timestamp"]
    elif case == "unknown-stop":
        b["message"]["stop_reason"] = "future"
    data = _encode([_request(0), a, b])
    if case == "duplicate-key":
        data = data.replace(b'"output_tokens": 4', b'"output_tokens": 6, "output_tokens": 4')
    (tmp_path / "sample.jsonl").write_bytes(data)
    store = InMemoryStorage()
    assert local.capture_local_agents(store, tenant_id="a", claude_root=tmp_path).stored == 1
    [bundle] = store.list_agent_run_bundles("a")
    [trace] = store.list_traces(tenant_id="a")
    assert trace.output_tokens is bundle.turns[0].total_tokens is None


@pytest.mark.parametrize("compressed", [False, True])
def test_cancel_large_read_before_a_later_invalid_record(tmp_path, compressed):
    path = tmp_path / ("stream.jsonl.zst" if compressed else "stream.jsonl")
    data = _encode([{"type": "ignored", "data": "x" * 4096}]) * 2048 + b"bad\n"
    path.write_bytes(zstandard.ZstdCompressor().compress(data) if compressed else data)
    store = SQLiteStorage(str(tmp_path / "cancel.db"))
    checks = itertools.count()
    with pytest.raises(local.CaptureCancelled):
        local.capture_local_agents(store, tenant_id="a", codex_root=tmp_path,
                                   should_cancel=lambda: next(checks) >= 2)
    try:
        assert store.local_scan_attempt_summary("a")[0][0] == "cancelled"
        assert not store.list_agent_run_bundles("a")
    finally:
        store.close()


def test_replayed_completion_cannot_supply_the_only_stop(tmp_path):
    message = _answer(1, 4, stop="end_turn")
    path = tmp_path / "sample.jsonl"
    path.write_bytes(_encode([_request(0), message, _request(2), message,
                               _answer(3, 5, response="new", stop="tool_use")]))
    store = InMemoryStorage()
    assert local.capture_local_agents(store, tenant_id="a", claude_root=tmp_path).stored == 1
    [bundle] = store.list_agent_run_bundles("a")
    last = bundle.turns[-1]
    assert last.ended_at is last.total_tokens is None
    assert last.output_tokens == 5 and last.status.value == "unknown"


def test_repeated_terminal_and_unrelated_provider_error(tmp_path):
    path = tmp_path / "sample.jsonl"
    path.write_bytes(_encode([_request(0), _answer(1, 4), _answer(2, 15, stop="tool_use"),
                               _answer(3, 15, stop="tool_use"),
                               _answer(4, 0, response="other", isApiErrorMessage=True)]))
    store = InMemoryStorage()
    assert local.capture_local_agents(store, tenant_id="a", claude_root=tmp_path).stored == 1
    [bundle] = store.list_agent_run_bundles("a")
    assert bundle.turns[0].output_tokens == 15
    assert len(bundle.events) == 2 and bundle.events[-1].status.value == "failed"


@pytest.mark.parametrize("field", ["error", "stop", "input"])
def test_skipped_fragment_cannot_hide_contradictory_evidence(tmp_path, field):
    skipped = _answer(2, 7)
    skipped["message"]["content"] = None
    if field == "error":
        skipped["isApiErrorMessage"] = True
    if field == "stop":
        skipped["message"]["stop_reason"] = "end_turn"
    if field == "input":
        skipped["message"]["usage"]["input_tokens"] = 22
    (tmp_path / "sample.jsonl").write_bytes(_encode([
        _request(0), _answer(1, 4), skipped, _answer(3, 9, stop="end_turn"),
    ]))
    store = InMemoryStorage()
    assert local.capture_local_agents(store, tenant_id="a", claude_root=tmp_path).stored == 1
    [bundle] = store.list_agent_run_bundles("a")
    assert bundle.turns[0].total_tokens is None


def test_duplicate_json_keys_cannot_prove_replay(tmp_path):
    first = _answer(1, 5, stop="tool_use")
    ambiguous = _encode([first]).replace(b'"model":', b'"model": "foreign", "model":')
    (tmp_path / "sample.jsonl").write_bytes(
        _encode([_request(0), first, _request(2)]) + ambiguous)
    parsed = local._parse_claude(tmp_path / "sample.jsonl", home=None)
    assert not parsed.input_peaks


def test_codex_aggregate_text_budget_preserves_prior_revision(tmp_path, monkeypatch):
    path = tmp_path / "source.jsonl"
    path.write_bytes(_encode([_row("session_meta", 0, payload={"id": "s"}),
                              _row("event_msg", 1, payload={"type": "task_started", "turn_id": "a"})]))
    store = InMemoryStorage()
    assert local.capture_local_agents(store, tenant_id="a", codex_root=tmp_path).stored == 1
    before = store.list_agent_run_bundles("a")
    monkeypatch.setattr(local, "_MAX_CODEX_PAYLOAD_BYTES", 4096)
    with path.open("ab") as file:
        for i in range(4):
            file.write(_encode([
                _row("event_msg", 2, payload={"type": "task_started", "turn_id": f"b{i}"}),
                _row("event_msg", 3, payload={"type": "user_message", "message": "x" * 1500}),
            ]))
    result = local.capture_local_agents(store, tenant_id="a", codex_root=tmp_path)
    assert result.skip_reasons == {"history_event_limit": 1}
    assert store.list_agent_run_bundles("a") == before
    assert local.capture_local_agents(
        store, tenant_id="a", codex_root=tmp_path, capture_content=False,
    ).stored == 1


def test_append_cannot_orphan_previously_linked_evidence(tmp_path, store):
    from dataclasses import replace

    from verdict.capture import AgentCaptureService

    path = tmp_path / "sample.jsonl"
    result = _row("user", 2, sessionId="s", uuid="result", message={"content": [
        {"type": "tool_result", "tool_use_id": "c", "content": "value"}]})
    path.write_bytes(_encode([_request(0), _answer(1, 6, stop="tool_use"), result,
                               _request(3), result]))
    assert local.capture_local_agents(store, tenant_id="a", claude_root=tmp_path).stored == 1
    [bundle] = store.list_agent_run_bundles("a")
    # Seed the extra stored event of an older importer via the normal capture contract.
    original = next(e for e in bundle.events if e.event_type.value == "tool_result")
    old_copy = replace(original, event_id="old-result", turn_id=bundle.turns[1].turn_id, sequence=0)
    AgentCaptureService(store).capture(replace(bundle, events=(*bundle.events, old_copy)))
    before = store.list_agent_run_bundles("a")
    with path.open("ab") as file:
        file.write(_encode([_request(4), _answer(5, 9, response="new", stop="end_turn")]))
    result = local.capture_local_agents(store, tenant_id="a", claude_root=tmp_path)
    assert result.skip_reasons == {"local_source_reprojection_required": 1}
    assert store.list_agent_run_bundles("a") == before


def test_generic_producer_cannot_advance_linked_output(tmp_path, store):
    from dataclasses import replace

    from verdict.capture import AgentCaptureService

    (tmp_path / "sample.jsonl").write_bytes(_encode([_request(0), _answer(1, 4)]))
    assert local.capture_local_agents(store, tenant_id="a", claude_root=tmp_path).stored == 1
    [bundle] = store.list_agent_run_bundles("a")
    [trace] = store.list_traces(tenant_id="a")
    [event] = bundle.events
    forged = replace(event, attributes={**event.attributes, "output_tokens": 8,
                                        "finish_reason": "end_turn"})
    with pytest.raises(ValueError):
        AgentCaptureService(store).capture(
            replace(bundle, events=(forged,)),
            traces=[replace(trace, output_tokens=8, finish_reason="end_turn")],
        )
    assert store.list_traces(tenant_id="a")[0].output_tokens == 4


def test_conflicting_terminal_cannot_certify_a_stale_snapshot(tmp_path, store):
    path = tmp_path / "sample.jsonl"
    path.write_bytes(_encode([_request(0), _answer(1, 4), _answer(2, 9, stop="end_turn")]))
    assert local.capture_local_agents(store, tenant_id="a", claude_root=tmp_path).stored == 1
    [before] = store.list_agent_run_bundles("a")
    _, revision = store.get_agent_capture_snapshot("a", before.run.run_id)
    with path.open("ab") as stream:
        stream.write(_encode([_answer(3, 25, stop="end_turn")]))
    capture = local.capture_local_agents(store, tenant_id="a", claude_root=tmp_path)
    assert capture.stored == 0 and capture.skipped == 1
    assert store.get_agent_capture_snapshot("a", before.run.run_id) == (before, revision)
    assert store.list_traces(tenant_id="a")[0].output_tokens == 9
    fresh = InMemoryStorage()
    assert local.capture_local_agents(fresh, tenant_id="a", claude_root=tmp_path).stored == 1
    assert fresh.list_agent_run_bundles("a")[0].turns[0].total_tokens is None


@pytest.mark.parametrize("conflict", [False, True])
def test_uncertified_legacy_output_cannot_advance(tmp_path, store, conflict):
    from verdict.capture import AgentCaptureService

    path = tmp_path / "sample.jsonl"
    path.write_bytes(_encode([_request(0), _answer(1, 4)]))
    seed = InMemoryStorage()
    assert local.capture_local_agents(seed, tenant_id="a", claude_root=tmp_path).stored == 1
    [bundle] = seed.list_agent_run_bundles("a")
    AgentCaptureService(store).capture(bundle, traces=seed.list_traces(tenant_id="a"))
    if conflict:
        path.write_bytes(_encode([_request(0), _answer(1, 4), _answer(2, 3, stop="end_turn")]))
    else:
        path.write_bytes(_encode([_request(0), _answer(1, 10, response="b", stop="end_turn")]))
    result = local.capture_local_agents(store, tenant_id="a", claude_root=tmp_path)
    assert result.skipped == 1
    assert store.list_traces(tenant_id="a")[0].output_tokens == 4


@pytest.mark.parametrize("compressed", [False, True])
def test_bad_codex_kind_cannot_abort_another_file(tmp_path, compressed):
    data = _encode([_row("session_meta", 0, payload={"id": "a"}),
                    _row("event_msg", 1, payload={"type": "task_started", "turn_id": "u"}),
                    _row("response_item", 2, payload={"type": {"invalid": True}})])
    path = tmp_path / ("bad.jsonl.zst" if compressed else "bad.jsonl")
    path.write_bytes(zstandard.ZstdCompressor().compress(data) if compressed else data)
    (tmp_path / "ok.jsonl").write_bytes(_encode([
        _row("session_meta", 0, payload={"id": "b"}),
        _row("event_msg", 1, payload={"type": "task_started", "turn_id": "v"}),
    ]))
    store = InMemoryStorage()
    summary = local.capture_local_agents(store, tenant_id="a", codex_root=tmp_path)
    assert summary.files == 2 and summary.stored == 1
    assert summary.skip_reasons == {"malformed_record": 1}


@pytest.mark.parametrize("ending", [b"", b"\n", b'\n{"type":'])
def test_replayed_source_can_grow_past_a_complete_or_partial_line(tmp_path, ending):
    path = tmp_path / "sample.jsonl"
    first = _answer(1, 4, stop="tool_use")
    prefix = _encode([_request(0), first, _request(2), first]).rstrip(b"\n")
    path.write_bytes(prefix + ending)
    store = InMemoryStorage()
    assert local.capture_local_agents(store, tenant_id="a", claude_root=tmp_path).stored == 1
    path.write_bytes(prefix + b"\n" + _encode([_answer(3, 10, response="b", stop="end_turn")]))
    assert local.capture_local_agents(store, tenant_id="a", claude_root=tmp_path).stored == 1
    [bundle] = store.list_agent_run_bundles("a")
    assert [t.output_tokens for t in bundle.turns] == [4, 10]


def test_new_output_cannot_inherit_an_old_replay_slot(tmp_path, store):
    from dataclasses import replace

    from verdict.capture import AgentCaptureService

    first = _answer(3, 4)
    head = [_request(0), first, _request(2)]
    path = tmp_path / "sample.jsonl"
    # Construct a legacy projection with a second stored observation in the slot.
    path.write_bytes(_encode([*head, {**first, "uuid": "other"}]))
    seed = InMemoryStorage()
    assert local.capture_local_agents(seed, tenant_id="a", claude_root=tmp_path).stored == 1
    [before] = seed.list_agent_run_bundles("a")
    _, revision = seed.get_agent_capture_snapshot("a", before.run.run_id)
    raw = _encode([*head, first])
    path.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    prior = replace(revision, full_bytes=len(raw), complete_prefix_bytes=len(raw),
                    full_sha256=digest, complete_prefix_sha256=digest)
    AgentCaptureService(store)._capture_local_history(
        before, traces=seed.list_traces(tenant_id="a"), source_revision=prior, source_path=path,
    )
    committed = store.get_agent_capture_snapshot("a", before.run.run_id)
    path.write_bytes(raw + _encode([_answer(3, 25, response="other", stop="end_turn")]))
    summary = local.capture_local_agents(store, tenant_id="a", claude_root=tmp_path)
    assert summary.skip_reasons == {"local_source_reprojection_required": 1}
    assert all(t.output_tokens == 4 for t in store.list_traces(tenant_id="a"))
    assert store.get_agent_capture_snapshot("a", before.run.run_id) == committed


@pytest.mark.parametrize("omitted", [True, False])
def test_rescan_uses_current_turn_usage_even_outside_the_event_window(tmp_path, store, omitted):
    def results(i, count):
        return {**_request(i), "message": {"content": [
            {"type": "tool_result", "tool_use_id": f"{i}-{j}", "content": "ok"}
            for j in range(count)
        ]}}

    rows = [_request(0)]
    if omitted:
        rows.append(results(1, 1500))
    rows.extend([_answer(2, 1), _answer(3, 3, stop="end_turn")])
    if omitted:
        # Put the response outside both the timeline and the recent window.
        rows.append(results(4, 55))
        rows.extend([{"type": "progress"}] * 5000)
        extra = _answer(5, 7, stop="end_turn")
    else:
        extra = _answer(5, 7, response="next", stop="end_turn")
        del extra["message"]["usage"]["output_tokens"]
    path = tmp_path / "sample.jsonl"
    path.write_bytes(_encode(rows))
    assert local.capture_local_agents(store, tenant_id="a", claude_root=tmp_path).stored == 1
    [bundle] = store.list_agent_run_bundles("a")
    assert bundle.turns[0].total_tokens == 16
    if omitted:
        assert not store.list_traces(tenant_id="a")
    path.write_bytes(_encode([*rows, extra]))
    for target in (store, InMemoryStorage()):
        result = local.capture_local_agents(target, tenant_id="a", claude_root=tmp_path)
        assert result.stored == 1
        [current] = target.list_agent_run_bundles("a")
        [turn] = current.turns
        assert turn.total_tokens is None
        assert turn.input_tokens == (None if omitted else 14)
        assert turn.output_tokens == (None if omitted else 3)
        assert turn.token_usage_basis == (None if omitted else "claude_provider_response_sum")


@pytest.mark.parametrize("legacy", [False, True])
def test_conflicting_event_on_an_already_unavailable_turn(tmp_path, store, legacy):
    from verdict.capture import AgentCaptureService

    path = tmp_path / "sample.jsonl"
    rows = [_request(0), _answer(1, 4), _answer(2, 3), _answer(3, 5, response="b")]
    path.write_bytes(_encode(rows))
    seed = InMemoryStorage() if legacy else store
    assert local.capture_local_agents(seed, tenant_id="a", claude_root=tmp_path).stored == 1
    if legacy:
        AgentCaptureService(store).capture(
            seed.list_agent_run_bundles("a")[0], traces=seed.list_traces(tenant_id="a"),
        )
    [bundle] = store.list_agent_run_bundles("a")
    assert bundle.turns[0].token_usage_basis is None
    assert bundle.events[-1].attributes["output_tokens"] == 5
    before = store.get_agent_capture_snapshot("a", bundle.run.run_id)
    path.write_bytes(_encode([*rows, _answer(4, 2, response="b", stop="end_turn")]))
    result = local.capture_local_agents(store, tenant_id="a", claude_root=tmp_path)
    assert result.skip_reasons == {"local_source_conflict": 1}
    assert store.get_agent_capture_snapshot("a", bundle.run.run_id) == before


@pytest.mark.parametrize("bad_total", [9, -1, True])
def test_codex_rescan_replaces_all_usage_from_the_verified_turn(tmp_path, store, bad_total):
    def counts(i, value):
        return _row("event_msg", i, payload={"type": "token_count", "info": {
            "last_token_usage": {"total_tokens": 10, "input_tokens": 7, "output_tokens": 3},
            "total_token_usage": {"total_tokens": value, "input_tokens": 7, "output_tokens": 3},
        }})

    rows = [_row("session_meta", 0, payload={"id": "sample"}),
            _row("event_msg", 1, payload={"type": "task_started", "turn_id": "first"}),
            counts(2, 10)]
    path = tmp_path / "sample.jsonl"
    path.write_bytes(_encode(rows))
    assert local.capture_local_agents(store, tenant_id="a", codex_root=tmp_path).stored == 1
    [initial] = store.list_agent_run_bundles("a")
    assert initial.turns[0].total_tokens == 10
    path.write_bytes(_encode([*rows, counts(3, bad_total)]))
    for target in (store, store, InMemoryStorage()):
        assert local.capture_local_agents(target, tenant_id="a", codex_root=tmp_path).stored == 1
        [bundle] = target.list_agent_run_bundles("a")
        [turn] = bundle.turns
        assert turn.turn_id == initial.turns[0].turn_id
        assert (turn.total_tokens, turn.input_tokens, turn.output_tokens,
                turn.token_usage_basis) == (None, None, None, None)
        assert not target.list_agent_run_bundles("other")


@pytest.mark.parametrize("archive", [False, True])
def test_rescan_replaces_partial_counts_and_recovers_in_run_detail(tmp_path, archive):
    def snapshot(i, **usage):
        return _row("event_msg", i, payload={"type": "token_count", "info": {
            "last_token_usage": usage, "total_token_usage": usage,
        }})

    path = tmp_path / "source.jsonl"
    rows = [_row("session_meta", 0, payload={"id": "sample"}),
            _row("event_msg", 1, payload={"type": "task_started", "turn_id": "first"})]
    db = str(tmp_path / "capture.db")
    for i, (inputs, total) in enumerate([(9, 12), (14, None), (20, 23)], start=2):
        fields = {"input_tokens": inputs, "output_tokens": 3}
        if total is not None:
            fields["total_tokens"] = total
        rows.append(snapshot(i, **fields))
        if archive and i == 3:
            path.unlink()
            path = path.with_suffix(".jsonl.zst")
            path.write_bytes(zstandard.ZstdCompressor().compress(_encode(rows)))
        elif archive and i == 4:
            with path.open("ab") as handle:
                handle.write(zstandard.ZstdCompressor().compress(_encode(rows[-1:])))
        else:
            path.write_bytes(_encode(rows))
        with ExitStack() as stack:
            store = SQLiteStorage(db)
            stack.callback(store.close)
            assert local.capture_local_agents(store, tenant_id="a", codex_root=tmp_path).stored == 1
            [bundle] = store.list_agent_run_bundles("a")
        detail = build_agent_run_detail(db, tenant="a", run_id=bundle.run.run_id)
        usage = detail["turns"][0]["tokenUsage"]
        assert (usage["inputTokens"], usage["outputTokens"], usage["totalTokens"]) == (
            inputs, 3, total,
        )


def test_incremental_producer_has_no_local_snapshot_authority(tmp_path, store):
    from dataclasses import replace

    from verdict.capture import AgentCaptureService

    (tmp_path / "sample.jsonl").write_bytes(_encode([_request(0), _answer(1, 4, stop="end_turn")]))
    seed = InMemoryStorage()
    assert local.capture_local_agents(seed, tenant_id="a", claude_root=tmp_path).stored == 1
    [bundle] = seed.list_agent_run_bundles("a")
    [turn] = bundle.turns
    service = AgentCaptureService(store)
    traces = seed.list_traces(tenant_id="a")
    service.capture(bundle, traces=traces)
    service.capture(replace(bundle, turns=(replace(turn, total_tokens=None),)), traces=traces)
    [saved] = store.list_agent_run_bundles("a")
    assert saved.turns[0].total_tokens == 17
    with pytest.raises(ValueError, match="cannot decrease"):
        service.capture(replace(bundle, turns=(replace(turn, total_tokens=16),)), traces=traces)


def test_pre_checkpoint_codex_import_advances_rolling_progress(tmp_path, store):
    from verdict.capture import AgentCaptureService

    rows = [_row("session_meta", 0, payload={"id": "sample"}),
            _row("event_msg", 1, payload={"type": "task_started", "turn_id": "first"})]
    rows.extend(_row("response_item", i, payload={
        "type": "message", "role": "assistant", "phase": "commentary",
        "content": [{"type": "output_text", "text": f"Update {i}"}],
    }) for i in range(2, 15))
    path = tmp_path / "sample.jsonl"
    path.write_bytes(_encode(rows[:-1]))
    seed = InMemoryStorage()
    assert local.capture_local_agents(seed, tenant_id="a", codex_root=tmp_path).stored == 1
    [before] = seed.list_agent_run_bundles("a")
    AgentCaptureService(store).capture(before)
    path.write_bytes(_encode(rows))
    assert local.capture_local_agents(store, tenant_id="a", codex_root=tmp_path).stored == 1
    [after] = store.list_agent_run_bundles("a")
    assert "Update 14" in after.turns[0].progress_redacted
