"""Scoped run and tool evaluation via real SQLite/API with a mocked provider."""

import asyncio
import builtins
import contextlib
import hashlib
import multiprocessing
import os
import queue
import time
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import httpx
import pytest
import verdict.dashboard.scoped_evaluation as scoped_evaluation
from verdict.dashboard.app import build_agent_session_bundle, build_agent_turn_analysis, create_app
from verdict.dashboard.control_plane import ControlStore
from verdict.dashboard.evaluator_lab import _IdentityOnlyProvider
from verdict.dashboard.recommendations import run_recommendations
from verdict.dashboard.scoped_evaluation import (
    cancel_scheduled_once,
    execute_scoped,
    preview_scoped,
    run_scheduled_once,
    schedule_scoped_once,
)
from verdict.evidence import (
    AgentEvent,
    AgentEventType,
    AgentRun,
    AgentRunBundle,
    AgentTurn,
    EvidenceState,
    ExecutionStatus,
    PrivacyClassification,
    SourceSession,
    event_order_key,
)
from verdict.storage import SQLiteStorage
from verdict_eval.providers import CompletionResponse


def _config(scope="run"):
    return {"scope": scope, "runId": "run-a", "provider": "anthropic",
            "model": "claude-haiku-4-5", "maxOutputTokens": 256,
            "maxEstimatedUsd": 1,
            "rubric": {"name": "task_review", "version": "1", "dimensions": [
                {"name": "completion", "description": "Did the recorded work meet the stated task?"},
            ]}, **({"eventId": "call"} if scope == "tool_action" else {})}


def _bundle(tenant="local"):
    now = datetime(2026, 10, 11, tzinfo=timezone.utc)
    turn = AgentTurn("turn-a", "run-a", 0, now, ExecutionStatus.COMPLETED, now,
                     "Read the requested file", "I read the file.",
                     EvidenceState.PRESENT, EvidenceState.PRESENT)
    def event(event_id, sequence, kind, attributes, status=ExecutionStatus.COMPLETED,
              privacy=PrivacyClassification.REDACTED):
        return AgentEvent(event_id, "turn-a", sequence, now, kind, status,
                          "synthetic", attributes, privacy)
    return AgentRunBundle(
        SourceSession(f"source-{tenant}", tenant, "synthetic-agent", "a" * 64, now, now),
        AgentRun("run-a", f"source-{tenant}", tenant, now, ExecutionStatus.COMPLETED, now),
        (turn,), (
            event("contract", 0, AgentEventType.INSTRUCTION,
                  {"name": "tool_contract", "text": "read_file(path) reads one file"}),
            event("call", 1, AgentEventType.TOOL_CALL,
                  {"tool_name": "read_file", "call_id": "call-1",
                   "arguments": {"path": "requested.txt"}}),
            event("result", 2, AgentEventType.TOOL_RESULT,
                  {"tool_name": "read_file", "call_id": "call-1", "result": "contents",
                   "is_error": False}),
        ),
    )


def test_scoped_run_preview_omits_internal_check_identity(tmp_path):
    storage = SQLiteStorage(str(tmp_path / "check-identity-scoped.db"))
    bundle = _bundle()
    digest = hashlib.sha256(b"synthetic-check").hexdigest()
    event = AgentEvent("test-check", "turn-a", 3, bundle.events[-1].occurred_at,
                       AgentEventType.TEST_RESULT, ExecutionStatus.FAILED,
                       "synthetic", {"failed": 1, "check_id_hash": digest})
    storage.replace_agent_run_bundle(replace(bundle, events=(*bundle.events, event)))
    preview = preview_scoped(storage, tenant="local", config=_config())
    assert preview["plannedCalls"] == 1
    assert digest not in str(preview["evidencePreview"])
    assert "check_id_hash" not in str(preview["evidencePreview"])
    storage.close()


class MockProvider:
    name = "anthropic"
    base_url = "https://api.anthropic.com"

    def __init__(self, citation="[event:call]"):
        self.supports_temperature = _IdentityOnlyProvider("anthropic").supports_temperature
        self.calls = 0
        self.citation = citation

    def complete(self, request):
        self.calls += 1
        return CompletionResponse(text=(
            '{"completion":{"reasoning":"' + self.citation +
            ' shows the selected action","verdict":"PASS"}}'
        ), input_tokens=10, output_tokens=10)


def test_direct_scoped_judge_requires_a_current_static_price_ceiling_before_egress(tmp_path):
    path = tmp_path / "direct-budget.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle())
    config = _config()
    preview = preview_scoped(storage, tenant="local", config=config)
    bound = preview["scheduledUpperStaticListPriceUsd"]
    assert bound > 0
    approved = {**config, "planFingerprint": preview["planFingerprint"]}
    approved.pop("maxEstimatedUsd")
    provider = MockProvider()
    for cap in (None, 0, -1, True, "1", bound / 2, 101, float("nan"), float("inf"),
                10**400, -(10**400)):
        candidate = {**approved}
        if cap is not None:
            candidate["maxEstimatedUsd"] = cap
        with pytest.raises(ValueError, match="estimated-spend"):
            execute_scoped(storage, storage_url=url, tenant="local", config=candidate,
                           confirm_external_egress=True, provider=provider)
    assert provider.calls == 0
    unknown = {**config, "model": "unpriced-synthetic-model"}
    unknown_preview = preview_scoped(storage, tenant="local", config=unknown)
    assert unknown_preview["upperStaticListPriceUsd"] is None
    with pytest.raises(ValueError, match="estimated-spend"):
        execute_scoped(storage, storage_url=url, tenant="local",
                       config={**unknown, "planFingerprint": unknown_preview["planFingerprint"],
                               "maxEstimatedUsd": 1},
                       confirm_external_egress=True, provider=provider)
    assert provider.calls == 0
    result = execute_scoped(storage, storage_url=url, tenant="local",
                            config={**approved, "maxEstimatedUsd": bound},
                            confirm_external_egress=True, provider=provider)
    assert result["status"] == "completed"
    assert provider.calls == 1
    assert execute_scoped(storage, storage_url=url, tenant="local", config=approved,
                          confirm_external_egress=True, provider=provider) == result
    assert provider.calls == 1
    storage.close()


def test_custom_endpoint_has_no_scoped_list_price_or_approved_egress(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://synthetic-judge.example/v1")
    path = tmp_path / "custom-price.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle())
    config = _config()
    preview = preview_scoped(storage, tenant="local", config=config)
    assert preview["plannedCalls"] == 1
    assert preview["upperStaticListPriceUsd"] is None
    assert preview["scheduledUpperStaticListPriceUsd"] is None
    provider = MockProvider()
    with pytest.raises(ValueError, match="estimated-spend"):
        execute_scoped(storage, storage_url=url, tenant="local",
                       config={**config, "planFingerprint": preview["planFingerprint"],
                               "maxEstimatedUsd": 100},
                       confirm_external_egress=True, provider=provider)
    with pytest.raises(ValueError, match="estimated-spend"):
        schedule_scoped_once(storage, storage_url=url, tenant="local",
                             config={**config, "planFingerprint": preview["planFingerprint"]},
                             max_estimated_usd=100, confirm_persistent_egress=True)
    assert provider.calls == 0
    monkeypatch.delenv("ANTHROPIC_BASE_URL")
    derivative = preview_scoped(storage, tenant="local",
                                config={**config, "model": "custom-claude-haiku-4-5-private"})
    assert derivative["upperStaticListPriceUsd"] is None
    with pytest.raises(ValueError, match="estimated-spend"):
        execute_scoped(storage, storage_url=url, tenant="local",
                       config={**config, "model": "custom-claude-haiku-4-5-private",
                               "planFingerprint": derivative["planFingerprint"],
                               "maxEstimatedUsd": 100},
                       confirm_external_egress=True, provider=provider)
    assert provider.calls == 0
    storage.close()


def test_direct_scoped_api_rejects_over_budget_before_provider_call(tmp_path, monkeypatch):
    path = tmp_path / "direct-budget-api.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle())
    storage.close()
    provider = MockProvider()
    monkeypatch.setattr(scoped_evaluation, "_provider", lambda _name: provider)
    app = create_app(storage=url, tenant_id="local")

    async def request():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            token = (await client.get("/api/setup/token")).json()["setupToken"]
            headers = {"X-Verdict-Setup": token}
            preview_response = await client.post("/api/scoped/preview", json=_config(), headers=headers)
            assert preview_response.status_code == 200
            preview = preview_response.json()
            bound = preview["upperStaticListPriceUsd"]
            approved = {**_config(), "planFingerprint": preview["planFingerprint"],
                        "confirmExternalEgress": True}
            denied = await client.post("/api/scoped/run", json={**approved,
                "maxEstimatedUsd": bound / 2}, headers=headers)
            assert denied.status_code == 400
            assert provider.calls == 0
            accepted = await client.post("/api/scoped/run", json={**approved,
                "maxEstimatedUsd": bound}, headers=headers)
            assert accepted.status_code == 200
            assert accepted.json()["status"] == "completed"
            assert provider.calls == 1

    asyncio.run(request())


def test_scoped_routes_report_missing_optional_eval_package_without_egress(tmp_path, monkeypatch):
    path = tmp_path / "missing-eval.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle())
    storage.close()
    app = create_app(storage=url, tenant_id="local")
    real_import = builtins.__import__

    def without_eval(name, *args, **kwargs):
        if name == "verdict_eval" or name.startswith("verdict_eval."):
            raise ModuleNotFoundError("No module named 'verdict_eval'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_eval)

    async def requests():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            token = (await client.get("/api/setup/token")).json()["setupToken"]
            headers = {"X-Verdict-Setup": token}
            config = _config()
            return [await client.post(path, json={**config, **extra}, headers=headers)
                    for path, extra in (
                        ("/api/scoped/preview", {}),
                        ("/api/scoped/run", {"planFingerprint": "unavailable", "confirmExternalEgress": True}),
                        ("/api/scoped/schedule", {"planFingerprint": "unavailable",
                                                  "maxEstimatedUsd": 0.05,
                                                  "confirmPersistentExternalEgress": True}),
                    )]

    responses = asyncio.run(requests())
    assert [response.status_code for response in responses] == [503, 503, 503]
    assert all(response.json() == {"error": "optional evaluation package unavailable"}
               for response in responses)
    assert not ControlStore(url).list_current("local")


def _sqlite_scoped_worker(path, approved, start, calls, outcomes):
    child_storage = SQLiteStorage(str(path))

    class SlowProvider(MockProvider):
        def complete(self, request):
            calls.put("called")
            time.sleep(0.4)
            return super().complete(request)

    start.wait()
    try:
        result = execute_scoped(
            child_storage, storage_url=f"sqlite:///{path}", tenant="local", config=approved,
            confirm_external_egress=True, provider=SlowProvider(),
        )
        outcomes.put(("ok", result["resultId"]))
    except Exception as exc:
        outcomes.put(("error", type(exc).__name__))
    finally:
        child_storage.close()


def _waiting_scheduled_worker(url, signal, calls, outcomes):
    original_guard = scoped_evaluation._cross_process_scoped_guard

    @contextlib.contextmanager
    def signalled_guard(storage_url):
        signal.put("waiting")
        with original_guard(storage_url):
            yield

    class CountingProvider(MockProvider):
        def complete(self, request):
            calls.put("called")
            return super().complete(request)

    scoped_evaluation._cross_process_scoped_guard = signalled_guard
    try:
        outcomes.put(run_scheduled_once(url, tenant="local", provider=CountingProvider()))
    except Exception as exc:
        outcomes.put({"status": "error", "error": type(exc).__name__})


@pytest.mark.skipif(os.name != "posix", reason="SQLite cross-process lock requires POSIX")
@pytest.mark.parametrize("while_waiting", ["cancel", "change_evidence", "terminate"])
def test_scheduled_approval_stays_pending_while_scoped_lock_is_held(
    tmp_path, while_waiting,
):
    path = tmp_path / "scheduled-wait.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle())
    config = _config()
    preview = preview_scoped(storage, tenant="local", config=config)
    queued = schedule_scoped_once(
        storage, storage_url=url, tenant="local",
        config={**config, "planFingerprint": preview["planFingerprint"]},
        max_estimated_usd=1, confirm_persistent_egress=True,
    )
    storage.close()
    context = multiprocessing.get_context("spawn")
    signal = context.Queue()
    calls = context.Queue()
    outcomes = context.Queue()
    process = context.Process(target=_waiting_scheduled_worker,
                              args=(url, signal, calls, outcomes))
    with scoped_evaluation._cross_process_scoped_guard(url):
        process.start()
        assert signal.get(timeout=10) == "waiting"
        current = ControlStore(url).history("local", "scheduled_evaluation", queued["jobId"])[0]
        assert current["state"] == "pending"
        if while_waiting == "cancel":
            cancel_scheduled_once(url, tenant="local", job_id=queued["jobId"],
                                  expected_revision=queued["revision"])
        elif while_waiting == "change_evidence":
            changed = _bundle()
            changed_turn = replace(changed.turns[0],
                                   final_response_redacted="I read the file. Additional detail.")
            writable = SQLiteStorage(str(path))
            writable.replace_agent_run_bundle(replace(changed, turns=(changed_turn,)))
            writable.close()
        else:
            process.terminate()
            process.join(timeout=10)
            assert process.exitcode is not None
    if while_waiting != "terminate":
        process.join(timeout=10)
        assert process.exitcode == 0
        outcome = outcomes.get(timeout=1)
        assert outcome["status"] == ("approval_changed" if while_waiting == "cancel" else "cancelled")
    final = ControlStore(url).history("local", "scheduled_evaluation", queued["jobId"])[0]
    assert final["state"] == ("pending" if while_waiting == "terminate" else "cancelled")
    with pytest.raises(queue.Empty):
        calls.get_nowait()


@pytest.mark.skipif(os.name != "posix", reason="SQLite cross-process lock requires POSIX")
def test_identical_scoped_evaluations_across_processes_make_one_provider_call(tmp_path):
    path = tmp_path / "concurrent-scoped.db"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle())
    config = _config()
    preview = preview_scoped(storage, tenant="local", config=config)
    approved = {**config, "planFingerprint": preview["planFingerprint"]}
    storage.close()
    context = multiprocessing.get_context("spawn")
    start = context.Event()
    calls = context.Queue()
    outcomes = context.Queue()

    processes = [context.Process(target=_sqlite_scoped_worker,
                                 args=(path, approved, start, calls, outcomes))
                 for _ in range(2)]
    for process in processes:
        process.start()
    start.set()
    for process in processes:
        process.join(timeout=10)
        assert process.exitcode == 0
    results = [outcomes.get(timeout=1) for _ in processes]
    assert results[0][0] == results[1][0] == "ok"
    assert results[0][1] == results[1][1]
    assert calls.get(timeout=1) == "called"
    with pytest.raises(queue.Empty):
        calls.get_nowait()


def test_ready_scheduled_approval_is_not_blocked_by_missing_key(tmp_path, monkeypatch):
    path = tmp_path / "mixed-provider-approvals.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle())
    rubric = _config()["rubric"]
    configs = [
        {**_config(), "provider": "anthropic"},
        {**_config(), "provider": "openai", "model": "gpt-4o-mini"},
    ]
    ids = iter(("0" * 32, "f" * 32))
    monkeypatch.setattr(scoped_evaluation.secrets, "token_hex", lambda size: next(ids))
    for config in configs:
        preview = preview_scoped(storage, tenant="local", config=config)
        schedule_scoped_once(
            storage, storage_url=url, tenant="local",
            config={**config, "rubric": rubric, "planFingerprint": preview["planFingerprint"]},
            max_estimated_usd=1, confirm_persistent_egress=True,
        )

    class OpenAIProvider:
        name = "openai"
        base_url = "https://api.openai.com/v1"
        supports_temperature = _IdentityOnlyProvider("openai").supports_temperature
        calls = 0

        def __init__(self, **kwargs):
            pass

        def complete(self, request):
            self.calls += 1
            return CompletionResponse(text=(
                '{"completion":{"reasoning":"[turn:turn-a] shows completion",'
                '"verdict":"PASS"}}'
            ), input_tokens=10, output_tokens=10)

    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-test-key")
    monkeypatch.setattr("verdict_eval.providers.OpenAIAdapter", OpenAIProvider)
    ready = run_scheduled_once(url, tenant="local")
    assert ready["jobId"] == "f" * 32
    assert ready["status"] == "completed"
    waiting = run_scheduled_once(url, tenant="local")
    assert waiting["jobId"] == "0" * 32
    assert waiting["status"] == "waiting_provider"
    storage.close()


def test_scoped_run_reports_unsupported_sqlite_lock_platform(tmp_path, monkeypatch):
    path = tmp_path / "platform.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle("__verdict_local__"))
    preview = preview_scoped(storage, tenant="__verdict_local__", config=_config())
    storage.close()

    @contextlib.contextmanager
    def unsupported(_storage_url):
        raise scoped_evaluation.UnsupportedScopedPlatform(
            "SQLite scoped evaluation locking requires POSIX; use PostgreSQL"
        )
        yield

    monkeypatch.setattr(scoped_evaluation, "_cross_process_scoped_guard", unsupported)

    async def request():
        transport = httpx.ASGITransport(app=create_app(storage=url))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            token = (await client.get("/api/setup/token")).json()["setupToken"]
            return await client.post(
                "/api/scoped/run", headers={"X-Verdict-Setup": token},
                json={**_config(), "planFingerprint": preview["planFingerprint"],
                      "confirmExternalEgress": True},
            )

    response = asyncio.run(request())
    assert response.status_code == 501
    assert "requires POSIX" in response.json()["error"]


def test_event_order_key_matches_typed_and_session_projection_with_ties(tmp_path):
    bundle = _bundle()
    first = replace(bundle.events[0], event_id="first", producer_id="one",
                    producer_sequence=1, event_type=AgentEventType.TEST_RESULT,
                    status=ExecutionStatus.FAILED, attributes={"failed": 1})
    second = replace(bundle.events[1], event_id="second", producer_id="one",
                     producer_sequence=0, event_type=AgentEventType.TEST_RESULT,
                     status=ExecutionStatus.FAILED, attributes={"failed": 1})
    ordered = [item.event_id for item in sorted((first, second), key=event_order_key)]
    assert ordered == ["second", "first"]
    projected = [
        {"eventId": item.event_id, "occurredAt": item.occurred_at.isoformat(),
         "runId": item.turn_id, "producerId": item.producer_id,
         "producerSequence": item.producer_sequence, "sequence": item.sequence}
        for item in (first, second)
    ]
    assert [item["eventId"] for item in sorted(projected, key=event_order_key)] == ordered
    ordered_bundle = replace(bundle, events=(first, second))
    assert run_recommendations(ordered_bundle)[0]["evidenceEventIds"] == ["first"]
    path = tmp_path / "ordered.db"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(ordered_bundle)
    url = f"sqlite:///{path}"
    preview = preview_scoped(storage, tenant="local", config=_config())
    transcript = preview["evidencePreview"]["response"]
    assert transcript.index("[event:second]") < transcript.index("[event:first]")
    session = build_agent_session_bundle(
        url, tenant="local", source_kind="synthetic-agent", session_id="source-local",
    )
    assert [item["eventId"] for item in session["events"]] == ordered
    turn = build_agent_turn_analysis(url, tenant="local", run_id="run-a", turn_id="turn-a")
    assert [item["eventId"] for item in turn["reviewSignals"]] == ordered
    storage.close()


@pytest.mark.parametrize("variant", ["missing_arguments", "blank_contract", "duplicate_call", "redacted_arguments"])
def test_tool_action_withholds_judging_when_captured_evidence_is_incomplete(tmp_path, variant):
    bundle = _bundle()
    contract, call, result = bundle.events
    if variant == "missing_arguments":
        call = replace(call, attributes={"tool_name": "read_file", "call_id": "call-1"})
    elif variant == "blank_contract":
        contract = replace(contract, attributes={"name": "tool_contract", "text": "  "})
    elif variant == "duplicate_call":
        duplicate = replace(call, event_id="duplicate-call", sequence=2)
        result = replace(result, sequence=3)
        bundle = replace(bundle, events=(contract, call, duplicate, result))
    elif variant == "redacted_arguments":
        call = replace(call, attributes={**call.attributes, "arguments": {"path": "<REDACTED>"}})
    if variant != "duplicate_call":
        bundle = replace(bundle, events=(contract, call, result))
    path = tmp_path / f"{variant}.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(bundle)
    config = _config("tool_action")
    preview = preview_scoped(storage, tenant="local", config=config)
    assert preview["coverage"] == "partial"
    assert preview["plannedCalls"] == 0
    provider = MockProvider()
    with pytest.raises(ValueError):
        execute_scoped(storage, storage_url=url, tenant="local",
                       config={**config, "planFingerprint": preview["planFingerprint"]},
                       confirm_external_egress=True, provider=provider)
    assert provider.calls == 0
    assert not [row for row in ControlStore(url).list_current("local")
                if row["kind"] == "scoped_evaluation"]
    storage.close()


def test_explicit_empty_tool_arguments_remain_eligible(tmp_path):
    bundle = _bundle()
    call = replace(bundle.events[1], attributes={**bundle.events[1].attributes, "arguments": {}})
    path = tmp_path / "empty-arguments.db"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(replace(bundle, events=(bundle.events[0], call, bundle.events[2])))
    preview = preview_scoped(storage, tenant="local", config=_config("tool_action"))
    assert preview["coverage"] == "complete"
    assert preview["plannedCalls"] == 1
    storage.close()


def test_prior_turn_capture_limit_blocks_later_tool_action_judge(tmp_path):
    path = tmp_path / "limited-tool-action.db"
    storage = SQLiteStorage(str(path))
    bundle = _bundle()
    earlier = replace(bundle.turns[0], turn_id="earlier", sequence=0)
    later = replace(bundle.turns[0], sequence=1)
    marker = AgentEvent(
        "limit", "earlier", 0, earlier.started_at, AgentEventType.CONTEXT,
        ExecutionStatus.UNKNOWN, "verdict:capture_limit",
        {"name": "source_events_omitted"}, PrivacyClassification.METADATA,
    )
    storage.replace_agent_run_bundle(replace(
        bundle, turns=(earlier, later), events=(marker, *bundle.events),
    ))
    config = _config("tool_action")
    preview = preview_scoped(storage, tenant="local", config=config)
    assert preview["plannedCalls"] == 0
    assert preview["unavailableReason"] == "source_capture_partial"
    assert preview["evidencePreview"]["query"] == ""
    assert preview["evidencePreview"]["response"] == ""
    provider = MockProvider()
    with pytest.raises(ValueError):
        execute_scoped(
            storage, storage_url=f"sqlite:///{path}", tenant="local",
            config={**config, "planFingerprint": preview["planFingerprint"]},
            confirm_external_egress=True, provider=provider,
        )
    assert provider.calls == 0
    storage.close()


def test_capture_limit_after_action_does_not_suppress_earlier_complete_action(tmp_path):
    path = tmp_path / "later-limit.db"
    storage = SQLiteStorage(str(path))
    bundle = _bundle()
    later = replace(bundle.turns[0], turn_id="later", sequence=1)
    marker = AgentEvent(
        "limit", "later", 0, bundle.turns[0].started_at,
        AgentEventType.CONTEXT, ExecutionStatus.UNKNOWN,
        "verdict:capture_limit", {"name": "source_events_omitted"},
        PrivacyClassification.METADATA,
    )
    storage.replace_agent_run_bundle(replace(
        bundle, turns=(bundle.turns[0], later), events=(*bundle.events, marker),
    ))
    preview = preview_scoped(storage, tenant="local", config=_config("tool_action"))
    assert preview["plannedCalls"] == 1
    storage.close()


def test_tool_action_requires_prior_contract_and_exposes_wrong_arguments(tmp_path):
    path = tmp_path / "tool-context.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    bundle = _bundle()
    wrong = replace(bundle.events[1], attributes={
        "tool_name": "read_file", "call_id": "call-1", "arguments": {"path": "wrong.txt"},
    })
    storage.replace_agent_run_bundle(replace(bundle, events=(bundle.events[0], wrong, bundle.events[2])))
    config = _config("tool_action")
    preview = preview_scoped(storage, tenant="local", config=config)
    assert "wrong.txt" in preview["evidencePreview"]["response"]
    assert "requested.txt" not in preview["evidencePreview"]["response"]
    assert preview["plannedCalls"] == 1

    class RejectingProvider(MockProvider):
        def complete(self, request):
            self.calls += 1
            return CompletionResponse(text=(
                '{"completion":{"reasoning":"[event:call] used the wrong path",'
                '"verdict":"FAIL"}}'
            ))

    provider = RejectingProvider()
    try:
        execute_scoped(storage, storage_url=url, tenant="local",
                       config={**config, "planFingerprint": preview["planFingerprint"]},
                       confirm_external_egress=False, provider=provider)
    except ValueError as exc:
        assert "not confirmed" in str(exc)
    else:
        raise AssertionError("egress denial was ignored")
    assert provider.calls == 0
    result = execute_scoped(storage, storage_url=url, tenant="local",
                            config={**config, "planFingerprint": preview["planFingerprint"]},
                            confirm_external_egress=True, provider=provider)
    assert provider.calls == 1
    assert result["dimensions"][0]["verdict"] == "fail"
    storage.close()

    later = replace(bundle.events[0], sequence=2, event_id="late-contract")
    late_bundle = replace(bundle, events=(replace(wrong, sequence=0),
                                          replace(bundle.events[2], sequence=1), later))
    path2 = tmp_path / "late.db"
    second = SQLiteStorage(str(path2))
    second.replace_agent_run_bundle(late_bundle)
    late_preview = preview_scoped(second, tenant="local", config=config)
    assert late_preview["plannedCalls"] == 0
    assert late_preview["unavailableReason"] == "tool_contract_or_task_unavailable"
    second.close()


def test_large_and_partial_runs_are_not_sent_to_judge(tmp_path):
    path = tmp_path / "partial.db"
    storage = SQLiteStorage(str(path))
    bundle = _bundle()
    storage.replace_agent_run_bundle(replace(bundle, turns=(replace(
        bundle.turns[0], response_truncated=True,
    ),)))
    preview = preview_scoped(storage, tenant="local", config=_config())
    assert preview["plannedCalls"] == 0
    assert preview["unavailableReason"] == "turn_content_partial"
    storage.close()

    large_path = tmp_path / "large.db"
    large = SQLiteStorage(str(large_path))
    large.replace_agent_run_bundle(replace(bundle, turns=(replace(
        bundle.turns[0], final_response_redacted="x" * 9_000,
    ),)))
    too_large = preview_scoped(large, tenant="local", config=_config())
    assert too_large["plannedCalls"] == 0
    assert too_large["unavailableReason"] == "evidence_limit"
    large.close()

    session_path = tmp_path / "large-session.db"
    session_storage = SQLiteStorage(str(session_path))
    many = tuple(replace(bundle.turns[0], turn_id=f"turn-{index}", sequence=index)
                 for index in range(21))
    session_storage.replace_agent_run_bundle(replace(
        bundle, run=replace(bundle.run, session_id="large-session"),
        turns=many, events=(),
    ))
    session_config = {**_config(), "scope": "session", "sessionId": "large-session",
                      "sourceKind": "synthetic-agent"}
    session_config.pop("runId")
    preview = preview_scoped(session_storage, tenant="local", config=session_config,
                             storage_url=f"sqlite:///{session_path}")
    assert preview["plannedCalls"] == 0
    assert preview["unavailableReason"] == "turn_limit"
    session_storage.close()


@pytest.mark.parametrize("scope", ["run", "session"])
def test_oversized_scope_returns_original_limit_before_redaction(tmp_path, monkeypatch, scope):
    path = tmp_path / f"oversized-{scope}.db"
    storage = SQLiteStorage(str(path))
    bundle = _bundle()
    turns = tuple(replace(bundle.turns[0], turn_id=f"turn-{index}", sequence=index)
                  for index in range(21))
    events = tuple(replace(bundle.events[0], event_id=f"event-{index}",
                           turn_id="turn-0", sequence=index)
                   for index in range(81))
    storage.replace_agent_run_bundle(replace(bundle, turns=turns, events=events))

    def forbidden_redaction(*_args, **_kwargs):
        raise AssertionError("oversized evidence reached scoped redaction")

    monkeypatch.setattr(scoped_evaluation, "redact_structure", forbidden_redaction)
    config = _config()
    if scope == "session":
        config = {**config, "scope": "session", "sessionId": "source-local",
                  "sourceKind": "synthetic-agent"}
        config.pop("runId")
    preview = preview_scoped(storage, tenant="local", config=config,
                             storage_url=f"sqlite:///{path}")
    assert preview["plannedCalls"] == 0
    assert preview["unavailableReason"] == ("evidence_limit" if scope == "run" else "turn_limit")
    assert preview["evidencePreview"]["query"] == ""
    assert preview["evidencePreview"]["response"] == ""
    assert len(preview["evidencePreview"]["evidenceReferences"]) <= 100
    storage.close()


def test_scoped_run_and_tool_previews_bind_ordered_evidence_and_store_results(tmp_path):
    path = tmp_path / "scoped.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle())
    for scope in ("run", "tool_action"):
        config = _config(scope)
        preview = preview_scoped(storage, tenant="local", config=config)
        assert preview["plannedCalls"] == 1
        assert "requested.txt" in preview["evidencePreview"]["response"]
        if scope == "run":
            transcript = preview["evidencePreview"]["response"]
            assert transcript.index("[event:contract]") < transcript.index("I read the file.")
        assert preview["evidencePreview"]["coverage"] == "complete"
        provider = MockProvider()
        result = execute_scoped(storage, storage_url=url, tenant="local",
                                config={**config, "planFingerprint": preview["planFingerprint"]},
                                confirm_external_egress=True, provider=provider)
        assert provider.calls == 1
        assert result["status"] == "completed"
        assert result["dimensions"][0]["evidenceReferences"] == ["event:call"]
        assert ControlStore(url).history("local", "scoped_evaluation", result["resultId"])
    storage.close()


def test_saved_scoped_result_is_found_by_exact_plan_after_reload(tmp_path):
    path = tmp_path / "saved-scoped-plan.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    bundle = _bundle()
    storage.replace_agent_run_bundle(bundle)
    storage.replace_agent_run_bundle(_bundle(tenant="foreign"))
    config = _config()
    preview = preview_scoped(storage, tenant="local", config=config)
    provider = MockProvider()
    result = execute_scoped(
        storage, storage_url=url, tenant="local",
        config={**config, "planFingerprint": preview["planFingerprint"]},
        confirm_external_egress=True, provider=provider,
    )
    error_config = {**config, "rubric": {**config["rubric"], "version": "2"}}
    error_preview = preview_scoped(storage, tenant="local", config=error_config)

    class FailingProvider(MockProvider):
        def complete(self, request):
            raise RuntimeError("synthetic provider failure")

    failed = execute_scoped(
        storage, storage_url=url, tenant="local",
        config={**error_config, "planFingerprint": error_preview["planFingerprint"]},
        confirm_external_egress=True, provider=FailingProvider(),
    )
    assert failed["status"] == "error"
    storage.close()

    async def request():
        app = create_app(storage=url, tenant_id="local")
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            token = (await client.get("/api/setup/token")).json()["setupToken"]
            exact = await client.post("/api/scoped/preview", json=config,
                                      headers={"X-Verdict-Setup": token})
            exact_error = await client.post("/api/scoped/preview", json=error_config,
                                            headers={"X-Verdict-Setup": token})
            changed_criterion = await client.post("/api/scoped/preview", json={
                **config, "rubric": {**config["rubric"], "dimensions": [{
                    "name": "completion", "description": "A different synthetic criterion",
                }]},
            }, headers={"X-Verdict-Setup": token})
            denied = await client.post("/api/scoped/preview", json=config)
        foreign = create_app(storage=url, tenant_id="foreign")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=foreign),
                                     base_url="http://testserver") as client:
            token = (await client.get("/api/setup/token")).json()["setupToken"]
            other_tenant = await client.post("/api/scoped/preview", json=config,
                                             headers={"X-Verdict-Setup": token})
        return exact, exact_error, changed_criterion, denied, other_tenant

    exact, exact_error, changed_criterion, denied, other_tenant = asyncio.run(request())
    assert exact.status_code == 200
    assert exact.json()["savedResult"]["resultId"] == result["resultId"]
    assert exact.json()["savedResult"]["dimensions"] == result["dimensions"]
    assert exact_error.json()["savedResult"]["resultId"] == failed["resultId"]
    assert exact_error.json()["savedResult"]["status"] == "error"
    assert changed_criterion.status_code == other_tenant.status_code == 200
    assert changed_criterion.json().get("savedResult") is None
    assert other_tenant.json().get("savedResult") is None
    assert denied.status_code == 403
    assert provider.calls == 1

    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(replace(
        bundle, turns=(replace(bundle.turns[0], final_response_redacted="I read the file. Additional detail."),),
    ))
    storage.close()
    after_change = asyncio.run(request())[0]
    assert after_change.status_code == 200
    assert after_change.json().get("savedResult") is None


def test_adjacent_turn_review_previews_only_two_turns_in_large_run_and_saves_cited_result(tmp_path):
    path = tmp_path / "adjacent-turns.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    original = _bundle()
    turns = tuple(replace(
        original.turns[0], turn_id=f"turn-{index}", sequence=index,
        started_at=original.turns[0].started_at + timedelta(minutes=index),
        ended_at=original.turns[0].ended_at + timedelta(minutes=index),
        user_request_redacted=f"Request {index}",
        final_response_redacted=f"Answer {index}",
        progress_redacted=("early progress " + "x" * 700 + " latest progress update"
                           if index == 21 else None),
    ) for index in range(22))
    excluded = replace(original.events[0], event_id="older-event", turn_id="turn-19",
                       occurred_at=turns[19].started_at)
    included = replace(original.events[1], event_id="selected-event", turn_id="turn-20", sequence=0,
                       occurred_at=turns[20].started_at)
    storage.replace_agent_run_bundle(replace(original, turns=turns, events=(excluded, included)))
    config = {**_config("turn_window"), "turnId": "turn-21"}

    async def preview_request():
        transport = httpx.ASGITransport(app=create_app(storage=url, tenant_id="local"))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            token = (await client.get("/api/setup/token")).json()["setupToken"]
            response = await client.post("/api/scoped/preview", json=config,
                                         headers={"X-Verdict-Setup": token})
            return response

    response = asyncio.run(preview_request())
    assert response.status_code == 200
    preview = response.json()
    assert preview["plannedCalls"] == 1
    evidence = preview["evidencePreview"]
    assert evidence["turnId"] == "turn-21"
    assert evidence["evidenceReferences"] == ["turn:turn-20", "turn:turn-21", "event:selected-event"]
    assert "Request 20" in evidence["query"] and "Request 21" in evidence["query"]
    assert "Request 19" not in evidence["query"] and "Request 0" not in evidence["query"]
    assert "not proof of silence" in evidence["query"]
    assert "latest progress update" in evidence["response"]
    assert "earlier recorded progress omitted" in evidence["response"]
    assert "early progress" not in evidence["response"]
    assert "Answer 20" in evidence["response"] and "Answer 21" in evidence["response"]
    assert "older-event" not in str(evidence)
    assert preview_scoped(storage, tenant="local", config=_config())["plannedCalls"] == 0
    result = execute_scoped(
        storage, storage_url=url, tenant="local",
        config={**config, "planFingerprint": preview["planFingerprint"]},
        confirm_external_egress=True, provider=MockProvider("[turn:turn-20] [turn:turn-21]"),
    )
    assert result["scope"] == "turn_window"
    assert result["turnId"] == "turn-21"
    assert result["criterionDescriptions"] == {
        "completion": "Did the recorded work meet the stated task?",
    }
    assert result["dimensions"][0]["evidenceReferences"] == ["turn:turn-20", "turn:turn-21"]
    saved = ControlStore(url).history("local", "scoped_evaluation", result["resultId"])
    assert {item["name"]: item["description"] for item in saved[0]["payload"]["criteria"]} == result["criterionDescriptions"]
    queued = schedule_scoped_once(
        storage, storage_url=url, tenant="local",
        config={**config, "planFingerprint": preview["planFingerprint"]},
        max_estimated_usd=1, confirm_persistent_egress=True,
    )
    assert ControlStore(url).history("local", "scheduled_evaluation", queued["jobId"])[0]["payload"]["config"]["turnId"] == "turn-21"
    replay_provider = MockProvider("[turn:turn-20]")
    assert run_scheduled_once(url, tenant="local", provider=replay_provider)["resultId"] == result["resultId"]
    assert replay_provider.calls == 0
    storage.replace_agent_run_bundle(replace(
        original, turns=(*turns[:-2], replace(turns[-2], final_response_redacted="Answer 20. More detail"), turns[-1]),
        events=(excluded, included),
    ))
    with pytest.raises(ValueError, match="no longer current"):
        execute_scoped(storage, storage_url=url, tenant="local",
                       config={**config, "planFingerprint": preview["planFingerprint"]},
                       confirm_external_egress=True, provider=MockProvider())
    storage.close()


def test_adjacent_turn_review_rejects_first_missing_and_incomplete_selected_turn(tmp_path):
    path = tmp_path / "adjacent-invalid.db"
    storage = SQLiteStorage(str(path))
    original = _bundle()
    second = replace(original.turns[0], turn_id="turn-b", sequence=1,
                     user_request_redacted="Please correct that answer")
    storage.replace_agent_run_bundle(replace(original, turns=(original.turns[0], second)))
    for turn_id in ("turn-a", "fabricated"):
        with pytest.raises((ValueError, KeyError)):
            preview_scoped(storage, tenant="local",
                           config={**_config("turn_window"), "turnId": turn_id})
    storage.replace_agent_run_bundle(replace(
        original, turns=(original.turns[0], replace(second, response_truncated=True))))
    preview = preview_scoped(storage, tenant="local",
                             config={**_config("turn_window"), "turnId": "turn-b"})
    assert preview["plannedCalls"] == 0
    assert preview["unavailableReason"] == "turn_content_partial"
    storage.close()


def test_adjacent_turn_review_withholds_when_earlier_capture_limit_affects_window(tmp_path):
    path = tmp_path / "adjacent-capture-limit.db"
    storage = SQLiteStorage(str(path))
    original = _bundle()
    turns = (
        original.turns[0],
        replace(original.turns[0], turn_id="turn-b", sequence=1),
        replace(original.turns[0], turn_id="turn-c", sequence=2),
    )
    limit = replace(original.events[0], provenance="verdict:capture_limit")
    storage.replace_agent_run_bundle(replace(original, turns=turns, events=(limit,)))
    preview = preview_scoped(storage, tenant="local",
                             config={**_config("turn_window"), "turnId": "turn-c"})
    assert preview["plannedCalls"] == 0
    assert preview["unavailableReason"] == "source_capture_partial"
    storage.close()


def test_partial_run_allows_only_fixed_text_followup_review(tmp_path):
    path = tmp_path / "followup-text.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    original = _bundle()
    first = replace(original.turns[0], user_request_redacted="Summarize the result",
                    final_response_redacted="The result is ready")
    second = replace(first, turn_id="turn-b", sequence=1,
                     user_request_redacted="That did not answer my request; summarize the result",
                     final_response_redacted="I will revise it")
    marker = replace(original.events[0], provenance="verdict:capture_limit")
    storage.replace_agent_run_bundle(replace(original, turns=(first, second), events=(marker,)))
    config = {key: value for key, value in _config("followup_text").items() if key != "rubric"}
    config["turnId"] = "turn-b"

    async def preview_request(payload):
        app = create_app(storage=url, tenant_id="local")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                    base_url="http://testserver") as client:
            token = (await client.get("/api/setup/token")).json()["setupToken"]
            return await client.post("/api/scoped/preview", json=payload,
                                     headers={"X-Verdict-Setup": token})

    generic = preview_scoped(storage, tenant="local",
                             config={**_config("turn_window"), "turnId": "turn-b"})
    assert generic["plannedCalls"] == 0
    response = asyncio.run(preview_request(config))
    assert response.status_code == 200
    preview = response.json()
    assert preview["plannedCalls"] == 1
    assert preview["rubric"]["dimensions"] == ["correction"]
    evidence = preview["evidencePreview"]
    assert evidence["coverageBasis"] == "recorded_text_only"
    assert evidence["sourceCoveragePartial"] is True
    assert evidence["evidenceReferences"] == ["turn:turn-a", "turn:turn-b"]
    assert "Summarize the result" in evidence["query"]
    assert "That did not answer" in evidence["query"]
    assert "The result is ready" in evidence["response"]
    assert "I will revise it" not in str(evidence)
    assert "contract" not in str(evidence)
    assert asyncio.run(preview_request({**config, "rubric": _config()["rubric"]})).status_code == 400
    with pytest.raises(KeyError):
        preview_scoped(storage, tenant="other", config=config)

    class CorrectionProvider(MockProvider):
        def complete(self, request):
            self.calls += 1
            return CompletionResponse(text=(
                '{"correction":{"reasoning":"[turn:turn-a] [turn:turn-b] show a recorded '
                'correction, without proving agent fault","verdict":"FAIL"}}'
            ), input_tokens=10, output_tokens=10)

    provider = CorrectionProvider()
    result = execute_scoped(storage, storage_url=url, tenant="local",
                            config={**config, "planFingerprint": preview["planFingerprint"]},
                            confirm_external_egress=True, provider=provider)
    assert provider.calls == 1
    assert result["scope"] == "followup_text"
    assert result["turnId"] == "turn-b"
    assert result["dimensions"][0]["verdict"] == "fail"
    assert result["dimensions"][0]["evidenceReferences"] == ["turn:turn-a", "turn:turn-b"]
    assert ControlStore(url).history("local", "scoped_evaluation", result["resultId"])
    storage.replace_agent_run_bundle(replace(original, turns=(replace(first,
        final_response_redacted="The result is ready, with added detail"), second), events=(marker,)))
    with pytest.raises(ValueError, match="no longer current"):
        execute_scoped(storage, storage_url=url, tenant="local",
                       config={**config, "planFingerprint": preview["planFingerprint"]},
                       confirm_external_egress=True, provider=CorrectionProvider())
    storage.close()


def test_text_followup_requires_complete_bounded_adjacent_text(tmp_path):
    original = _bundle()
    second = replace(original.turns[0], turn_id="turn-b", sequence=1,
                     user_request_redacted="Please correct the answer")
    config = {key: value for key, value in _config("followup_text").items() if key != "rubric"}
    storage = SQLiteStorage(str(tmp_path / "followup-text-missing-pair.db"))
    storage.replace_agent_run_bundle(original)
    with pytest.raises((KeyError, ValueError)):
        preview_scoped(storage, tenant="local", config={**config, "turnId": "turn-b"})
    storage.close()
    for index, changed in enumerate((replace(original.turns[0], response_state=EvidenceState.MISSING,
                            final_response_redacted=None),
                    replace(original.turns[0], response_truncated=True),
                    replace(original.turns[0], final_response_redacted="x" * 9_000))):
        storage = SQLiteStorage(str(tmp_path / f"followup-text-invalid-{index}.db"))
        storage.replace_agent_run_bundle(replace(original, turns=(changed, second)))
        preview = preview_scoped(storage, tenant="local",
                                 config={**config, "turnId": "turn-b"})
        assert preview["plannedCalls"] == 0, (changed, preview)
        storage.close()


def test_text_followup_queued_review_rechecks_fixed_criterion(tmp_path):
    path = tmp_path / "followup-text-queued.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    original = _bundle()
    second = replace(original.turns[0], turn_id="turn-b", sequence=1,
                     user_request_redacted="That answer missed my request; please correct it")
    marker = replace(original.events[0], provenance="verdict:capture_limit")
    storage.replace_agent_run_bundle(replace(original, turns=(original.turns[0], second),
                                           events=(marker,)))
    config = {key: value for key, value in _config("followup_text").items() if key != "rubric"}
    config["turnId"] = "turn-b"
    preview = preview_scoped(storage, tenant="local", config=config)
    approved = {**config, "planFingerprint": preview["planFingerprint"]}
    async def queue_request():
        app = create_app(storage=url, tenant_id="local")
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                    base_url="http://testserver") as client:
            token = (await client.get("/api/setup/token")).json()["setupToken"]
            return await client.post("/api/scoped/schedule", json={
                **approved, "maxEstimatedUsd": 1,
                "confirmPersistentExternalEgress": True,
            }, headers={"X-Verdict-Setup": token})

    response = asyncio.run(queue_request())
    assert response.status_code == 200, response.text
    job = response.json()
    assert job["state"] == "pending"
    assert run_scheduled_once(url, tenant="other", provider=MockProvider())["status"] == "idle"

    class CorrectionProvider(MockProvider):
        def complete(self, request):
            self.calls += 1
            return CompletionResponse(text=(
                '{"correction":{"reasoning":"[turn:turn-a] [turn:turn-b] record an '
                'explicit correction","verdict":"FAIL"}}'
            ), input_tokens=10, output_tokens=10)

    provider = CorrectionProvider()
    result = run_scheduled_once(url, tenant="local", provider=provider)
    assert provider.calls == 1
    assert result["resultId"]
    assert result["status"] == "completed"
    assert preview_scoped(storage, tenant="local", config=config,
                          storage_url=url)["savedResult"]["resultId"] == result["resultId"]
    storage.close()


def test_session_evaluation_covers_two_runs_and_rejects_stale_append(tmp_path):
    path = tmp_path / "session-evaluation.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    first = _bundle()
    first = replace(first, run=replace(first.run, session_id="shared"))
    storage.replace_agent_run_bundle(first)
    second = replace(
        first,
        session=replace(first.session, source_session_id="source-two",
                        source_locator_hash=hashlib.sha256(b"two").hexdigest()),
        run=replace(first.run, run_id="run-b", source_session_id="source-two"),
        turns=(replace(first.turns[0], run_id="run-b", turn_id="turn-b",
                       user_request_redacted="Check the second file"),),
        events=tuple(replace(event, event_id=f"b-{event.event_id}", turn_id="turn-b")
                     for event in first.events),
    )
    storage.replace_agent_run_bundle(second)
    config = {**_config(), "scope": "session", "sessionId": "shared",
              "sourceKind": "synthetic-agent"}
    config.pop("runId")
    preview = preview_scoped(storage, tenant="local", config=config, storage_url=url)
    assert preview["plannedCalls"] == 1
    assert preview["evidencePreview"]["runIds"] == ["run-a", "run-b"]
    assert "[turn:run-b/turn-b]" in preview["evidencePreview"]["query"]
    session_timeline = preview["evidencePreview"]["response"]
    assert session_timeline.index("[event:run-a/contract]") < session_timeline.index("[event:run-a/call]")
    storage.replace_agent_run_bundle(replace(
        second, turns=(replace(second.turns[0], final_response_redacted="I read the file. More detail."),),
    ))
    provider = MockProvider("[event:run-a/call]")
    try:
        execute_scoped(storage, storage_url=url, tenant="local",
                       config={**config, "planFingerprint": preview["planFingerprint"]},
                       confirm_external_egress=True, provider=provider)
    except ValueError as exc:
        assert "no longer current" in str(exc)
    else:
        raise AssertionError("stale session preview was accepted")
    assert provider.calls == 0
    fresh = preview_scoped(storage, tenant="local", config=config, storage_url=url)
    result = execute_scoped(storage, storage_url=url, tenant="local",
                            config={**config, "planFingerprint": fresh["planFingerprint"]},
                            confirm_external_egress=True, provider=provider)
    assert provider.calls == 1
    assert result["status"] == "completed"
    assert result["scope"] == "session"
    assert result["runIds"] == ["run-a", "run-b"]
    storage.close()


def test_scheduled_evaluation_consumes_one_approved_attempt_and_never_retries(tmp_path, monkeypatch):
    path = tmp_path / "scheduled-scoped.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle())
    config = _config()
    preview = preview_scoped(storage, tenant="local", config=config)
    assert preview["scheduledUpperStaticListPriceUsd"] is not None
    approved = {**config, "planFingerprint": preview["planFingerprint"]}
    try:
        schedule_scoped_once(storage, storage_url=url, tenant="local", config=approved,
                             max_estimated_usd=1, confirm_persistent_egress=False)
    except ValueError:
        pass
    else:
        raise AssertionError("persistent egress was scheduled without consent")
    try:
        schedule_scoped_once(storage, storage_url=url, tenant="local", config=approved,
                             max_estimated_usd=0.000001, confirm_persistent_egress=True)
    except ValueError:
        pass
    else:
        raise AssertionError("estimated-spend limit was ignored")
    job = schedule_scoped_once(storage, storage_url=url, tenant="local", config=approved,
                               max_estimated_usd=1, confirm_persistent_egress=True)
    assert job["state"] == "pending"
    try:
        schedule_scoped_once(storage, storage_url=url, tenant="local", config=approved,
                             max_estimated_usd=1, confirm_persistent_egress=True)
    except ValueError:
        pass
    else:
        raise AssertionError("same plan received a second approval")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    assert run_scheduled_once(url, tenant="local")["status"] == "waiting_provider"
    assert ControlStore(url).history("local", "scheduled_evaluation", job["jobId"])[0]["state"] == "pending"
    provider = MockProvider()
    result = run_scheduled_once(url, tenant="local", provider=provider)
    assert result["status"] == "completed"
    assert provider.calls == 1
    assert run_scheduled_once(url, tenant="local", provider=provider)["status"] == "idle"
    assert provider.calls == 1
    history = ControlStore(url).history("local", "scheduled_evaluation", job["jobId"])
    assert [item["state"] for item in history] == ["spent", "spent", "pending"]
    assert history[0]["payload"]["outcome"] == "completed"
    assert history[0]["payload"]["resultId"] == result["resultId"]
    async def read_saved():
        visible = httpx.ASGITransport(app=create_app(storage=url, tenant_id="local"))
        hidden = httpx.ASGITransport(app=create_app(storage=url, tenant_id="other"))
        async with httpx.AsyncClient(transport=visible, base_url="http://testserver") as client:
            job_list = await client.get("/api/scoped/scheduled")
            saved = await client.get(f"/api/scoped/result/{result['resultId']}")
        async with httpx.AsyncClient(transport=hidden, base_url="http://testserver") as client:
            other = await client.get(f"/api/scoped/result/{result['resultId']}")
        return job_list, saved, other

    job_list, saved, other = asyncio.run(read_saved())
    assert job_list.status_code == 200
    assert job_list.json()["jobs"][0]["resultId"] == result["resultId"]
    assert saved.status_code == 200
    assert saved.json()["dimensions"][0]["citationStatus"] == "linked"
    assert other.status_code == 404
    try:
        ControlStore(url).rollback("local", kind="scheduled_evaluation",
                                   document_id=job["jobId"], target_revision=1,
                                   expected_revision=3)
    except ValueError:
        pass
    else:
        raise AssertionError("spent authorization was rearmed")
    storage.close()


def test_scheduled_evaluation_stale_cancel_and_cross_tenant_are_call_free(tmp_path):
    path = tmp_path / "scheduled-stale.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    bundle = _bundle()
    storage.replace_agent_run_bundle(bundle)
    config = _config()
    preview = preview_scoped(storage, tenant="local", config=config)
    schedule_scoped_once(storage, storage_url=url, tenant="local",
                         config={**config, "planFingerprint": preview["planFingerprint"]},
                         max_estimated_usd=1, confirm_persistent_egress=True)
    provider = MockProvider()
    assert run_scheduled_once(url, tenant="other", provider=provider)["status"] == "idle"
    storage.replace_agent_run_bundle(replace(
        bundle, turns=(replace(bundle.turns[0], final_response_redacted="I read the file. Then checked it."),),
    ))
    result = run_scheduled_once(url, tenant="local", provider=provider)
    assert result["status"] == "cancelled"
    assert provider.calls == 0
    assert run_scheduled_once(url, tenant="local", provider=provider)["status"] == "idle"
    fresh = preview_scoped(storage, tenant="local", config=config)
    second = schedule_scoped_once(storage, storage_url=url, tenant="local",
                                  config={**config, "planFingerprint": fresh["planFingerprint"]},
                                  max_estimated_usd=1, confirm_persistent_egress=True)
    assert cancel_scheduled_once(url, tenant="local", job_id=second["jobId"],
                                 expected_revision=second["revision"])["state"] == "cancelled"
    assert run_scheduled_once(url, tenant="local", provider=provider)["status"] == "idle"
    assert provider.calls == 0
    storage.close()


def test_scheduled_evaluation_crash_after_reservation_is_not_retried(tmp_path):
    path = tmp_path / "scheduled-crash.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle())
    config = _config()
    preview = preview_scoped(storage, tenant="local", config=config)
    job = schedule_scoped_once(storage, storage_url=url, tenant="local",
                               config={**config, "planFingerprint": preview["planFingerprint"]},
                               max_estimated_usd=1, confirm_persistent_egress=True)

    class InterruptingProvider(MockProvider):
        def complete(self, request):
            self.calls += 1
            raise KeyboardInterrupt("simulated process interruption")

    provider = InterruptingProvider()
    try:
        run_scheduled_once(url, tenant="local", provider=provider)
    except KeyboardInterrupt:
        pass
    else:
        raise AssertionError("simulated interruption did not reach worker")
    assert provider.calls == 1
    assert ControlStore(url).history("local", "scheduled_evaluation", job["jobId"])[0]["state"] == "spent"
    assert run_scheduled_once(url, tenant="local", provider=provider)["status"] == "idle"
    assert provider.calls == 1
    storage.close()


def test_scheduled_provider_error_links_terminal_job_to_saved_error(tmp_path):
    path = tmp_path / "scheduled-error.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle())
    config = _config()
    preview = preview_scoped(storage, tenant="local", config=config)
    job = schedule_scoped_once(
        storage, storage_url=url, tenant="local",
        config={**config, "planFingerprint": preview["planFingerprint"]},
        max_estimated_usd=1, confirm_persistent_egress=True,
    )

    class FailingProvider(MockProvider):
        def complete(self, request):
            self.calls += 1
            raise RuntimeError("synthetic provider failure")

    provider = FailingProvider()
    result = run_scheduled_once(url, tenant="local", provider=provider)
    assert result["status"] == "error"
    assert provider.calls == 1
    latest = ControlStore(url).history("local", "scheduled_evaluation", job["jobId"])[0]
    assert latest["state"] == "spent"
    assert latest["payload"]["outcome"] == "error"
    assert latest["payload"]["resultId"] == result["resultId"]
    assert latest["payload"]["error"] == "RuntimeError"
    assert run_scheduled_once(url, tenant="local", provider=provider)["status"] == "idle"
    assert provider.calls == 1
    storage.close()


def test_scoped_evaluation_rejects_stale_and_fabricated_references(tmp_path):
    path = tmp_path / "stale.db"
    storage = SQLiteStorage(str(path))
    bundle = _bundle()
    storage.replace_agent_run_bundle(bundle)
    config = _config()
    preview = preview_scoped(storage, tenant="local", config=config)
    storage.replace_agent_run_bundle(replace(bundle, turns=(replace(
        bundle.turns[0], final_response_redacted="I read the file. More detail.",
    ),)))
    try:
        execute_scoped(storage, storage_url=f"sqlite:///{path}", tenant="local",
                       config={**config, "planFingerprint": preview["planFingerprint"]},
                       confirm_external_egress=True, provider=MockProvider())
    except ValueError as exc:
        assert "no longer current" in str(exc)
    else:
        raise AssertionError("stale preview was accepted")
    current = preview_scoped(storage, tenant="local", config=config)
    provider = MockProvider("[event:fabricated]")
    result = execute_scoped(storage, storage_url=f"sqlite:///{path}", tenant="local",
                            config={**config, "planFingerprint": current["planFingerprint"]},
                            confirm_external_egress=True, provider=provider)
    assert result["status"] == "error"
    assert result["dimensions"] == []
    storage.close()


@pytest.mark.parametrize("reasoning", ["No specific event cited", "[see: above]"])
def test_uncited_scoped_verdict_is_saved_as_uncited_opinion(tmp_path, reasoning):
    path = tmp_path / "uncited.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle())
    config = _config()
    preview = preview_scoped(storage, tenant="local", config=config)
    assert "cite at least one exact" in preview["evidencePreview"]["query"]
    result = execute_scoped(
        storage, storage_url=url, tenant="local",
        config={**config, "planFingerprint": preview["planFingerprint"]},
        confirm_external_egress=True, provider=MockProvider(reasoning),
    )
    assert result["status"] == "completed"
    assert result["dimensions"][0]["verdict"] == "pass"
    assert result["dimensions"][0]["citationStatus"] == "uncited_opinion"
    assert result["dimensions"][0]["evidenceReferences"] == []
    saved = ControlStore(url).history("local", "scoped_evaluation", result["resultId"])[0]
    assert saved["payload"]["dimensions"][0]["citationStatus"] == "uncited_opinion"
    storage.close()


def test_unknown_bracket_kind_is_prose_but_real_citation_is_linked(tmp_path):
    path = tmp_path / "unknown-bracket.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle())
    config = _config()
    preview = preview_scoped(storage, tenant="local", config=config)
    provider = MockProvider("[see: above] [event:call]")
    result = execute_scoped(
        storage, storage_url=url, tenant="local",
        config={**config, "planFingerprint": preview["planFingerprint"]},
        confirm_external_egress=True, provider=provider,
    )
    assert provider.calls == 1
    assert result["status"] == "completed"
    assert result["dimensions"][0]["citationStatus"] == "linked"
    assert result["dimensions"][0]["evidenceReferences"] == ["event:call"]
    saved = ControlStore(url).history("local", "scoped_evaluation", result["resultId"])[0]
    assert saved["payload"]["dimensions"][0]["evidenceReferences"] == ["event:call"]
    storage.close()


def test_destination_change_invalidates_consent_and_midcall_change_invalidates_result(tmp_path, monkeypatch):
    path = tmp_path / "destination.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    bundle = _bundle()
    storage.replace_agent_run_bundle(bundle)
    config = _config()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://user:secret@judge-a.example/v1?key=secret")
    with pytest.raises(ValueError, match="destination") as error:
        preview_scoped(storage, tenant="local", config=config)
    assert "secret" not in str(error.value)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://judge-a.example/v1")
    first = preview_scoped(storage, tenant="local", config=config)
    assert first["destination"] == "https://judge-a.example/v1"
    assert "secret" not in str(first)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://judge-a.example/v1/")
    with pytest.raises(ValueError, match="no longer current"):
        execute_scoped(storage, storage_url=url, tenant="local",
                       config={**config, "planFingerprint": first["planFingerprint"]},
                       confirm_external_egress=True, provider=MockProvider())
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://judge-b.example/v1")
    try:
        execute_scoped(storage, storage_url=url, tenant="local",
                       config={**config, "planFingerprint": first["planFingerprint"]},
                       confirm_external_egress=True, provider=MockProvider())
    except ValueError as exc:
        assert "no longer current" in str(exc)
    else:
        raise AssertionError("destination change was accepted")

    class MutatingProvider(MockProvider):
        def complete(self, request):
            try:
                storage.replace_agent_run_bundle(replace(bundle, events=(*bundle.events, replace(
                    bundle.events[-1], event_id="late-feedback", sequence=3,
                    event_type=AgentEventType.FEEDBACK,
                    attributes={"kind": "user_feedback", "value": "later evidence"},
                ))))
            except Exception as exc:
                self.mutation_error = repr(exc)
            return super().complete(request)

    monkeypatch.delenv("ANTHROPIC_BASE_URL")
    current = preview_scoped(storage, tenant="local", config=config)
    provider = MutatingProvider()
    result = execute_scoped(storage, storage_url=url, tenant="local",
                            config={**config, "planFingerprint": current["planFingerprint"]},
                            confirm_external_egress=True, provider=provider)
    assert not getattr(provider, "mutation_error", None)
    assert result["status"] == "error"
    assert result["error"] == "evidence_changed_during_evaluation"
    assert not result["dimensions"]
    storage.close()


def test_scoped_api_requires_authorization_and_hides_other_tenant(tmp_path):
    path = tmp_path / "isolation.db"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle("other"))
    storage.close()

    async def request():
        transport = httpx.ASGITransport(app=create_app(storage=f"sqlite:///{path}", tenant_id="local"))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            denied = await client.post("/api/scoped/preview", json=_config())
            token = (await client.get("/api/setup/token")).json()["setupToken"]
            hidden = await client.post("/api/scoped/preview", json=_config(),
                                       headers={"X-Verdict-Setup": token})
            return denied, hidden

    denied, hidden = asyncio.run(request())
    assert denied.status_code == 403
    assert hidden.status_code == 400


def test_scheduled_api_requires_explicit_approval_and_can_cancel(tmp_path):
    path = tmp_path / "scheduled-api.db"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle())
    storage.close()

    async def request():
        transport = httpx.ASGITransport(app=create_app(storage=f"sqlite:///{path}", tenant_id="local"))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            token = (await client.get("/api/setup/token")).json()["setupToken"]
            headers = {"X-Verdict-Setup": token}
            preview = (await client.post("/api/scoped/preview", json=_config(),
                                         headers=headers)).json()
            payload = {**_config(), "planFingerprint": preview["planFingerprint"],
                       "maxEstimatedUsd": 1, "confirmPersistentExternalEgress": True}
            denied = await client.post("/api/scoped/schedule", json=payload)
            missing_consent = await client.post("/api/scoped/schedule", headers=headers,
                                                json={**payload, "confirmPersistentExternalEgress": False})
            queued = await client.post("/api/scoped/schedule", headers=headers, json=payload)
            blocked_generic = await client.post(
                f"/api/control/scheduled_evaluation/{queued.json()['jobId']}",
                headers=headers, json={"state": "pending", "payload": {}},
            )
            cancelled = await client.post(
                f"/api/scoped/scheduled/{queued.json()['jobId']}/cancel", headers=headers,
                json={"expectedRevision": queued.json()["revision"]},
            )
            return denied, missing_consent, queued, blocked_generic, cancelled

    denied, missing_consent, queued, blocked_generic, cancelled = asyncio.run(request())
    assert denied.status_code == 403
    assert missing_consent.status_code == 409
    assert queued.status_code == 200
    assert blocked_generic.status_code == 400
    assert cancelled.status_code == 200
    assert cancelled.json()["state"] == "cancelled"


@pytest.mark.parametrize("mode,expected_calls", [("guided", 0), ("opt_in", 1), ("legacy", 1)])
def test_manual_guided_cycle_respects_approved_evaluation_choice(tmp_path, monkeypatch, mode, expected_calls):
    path = tmp_path / f"manual-{mode}.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle())
    preview = preview_scoped(storage, tenant="local", config=_config())
    job = schedule_scoped_once(storage, storage_url=url, tenant="local",
                               config={**_config(), "planFingerprint": preview["planFingerprint"]},
                               max_estimated_usd=1, confirm_persistent_egress=True)
    storage.close()
    provider = MockProvider()
    original = scoped_evaluation.run_scheduled_once
    monkeypatch.setattr(scoped_evaluation, "run_scheduled_once",
                        lambda storage_url, *, tenant: original(storage_url, tenant=tenant, provider=provider))
    payload = {"analyzeOnly": True}
    if mode != "legacy":
        payload["includeApprovedEvaluations"] = mode == "opt_in"

    async def scenario():
        transport = httpx.ASGITransport(app=create_app(storage=url, tenant_id="local"))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            token = (await client.get("/api/setup/token")).json()["setupToken"]
            return await client.post("/api/control/actions/run-schedule", json=payload,
                                     headers={"X-Verdict-Setup": token})

    result = asyncio.run(scenario())
    assert result.status_code == 200
    assert result.json()["analysis"]["status"] == "completed"
    assert provider.calls == expected_calls
    assert ControlStore(url).history("local", "scheduled_evaluation", job["jobId"])[0]["state"] == (
        "pending" if expected_calls == 0 else "spent"
    )


@pytest.mark.parametrize("bad_value", [0, None, "false"])
def test_manual_cycle_rejects_malformed_judge_choice_without_consuming_approval(tmp_path, monkeypatch, bad_value):
    path = tmp_path / "invalid-manual.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle())
    preview = preview_scoped(storage, tenant="local", config=_config())
    job = schedule_scoped_once(storage, storage_url=url, tenant="local",
                               config={**_config(), "planFingerprint": preview["planFingerprint"]},
                               max_estimated_usd=1, confirm_persistent_egress=True)
    storage.close()
    provider = MockProvider()
    original = scoped_evaluation.run_scheduled_once
    monkeypatch.setattr(scoped_evaluation, "run_scheduled_once",
                        lambda storage_url, *, tenant: original(storage_url, tenant=tenant, provider=provider))

    async def scenario():
        transport = httpx.ASGITransport(app=create_app(storage=url, tenant_id="local"))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            token = (await client.get("/api/setup/token")).json()["setupToken"]
            return await client.post("/api/control/actions/run-schedule",
                                     json={"analyzeOnly": True, "includeApprovedEvaluations": bad_value},
                                     headers={"X-Verdict-Setup": token})

    result = asyncio.run(scenario())
    assert result.status_code == 400
    assert provider.calls == 0
    assert ControlStore(url).history("local", "scheduled_evaluation", job["jobId"])[0]["state"] == "pending"


@pytest.mark.parametrize("mode,expected_calls", [("guided", 0), ("opt_in", 1), ("legacy", 1)])
def test_worker_cycle_respects_saved_approved_evaluation_choice(tmp_path, monkeypatch, mode, expected_calls):
    from verdict.service import TENANT, _schedule, run_cycle

    path = tmp_path / f"worker-{mode}.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle(TENANT))
    preview = preview_scoped(storage, tenant=TENANT, config=_config())
    job = schedule_scoped_once(storage, storage_url=url, tenant=TENANT,
                               config={**_config(), "planFingerprint": preview["planFingerprint"]},
                               max_estimated_usd=1, confirm_persistent_egress=True)
    storage.close()
    payload = {"analyzeOnly": True, "intervalHours": 24}
    if mode != "legacy":
        payload["includeApprovedEvaluations"] = mode == "opt_in"
    ControlStore(url).append(TENANT, kind="schedule", document_id="daily",
                             state="active", payload=payload, expected_revision=None)
    provider = MockProvider()
    original = scoped_evaluation.run_scheduled_once
    monkeypatch.setattr(scoped_evaluation, "run_scheduled_once",
                        lambda storage_url, *, tenant: original(storage_url, tenant=tenant, provider=provider))
    result = run_cycle(url, _schedule(url))
    assert result["analysis"]["status"] == "completed"
    assert provider.calls == expected_calls
    assert ControlStore(url).history(TENANT, "scheduled_evaluation", job["jobId"])[0]["state"] == (
        "pending" if expected_calls == 0 else "spent"
    )


def test_scoped_approval_rejects_a_differently_bound_client(tmp_path):
    path = tmp_path / "changed.db"
    storage = SQLiteStorage(str(path))
    try:
        storage.replace_agent_run_bundle(_bundle())
        config = _config()
        preview = preview_scoped(storage, tenant="local", config=config)
        provider = MockProvider()
        provider.base_url = "https://other.invalid/v1"
        with pytest.raises(ValueError, match="provider behavior changed"):
            execute_scoped(storage, storage_url=f"sqlite:///{path}", tenant="local",
                           config={**config, "planFingerprint": preview["planFingerprint"]},
                           confirm_external_egress=True, provider=provider)
        assert provider.calls == 0
    finally:
        storage.close()
def test_sensitive_criterion_is_withheld_from_preview_and_saved_view(tmp_path, caplog):
    import json

    from fastapi.testclient import TestClient

    path = tmp_path / "preview.db"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle())
    storage.close()
    api = TestClient(create_app(storage=f"sqlite:///{path}", tenant_id="local"))
    api.headers["x-verdict-setup"] = api.get("/api/setup/token").json()["setupToken"]
    config = _config()
    description = 'header {"api_key":"SYNTHETIC-CANARY-ABCDE"} or sensitive@example.net'
    config["rubric"]["dimensions"][0]["description"] = description
    result = api.post("/api/scoped/preview", json=config)
    assert result.status_code == 200
    assert "withheld" in result.json()["evaluatorDefinition"]
    for value in ("SYNTHETIC-CANARY-ABCDE", "sensitive@example.net"):
        assert value not in json.dumps(result.json()) + caplog.text
        assert value.encode() not in path.read_bytes()


def test_sensitive_instructions_cannot_be_scheduled_for_plaintext_replay(tmp_path):
    path = tmp_path / "approval.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle())
    config = {**_config(), "provider": "openai", "model": "gpt-4o-mini"}
    config["rubric"]["dimensions"][0]["description"] = 'Check {"api_key":"OFFLINE_CANARY_SECRET"}'
    preview = preview_scoped(storage, tenant="local", config=config, storage_url=url)
    assert preview["plannedCalls"] == 1
    with pytest.raises(ValueError, match="safely"):
        schedule_scoped_once(storage, storage_url=url, tenant="local",
            config={**config, "planFingerprint": preview["planFingerprint"]},
            max_estimated_usd=1, confirm_persistent_egress=True)
    storage.close()
    assert b"OFFLINE_CANARY_SECRET" not in path.read_bytes()
    assert not ControlStore(url).list_current("local")


def test_withheld_scoped_definition_binds_the_saved_model(tmp_path):
    import sqlite3

    path = tmp_path / "withheld.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle())
    config = _config()
    config["rubric"]["dimensions"][0]["description"] = "Review the response for private@example.net"
    preview = preview_scoped(storage, tenant="local", config=config, storage_url=url)
    saved = execute_scoped(storage, storage_url=url, tenant="local",
                           config={**config, "planFingerprint": preview["planFingerprint"]},
                           confirm_external_egress=True, provider=MockProvider())
    assert saved["definitionStatus"] == "digest_only"
    with sqlite3.connect(path) as connection:
        connection.execute("""UPDATE product_control_documents
            SET payload_json=json_set(payload_json, '$.model', 'different')
            WHERE document_id=?""", (saved["resultId"],))
    loaded = preview_scoped(storage, tenant="local", config=config, storage_url=url)
    storage.close()
    assert loaded["savedResult"]["definitionStatus"] == "invalid"
    assert b"private@example.net" not in path.read_bytes()
