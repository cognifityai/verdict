import asyncio
import hashlib
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from threading import Event, current_thread

import httpx
import pytest
import verdict
import verdict.dashboard.analysis_service as analysis_service
import verdict.dashboard.app as dashboard_app
import verdict.dashboard.query as dashboard_query
from fastapi import FastAPI, Request
from verdict.agent_judgment import (
    AgentTurnJudgment,
    TurnToolCounts,
    agent_turn_judgment_to_json,
    turn_evidence_fingerprint,
)
from verdict.analysis_records import AnalysisRunStatus, DeterministicAnalysisRun
from verdict.capture import AgentCaptureService
from verdict.dashboard import agent_evidence_queries
from verdict.dashboard.analysis_service import read_latest_analysis, run_analysis
from verdict.dashboard.app import (
    _dashboard_agent_event_attributes,
    build_agent_insights_bundle,
    build_agent_run_detail,
    build_agent_runs_bundle,
    build_agent_session_bundle,
    build_bundle,
    create_app,
)
from verdict.dashboard.control_plane import ControlStore
from verdict.dashboard.evaluator_lab import _IdentityOnlyProvider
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
)
from verdict.normalized_evidence import normalized_bundle_digest
from verdict.schema import DimensionScore, Judgment, Operation, Trace, Verdict
from verdict.storage import SQLiteStorage
from verdict_eval.providers import CompletionResponse


def _bundle(
    tenant: str, now: datetime, *, with_turn: bool = False, trace_link: bool = False,
    source_kind: str = "synthetic-test-agent",
) -> AgentRunBundle:
    turns = (
        AgentTurn(
            "turn", f"r-{tenant}", 0, now, ExecutionStatus.COMPLETED, now,
            "request", "response", EvidenceState.PRESENT, EvidenceState.PRESENT,
        ),
    ) if with_turn else ()
    events = (
        AgentEvent(
            "event-1", "turn", 0, now, AgentEventType.MODEL_CALL,
            ExecutionStatus.COMPLETED, "claude:assistant",
            {"provider": "anthropic", "request_model": "claude-test", "input_tokens": 7,
             "output_tokens": 11}, PrivacyClassification.METADATA,
            trace_id="trace-1" if trace_link else None,
        ),
        AgentEvent(
            "event-2", "turn", 1, now, AgentEventType.COMMAND,
            ExecutionStatus.FAILED, "claude:tool_result",
            {"command": "pytest", "exit_code": 1, "stdout": "failed"},
            PrivacyClassification.REDACTED,
        ),
    ) if with_turn else ()
    return AgentRunBundle(
        SourceSession(f"s-{tenant}", tenant, source_kind, "a" * 64, now, now),
        AgentRun(f"r-{tenant}", f"s-{tenant}", tenant, now, ExecutionStatus.UNKNOWN),
        turns,
        events,
    )


def test_run_detail_focuses_exact_turn_beyond_first_page(tmp_path):
    path = tmp_path / "focused-turn.db"
    now = datetime(2026, 11, 2, tzinfo=timezone.utc)
    original = _bundle("local", now, with_turn=True)
    turns = tuple(replace(original.turns[0], turn_id=f"turn-{index}",
                          sequence=index) for index in range(25))
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(replace(original, turns=turns, events=()))
    storage.close()

    focused = build_agent_run_detail(path, tenant="local", run_id="r-local",
                                    turn_limit=20, turn_id="turn-24")
    assert focused["turnPage"]["offset"] == 20
    assert [turn["turnId"] for turn in focused["turns"]] == [
        f"turn-{index}" for index in range(20, 25)
    ]
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE agent_turns SET sequence=48 WHERE turn_id='turn-24'")
    sparse = build_agent_run_detail(path, tenant="local", run_id="r-local",
                                    turn_limit=20, turn_id="turn-24")
    assert sparse["turnPage"]["offset"] == 20
    first = build_agent_run_detail(path, tenant="local", run_id="r-local",
                                   turn_limit=20, turn_id="turn-0")
    assert first["turnPage"]["offset"] == 0
    assert first["turns"][0]["turnId"] == "turn-0"
    with pytest.raises(KeyError):
        build_agent_run_detail(path, tenant="local", run_id="r-local",
                               turn_id="missing")
    with pytest.raises(KeyError):
        build_agent_run_detail(path, tenant="other", run_id="r-local", turn_id="turn-24")
    with pytest.raises(ValueError):
        build_agent_run_detail(path, tenant="local", run_id="r-local", turn_id="bad\0id")

    async def request_detail():
        transport = httpx.ASGITransport(app=create_app(storage=f"sqlite:///{path}", tenant_id="local"))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return (await client.get("/api/runs/r-local?turn_id=turn-24"),
                    await client.get("/api/runs/r-local?turn_id=missing"))

    response, missing = asyncio.run(request_detail())
    assert response.status_code == 200
    assert response.json()["turnPage"]["offset"] == 20
    assert missing.status_code == 404


def test_recent_followups_are_bounded_candidates_with_exact_tenant_links(tmp_path):
    path = tmp_path / "followups.db"
    now = datetime(2026, 11, 2, tzinfo=timezone.utc)
    prior_answer = "The report is complete" + "x" * 2000
    followup_request = "You missed the summary; please fix it" + "y" * 2000
    storage = SQLiteStorage(str(path))
    for tenant in ("local", "other"):
        original = _bundle(tenant, now, with_turn=True, source_kind="codex")
        first = replace(original.turns[0], turn_id=f"{tenant}-0", sequence=0,
                        user_request_redacted="Build the report",
                        final_response_redacted=prior_answer)
        second = replace(first, turn_id=f"{tenant}-1", sequence=1,
                         started_at=now + timedelta(minutes=1),
                         ended_at=now + timedelta(minutes=2),
                         user_request_redacted=followup_request,
                         final_response_redacted="Added the summary")
        request_only = replace(second, turn_id=f"{tenant}-2", sequence=2,
                               started_at=now + timedelta(minutes=3),
                               ended_at=now + timedelta(minutes=4),
                               user_request_redacted="Please send a status update",
                               response_state=EvidenceState.MISSING,
                               final_response_redacted=None)
        unfinished = replace(request_only, turn_id=f"{tenant}-3", sequence=3,
                             started_at=now + timedelta(minutes=5), ended_at=None)
        storage.replace_agent_run_bundle(replace(original, turns=(first, second, request_only, unfinished), events=()))
    storage.close()

    result = build_agent_runs_bundle(path, tenant="local", view="followups", limit=10)
    assert result["page"] == {"shown": 2, "limit": 10, "hasMore": False}
    assert result["followups"] == [{
        "runId": "r-local", "turnId": "local-2", "priorTurnId": "local-1",
        "sourceKind": "codex", "agentName": None,
        "startedAt": (now + timedelta(minutes=3)).isoformat(),
        "priorResponseExcerpt": "Added the summary",
        "requestExcerpt": "Please send a status update",
        "reviewStatus": "not_reviewed",
    }, {
        "runId": "r-local", "turnId": "local-1", "priorTurnId": "local-0",
        "sourceKind": "codex", "agentName": None,
        "startedAt": (now + timedelta(minutes=1)).isoformat(),
        "priorResponseExcerpt": prior_answer[:160],
        "requestExcerpt": followup_request[:160],
        "reviewStatus": "not_reviewed",
    }]

    async def request_candidates():
        transport = httpx.ASGITransport(app=create_app(storage=f"sqlite:///{path}", tenant_id="local"))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.get("/api/runs?view=followups&limit=10")

    response = asyncio.run(request_candidates())
    assert response.status_code == 200
    assert response.json()["followups"] == result["followups"]
    assert [item["reviewStatus"] for item in result["followups"]] == [
        "not_reviewed", "not_reviewed",
    ]
    pair = dashboard_app.build_followup_review(
        path, tenant="local", run_id="r-local", turn_id="local-1",
    )
    with sqlite3.connect(path) as connection:
        connection.execute(ControlStore._schema(False))
        connection.execute(
            "INSERT INTO product_control_documents "
            "(tenant_id,kind,document_id,revision,state,payload_json,actor,created_at) "
            "VALUES (?,?,?,?,?,?,?,?)",
            ("local", "review", pair["documentId"], 1, "resolved", json.dumps({
                "reviewType": "followup_correction_v1", "runId": "r-local",
                "turnId": "local-1", "priorTurnId": "local-0",
                "evidenceFingerprint": pair["evidenceFingerprint"],
                "label": ["fail"],
            }), "test-fixture", now.isoformat()),
        )
    assert build_agent_runs_bundle(path, tenant="local", view="followups", limit=10)[
        "followups"
    ][1]["reviewStatus"] == "stale"
    response = asyncio.run(request_candidates())
    assert response.status_code == 200
    assert response.json()["followups"][1]["reviewStatus"] == "stale"
    async def request_label():
        transport = httpx.ASGITransport(app=create_app(storage=f"sqlite:///{path}", tenant_id="local"))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.get("/api/runs/r-local/followup-review/local-1")

    label_response = asyncio.run(request_label())
    assert label_response.status_code == 200
    assert label_response.json()["stale"] is True
    open_pair = dashboard_app.build_followup_review(
        path, tenant="local", run_id="r-local", turn_id="local-2",
    )
    ControlStore(f"sqlite:///{path}").append(
        "local", kind="review", document_id=open_pair["documentId"], state="open",
        payload={"reviewType": "followup_correction_v1", "runId": "r-local",
                 "turnId": "local-2", "priorTurnId": "local-1",
                 "evidenceFingerprint": open_pair["evidenceFingerprint"],
                 "label": "fail"},
        expected_revision=None,
    )
    assert build_agent_runs_bundle(path, tenant="local", view="followups", limit=10)[
        "followups"
    ][0]["reviewStatus"] == "stale"
    unresolved = dashboard_app.build_followup_review(
        path, tenant="local", run_id="r-local", turn_id="local-2",
    )
    assert unresolved["stale"] is True
    assert unresolved["label"] is None


def test_followup_excerpts_redact_full_legacy_text_before_shortening(tmp_path):
    path = tmp_path / "legacy-followup.db"
    now = datetime(2026, 11, 2, tzinfo=timezone.utc)
    original = _bundle("local", now, with_turn=True, source_kind="codex")
    prior = replace(original.turns[0], turn_id="prior")
    later = replace(prior, turn_id="later", sequence=1,
                    started_at=now + timedelta(minutes=1),
                    ended_at=now + timedelta(minutes=2))
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(replace(original, turns=(prior, later), events=()))
    storage.close()
    canary = "sk-ant-" + "S" * 24
    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE agent_turns SET user_request_redacted=? WHERE tenant_id=? AND turn_id=?",
            ("a" * 148 + " " + canary + " more text", "local", "later"),
        )
        connection.execute(
            "UPDATE agent_turns SET final_response_redacted=? WHERE tenant_id=? AND turn_id=?",
            ("b" * 148 + " " + canary + " more text", "local", "prior"),
        )
    async def request_candidates():
        transport = httpx.ASGITransport(app=create_app(storage=f"sqlite:///{path}", tenant_id="local"))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.get("/api/runs?view=followups&limit=20")

    response = asyncio.run(request_candidates())
    assert response.status_code == 200
    assert canary not in response.text
    assert "sk-ant-" not in response.text
    assert "a" * 100 in response.json()["followups"][0]["requestExcerpt"]


def test_human_followup_review_is_bound_to_current_pair_and_tenant(tmp_path):
    path = tmp_path / "human-followup.db"
    now = datetime(2026, 11, 2, tzinfo=timezone.utc)
    storage = SQLiteStorage(str(path))
    for tenant in ("local", "other"):
        original = _bundle(tenant, now, with_turn=True, source_kind="codex")
        prior = replace(original.turns[0], turn_id=f"{tenant}-prior",
                        user_request_redacted="Prepare a summary",
                        final_response_redacted="Summary is complete" + "x" * 1500)
        later = replace(prior, turn_id=f"{tenant}-later", sequence=1,
                        started_at=now + timedelta(minutes=1),
                        ended_at=now + timedelta(minutes=2),
                        user_request_redacted="The summary is missing; fix it",
                        response_state=EvidenceState.MISSING,
                        final_response_redacted=None)
        storage.replace_agent_run_bundle(replace(original, turns=(prior, later), events=()))
    storage.close()

    async def review():
        app = create_app(storage=f"sqlite:///{path}", tenant_id="local")
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            endpoint = "/api/runs/r-local/followup-review/local-later"
            token = (await client.get("/api/setup/token")).json()["setupToken"]
            headers = {"X-Verdict-Setup": token}
            preview = await client.get(endpoint)
            assert preview.status_code == 200
            before = preview.json()
            assert before["eligible"] is True
            assert before["label"] is None
            assert before["priorTurnId"] == "local-prior"
            assert before["priorAnswer"] == "Summary is complete" + "x" * 1500
            assert before["laterRequest"] == "The summary is missing; fix it"
            unauthorized = await client.post(endpoint, json={
                "label": "correction", "evidenceFingerprint": before["evidenceFingerprint"],
                "expectedRevision": None,
            })
            assert unauthorized.status_code == 403
            saved = await client.post(endpoint, headers=headers, json={
                "label": "correction", "evidenceFingerprint": before["evidenceFingerprint"],
                "expectedRevision": None,
            })
            assert saved.status_code == 200
            assert saved.json()["label"] == "correction"
            assert saved.json()["revision"] == 1
            page = await client.get("/api/runs?view=followups&limit=20")
            assert page.status_code == 200
            assert page.json()["followups"][0]["reviewStatus"] == "correction"
            generic = await client.post(
                f"/api/control/review/{before['documentId']}", headers=headers,
                json={"state": "resolved", "payload": {"label": "pass"},
                      "expectedRevision": 1},
            )
            assert generic.status_code == 400
            rollback = await client.post(
                f"/api/control/review/{before['documentId']}/rollback", headers=headers,
                json={"targetRevision": 1, "expectedRevision": 1},
            )
            assert rollback.status_code == 400
            assert (await client.get(endpoint)).json()["label"] == "correction"
            duplicate = await client.post(endpoint, headers=headers, json={
                "label": "correction", "evidenceFingerprint": before["evidenceFingerprint"],
                "expectedRevision": None,
            })
            assert duplicate.status_code == 409
            foreign = await client.get("/api/runs/r-other/followup-review/other-later")
            assert foreign.status_code == 404
            missing = await client.get("/api/runs/r-local/followup-review/local-prior")
            assert missing.status_code == 409
            bad = await client.post(endpoint, headers=headers, json={
                "label": "agent_failed", "evidenceFingerprint": before["evidenceFingerprint"],
                "expectedRevision": 1,
            })
            assert bad.status_code == 400
            malformed = await client.post(endpoint, headers=headers, json={
                "label": ["correction"], "evidenceFingerprint": before["evidenceFingerprint"],
                "expectedRevision": 1,
            })
            assert malformed.status_code == 400
            return before

    before = asyncio.run(review())
    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE agent_turns SET final_response_redacted=? "
            "WHERE tenant_id='local' AND turn_id='local-prior'",
            ("Summary is complete" + "x" * 1499 + "y",),
        )
    async def check_stale():
        app = create_app(storage=f"sqlite:///{path}", tenant_id="local")
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            endpoint = "/api/runs/r-local/followup-review/local-later"
            token = (await client.get("/api/setup/token")).json()["setupToken"]
            current = await client.get(endpoint)
            assert current.status_code == 200
            assert current.json()["stale"] is True
            assert current.json()["label"] is None
            page = await client.get("/api/runs?view=followups&limit=20")
            assert page.status_code == 200
            assert page.json()["followups"][0]["reviewStatus"] == "stale"
            old = await client.post(endpoint, headers={"X-Verdict-Setup": token}, json={
                "label": "correction", "evidenceFingerprint": before["evidenceFingerprint"],
                "expectedRevision": 1,
            })
            assert old.status_code == 409
    asyncio.run(check_stale())
    documents = ControlStore(f"sqlite:///{path}").list_current("local")
    review_doc = next(item for item in documents if item["kind"] == "review")
    assert "summary" not in json.dumps(review_doc["payload"]).lower()
    assert "missing" not in json.dumps(review_doc["payload"]).lower()


def test_concurrent_followup_labels_conflict_instead_of_failing(tmp_path):
    path = tmp_path / "concurrent-followup.db"
    now = datetime(2026, 11, 2, tzinfo=timezone.utc)
    original = _bundle("local", now, with_turn=True)
    prior = replace(original.turns[0], turn_id="prior")
    later = replace(prior, turn_id="later", sequence=1,
                    started_at=now + timedelta(minutes=1),
                    ended_at=now + timedelta(minutes=2))
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(replace(original, turns=(prior, later), events=()))
    storage.close()

    async def race():
        app = create_app(storage=f"sqlite:///{path}", tenant_id="local")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://testserver",
        ) as client:
            token = (await client.get("/api/setup/token")).json()["setupToken"]
            headers = {"X-Verdict-Setup": token}
            endpoint = "/api/runs/r-local/followup-review/later"
            for _ in range(24):
                current = (await client.get(endpoint)).json()
                body = {"label": "correction", "expectedRevision": current["revision"],
                        "evidenceFingerprint": current["evidenceFingerprint"]}
                first, second = await asyncio.gather(
                    client.post(endpoint, headers=headers, json=body),
                    client.post(endpoint, headers=headers, json=body),
                )
                assert sorted((first.status_code, second.status_code)) == [200, 409]

    asyncio.run(race())


@pytest.mark.parametrize("event_type, attributes, failure_key, coverage_key", [
    (AgentEventType.TOOL_RESULT, {"tool_name": "search"},
     "toolErrors", "toolOutcomesReported"),
    (AgentEventType.COMMAND, {"command": "pytest"},
     "commandFailures", "commandOutcomesReported"),
    (AgentEventType.TEST_RESULT, {"command": "pytest"},
     "testFailures", "testOutcomesReported"),
])
def test_explicit_timeout_counts_as_reported_outcome_in_insights_api(
    tmp_path, event_type, attributes, failure_key, coverage_key,
):
    path = tmp_path / "timeout-coverage.db"
    url = f"sqlite:///{path}"
    now = datetime(2026, 10, 19, tzinfo=timezone.utc)
    original = _bundle("local", now, with_turn=True)
    timeout = replace(original.events[1], sequence=0, event_type=event_type,
                      status=ExecutionStatus.TIMED_OUT, attributes=attributes)
    storage = SQLiteStorage(str(path))
    try:
        storage.replace_agent_run_bundle(replace(original, events=(timeout,)))
    finally:
        storage.close()
    run_analysis(url, tenant="local", build=lambda: build_agent_insights_bundle(
        url, tenant="local", _include_input_fingerprint=True,
    ))

    async def request():
        app = create_app(storage=url, tenant_id="local")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://testserver"
        ) as client:
            return await client.get("/api/insights?tenant=local")

    response = asyncio.run(request())
    assert response.status_code == 200
    reliability = response.json()["reliability"]
    assert reliability[failure_key] == 1
    assert reliability[coverage_key] == 1


def test_dashboard_reports_tenant_scoped_last_bundle_write_on_same_count_reimport(tmp_path):
    path = tmp_path / "freshness.db"
    url = f"sqlite:///{path}"
    now = datetime(2026, 10, 17, tzinfo=timezone.utc)
    storage = SQLiteStorage(str(path))
    original = _bundle("local", now, with_turn=True)
    storage.replace_agent_run_bundle(original)
    storage.replace_agent_run_bundle(_bundle("other", now, with_turn=True))
    before = build_bundle(url, registry_tenant="local")["meta"]
    other_before = build_bundle(url, registry_tenant="other")["meta"]["lastAgentStoredAt"]
    analysis = run_analysis(url, tenant="local", build=lambda: build_agent_insights_bundle(
        url, tenant="local", _include_input_fingerprint=True,
    ))
    changed = replace(original, run=replace(original.run, status=ExecutionStatus.FAILED,
                                            ended_at=now))
    storage.replace_agent_run_bundle(changed)
    after = build_bundle(url, registry_tenant="local")["meta"]
    assert after["totalAgentRuns"] == before["totalAgentRuns"] == 1
    assert after["lastAgentStoredAt"] > analysis["analysisState"]["cutoff"]
    assert after["lastAgentStoredAt"] > before["lastAgentStoredAt"]
    assert build_bundle(url, registry_tenant="other")["meta"]["lastAgentStoredAt"] == other_before
    storage.close()


def test_unchanged_rescan_reverifies_deduplicated_analysis(tmp_path):
    path = tmp_path / "unchanged-rescan.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    bundle = _bundle("local", datetime(2026, 10, 17, tzinfo=timezone.utc), with_turn=True)
    storage.replace_agent_run_bundle(bundle)
    def build():
        return build_agent_insights_bundle(
            url, tenant="local", _include_input_fingerprint=True,
        )
    first = run_analysis(url, tenant="local", build=build)
    first_revision = first["analysisState"]["verifiedRevision"]
    storage.replace_agent_run_bundle(bundle)
    current_revision = build_bundle(url, registry_tenant="local")["meta"]["evidenceRevision"]
    assert current_revision > first_revision
    second = run_analysis(url, tenant="local", build=build)
    assert second["analysisState"]["analysisId"] == first["analysisState"]["analysisId"]
    assert second["analysisState"]["cutoff"] == first["analysisState"]["cutoff"]
    assert second["analysisState"]["verifiedRevision"] == current_revision
    assert read_latest_analysis(url, tenant="local", empty_result={})["analysisState"][
        "verifiedRevision"
    ] == current_revision
    storage.close()


def test_legacy_analysis_builder_reuses_without_fabricating_revision(tmp_path):
    url = f"sqlite:///{tmp_path / 'legacy-builder.db'}"
    def build():
        return {
            "schema": "agent-insights-v2",
            "sourceActivity": [],
            "_analysisInputFingerprint": "a" * 64,
        }
    first = run_analysis(url, tenant="local", build=build)
    second = run_analysis(url, tenant="local", build=build)
    assert first == second
    assert second["analysisState"]["verifiedRevision"] is None
    assert read_latest_analysis(url, tenant="local", empty_result={}) == second
    coverage = build_bundle(url, registry_tenant="local")["coverage"]["deterministicAnalysis"]
    assert coverage["status"] == "completed"
    assert coverage["needsRefresh"] is True


def test_read_only_dashboard_reports_legacy_analysis_without_revision_column(tmp_path):
    path = tmp_path / "legacy-analysis-column.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 10, 17, tzinfo=timezone.utc)
    storage.save_deterministic_analysis_run(DeterministicAnalysisRun(
        analysis_id="a" * 64, tenant_id="local", scope_key="agent-and-trace",
        cutoff=now, completed_at=now, status=AnalysisRunStatus.COMPLETED,
        analyzer_version="agent-insights-v7", input_fingerprint="b" * 64,
        result={"schema": "agent-insights-v2", "scope": {"availableRuns": 0,
            "analyzedRuns": 0, "complete": True, "traces": {"available": 0,
                "analyzed": 0, "complete": True}}},
    ))
    storage.close()
    with sqlite3.connect(path) as connection:
        connection.execute("ALTER TABLE deterministic_analysis_runs DROP COLUMN verified_revision")
    coverage = build_bundle(f"sqlite:///{path}", registry_tenant="local")["coverage"][
        "deterministicAnalysis"
    ]
    assert coverage["status"] == "completed"
    assert coverage["complete"] is True
    assert coverage["needsRefresh"] is True


@pytest.mark.parametrize("old_version", ["agent-insights-v5", "agent-insights-v6"])
def test_previous_analyzer_is_not_current_after_finding_semantics_change(tmp_path, old_version):
    path = tmp_path / "old-outcomes.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    now = datetime.now(timezone.utc)
    storage.save_deterministic_analysis_run(DeterministicAnalysisRun(
        analysis_id="a" * 64, tenant_id="local", scope_key="agent-and-trace",
        cutoff=now, completed_at=now, status=AnalysisRunStatus.COMPLETED,
        analyzer_version=old_version, input_fingerprint="b" * 64,
        result={"schema": "agent-insights-v2", "reliability": {
            "traceOutcomes": {"succeeded": 1},
        }},
    ))
    storage.close()
    current = read_latest_analysis(url, tenant="local", empty_result={
        "schema": "agent-insights-v2", "reliability": {"traceOutcomes": {}},
    })
    assert current["analysisState"]["status"] == "never_run"
    assert current["analysisState"]["analyzerVersion"] == "agent-insights-v7"
    assert current["reliability"]["traceOutcomes"] == {}

    async def request_data():
        transport = httpx.ASGITransport(app=create_app(storage=f"sqlite:///{path}", tenant_id="local"))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.get("/api/data")

    response = asyncio.run(request_data())
    assert response.status_code == 200
    assert response.json()["coverage"]["deterministicAnalysis"]["status"] == "never_run"


def test_saved_insights_with_redacted_distinct_calls_has_no_loop_finding(tmp_path):
    path = tmp_path / "redacted-calls.db"
    now = datetime(2026, 11, 2, tzinfo=timezone.utc)
    bundle = _bundle("local", now, with_turn=True)
    calls = tuple(AgentEvent(
        f"read-{index}", "turn", index + 2, now, AgentEventType.TOOL_CALL,
        ExecutionStatus.COMPLETED, "synthetic:tool",
        {"tool_name": "web_read", "call_id": f"read-{index}",
         "arguments": f'{{"url":"https://example.invalid/page/{index}"}}'},
        PrivacyClassification.REDACTED,
    ) for index in range(4))
    storage = SQLiteStorage(str(path))
    AgentCaptureService(storage).capture(replace(bundle, events=(*bundle.events, *calls)))
    storage.close()

    async def check_path():
        transport = httpx.ASGITransport(app=create_app(storage=f"sqlite:///{path}", tenant_id="local"))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            token = (await client.get("/api/setup/token")).json()["setupToken"]
            result = await client.post("/api/insights/run", headers={"X-Verdict-Setup": token})
            saved = await client.get("/api/insights")
            run = await client.get("/api/runs/r-local?tenant=local")
            return result, saved, run

    result, saved, run = asyncio.run(check_path())
    assert result.status_code == saved.status_code == run.status_code == 200
    assert result.json() == saved.json()
    assert result.json()["analysisState"]["analyzerVersion"] == "agent-insights-v7"
    assert not any(row["code"] == "possible_tool_loop" for row in saved.json()["findings"])
    assert len([event for event in run.json()["events"] if event["type"] == "tool_call"]) == 4


def test_concurrent_same_identity_analysis_recheck_publishes_the_returned_row(
    tmp_path, monkeypatch,
):
    url = f"sqlite:///{tmp_path / 'analysis-race.db'}"
    instant = datetime(2026, 10, 17, tzinfo=timezone.utc)

    class FrozenDatetime(datetime):
        @classmethod
        def now(cls, tz=None):
            return instant if tz is not None else instant.replace(tzinfo=None)

    monkeypatch.setattr(analysis_service, "datetime", FrozenDatetime)
    original_save = SQLiteStorage.save_deterministic_analysis_run
    entered, resume = Event(), Event()

    def delayed_save(self, run):
        if current_thread().name.startswith("delayed-analysis"):
            entered.set()
            assert resume.wait(10)
        return original_save(self, run)

    monkeypatch.setattr(SQLiteStorage, "save_deterministic_analysis_run", delayed_save)

    def build(fingerprint):
        return lambda: {"schema": "agent-insights-v2", "sourceActivity": [],
                        "_analysisInputFingerprint": fingerprint}

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="delayed-analysis") as pool:
        delayed = pool.submit(run_analysis, url, tenant="local", build=build("a" * 64))
        assert entered.wait(10)
        try:
            competing = run_analysis(url, tenant="local", build=build("a" * 64))
            newer = run_analysis(url, tenant="local", build=build("b" * 64))
            assert read_latest_analysis(url, tenant="local", empty_result={})[
                "analysisState"
            ]["analysisId"] == newer["analysisState"]["analysisId"]
        finally:
            resume.set()
        returned = delayed.result(timeout=10)
    assert returned["analysisState"]["analysisId"] == competing[
        "analysisState"
    ]["analysisId"]
    assert read_latest_analysis(url, tenant="local", empty_result={})[
        "analysisState"
    ]["analysisId"] == returned["analysisState"]["analysisId"]


def test_failed_analysis_remains_latest_after_reload_until_successful_recheck(tmp_path):
    url = f"sqlite:///{tmp_path / 'analysis-attempt.db'}"
    storage = SQLiteStorage(str(tmp_path / "analysis-attempt.db"))
    storage.replace_agent_run_bundle(_bundle(
        "local", datetime(2026, 10, 17, tzinfo=timezone.utc), with_turn=True,
    ))
    def build():
        return build_agent_insights_bundle(
            url, tenant="local", _include_input_fingerprint=True,
        )
    completed = run_analysis(url, tenant="local", build=build)
    failed = run_analysis(
        url, tenant="local",
        build=lambda: (_ for _ in ()).throw(RuntimeError("synthetic build failure")),
    )
    assert failed["analysisState"]["status"] == "error"
    latest = read_latest_analysis(url, tenant="local", empty_result={"scope": {}})
    assert latest["analysisState"]["analysisId"] == failed["analysisState"]["analysisId"]
    assert build_bundle(url, registry_tenant="local")["coverage"]["deterministicAnalysis"][
        "analysisId"
    ] == failed["analysisState"]["analysisId"]
    rechecked = run_analysis(url, tenant="local", build=build)
    assert rechecked["analysisState"]["analysisId"] == completed["analysisState"]["analysisId"]
    assert read_latest_analysis(url, tenant="local", empty_result={})["analysisState"][
        "analysisId"
    ] == rechecked["analysisState"]["analysisId"]
    assert build_bundle(url, registry_tenant="local")["coverage"]["deterministicAnalysis"][
        "analysisId"
    ] == rechecked["analysisState"]["analysisId"]
    storage.close()


def test_dashboard_latest_analysis_and_coverage_follow_terminal_attempt(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path / 'analysis-api.db'}"
    storage = SQLiteStorage(str(tmp_path / "analysis-api.db"))
    storage.replace_agent_run_bundle(_bundle(
        "local", datetime(2026, 10, 17, tzinfo=timezone.utc), with_turn=True,
    ))
    storage.close()
    original = dashboard_app.build_agent_insights_bundle

    async def request():
        transport = httpx.ASGITransport(app=create_app(storage=url, tenant_id="local"))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            token = (await client.get("/api/setup/token")).json()["setupToken"]
            headers = {"X-Verdict-Setup": token}
            first = (await client.post("/api/insights/run", headers=headers)).json()

            def fail_build(*args, **kwargs):
                raise RuntimeError("synthetic analysis fault")

            monkeypatch.setattr(dashboard_app, "build_agent_insights_bundle", fail_build)
            failed = (await client.post("/api/insights/run", headers=headers)).json()
            latest = (await client.get("/api/insights")).json()
            coverage = (await client.get("/api/data")).json()["coverage"]["deterministicAnalysis"]
            assert failed["analysisState"]["status"] == "error"
            assert latest["analysisState"]["analysisId"] == failed["analysisState"]["analysisId"]
            assert coverage["analysisId"] == failed["analysisState"]["analysisId"]
            monkeypatch.setattr(dashboard_app, "build_agent_insights_bundle", original)
            rechecked = (await client.post("/api/insights/run", headers=headers)).json()
            latest = (await client.get("/api/insights")).json()
            coverage = (await client.get("/api/data")).json()["coverage"]["deterministicAnalysis"]
            assert rechecked["analysisState"]["analysisId"] == first["analysisState"]["analysisId"]
            assert latest["analysisState"]["analysisId"] == rechecked["analysisState"]["analysisId"]
            assert coverage["analysisId"] == rechecked["analysisState"]["analysisId"]

    asyncio.run(request())


def test_same_count_trace_rewrite_and_revert_advance_tenant_revision(tmp_path):
    path = tmp_path / "trace-revision.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 10, 17, tzinfo=timezone.utc)
    trace = Trace(trace_id="same-trace", tenant_id="local", started_at=now,
                  prompt_redacted="synthetic request", response_redacted="synthetic reply")
    storage.insert_trace(trace)
    def build():
        return build_agent_insights_bundle(
            url, tenant="local", _include_input_fingerprint=True,
        )
    first = run_analysis(url, tenant="local", build=build)
    other_before = build_bundle(url, registry_tenant="other")["meta"]["evidenceRevision"]
    storage.insert_trace(replace(trace, error="synthetic provider error"))
    changed_meta = build_bundle(url, registry_tenant="local")["meta"]
    assert changed_meta["totalTraces"] == 1
    assert changed_meta["evidenceRevision"] > first["analysisState"]["verifiedRevision"]
    stale_coverage = build_bundle(url, registry_tenant="local")["coverage"][
        "deterministicAnalysis"
    ]
    assert stale_coverage["complete"] is True
    assert stale_coverage["needsRefresh"] is True
    second = run_analysis(url, tenant="local", build=build)
    assert second["analysisState"]["analysisId"] != first["analysisState"]["analysisId"]
    storage.insert_trace(trace)
    third = run_analysis(url, tenant="local", build=build)
    assert third["analysisState"]["analysisId"] == first["analysisState"]["analysisId"]
    assert third["analysisState"]["verifiedRevision"] > second["analysisState"]["verifiedRevision"]
    assert build_bundle(url, registry_tenant="local")["coverage"]["deterministicAnalysis"][
        "analysisId"
    ] == third["analysisState"]["analysisId"]
    assert build_bundle(url, registry_tenant="local")["coverage"]["deterministicAnalysis"][
        "needsRefresh"
    ] is False
    storage.insert_trace(replace(trace, trace_id="other-trace", tenant_id="other"))
    assert build_bundle(url, registry_tenant="local")["meta"]["evidenceRevision"] == third[
        "analysisState"
    ]["verifiedRevision"]
    assert build_bundle(url, registry_tenant="other")["meta"]["evidenceRevision"] > other_before
    storage.delete_trace("same-trace")
    assert build_bundle(url, registry_tenant="local")["meta"]["evidenceRevision"] > third[
        "analysisState"
    ]["verifiedRevision"]
    storage.close()


def test_trace_identity_cannot_be_reused_across_tenants(tmp_path):
    storage = SQLiteStorage(str(tmp_path / "tenant-trace.db"))
    trace = Trace(
        trace_id="shared-id", tenant_id="tenant-a",
        started_at=datetime(2026, 10, 17, tzinfo=timezone.utc),
        prompt_redacted="synthetic A", response_redacted="synthetic reply",
    )
    storage.insert_trace(trace)
    before = storage.get_evidence_revision("tenant-a")
    with pytest.raises(ValueError, match="tenant"):
        storage.insert_trace(replace(trace, tenant_id="tenant-b",
                                     response_redacted="synthetic B"))
    with pytest.raises(sqlite3.IntegrityError, match="tenant"):
        storage._conn.execute(
            "UPDATE traces SET tenant_id=? WHERE trace_id=?", ("tenant-b", trace.trace_id),
        )
    assert storage.get_trace(trace.trace_id).tenant_id == "tenant-a"
    assert storage.get_trace(trace.trace_id).response_redacted == "synthetic reply"
    assert storage.get_evidence_revision("tenant-a") == before
    assert storage.get_evidence_revision("tenant-b") == 0
    storage.replace_agent_run_bundle(_bundle(
        "tenant-a", datetime(2026, 10, 17, tzinfo=timezone.utc), with_turn=True,
    ))
    run_revision = storage.get_evidence_revision("tenant-a")
    with pytest.raises(sqlite3.IntegrityError, match="tenant"):
        storage._conn.execute(
            "UPDATE agent_runs SET tenant_id=? WHERE tenant_id=?",
            ("tenant-b", "tenant-a"),
        )
    assert storage.get_evidence_revision("tenant-a") == run_revision
    assert storage.get_evidence_revision("tenant-b") == 0
    storage.close()


def test_source_metadata_without_legacy_update_column_is_unknown(tmp_path):
    from verdict.dashboard.query import SQLiteSession

    connection = sqlite3.connect(tmp_path / "legacy-agent.db")
    connection.row_factory = sqlite3.Row
    connection.executescript("""
        CREATE TABLE import_sources (tenant_id TEXT,source_session_id TEXT,source_kind TEXT);
        CREATE TABLE agent_runs (tenant_id TEXT,run_id TEXT,source_session_id TEXT,started_at TEXT);
        CREATE TABLE agent_turns (tenant_id TEXT);
        CREATE TABLE agent_events (tenant_id TEXT);
        INSERT INTO import_sources VALUES ('local','s-local','codex');
        INSERT INTO agent_runs VALUES ('local','r-local','s-local','2026-10-17T10:00:00+00:00');
    """)
    metadata = agent_evidence_queries.source_metadata(SQLiteSession(connection), "local")
    assert metadata["available"] == 1
    assert metadata["lastStoredAt"] is None
    assert metadata["agents"] == []
    connection.close()


def test_dashboard_agent_groups_are_tenant_scoped_and_bounded(tmp_path):
    path = tmp_path / "agent-groups.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 10, 17, tzinfo=timezone.utc)
    for index, (tenant, name) in enumerate((
        ("local", "researcher"), ("local", "researcher"),
        ("local", "writer"), ("other", "private-agent"),
    )):
        original = _bundle(tenant, now)
        source_id = f"source-{tenant}-{index}"
        storage.replace_agent_run_bundle(replace(
            original,
            session=replace(original.session, source_session_id=source_id,
                            source_locator_hash=f"{index + 1:064x}"),
            run=replace(original.run, run_id=f"run-{tenant}-{index}",
                        source_session_id=source_id, agent_name=name),
        ))
    local = build_bundle(url, registry_tenant="local")["meta"]
    other = build_bundle(url, registry_tenant="other")["meta"]
    assert local["agentRunAgents"] == [
        {"agentName": "researcher", "runs": 2},
        {"agentName": "writer", "runs": 1},
    ]
    assert local["agentRunAgentsTruncated"] is False
    assert other["agentRunAgents"] == [{"agentName": "private-agent", "runs": 1}]
    storage.close()


def test_group_selection_filters_the_tenant_scoped_run_list(tmp_path):
    path = tmp_path / "filtered-runs.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 10, 17, tzinfo=timezone.utc)
    for index, (tenant, source, agent) in enumerate((
        ("local", "codex", "researcher"),
        ("local", "custom-agent", "writer"),
        ("local", "custom-agent", "researcher"),
        ("other", "codex", "researcher"),
    )):
        original = _bundle(tenant, now)
        source_id = f"source-{tenant}-{index}"
        storage.replace_agent_run_bundle(replace(
            original,
            session=replace(original.session, source_session_id=source_id,
                            source_kind=source, source_locator_hash=f"{index + 1:064x}"),
            run=replace(original.run, run_id=f"run-{tenant}-{index}",
                        source_session_id=source_id, agent_name=agent),
        ))
    by_source = build_agent_runs_bundle(url, tenant="local", view="list", source_kind="codex")
    by_agent = build_agent_runs_bundle(url, tenant="local", view="list", agent_name="researcher")
    exact_group = build_agent_runs_bundle(
        url, tenant="local", view="list", source_kind="codex", agent_name="researcher",
    )
    assert by_source["summary"]["available"] == 1
    assert [run["runId"] for run in by_source["runs"]] == ["run-local-0"]
    assert {run["runId"] for run in by_agent["runs"]} == {"run-local-0", "run-local-2"}
    assert [run["runId"] for run in exact_group["runs"]] == ["run-local-0"]
    assert by_source["selectedRun"]["runId"] == "run-local-0"
    with pytest.raises(ValueError, match="group filter"):
        build_agent_runs_bundle(url, tenant="local", view="list", source_kind="x" * 257)
    with pytest.raises(ValueError, match="group filter"):
        build_agent_runs_bundle(url, tenant="local", view="list", source_kind="codex",
                                run_ids=("run-local-1",))
    async def read_exact_group():
        transport = httpx.ASGITransport(app=create_app(storage=url, tenant_id="local"))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.get("/api/runs?view=list&source_kind=codex&agent_name=researcher")

    response = asyncio.run(read_exact_group())
    assert response.status_code == 200
    assert [run["runId"] for run in response.json()["runs"]] == ["run-local-0"]
    storage.close()


def test_run_detail_links_only_recorded_children_in_same_tenant(tmp_path):
    path = tmp_path / "agent-family.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 10, 17, tzinfo=timezone.utc)
    parent = _bundle("local", now)
    child = replace(parent, run=replace(parent.run, run_id="child-local",
                                        parent_run_id=parent.run.run_id, agent_name="researcher"))
    sibling = replace(parent, run=replace(parent.run, run_id="child-local-2",
                                          parent_run_id=parent.run.run_id, agent_name="writer"))
    orphan = replace(parent, run=replace(parent.run, run_id="orphan-local",
                                         parent_run_id="missing-local", agent_name="writer"))
    foreign = _bundle("other", now)
    foreign_child = replace(foreign, run=replace(foreign.run, run_id="child-other",
                                               parent_run_id=parent.run.run_id))
    for bundle in (parent, child, sibling, orphan, foreign_child):
        storage.replace_agent_run_bundle(bundle)
    report = build_agent_run_detail(f"sqlite:///{path}", tenant="local", run_id=parent.run.run_id)
    assert report["children"] == [
        {"runId": "child-local", "agentName": "researcher",
         "status": "unknown", "startedAt": now.isoformat()},
        {"runId": "child-local-2", "agentName": "writer",
         "status": "unknown", "startedAt": now.isoformat()},
    ]
    assert report["childrenTruncated"] is False
    assert report["parentAvailable"] is None
    assert build_agent_run_detail(f"sqlite:///{path}", tenant="local", run_id="child-local")["parentAvailable"] is True
    assert build_agent_run_detail(f"sqlite:///{path}", tenant="local", run_id="orphan-local")["parentAvailable"] is False
    assert build_agent_run_detail(f"sqlite:///{path}", tenant="other", run_id="child-other")["parentAvailable"] is False
    storage.close()


def test_run_and_session_list_eligibility_matches_their_preview(tmp_path):
    path = tmp_path / "eligibility.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 10, 11, tzinfo=timezone.utc)
    bundle = _bundle("local", now, with_turn=True, source_kind="synthetic-test-agent")
    storage.replace_agent_run_bundle(replace(bundle, turns=(replace(
        bundle.turns[0], final_response_redacted="synthetic " * 900,
    ),)))
    config = {"scope": "run", "runId": "r-local", "provider": "anthropic",
              "model": "claude-haiku-4-5", "maxOutputTokens": 256,
              "rubric": {"name": "task_review", "version": "1", "dimensions": [{
                  "name": "completion", "description": "Did the recorded work meet the stated task?",
              }]}}
    run_preview = preview_scoped(storage, tenant="local", config=config)
    run = build_agent_runs_bundle(url, tenant="local")["runs"][0]
    assert run["scopedEvaluationEligible"] is (run_preview["plannedCalls"] == 1)
    assert run["scopedEvaluationUnavailableReason"] == run_preview["unavailableReason"]
    session_config = {**config, "scope": "session", "sessionId": "s-local",
                      "sourceKind": "synthetic-test-agent"}
    session_config.pop("runId")
    session_preview = preview_scoped(storage, tenant="local", config=session_config,
                                     storage_url=url)
    report = build_agent_session_bundle(
        url, tenant="local", source_kind="synthetic-test-agent", session_id="s-local",
    )
    assert report["scopedEvaluationEligible"] is (session_preview["plannedCalls"] == 1)
    assert report["scopedEvaluationUnavailableReason"] == session_preview["unavailableReason"]
    assert run_preview["unavailableReason"] == session_preview["unavailableReason"] == "evidence_limit"
    eligible_path = tmp_path / "eligible.db"
    eligible_url = f"sqlite:///{eligible_path}"
    eligible_storage = SQLiteStorage(str(eligible_path))
    eligible_storage.replace_agent_run_bundle(bundle)
    run_preview = preview_scoped(eligible_storage, tenant="local", config=config)
    run = build_agent_runs_bundle(eligible_url, tenant="local")["runs"][0]
    report = build_agent_session_bundle(
        eligible_url, tenant="local", source_kind="synthetic-test-agent", session_id="s-local",
    )
    session_preview = preview_scoped(eligible_storage, tenant="local", config=session_config,
                                     storage_url=eligible_url)
    assert run["scopedEvaluationEligible"] is True
    assert report["scopedEvaluationEligible"] is True
    assert run_preview["plannedCalls"] == session_preview["plannedCalls"] == 1
    eligible_storage.close()
    storage.close()


def test_identical_scoped_execution_replays_stored_result_without_provider_call(tmp_path):
    path = tmp_path / "stored-replay.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle(
        "local", datetime(2026, 10, 11, tzinfo=timezone.utc), with_turn=True,
        source_kind="synthetic-test-agent",
    ))
    config = {"scope": "run", "runId": "r-local", "provider": "anthropic",
              "model": "claude-haiku-4-5", "maxOutputTokens": 256,
              "rubric": {"name": "task_review", "version": "1", "dimensions": [{
                  "name": "completion", "description": "Did the recorded work meet the stated task?",
              }]}}
    preview = preview_scoped(storage, tenant="local", config=config)

    class CountingProvider:
        name = "anthropic"
        base_url = "https://api.anthropic.com"
        supports_temperature = _IdentityOnlyProvider("anthropic").supports_temperature

        def __init__(self):
            self.calls = 0

        def complete(self, request):
            self.calls += 1
            return CompletionResponse(text=(
                '{"completion":{"reasoning":"[event:event-1] records the action",'
                '"verdict":"PASS"}}'
            ), input_tokens=10, output_tokens=10)

    provider = CountingProvider()
    approved = {**config, "planFingerprint": preview["planFingerprint"],
                "maxEstimatedUsd": preview["upperStaticListPriceUsd"]}
    first = execute_scoped(storage, storage_url=url, tenant="local", config=approved,
                           confirm_external_egress=True, provider=provider)
    second = execute_scoped(storage, storage_url=url, tenant="local", config=approved,
                            confirm_external_egress=True, provider=provider)
    assert provider.calls == 1
    assert second == first
    assert second["status"] == "completed"
    error_config = {**config, "rubric": {**config["rubric"], "version": "2"}}
    error_preview = preview_scoped(storage, tenant="local", config=error_config)

    class ErrorProvider(CountingProvider):
        def complete(self, request):
            self.calls += 1
            raise RuntimeError("synthetic provider error")

    failing = ErrorProvider()
    error_approved = {**error_config, "planFingerprint": error_preview["planFingerprint"],
                      "maxEstimatedUsd": error_preview["upperStaticListPriceUsd"]}
    first_error = execute_scoped(storage, storage_url=url, tenant="local", config=error_approved,
                                 confirm_external_egress=True, provider=failing)
    second_error = execute_scoped(storage, storage_url=url, tenant="local", config=error_approved,
                                  confirm_external_egress=True, provider=failing)
    assert failing.calls == 1
    assert first_error == second_error
    assert first_error["status"] == "error"
    storage.close()


def test_cancelled_and_preflight_failed_approval_can_be_queued_again(tmp_path, monkeypatch):
    path = tmp_path / "approval-requeue.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle(
        "local", datetime(2026, 10, 11, tzinfo=timezone.utc), with_turn=True,
        source_kind="synthetic-test-agent",
    ))
    config = {"scope": "run", "runId": "r-local", "provider": "anthropic",
              "model": "claude-haiku-4-5", "maxOutputTokens": 256,
              "rubric": {"name": "task_review", "version": "1", "dimensions": [{
                  "name": "completion", "description": "Did the recorded work meet the stated task?",
              }]}}
    preview = preview_scoped(storage, tenant="local", config=config)
    approved = {**config, "planFingerprint": preview["planFingerprint"]}

    def queue():
        return schedule_scoped_once(
            storage, storage_url=url, tenant="local", config=approved,
            max_estimated_usd=1, confirm_persistent_egress=True,
        )

    first = queue()
    cancel_scheduled_once(url, tenant="local", job_id=first["jobId"],
                          expected_revision=first["revision"])
    second = queue()
    assert second["jobId"] != first["jobId"]
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-test-key")
    from verdict_eval.providers import AnthropicAdapter as installed_adapter

    def missing_sdk(*args, **kwargs):
        if kwargs.get("api_key") == "unused-preview-key":
            return installed_adapter(*args, **kwargs)
        raise ImportError("synthetic missing provider extra")

    monkeypatch.setattr("verdict_eval.providers.AnthropicAdapter", missing_sdk)
    preflight = run_scheduled_once(url, tenant="local")
    assert preflight["status"] == "cancelled"
    assert preflight["reason"] == "preflight_failed"
    assert ControlStore(url).history("local", "scheduled_evaluation", second["jobId"])[0]["state"] == "cancelled"
    third = queue()
    assert third["jobId"] not in {first["jobId"], second["jobId"]}
    monkeypatch.setattr(
        "verdict.dashboard.scoped_evaluation.execute_scoped",
        lambda *args, **kwargs: pytest.fail("provider execution must not start before preflight"),
    )
    monkeypatch.setattr(
        "verdict_eval.providers.AnthropicAdapter",
        lambda *args, **kwargs: (_ for _ in ()).throw(ImportError("synthetic missing SDK")),
    )
    missing_during_plan = run_scheduled_once(url, tenant="local")
    assert missing_during_plan["reason"] == "preflight_failed"
    assert missing_during_plan["status"] == "cancelled"
    monkeypatch.setattr("verdict_eval.providers.AnthropicAdapter", installed_adapter)
    fourth = queue()
    assert fourth["jobId"] not in {first["jobId"], second["jobId"], third["jobId"]}
    storage.close()


def test_run_detail_shows_current_native_turn_scores_without_cross_tenant_leak(tmp_path):
    path = tmp_path / "turn-scores.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 8, 31, tzinfo=timezone.utc)
    local = _bundle("local", now, with_turn=True)
    other = _bundle("other", now, with_turn=True)
    storage.replace_agent_run_bundle(local)
    storage.replace_agent_run_bundle(other)
    result = AgentTurnJudgment(
        tenant_id="local", run_id="r-local", turn_id="turn",
        evaluator_fingerprint="a" * 64,
        evidence_fingerprint=turn_evidence_fingerprint(local.turns[0]),
        evaluator_provider="anthropic", evaluator_config={}, judge_models=["test"],
        expected_dimensions=["relevance"], rubric_name="test", rubric_version="1",
        dimensions=[DimensionScore("relevance", Verdict.PASS, "ok", "test")],
    )
    assert storage.save_agent_turn_judgment_if_current(result) == "saved"
    storage.close()
    visible = build_agent_run_detail(path, tenant="local", run_id="r-local")
    hidden = build_agent_run_detail(path, tenant="other", run_id="r-other")
    assert visible["turns"][0]["evaluation"]["status"] == "completed"
    assert hidden["turns"][0]["evaluation"] is None
    assert "request" not in json.dumps(visible["turns"][0]["evaluation"])
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(replace(local, turns=(replace(
        local.turns[0], final_response_redacted="response extended",
    ),)))
    storage.close()
    stale = build_agent_run_detail(path, tenant="local", run_id="r-local")
    assert stale["turns"][0]["evaluation"] is None


def test_run_detail_batches_tool_metadata_for_turn_page(tmp_path, monkeypatch):
    path = tmp_path / "detail-batch.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 8, 31, tzinfo=timezone.utc)
    bundle = _bundle("local", now, with_turn=True)
    turns = tuple(replace(bundle.turns[0], turn_id=f"turn-{index}", sequence=index)
                  for index in range(50))
    storage.replace_agent_run_bundle(replace(bundle, turns=turns, events=()))
    storage.close()

    event_queries = []
    original = dashboard_query.SQLiteSession.execute

    def counted(self, query, params=()):
        if "AS is_error" in query and "FROM agent_events" in query:
            event_queries.append(query)
        return original(self, query, params)

    monkeypatch.setattr(dashboard_query.SQLiteSession, "execute", counted)
    detail = build_agent_run_detail(path, tenant="local", run_id="r-local", turn_limit=50)
    assert len(detail["turns"]) == 50
    assert len(event_queries) == 1


def test_run_detail_shows_only_current_tool_count_judgment(tmp_path):
    path = tmp_path / "turn-tool-scores.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 8, 31, tzinfo=timezone.utc)
    bundle = _bundle("local", now, with_turn=True)
    call = AgentEvent(
        "call", "turn", 2, now, AgentEventType.TOOL_CALL,
        ExecutionStatus.COMPLETED, "sdk",
        {"tool_name": "secret_tool", "call_id": "secret_id", "arguments": "private",
         "tool_origin": "mcp"},
        PrivacyClassification.REDACTED,
    )
    with_call = replace(bundle, events=(*bundle.events, call))
    storage.replace_agent_run_bundle(with_call)
    [(turn, _status, counts)], _ = storage.list_agent_turn_evaluation_candidates(
        "local", "c" * 64, tool_evidence=True,
    )
    judgment = AgentTurnJudgment(
        tenant_id="local", run_id="r-local", turn_id="turn",
        evaluator_fingerprint="c" * 64,
        evidence_fingerprint=turn_evidence_fingerprint(turn, counts),
        evaluator_provider="anthropic", evaluator_config={
            "tool_evidence_mode": "counts_v1",
            "tool_evidence_template": TurnToolCounts.PROMPT_TEMPLATE,
        },
        judge_models=["test"], expected_dimensions=["relevance"],
        rubric_name="quality", rubric_version="1",
        dimensions=[DimensionScore("relevance", Verdict.PASS, "ok", "test")],
    )
    assert storage.save_agent_turn_judgment_if_current(judgment) == "saved"
    storage.close()
    visible = build_agent_run_detail(path, tenant="local", run_id="r-local")
    assert visible["turns"][0]["evaluation"]["toolEvidence"] == "counts_v1"
    assert visible["turns"][0]["evaluation"]["toolCounts"] == {
        "calls": 1, "results": 0, "errorResults": 0, "unknownResults": 0,
        "mcpCalls": 1, "applicationCalls": 0, "providerHostedCalls": 0,
        "originNotCapturedCalls": 0, "originUnusableCalls": 0,
    }
    assert "secret_tool" not in json.dumps(visible["turns"][0]["evaluation"])
    corrupt = json.loads(agent_turn_judgment_to_json(judgment))
    corrupt["evaluator_config"]["tool_evidence_mode"] = []
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE agent_turn_judgments SET result_json=?",
                           (json.dumps(corrupt),))
    assert build_agent_run_detail(path, tenant="local", run_id="r-local")["turns"][0]["evaluation"] is None

    async def detail_after_corruption():
        transport = httpx.ASGITransport(app=create_app(storage=f"sqlite:///{path}", tenant_id="local"))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.get("/api/runs/r-local")

    response = asyncio.run(detail_after_corruption())
    assert response.status_code == 200
    assert response.json()["turns"][0]["evaluation"] is None
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE agent_turn_judgments SET result_json=?",
                           (agent_turn_judgment_to_json(judgment),))
    storage = SQLiteStorage(str(path))
    result = AgentEvent(
        "result", "turn", 3, now, AgentEventType.TOOL_RESULT,
        ExecutionStatus.FAILED, "sdk",
        {"tool_name": "secret_tool", "call_id": "secret_id", "is_error": True,
         "result": "private"}, PrivacyClassification.REDACTED,
    )
    storage.replace_agent_run_bundle(replace(bundle, events=(*bundle.events, call, result)))
    storage.close()
    stale = build_agent_run_detail(path, tenant="local", run_id="r-local")
    assert stale["turns"][0]["evaluation"] is None


def test_run_detail_counts_but_never_displays_malformed_tool_origin(tmp_path):
    path = tmp_path / "malformed-tool-origin.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 9, 23, tzinfo=timezone.utc)
    bundle = _bundle("local", now, with_turn=True)
    call = AgentEvent(
        "call", "turn", 2, now, AgentEventType.TOOL_CALL,
        ExecutionStatus.COMPLETED, "sdk",
        {"tool_name": "visible-tool", "tool_origin": "application"},
        PrivacyClassification.REDACTED,
    )
    storage.replace_agent_run_bundle(replace(bundle, events=(*bundle.events, call)))
    storage.close()
    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE agent_events SET attributes_json=? WHERE event_id='call'",
            ('{"tool_name":"visible-tool",'
             '"tool_origin":{"private":"ORIGIN_PAYLOAD_CANARY"},'
             '"tool_origin":"application"}',),
        )
    storage = SQLiteStorage(str(path))
    with pytest.raises(ValueError, match="duplicate tool_origin"):
        storage.get_agent_run_bundle("local", "r-local")
    storage.close()
    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE agent_events SET attributes_json=? WHERE event_id IN ('event-1','event-2')",
            (json.dumps({"tool_origin": "NON_TOOL_ORIGIN_CANARY"}),),
        )
    storage = SQLiteStorage(str(path))
    [(turn, _status, counts)], _ = storage.list_agent_turn_evaluation_candidates(
        "local", "d" * 64, tool_evidence=True,
    )
    assert counts.origin_unusable_calls == 1
    judgment = AgentTurnJudgment(
        tenant_id="local", run_id="r-local", turn_id="turn",
        evaluator_fingerprint="d" * 64,
        evidence_fingerprint=turn_evidence_fingerprint(turn, counts),
        evaluator_provider="anthropic", evaluator_config={
            "tool_evidence_mode": "counts_v1",
            "tool_evidence_template": TurnToolCounts.PROMPT_TEMPLATE,
        },
        judge_models=["test"], expected_dimensions=["relevance"],
        rubric_name="quality", rubric_version="1",
        dimensions=[DimensionScore("relevance", Verdict.PASS, "ok", "test")],
    )
    assert storage.save_agent_turn_judgment_if_current(judgment) == "saved"
    storage.close()

    visible = build_agent_run_detail(path, tenant="local", run_id="r-local")
    serialized = json.dumps(visible)
    assert visible["turns"][0]["evaluation"]["toolCounts"]["originUnusableCalls"] == 1
    call_event = next(event for event in visible["events"] if event["eventId"] == "call")
    assert "tool_origin" not in call_event["attributes"]
    assert "ORIGIN_PAYLOAD_CANARY" not in serialized
    assert "NON_TOOL_ORIGIN_CANARY" not in serialized
    assert all(
        "tool_origin" not in event["attributes"]
        for event in visible["events"]
        if event["eventId"] in {"event-1", "event-2"}
    )


@pytest.mark.parametrize(
    "event_type",
    [item.value for item in AgentEventType if item is not AgentEventType.TOOL_CALL],
)
def test_dashboard_strips_tool_origin_from_every_non_call_event(event_type: str) -> None:
    attributes = _dashboard_agent_event_attributes(
        event_type,
        json.dumps({"tool_origin": "NON_CALL_ORIGIN_CANARY", "visible": "ok"}),
    )

    assert attributes == {"visible": "ok"}


def test_sqlite_blob_origin_is_unusable_for_preview_currentness_and_dashboard(tmp_path):
    path = tmp_path / "blob-tool-origin.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 9, 23, tzinfo=timezone.utc)
    bundle = _bundle("local", now, with_turn=True)
    call = AgentEvent(
        "call", "turn", 2, now, AgentEventType.TOOL_CALL,
        ExecutionStatus.COMPLETED, "sdk",
        {"tool_name": "visible-tool", "tool_origin": "application"},
        PrivacyClassification.REDACTED,
    )
    result = AgentEvent(
        "result", "turn", 3, now, AgentEventType.TOOL_RESULT,
        ExecutionStatus.COMPLETED, "sdk",
        {"tool_name": "visible-tool", "is_error": False},
        PrivacyClassification.REDACTED,
    )
    storage.replace_agent_run_bundle(replace(bundle, events=(*bundle.events, call, result)))
    storage._conn.execute(
        "UPDATE agent_events SET attributes_json=? WHERE event_id='call'",
        (sqlite3.Binary(b'{"tool_origin":"mcp"}'),),
    )
    storage._conn.execute(
        "UPDATE agent_events SET attributes_json=? WHERE event_id='result'",
        (sqlite3.Binary(b'{"is_error":true}'),),
    )

    [(turn, _status, counts)], _ = storage.list_agent_turn_evaluation_candidates(
        "local", "e" * 64, tool_evidence=True,
    )
    assert counts.mcp_calls == 0
    assert counts.origin_unusable_calls == 1
    assert counts.error_results == 0
    assert counts.unknown_results == 1
    false_mcp_counts = replace(counts, mcp_calls=1, origin_unusable_calls=0)
    stale = AgentTurnJudgment(
        tenant_id="local", run_id="r-local", turn_id="turn",
        evaluator_fingerprint="e" * 64,
        evidence_fingerprint=turn_evidence_fingerprint(turn, false_mcp_counts),
        evaluator_provider="anthropic", evaluator_config={
            "tool_evidence_mode": "counts_v1",
            "tool_evidence_template": TurnToolCounts.PROMPT_TEMPLATE,
        },
        judge_models=["test"], expected_dimensions=["relevance"],
        rubric_name="quality", rubric_version="1",
        dimensions=[DimensionScore("relevance", Verdict.PASS, "ok", "test")],
    )
    assert storage.save_agent_turn_judgment_if_current(stale) == "stale"
    judgment = AgentTurnJudgment(
        tenant_id="local", run_id="r-local", turn_id="turn",
        evaluator_fingerprint="e" * 64,
        evidence_fingerprint=turn_evidence_fingerprint(turn, counts),
        evaluator_provider="anthropic", evaluator_config={
            "tool_evidence_mode": "counts_v1",
            "tool_evidence_template": TurnToolCounts.PROMPT_TEMPLATE,
        },
        judge_models=["test"], expected_dimensions=["relevance"],
        rubric_name="quality", rubric_version="1",
        dimensions=[DimensionScore("relevance", Verdict.PASS, "ok", "test")],
    )
    assert storage.save_agent_turn_judgment_if_current(judgment) == "saved"
    storage.close()

    visible = build_agent_run_detail(path, tenant="local", run_id="r-local")
    assert visible["turns"][0]["evaluation"]["toolCounts"]["mcpCalls"] == 0
    assert visible["turns"][0]["evaluation"]["toolCounts"]["originUnusableCalls"] == 1
    blob_events = [
        event for event in visible["events"] if event["eventId"] in {"call", "result"}
    ]
    assert all(event["attributes"] == {} for event in blob_events)


def test_sqlite_normalized_read_rejects_invalid_origin_without_changing_counts(tmp_path):
    path = tmp_path / "invalid-origin-read.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 9, 23, tzinfo=timezone.utc)
    bundle = _bundle("local", now, with_turn=True)
    call = AgentEvent(
        "call", "turn", 2, now, AgentEventType.TOOL_CALL,
        ExecutionStatus.COMPLETED, "sdk",
        {"tool_name": "visible-tool", "tool_origin": "application"},
        PrivacyClassification.REDACTED,
    )
    storage.replace_agent_run_bundle(replace(bundle, events=(*bundle.events, call)))
    storage._conn.execute(
        "UPDATE agent_events SET attributes_json=? WHERE event_id='call'",
        (json.dumps({"tool_origin": {"private": "CANARY"}}),),
    )

    [(_turn, _status, before)], _ = storage.list_agent_turn_evaluation_candidates(
        "local", "f" * 64, tool_evidence=True,
    )
    assert before.origin_unusable_calls == 1
    with pytest.raises(ValueError, match="invalid tool_origin"):
        storage.get_agent_run_bundle("local", "r-local")
    [(_turn, _status, after)], _ = storage.list_agent_turn_evaluation_candidates(
        "local", "f" * 64, tool_evidence=True,
    )
    assert after == before
    storage.close()


def test_run_detail_labels_latest_turn_evaluator_and_filters_exact_identity(tmp_path):
    path = tmp_path / "multi-evaluator.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 8, 31, tzinfo=timezone.utc)
    bundle = _bundle("local", now, with_turn=True)
    storage.replace_agent_run_bundle(bundle)
    for fingerprint, version, when in (("a" * 64, "one", now),
                                       ("b" * 64, "two", now + timedelta(seconds=1))):
        assert storage.save_agent_turn_judgment_if_current(AgentTurnJudgment(
            tenant_id="local", run_id="r-local", turn_id="turn",
            evaluator_fingerprint=fingerprint,
            evidence_fingerprint=turn_evidence_fingerprint(bundle.turns[0]),
            evaluator_provider="anthropic", evaluator_config={}, judge_models=["test"],
            expected_dimensions=["relevance"], rubric_name="quality",
            rubric_version=version, evaluated_at=when,
            dimensions=[DimensionScore("relevance", Verdict.PASS, "ok", "test")],
        )) == "saved"
    storage.close()
    latest = build_agent_run_detail(path, tenant="local", run_id="r-local")
    exact = build_agent_run_detail(path, tenant="local", run_id="r-local",
                                   turn_evaluator_fingerprint="a" * 64)
    assert latest["turnEvaluationScope"]["mode"] == "latest_valid_bounded"
    assert latest["turnEvaluationScope"]["maxEvaluatorsPerTurn"] == 8
    assert latest["turns"][0]["evaluation"]["evaluatorFingerprint"] == "b" * 64
    assert latest["turns"][0]["evaluation"]["rubricVersion"] == "two"
    assert exact["turnEvaluationScope"]["mode"] == "exact_evaluator"
    assert exact["turnEvaluationScope"]["maxEvaluatorsPerTurn"] == 1
    assert exact["turns"][0]["evaluation"]["evaluatorFingerprint"] == "a" * 64
    assert exact["turns"][0]["evaluation"]["rubricVersion"] == "one"
    assert build_agent_run_detail(path, tenant="local", run_id="r-local",
                                  turn_evaluator_fingerprint="c" * 64)["turns"][0]["evaluation"] is None

    async def request_exact():
        transport = httpx.ASGITransport(app=create_app(storage=f"sqlite:///{path}", tenant_id="local"))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            exact_response = await client.get("/api/runs/r-local", params={
                "turn_evaluator_fingerprint": "a" * 64,
            })
            bad_response = await client.get("/api/runs/r-local", params={
                "turn_evaluator_fingerprint": "not-a-digest",
            })
            return exact_response, bad_response

    response, bad = asyncio.run(request_exact())
    assert response.status_code == 200
    assert response.json()["turns"][0]["evaluation"]["evaluatorFingerprint"] == "a" * 64
    assert bad.status_code == 400
    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE agent_turn_judgments SET result_json='[]' WHERE evaluator_fingerprint=?",
            ("b" * 64,),
        )
    fallback = build_agent_run_detail(path, tenant="local", run_id="r-local")
    assert fallback["turns"][0]["evaluation"]["evaluatorFingerprint"] == "a" * 64
    assert build_agent_run_detail(path, tenant="local", run_id="r-local",
                                  turn_evaluator_fingerprint="b" * 64)["turns"][0]["evaluation"] is None

    async def default_after_corruption():
        transport = httpx.ASGITransport(app=create_app(storage=f"sqlite:///{path}", tenant_id="local"))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.get("/api/runs/r-local")

    api_fallback = asyncio.run(default_after_corruption())
    assert api_fallback.status_code == 200
    assert api_fallback.json()["turns"][0]["evaluation"]["evaluatorFingerprint"] == "a" * 64


def test_malformed_stored_turn_result_does_not_break_run_detail(tmp_path):
    path = tmp_path / "malformed-evaluator.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 8, 31, tzinfo=timezone.utc)
    bundle = _bundle("local", now, with_turn=True)
    storage.replace_agent_run_bundle(bundle)
    result = AgentTurnJudgment(
        tenant_id="local", run_id="r-local", turn_id="turn",
        evaluator_fingerprint="a" * 64,
        evidence_fingerprint=turn_evidence_fingerprint(bundle.turns[0]),
        evaluator_provider="anthropic", evaluator_config={}, judge_models=["test"],
        expected_dimensions=["relevance"], rubric_name="test", rubric_version="1",
        dimensions=[DimensionScore("relevance", Verdict.PASS, "ok", "test")],
    )
    storage.save_agent_turn_judgment_if_current(result)
    storage._conn.execute("UPDATE agent_turn_judgments SET result_json='[]'")
    detail = build_agent_run_detail(path, tenant="local", run_id="r-local")
    assert detail["turns"][0]["evaluation"] is None
    original = json.loads(agent_turn_judgment_to_json(result))
    for change in ("invalid_model_list", "missing_score", "duplicate_score"):
        payload = json.loads(json.dumps(original))
        if change == "invalid_model_list":
            payload["judge_models"] = "not a list"
        elif change == "missing_score":
            payload["dimensions"] = []
        else:
            payload["dimensions"].append(payload["dimensions"][0])
        storage._conn.execute("UPDATE agent_turn_judgments SET result_json=?", (json.dumps(payload),))
        detail = build_agent_run_detail(path, tenant="local", run_id="r-local")
        assert detail["turns"][0]["evaluation"] is None
    storage.close()


def test_latest_turn_result_checks_only_bounded_newest_evaluator_slots(tmp_path):
    path = tmp_path / "bounded-evaluators.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 8, 31, tzinfo=timezone.utc)
    bundle = _bundle("local", now, with_turn=True)
    storage.replace_agent_run_bundle(bundle)
    for index in range(1, 10):
        fingerprint = f"{index:064x}"
        storage.save_agent_turn_judgment_if_current(AgentTurnJudgment(
            tenant_id="local", run_id="r-local", turn_id="turn",
            evaluator_fingerprint=fingerprint,
            evidence_fingerprint=turn_evidence_fingerprint(bundle.turns[0]),
            evaluator_provider="anthropic", evaluator_config={}, judge_models=["test"],
            expected_dimensions=["relevance"], rubric_name="test", rubric_version="1",
            dimensions=[DimensionScore("relevance", Verdict.PASS, "ok", "test")],
            evaluated_at=now + timedelta(seconds=index),
        ))
        if index > 1:
            storage._conn.execute(
                "UPDATE agent_turn_judgments SET result_json='[]' WHERE evaluator_fingerprint=?",
                (fingerprint,),
            )
    storage.close()
    bounded = build_agent_run_detail(path, tenant="local", run_id="r-local")
    assert bounded["turnEvaluationScope"]["maxEvaluatorsPerTurn"] == 8
    assert bounded["turns"][0]["evaluation"] is None
    exact = build_agent_run_detail(path, tenant="local", run_id="r-local",
                                   turn_evaluator_fingerprint=f"{1:064x}")
    assert exact["turns"][0]["evaluation"]["evaluatorFingerprint"] == f"{1:064x}"


def test_turn_result_latest_order_normalizes_timezone_offsets_in_sqlite(tmp_path):
    path = tmp_path / "offset-order.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 8, 31, tzinfo=timezone.utc)
    bundle = _bundle("local", now, with_turn=True)
    storage.replace_agent_run_bundle(bundle)
    for fingerprint, when in (
        ("a" * 64, datetime(2026, 8, 31, 10, tzinfo=timezone(timedelta(hours=2)))),
        ("b" * 64, datetime(2026, 8, 31, 9, tzinfo=timezone.utc)),
    ):
        assert storage.save_agent_turn_judgment_if_current(AgentTurnJudgment(
            tenant_id="local", run_id="r-local", turn_id="turn",
            evaluator_fingerprint=fingerprint,
            evidence_fingerprint=turn_evidence_fingerprint(bundle.turns[0]),
            evaluator_provider="anthropic", evaluator_config={}, judge_models=["test"],
            expected_dimensions=["relevance"], rubric_name="test", rubric_version="1",
            dimensions=[DimensionScore("relevance", Verdict.PASS, "ok", "test")],
            evaluated_at=when,
        )) == "saved"
    stored = storage._conn.execute(
        "SELECT evaluated_at FROM agent_turn_judgments ORDER BY evaluated_at DESC"
    ).fetchall()
    assert stored[0][0] == "2026-08-31T09:00:00+00:00"
    storage.close()
    detail = build_agent_run_detail(path, tenant="local", run_id="r-local")
    assert detail["turns"][0]["evaluation"]["evaluatorFingerprint"] == "b" * 64

    async def read_api():
        transport = httpx.ASGITransport(app=create_app(storage=f"sqlite:///{path}", tenant_id="local"))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.get("/api/runs/r-local")

    response = asyncio.run(read_api())
    assert response.status_code == 200
    assert response.json()["turns"][0]["evaluation"]["evaluatorFingerprint"] == "b" * 64


def test_agent_runs_api_exposes_typed_analysis_without_raw_envelopes(tmp_path):
    path = tmp_path / "runs.db"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(
        _bundle("local", datetime(2026, 8, 31, tzinfo=timezone.utc), with_turn=True)
    )
    storage.close()
    direct = build_agent_runs_bundle(path, tenant="local")

    async def request_runs():
        transport = httpx.ASGITransport(
            app=create_app(storage=f"sqlite:///{path}", tenant_id="local")
        )
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.get("/api/runs?tenant=local")

    response = asyncio.run(request_runs())
    assert response.status_code == 200
    assert response.json() == direct
    assert direct["summary"] == {"available": 1, "shown": 1}
    assert "turns" not in direct["runs"][0]
    assert "payload_json" not in json.dumps(direct)


def test_runs_api_leads_with_recorded_tool_failure_and_keeps_tenant_boundary(tmp_path):
    path = tmp_path / "run-actions.db"
    now = datetime(2026, 10, 19, tzinfo=timezone.utc)
    storage = SQLiteStorage(str(path))
    for tenant in ("local", "foreign"):
        bundle = _bundle(tenant, now, with_turn=True)
        call = AgentEvent(
            f"{tenant}-call", "turn", 2, now, AgentEventType.TOOL_CALL,
            ExecutionStatus.UNKNOWN, "synthetic:tool",
            {"tool_name": "shell", "call_id": f"{tenant}-1"},
        )
        result = AgentEvent(
            f"{tenant}-failure", "turn", 3, now, AgentEventType.TOOL_RESULT,
            ExecutionStatus.TIMED_OUT, "synthetic:result",
            {"tool_name": "shell", "call_id": f"{tenant}-1", "is_error": False},
        )
        gap = replace(call, event_id=f"{tenant}-gap", sequence=4,
                      attributes={"tool_name": "shell", "call_id": f"{tenant}-2"})
        storage.replace_agent_run_bundle(replace(bundle, events=(*bundle.events, call, result, gap)))
    storage.close()

    async def request_runs():
        transport = httpx.ASGITransport(
            app=create_app(storage=f"sqlite:///{path}", tenant_id="local")
        )
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.get("/api/runs?tenant=foreign")

    response = asyncio.run(request_runs())
    assert response.status_code == 200
    runs = response.json()["runs"]
    assert [run["runId"] for run in runs] == ["r-local"]
    assert [item["code"] for item in runs[0]["recommendations"][:2]] == [
        "review_tool_failure", "review_missing_tool_outcomes",
    ]
    assert runs[0]["recommendations"][0]["evidenceEventIds"] == ["local-failure"]


def test_runs_api_links_only_the_unmatched_call_beyond_first_twenty(tmp_path):
    path = tmp_path / "late-gap.db"
    now = datetime(2026, 10, 19, tzinfo=timezone.utc)
    bundle = _bundle("local", now, with_turn=True, source_kind="synthetic-test-agent")
    call = bundle.events[0]
    result = bundle.events[1]
    calls = tuple(replace(call, event_id=f"call-{index}", sequence=index,
                          event_type=AgentEventType.TOOL_CALL,
                          status=ExecutionStatus.UNKNOWN,
                          attributes={"tool_name": "shell", "call_id": f"c{index}"})
                  for index in range(21))
    results = tuple(replace(result, event_id=f"result-{index}",
                            sequence=21 + index, event_type=AgentEventType.TOOL_RESULT,
                            status=ExecutionStatus.COMPLETED,
                            attributes={"tool_name": "shell", "call_id": f"c{index}",
                                        "is_error": False})
                    for index in range(20))
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(replace(bundle, events=(*calls, *results)))
    storage.close()

    async def request_runs():
        transport = httpx.ASGITransport(
            app=create_app(storage=f"sqlite:///{path}", tenant_id="local")
        )
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return (await client.get("/api/runs"),
                    await client.get("/api/runs/r-local", params={
                        "event_id": "call-20", "event_limit": 1,
                    }))

    listing, detail = asyncio.run(request_runs())
    assert listing.status_code == detail.status_code == 200
    run = listing.json()["runs"][0]
    gap = next(item for item in run["findings"]
               if item["code"] == "tool_outcomes_incomplete")
    advice = next(item for item in run["recommendations"]
                  if item["code"] == "review_missing_tool_outcomes")
    assert gap["evidenceEventIds"] == advice["evidenceEventIds"] == ["call-20"]
    assert detail.json()["events"][0]["eventId"] == "call-20"


def test_run_detail_does_not_label_historical_boolean_exit_code_as_failure(tmp_path):
    path = tmp_path / "historical-boolean.db"
    now = datetime(2026, 10, 19, tzinfo=timezone.utc)
    bundle = _bundle("local", now, with_turn=True)
    command = replace(bundle.events[1], status=ExecutionStatus.COMPLETED,
                      attributes={"command": "synthetic-check", "exit_code": 0})
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(replace(bundle, events=(bundle.events[0], command)))
    storage.close()
    with sqlite3.connect(path) as connection:
        connection.execute("UPDATE agent_events SET attributes_json=? WHERE event_id=?",
                           ('{"command":"synthetic-check","exit_code":true}', "event-2"))

    async def request_detail():
        transport = httpx.ASGITransport(
            app=create_app(storage=f"sqlite:///{path}", tenant_id="local")
        )
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.get("/api/runs/r-local", params={"event_id": "event-2"})

    detail = asyncio.run(request_detail())
    assert detail.status_code == 200
    command_event = next(item for item in detail.json()["events"]
                         if item["eventId"] == "event-2")
    assert command_event["issueCode"] is None


def test_configured_dashboard_tenant_is_the_default_agent_run_scope(tmp_path):
    path = tmp_path / "configured-runs.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 8, 31, tzinfo=timezone.utc)
    storage.replace_agent_run_bundle(_bundle("customer-a", now, with_turn=True))
    storage.replace_agent_run_bundle(_bundle("customer-b", now, with_turn=True))
    storage.close()

    async def request_runs():
        app = create_app(storage=f"sqlite:///{path}", tenant_id="customer-a")
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return await client.get("/api/data"), await client.get("/api/runs")

    dashboard, runs = asyncio.run(request_runs())

    assert dashboard.status_code == 200
    assert dashboard.json()["meta"]["totalAgentRuns"] == 1
    assert runs.json()["summary"] == {"available": 1, "shown": 1}
    assert [item["runId"] for item in runs.json()["runs"]] == ["r-customer-a"]


def test_request_tenant_parameters_cannot_override_configured_workspace(tmp_path):
    path = tmp_path / "configured-authority.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 8, 31, tzinfo=timezone.utc)
    storage.replace_agent_run_bundle(_bundle("customer-a", now, with_turn=True))
    storage.replace_agent_run_bundle(_bundle("customer-b", now, with_turn=True))
    storage.close()

    async def requests():
        app = create_app(storage=f"sqlite:///{path}", tenant_id="customer-a")
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            token = (await client.get("/api/setup/token")).json()["setupToken"]
            return (
                await client.get("/api/runs", params={"tenant": "customer-b"}),
                await client.get(
                    "/api/runs/r-customer-b", params={"tenant": "customer-b"}
                ),
                await client.get("/api/registry", params={"tenant": "customer-b"}),
                await client.get("/api/insights", params={"tenant": "customer-b"}),
                await client.post(
                    "/api/insights/run",
                    params={"tenant": "customer-b"},
                    headers={"X-Verdict-Setup": token},
                ),
            )

    runs, detail, registry, before, analysis = asyncio.run(requests())

    assert [item["runId"] for item in runs.json()["runs"]] == ["r-customer-a"]
    assert detail.status_code == 404
    assert registry.json()["tenant"] == "customer-a"
    assert before.json()["analysisState"]["status"] == "never_run"
    assert analysis.status_code == 200
    storage = SQLiteStorage(str(path))
    assert storage.get_latest_deterministic_analysis_run(
        "customer-a", "agent-and-trace"
    ) is not None
    assert storage.get_latest_deterministic_analysis_run(
        "customer-b", "agent-and-trace"
    ) is None
    storage.close()


def test_trusted_host_tenant_state_overrides_process_configuration(tmp_path):
    path = tmp_path / "host-authority.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 8, 31, tzinfo=timezone.utc)
    storage.replace_agent_run_bundle(_bundle("customer-a", now, with_turn=True))
    storage.replace_agent_run_bundle(_bundle("customer-b", now, with_turn=True))
    storage.close()

    host = FastAPI()

    @host.middleware("http")
    async def authorize_tenant(request: Request, call_next):
        request.state.verdict_registry_tenant = "customer-b"
        return await call_next(request)

    host.mount(
        "/verdict",
        create_app(storage=f"sqlite:///{path}", tenant_id="customer-a"),
    )

    async def request_runs():
        transport = httpx.ASGITransport(app=host)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return await client.get(
                "/verdict/api/runs", params={"tenant": "customer-a"}
            )

    response = asyncio.run(request_runs())

    assert response.status_code == 200
    assert [item["runId"] for item in response.json()["runs"]] == ["r-customer-b"]


def test_invalid_trusted_host_tenant_is_rejected_consistently(tmp_path):
    path = tmp_path / "invalid-host-authority.db"
    SQLiteStorage(str(path)).close()
    host = FastAPI()

    @host.middleware("http")
    async def authorize_tenant(request: Request, call_next):
        request.state.verdict_registry_tenant = "a" * 129
        return await call_next(request)

    host.mount("/verdict", create_app(storage=f"sqlite:///{path}"))

    async def requests():
        transport = httpx.ASGITransport(app=host)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return await asyncio.gather(
                client.get("/verdict/api/data"),
                client.get("/verdict/api/registry"),
                client.get("/verdict/api/runs"),
                client.get("/verdict/api/insights"),
            )

    responses = asyncio.run(requests())

    assert [response.status_code for response in responses] == [400, 400, 400, 400]


def test_agent_run_detail_exposes_ordered_bounded_events_and_trace_links(tmp_path):
    path = tmp_path / "runs.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 8, 31, tzinfo=timezone.utc)
    trace = Trace(
        trace_id="trace-1", started_at=now, ended_at=now, provider="anthropic",
        request_model="claude-test", response_model="claude-test", input_tokens=7,
        output_tokens=11, prompt_redacted="request", response_redacted="I'm sorry, maybe.",
        tenant_id="local",
    )
    bundle = _bundle("local", now, with_turn=True, trace_link=True)
    bundle = replace(
        bundle,
        turns=(replace(
            bundle.turns[0],
            input_tokens=7,
            cached_input_tokens=4,
            output_tokens=11,
            total_tokens=18,
            token_usage_basis="claude_provider_response_sum",
            response_truncated=True,
        ),),
        events=(
            replace(bundle.events[0], producer_id="agent", producer_sequence=0),
            replace(bundle.events[1], producer_id="shell", producer_sequence=0),
        ),
    )
    AgentCaptureService(storage).capture(
        bundle, traces=(trace,),
    )
    storage.close()

    direct = build_agent_run_detail(path, tenant="local", run_id="r-local")

    async def request_detail():
        transport = httpx.ASGITransport(
            app=create_app(storage=f"sqlite:///{path}", tenant_id="local")
        )
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return (
                await client.get("/api/runs/r-local?tenant=local&event_limit=1"),
                await client.get(
                    "/api/runs/r-local?tenant=local&event_limit=1&event_id=event-2"
                ),
            )

    response, focused = asyncio.run(request_detail())
    assert response.status_code == 200
    assert [event["sequence"] for event in direct["events"]] == [0, 1]
    assert direct["turns"][0]["request"] == "request"
    assert direct["turns"][0]["tokenUsage"] == {
        "inputTokens": 7,
        "cachedInputTokens": 4,
        "cacheWriteInputTokens": None,
        "outputTokens": 11,
        "reasoningOutputTokens": None,
        "totalTokens": 18,
        "basis": "claude_provider_response_sum",
    }
    assert direct["turns"][0]["responseTruncated"] is True
    assert direct["events"][0]["traceId"] == "trace-1"
    assert direct["producerCount"] == 2
    assert {event["producerId"] for event in direct["events"]} == {"agent", "shell"}
    assert direct["events"][1]["attributes"] == {
        "command": "pytest", "exit_code": 1, "stdout": "failed"
    }
    assert response.json()["events"] == direct["events"][:1]
    assert response.json()["page"] == {
        "available": 2, "shown": 1, "offset": 0, "limit": 1, "truncated": True
    }
    assert [event["eventId"] for event in focused.json()["events"]] == ["event-2"]
    assert focused.json()["focusEventId"] == "event-2"
    assert focused.json()["page"]["offset"] == 1


def test_run_reads_withhold_malformed_foreign_trace_link_and_judgment(tmp_path):
    path = tmp_path / "foreign-trace-link.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 10, 19, tzinfo=timezone.utc)
    storage.replace_agent_run_bundle(_bundle("local", now, with_turn=True))
    storage.insert_trace(Trace(trace_id="foreign-trace", tenant_id="other", started_at=now,
                               prompt_redacted="foreign secret canary"))
    fingerprint = "f" * 64
    storage.insert_judgment(Judgment(
        judgment_id="foreign-judgment", trace_id="foreign-trace",
        evaluator_fingerprint=fingerprint,
        dimensions=[DimensionScore("foreign-quality", Verdict.FAIL)],
    ))
    # Simulate a malformed legacy link without weakening the validated capture API.
    storage._conn.execute(
        "UPDATE agent_events SET trace_id=? WHERE tenant_id=? AND run_id=? AND event_id=?",
        ("foreign-trace", "local", "r-local", "event-1"),
    )
    storage.close()

    async def request():
        transport = httpx.ASGITransport(app=create_app(storage=f"sqlite:///{path}", tenant_id="local"))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return (
                await client.get("/api/runs/r-local"),
                await client.get(f"/api/runs?view=list&evaluator_fingerprint={fingerprint}"),
            )

    detail_response, list_response = asyncio.run(request())
    assert detail_response.status_code == 200
    assert list_response.status_code == 200
    detail = detail_response.json()
    model_call = next(event for event in detail["events"] if event["eventId"] == "event-1")
    assert model_call["traceId"] is None
    assert model_call["judgment"] is None
    assert "foreign-quality" not in json.dumps(detail)
    run = list_response.json()["selectedRun"]
    assert run["evaluationCoverage"]["linkedTraces"] == 0
    assert run["evaluationCoverage"]["judged"] == 0
    assert build_agent_insights_bundle(path, tenant="local")["dataHealth"]["traceLinks"] == {
        "modelCalls": 1, "linked": 0, "unlinked": 1,
    }


def test_insights_foreign_link_change_has_new_immutable_analysis_identity(tmp_path):
    path = tmp_path / "foreign-link-analysis.db"
    url = f"sqlite:///{path}"
    now = datetime(2026, 10, 19, tzinfo=timezone.utc)
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle("local", now, with_turn=True))
    storage.insert_trace(Trace(trace_id="foreign", tenant_id="other", started_at=now))
    storage._conn.execute(
        "UPDATE agent_events SET trace_id=? WHERE tenant_id=? AND run_id=? AND event_id=?",
        ("foreign", "local", "r-local", "event-1"),
    )
    stored = storage.get_agent_run_bundle("local", "r-local")
    current = build_agent_insights_bundle(url, tenant="local", _include_input_fingerprint=True)
    old_hasher = hashlib.sha256()
    old_hasher.update(normalized_bundle_digest(stored).encode("ascii"))
    old_hasher.update(b"null")
    old_hasher.update(b"bounded-scope-v2\0")
    old_hasher.update(json.dumps(
        {"scanLimit": 10_000, "scope": current["scope"]},
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8"))
    old_fingerprint = old_hasher.hexdigest()
    assert current["_analysisInputFingerprint"] != old_fingerprint
    old_identity = hashlib.sha256(analysis_service._canonical({
        "tenant": "local", "scope": analysis_service.SCOPE_KEY,
        "version": analysis_service.ANALYZER_VERSION,
        "input": old_fingerprint, "status": "completed",
    })).hexdigest()
    old_result = {key: value for key, value in current.items() if not key.startswith("_")}
    old_result["dataHealth"]["traceLinks"] = {
        "modelCalls": 1, "linked": 1, "unlinked": 0,
    }
    storage.save_deterministic_analysis_run(DeterministicAnalysisRun(
        analysis_id=old_identity, tenant_id="local", scope_key=analysis_service.SCOPE_KEY,
        cutoff=now, completed_at=now, status=AnalysisRunStatus.COMPLETED,
        analyzer_version=analysis_service.ANALYZER_VERSION,
        input_fingerprint=old_fingerprint, result=old_result,
    ))
    storage.close()
    published = run_analysis(
        url, tenant="local", build=lambda: build_agent_insights_bundle(
            url, tenant="local", _include_input_fingerprint=True,
        ),
    )
    assert published["analysisState"]["analysisId"] != old_identity
    assert published["dataHealth"]["traceLinks"]["linked"] == 0


def test_postgres_run_reads_withhold_malformed_foreign_trace_link():
    import os

    from verdict.storage.postgres import PostgresStorage

    from packages.verdict.tests._postgres_test_safety import isolated_test_dsn, validate_test_dsn

    dsn, reason = validate_test_dsn(
        os.environ.get("VERDICT_TEST_POSTGRES_DSN"), allow_any_database=False,
    )
    if dsn is None:
        pytest.skip(reason)
    import psycopg

    now = datetime(2026, 10, 19, tzinfo=timezone.utc)
    with isolated_test_dsn(dsn) as storage_url:
        storage = PostgresStorage(storage_url)
        try:
            storage.replace_agent_run_bundle(_bundle("local", now, with_turn=True))
            storage.insert_trace(Trace(trace_id="foreign-trace", tenant_id="other", started_at=now))
            storage.insert_judgment(Judgment(
                judgment_id="foreign-judgment", trace_id="foreign-trace",
                evaluator_fingerprint="f" * 64,
                dimensions=[DimensionScore("foreign-quality", Verdict.FAIL)],
            ))
        finally:
            storage.close()
        with psycopg.connect(storage_url, autocommit=True) as connection:
            connection.execute(
                "UPDATE agent_events SET trace_id=%s WHERE tenant_id=%s AND run_id=%s AND event_id=%s",
                ("foreign-trace", "local", "r-local", "event-1"),
            )
        detail = build_agent_run_detail(storage_url, tenant="local", run_id="r-local")
        model_call = next(event for event in detail["events"] if event["eventId"] == "event-1")
        assert model_call["traceId"] is None
        assert model_call["judgment"] is None
        selected = build_agent_runs_bundle(
            storage_url, tenant="local", view="list", evaluator_fingerprint="f" * 64,
        )["selectedRun"]
        assert selected["evaluationCoverage"]["linkedTraces"] == 0
        assert selected["evaluationCoverage"]["judged"] == 0
        assert build_agent_insights_bundle(storage_url, tenant="local")["dataHealth"]["traceLinks"] == {
            "modelCalls": 1, "linked": 0, "unlinked": 1,
        }


def test_local_run_reads_keep_historical_tenantless_trace_link(tmp_path):
    tenant = "__verdict_local__"
    path = tmp_path / "tenantless-link.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 10, 19, tzinfo=timezone.utc)
    storage.replace_agent_run_bundle(_bundle(tenant, now, with_turn=True))
    storage.insert_trace(Trace(trace_id="legacy-trace", tenant_id=None, started_at=now))
    storage._conn.execute(
        "UPDATE agent_events SET trace_id=? WHERE tenant_id=? AND run_id=? AND event_id=?",
        ("legacy-trace", tenant, f"r-{tenant}", "event-1"),
    )
    storage.close()
    detail = build_agent_run_detail(path, tenant=tenant, run_id=f"r-{tenant}")
    assert detail["events"][0]["traceId"] == "legacy-trace"
    assert build_agent_insights_bundle(path, tenant=tenant)["dataHealth"]["traceLinks"] == {
        "modelCalls": 1, "linked": 1, "unlinked": 0,
    }


def test_run_detail_withholds_malformed_binary_trace_link(tmp_path):
    path = tmp_path / "binary-trace-link.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 10, 19, tzinfo=timezone.utc)
    storage.replace_agent_run_bundle(_bundle("local", now, with_turn=True))
    storage.close()
    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE agent_events SET trace_id=? WHERE tenant_id=? AND run_id=? AND event_id=?",
            (sqlite3.Binary(b"\xff"), "local", "r-local", "event-1"),
        )
    detail = build_agent_run_detail(path, tenant="local", run_id="r-local")
    model_call = next(event for event in detail["events"] if event["eventId"] == "event-1")
    assert model_call["traceId"] is None
    assert model_call["judgment"] is None


def test_agent_run_detail_redacts_historical_semantic_and_plural_credentials(tmp_path):
    path = tmp_path / "historical-redaction.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 8, 31, tzinfo=timezone.utc)
    storage.replace_agent_run_bundle(_bundle("local", now, with_turn=True))
    storage.close()
    canary = "opaque-historical-agent-canary"
    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE agent_events SET event_type=?,attributes_json=? "
            "WHERE tenant_id=? AND run_id=? AND event_id=?",
            (
                "context",
                json.dumps(
                    {
                        "name": "OIDCIDTokens",
                        "value": canary,
                        "api_keys": [canary],
                        "AWSSECRETACCESSKEYS": [canary],
                        "XAPIKeys": [canary],
                        "source": "historical",
                    }
                ),
                "local",
                "r-local",
                "event-2",
            ),
        )

    async def request_detail():
        transport = httpx.ASGITransport(
            app=create_app(storage=f"sqlite:///{path}", tenant_id="local")
        )
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return await client.get("/api/runs/r-local")

    response = asyncio.run(request_detail())

    assert response.status_code == 200
    assert canary not in response.text
    event = next(item for item in response.json()["events"] if item["eventId"] == "event-2")
    assert event["attributes"] == {
        "AWSSECRETACCESSKEYS": "<SECRET>",
        "XAPIKeys": "<SECRET>",
        "api_keys": "<SECRET>",
        "name": "OIDCIDTokens",
        "source": "historical",
        "value": "<SECRET>",
    }


def test_agent_run_detail_serves_multiple_maximum_size_turn_previews(tmp_path):
    path = tmp_path / "large-turns.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 8, 31, tzinfo=timezone.utc)
    bundle = _bundle("local", now, with_turn=True)
    maximum_preview = "x" * 65_536
    bundle = replace(
        bundle,
        turns=tuple(
            replace(
                bundle.turns[0],
                turn_id=f"turn-{sequence}",
                sequence=sequence,
                started_at=now + timedelta(seconds=sequence),
                ended_at=now + timedelta(seconds=sequence),
                user_request_redacted=maximum_preview,
                final_response_redacted=maximum_preview,
            )
            for sequence in range(8)
        ),
        events=(),
    )
    storage.replace_agent_run_bundle(bundle)
    storage.close()

    async def request_detail():
        transport = httpx.ASGITransport(
            app=create_app(storage=f"sqlite:///{path}", tenant_id="local")
        )
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return await client.get(
                "/api/runs/r-local?tenant=local&event_limit=1&turn_limit=20"
            )

    response = asyncio.run(request_detail())

    assert response.status_code == 200
    assert len(response.json()["turns"]) == 8
    assert all(len(turn["request"]) == 65_536 for turn in response.json()["turns"])
    assert all(len(turn["response"]) == 65_536 for turn in response.json()["turns"])


def test_agent_run_detail_reads_existing_schema_without_running_migrations(tmp_path):
    path = tmp_path / "existing.db"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(
        _bundle("local", datetime(2026, 8, 31, tzinfo=timezone.utc), with_turn=True)
    )
    storage.close()
    legacy_columns = (
        "tenant_id,turn_id,run_id,sequence,started_at,ended_at,status,"
        "user_request_redacted,final_response_redacted,request_state,response_state"
    )
    with sqlite3.connect(path) as connection:
        connection.execute("PRAGMA foreign_keys=OFF")
        connection.execute(
            """CREATE TABLE old_agent_turns (
                tenant_id TEXT NOT NULL, turn_id TEXT NOT NULL, run_id TEXT NOT NULL,
                sequence INTEGER NOT NULL, started_at TEXT NOT NULL, ended_at TEXT,
                status TEXT NOT NULL, user_request_redacted TEXT,
                final_response_redacted TEXT, request_state TEXT NOT NULL,
                response_state TEXT NOT NULL,
                PRIMARY KEY (tenant_id, run_id, turn_id),
                UNIQUE (tenant_id, run_id, sequence)
            )"""
        )
        connection.execute(
            f"INSERT INTO old_agent_turns ({legacy_columns}) "
            f"SELECT {legacy_columns} FROM agent_turns"
        )
        connection.execute("DROP TABLE agent_turns")
        connection.execute("ALTER TABLE old_agent_turns RENAME TO agent_turns")

    async def request_detail():
        transport = httpx.ASGITransport(
            app=create_app(storage=f"sqlite:///{path}", tenant_id="local")
        )
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return await client.get("/api/runs/r-local?tenant=local")

    response = asyncio.run(request_detail())

    assert response.status_code == 200
    [turn] = response.json()["turns"]
    assert turn["requestTruncated"] is False
    assert turn["responseTruncated"] is False
    assert turn["tokenUsage"] == {
        "inputTokens": None,
        "cachedInputTokens": None,
        "cacheWriteInputTokens": None,
        "outputTokens": None,
        "reasoningOutputTokens": None,
        "totalTokens": None,
        "basis": None,
    }


def test_agent_run_detail_does_not_reconstruct_a_whole_bundle(tmp_path, monkeypatch):
    path = tmp_path / "runs.db"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(
        _bundle("local", datetime(2026, 8, 31, tzinfo=timezone.utc), with_turn=True)
    )
    storage.close()
    monkeypatch.setattr(
        agent_evidence_queries,
        "bundle_from_normalized_rows",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("whole run read")),
    )

    detail = build_agent_run_detail(path, tenant="local", run_id="r-local", event_limit=1)

    assert detail["page"]["shown"] == 1
    assert detail["page"]["available"] == 2


def test_agent_run_detail_is_tenant_scoped_and_returns_not_found(tmp_path):
    path = tmp_path / "runs.db"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(
        _bundle("a", datetime(2026, 8, 31, tzinfo=timezone.utc), with_turn=True)
    )
    storage.close()

    async def request_detail():
        transport = httpx.ASGITransport(app=create_app(storage=f"sqlite:///{path}"))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.get("/api/runs/r-a?tenant=b")

    response = asyncio.run(request_detail())
    assert response.status_code == 404


def test_agent_insights_reports_dataset_wide_evidence_and_findings(tmp_path):
    path = tmp_path / "runs.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 8, 31, tzinfo=timezone.utc)
    trace = Trace(
        trace_id="trace-1", started_at=now, ended_at=now, provider="anthropic",
        request_model="claude-test", response_model="claude-test", input_tokens=7,
        output_tokens=11, prompt_redacted="prompt-evidence",
        response_redacted="I'm sorry, maybe.", tenant_id="local", cost_usd=0.001,
        tags={"verdict.agent_run_id": "r-local"},
        operation=Operation.CHAT, finish_reason="stop",
    )
    local_bundle = _bundle("local", now, with_turn=True, trace_link=True)
    local_bundle = replace(
        local_bundle,
        turns=(replace(
            local_bundle.turns[0],
            input_tokens=70,
            cached_input_tokens=50,
            output_tokens=30,
            total_tokens=100,
            token_usage_basis="codex_turn_delta",
        ),),
    )
    AgentCaptureService(storage).capture(local_bundle, traces=(trace,))
    storage.insert_trace(Trace(
        trace_id="trace-failed", started_at=now, ended_at=now, provider="openai",
        request_model="gpt-test", response_model="gpt-test",
        prompt_redacted="prompt", response_redacted=None, tenant_id="local",
        operation=Operation.TEXT_COMPLETION, error="provider unavailable",
        finish_reason="error",
    ))
    storage.close()

    report = build_agent_insights_bundle(path, tenant="local")

    async def request_insights():
        transport = httpx.ASGITransport(
            app=create_app(storage=f"sqlite:///{path}", tenant_id="local")
        )
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            before = await client.get("/api/insights?tenant=local")
            token = (await client.get("/api/setup/token")).json()["setupToken"]
            run = await client.post(
                "/api/insights/run?tenant=local",
                headers={"X-Verdict-Setup": token},
            )
            after = await client.get("/api/insights?tenant=local")
            return before, run, after

    before, response, after = asyncio.run(request_insights())
    assert before.json()["analysisState"]["status"] == "never_run"
    assert response.status_code == 200
    assert after.json() == response.json()
    persisted = response.json()
    assert persisted["analysisState"]["status"] == "completed"
    assert {key: value for key, value in persisted.items() if key != "analysisState"} == report
    assert report["schema"] == "agent-insights-v2"
    assert report["scope"] == {
        "availableRuns": 1, "analyzedRuns": 1, "partialRuns": 0, "complete": True,
        "traces": {"available": 2, "analyzed": 2, "complete": True},
    }
    assert report["dataHealth"]["counts"] == {"runs": 1, "turns": 1, "events": 2}
    assert report["dataHealth"]["eventTypes"] == {"command": 1, "model_call": 1}
    assert report["dataHealth"]["traceLinks"] == {
        "modelCalls": 1, "linked": 1, "unlinked": 0
    }
    assert report["reliability"]["commandFailures"] == 1
    assert report["reliability"]["traceOutcomes"] == {
        "ended_no_error_recorded": 1, "error_recorded": 1,
    }
    assert report["dataHealth"]["traceEvidence"] == {
        "promptPresent": 2,
        "responsePresent": 1,
        "judgeEligible": 1,
        "notEvaluable": 1,
        "notEvaluableReasons": {"provider_call_failed": 1},
    }
    assert report["dataHealth"]["traceOperations"] == {
        "chat": 1, "text_completion": 1,
    }
    assert report["dataHealth"]["traceFinishReasons"] == {"error": 1, "stop": 1}
    assert report["performance"]["modelCalls"] == 2
    assert report["performance"]["inputTokens"] == 7
    assert report["performance"]["outputTokens"] == 11
    assert report["behavior"]["capturedResponses"] == 1
    assert report["behavior"]["apologyStarts"] == 1
    assert report["behavior"]["hedges"] == 1
    assert report["sourceActivity"][0]["source"] == "synthetic-test-agent"
    assert report["sourceActivity"][0]["runs"] == 1
    assert report["sourceActivity"][0]["turns"] == 1
    assert report["sourceActivity"][0]["finalResponses"] == 1
    assert report["sourceActivity"][0]["totalTokens"] == 100
    assert report["sourceActivity"][0]["tokenUsageState"] == "complete"
    assert report["sourceActivity"][0]["runOutcomes"] == {"unknown": 1}
    command_finding = next(
        finding for finding in report["findings"] if finding["code"] == "command_failed"
    )
    assert command_finding["runIds"] == ["r-local"]
    assert command_finding["runIdsTruncated"] is False
    assert "prompt-evidence" not in json.dumps(report)
    assert "I'm sorry" not in json.dumps(report)


def test_insights_trace_evidence_states_include_unfinished_metadata(tmp_path):
    path = tmp_path / "insights-states.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 10, 19, tzinfo=timezone.utc)
    storage.replace_agent_run_bundle(_bundle("local", now, with_turn=True))
    for trace_id, ended_at, error in (
        ("ended-metadata", now, None),
        ("unfinished-metadata", None, None),
        ("provider-error", None, "timeout"),
        ("empty-error", now, ""),
    ):
        storage.insert_trace(Trace(
            trace_id=trace_id, started_at=now, ended_at=ended_at,
            provider="openai", request_model="test", tenant_id="local",
            error=error,
            prompt_redacted="question" if trace_id == "unfinished-metadata" else None,
            response_redacted="partial answer" if trace_id == "unfinished-metadata" else None,
        ))
    storage.close()
    insights = build_agent_insights_bundle(path, tenant="local")
    assert insights["reliability"]["traceOutcomes"] == {
        "ended_no_error_recorded": 1, "error_recorded": 2, "unfinished": 1,
    }
    assert sum(insights["reliability"]["traceOutcomes"].values()) == 4
    assert insights["dataHealth"]["traceEvidence"]["notEvaluableReasons"][
        "trace_unfinished"] == 1


def test_local_insights_include_tenantless_historical_imports(tmp_path):
    path = tmp_path / "historical.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 8, 31, tzinfo=timezone.utc)
    storage.insert_trace(Trace(
        trace_id="historical-trace", started_at=now, ended_at=now,
        provider="imported", request_model="historical-model",
        prompt_redacted="historical prompt", response_redacted="historical response",
        tenant_id=None,
    ))
    storage.close()

    local = build_agent_insights_bundle(path, tenant="__verdict_local__")
    unrelated = build_agent_insights_bundle(path, tenant="another-tenant")

    assert local["scope"]["traces"] == {
        "available": 1, "analyzed": 1, "complete": True,
    }
    assert local["behavior"]["capturedResponses"] == 1
    assert unrelated["scope"]["traces"] == {
        "available": 0, "analyzed": 0, "complete": True,
    }


def test_insights_reports_retries_captured_by_the_agent_sdk(tmp_path):
    path = tmp_path / "sdk.db"
    verdict.shutdown()
    verdict.init(
        storage=f"sqlite:///{path}",
        tenant_id="sdk-tenant",
        instrumentors=[],
    )
    try:
        with verdict.agent_run(name="support-agent") as run:
            with run.turn(user_input="retry the request") as turn:
                turn.record_retry(reason="rate limit", attempt=1)
                turn.record_test(command="pytest", exit_code=1, passed=2, failed=1)
                turn.set_output("done")
    finally:
        verdict.shutdown()

    report = build_agent_insights_bundle(path, tenant="sdk-tenant")

    [comparison] = report["sourceActivity"]
    assert comparison["source"] == "verdict_sdk"
    assert comparison["retries"] == 1
    assert comparison["retryState"] == "captured"
    assert comparison["testFailures"] == 1
    assert report["reliability"]["testFailures"] == 1


def test_trace_performance_never_falls_back_to_agent_event_usage(tmp_path):
    path = tmp_path / "source-only.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 8, 31, tzinfo=timezone.utc)
    storage.replace_agent_run_bundle(_bundle("local", now, with_turn=True))
    storage.close()

    report = build_agent_insights_bundle(path, tenant="local")

    assert report["scope"]["traces"]["available"] == 0
    assert report["performance"]["modelCalls"] == 0
    assert report["performance"]["inputTokens"] is None
    assert report["performance"]["outputTokens"] is None
    [activity] = report["sourceActivity"]
    assert activity["totalTokens"] is None
    assert activity["tokenUsageState"] == "not_captured"


def test_component_only_source_usage_is_partial_not_unavailable(tmp_path):
    path = tmp_path / "component-usage.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 8, 31, tzinfo=timezone.utc)
    bundle = _bundle("local", now, with_turn=True)
    bundle = replace(
        bundle,
        turns=(replace(
            bundle.turns[0],
            input_tokens=9,
            output_tokens=3,
            token_usage_basis="codex_turn_delta",
        ),),
    )
    storage.replace_agent_run_bundle(bundle)
    storage.close()

    runs = build_agent_runs_bundle(path, tenant="local")
    insights = build_agent_insights_bundle(path, tenant="local")

    assert runs["runs"][0]["sourceTokenUsage"] == {
        "totalTokens": None,
        "inputTokens": 9,
        "cachedInputTokens": None,
        "cacheWriteInputTokens": None,
        "outputTokens": 3,
        "reasoningOutputTokens": None,
        "turns": 1,
        "state": "partial",
        "pricedTurns": 0,
        "listPriceUsd": None,
    }
    [activity] = insights["sourceActivity"]
    assert activity["inputTokens"] == 9
    assert activity["outputTokens"] == 3
    assert activity["totalTokens"] is None
    assert activity["tokenUsageTurns"] == 1
    assert activity["tokenUsageState"] == "partial"


def test_insights_marks_missing_responses_not_evaluable(tmp_path):
    path = tmp_path / "missing-response.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 8, 31, tzinfo=timezone.utc)
    storage.insert_trace(
        Trace(
            trace_id="tool-call-only",
            started_at=now,
            ended_at=now,
            provider="imported",
            prompt_redacted="use the tool",
            response_redacted=None,
            tenant_id="local",
        )
    )
    storage.close()

    async def request_insights():
        transport = httpx.ASGITransport(
            app=create_app(storage=f"sqlite:///{path}", tenant_id="local")
        )
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            token = (await client.get("/api/setup/token")).json()["setupToken"]
            return await client.post(
                "/api/insights/run?tenant=local",
                headers={"X-Verdict-Setup": token},
            )

    evidence = asyncio.run(request_insights()).json()["dataHealth"]["traceEvidence"]

    assert evidence["judgeEligible"] == 0
    assert evidence["notEvaluableReasons"] == {"response_not_captured": 1}


def test_insights_surface_explicit_failed_business_outcomes(tmp_path):
    path = tmp_path / "failed-business-outcome.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 8, 31, tzinfo=timezone.utc)
    bundle = _bundle("local", now, with_turn=True)
    outcome = AgentEvent(
        "business-outcome",
        "turn",
        2,
        now,
        AgentEventType.OUTCOME,
        ExecutionStatus.FAILED,
        "verdict:sdk",
        {"name": "workflow_success", "value": False, "source": "application"},
        PrivacyClassification.REDACTED,
    )
    storage.replace_agent_run_bundle(replace(bundle, events=(*bundle.events, outcome)))
    storage.close()

    report = build_agent_insights_bundle(path, tenant="local")

    finding = next(item for item in report["findings"] if item["code"] == "business_outcome_failed")
    assert finding == {
        "code": "business_outcome_failed",
        "severity": "error",
        "message": "One or more explicit business outcomes reported failure.",
        "runs": 1,
        "runIds": ["r-local"],
        "runIdsTruncated": False,
        "partialRuns": 0,
    }


def test_sdk_negative_feedback_reaches_saved_insights_and_exact_run_api(tmp_path):
    path = tmp_path / "feedback.db"
    url = f"sqlite:///{path}"
    verdict.shutdown()
    verdict.init(storage=SQLiteStorage(str(path)), tenant_id="feedback-tenant",
                 service_name="synthetic-feedback-service", instrumentors=[])
    try:
        with verdict.agent_run(name="synthetic-agent") as run:
            with run.turn(user_input="Check the request") as turn:
                turn.record_feedback(kind="thumbs_down", value=True)
                turn.record_feedback(kind="follow_up_question", value=True)
                turn.set_output("Recorded answer")
        verdict.shutdown()
        run_id = run.run_id

        async def request():
            app = create_app(storage=url, tenant_id="feedback-tenant")
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://testserver"
            ) as client:
                token = (await client.get("/api/setup/token")).json()["setupToken"]
                insights = await client.post("/api/insights/run", headers={"X-Verdict-Setup": token})
                listing = await client.get("/api/runs")
                detail = await client.get(f"/api/runs/{run_id}")
                return insights, listing, detail

        insights, listing, detail = asyncio.run(request())
        assert insights.status_code == listing.status_code == detail.status_code == 200
        finding = next(item for item in insights.json()["findings"]
                       if item["code"] == "negative_feedback_recorded")
        assert finding["runs"] == 1
        assert finding["severity"] == "warning"
        assert finding["runIds"] == [run_id]
        selected = next(item for item in listing.json()["runs"] if item["runId"] == run_id)
        linked = next(item for item in selected["findings"]
                      if item["code"] == "negative_feedback_recorded")
        assert len(linked["evidenceEventIds"]) == 1
        event = next(item for item in detail.json()["events"]
                     if item["eventId"] == linked["evidenceEventIds"][0])
        assert event["type"] == "feedback"
        assert event["attributes"]["kind"] == "thumbs_down"
    finally:
        verdict.shutdown()


def test_analysis_failure_is_persisted_and_returned_as_an_explicit_state(tmp_path):
    storage_url = f"sqlite:///{tmp_path / 'analysis-error.db'}"

    result = run_analysis(
        storage_url,
        tenant="__verdict_local__",
        build=lambda: (_ for _ in ()).throw(ValueError("secret source detail")),
    )

    assert result["analysisState"]["status"] == "error"
    assert result["error"]["code"] == "analysis_failed"
    assert result["error"]["causeType"] == "ValueError"
    assert "secret source detail" not in json.dumps(result)


def test_analysis_build_does_not_hold_persistent_storage_open(monkeypatch):
    events = []

    class RecordingStorage:
        def __init__(self):
            self.saved = None

        def get_deterministic_analysis_run(self, *args, **kwargs):
            events.append("read")
            return None

        def save_deterministic_analysis_run(self, run):
            events.append("save")
            self.saved = run

        def verify_deterministic_analysis_run(self, analysis_id, *, revision):
            events.append("verify")
            assert self.saved.analysis_id == analysis_id
            assert self.saved.verified_revision == revision
            return self.saved

        def close(self):
            events.append("close")

    def open_storage(_storage_url):
        events.append("storage_open")
        return RecordingStorage()

    def build():
        events.append("build")
        assert events == ["storage_open", "close", "build"]
        return {
            "schema": "agent-insights-v2",
            "_analysisInputFingerprint": "a" * 64,
        }

    monkeypatch.setattr(analysis_service, "_storage", open_storage)

    result = run_analysis("unused", tenant="local", build=build)

    assert result["analysisState"]["status"] == "completed"
    assert events == ["storage_open", "close", "build", "storage_open", "read", "save", "verify", "close"]


def test_incompatible_persisted_insights_are_not_served_as_current(tmp_path):
    storage_url = f"sqlite:///{tmp_path / 'old-analysis.db'}"
    storage = SQLiteStorage(str(tmp_path / "old-analysis.db"))
    now = datetime(2026, 8, 31, tzinfo=timezone.utc)
    tenant = "__verdict_local__"
    storage.save_deterministic_analysis_run(DeterministicAnalysisRun(
        analysis_id="a" * 64,
        tenant_id=tenant,
        scope_key="agent-and-trace",
        cutoff=now,
        completed_at=now,
        status=AnalysisRunStatus.COMPLETED,
        analyzer_version="agent-insights-v1",
        input_fingerprint="b" * 64,
        result={"schema": "agent-insights-v1", "comparisons": []},
    ))
    storage.insert_trace(Trace(
        trace_id="analysis-version-trace",
        tenant_id=tenant,
        started_at=now,
        ended_at=now,
        provider="anthropic",
        request_model="claude-test",
        prompt_redacted="request",
        response_redacted="response",
    ))
    storage.close()

    async def request_current_views():
        transport = httpx.ASGITransport(app=create_app(storage=storage_url))
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return await client.get(
                f"/api/insights?tenant={tenant}"
            ), await client.get("/api/data")

    insights_response, data_response = asyncio.run(request_current_views())
    result = insights_response.json()

    assert insights_response.status_code == 200
    assert data_response.status_code == 200
    assert result["analysisState"]["status"] == "never_run"
    assert result["analysisState"]["analyzerVersion"] == "agent-insights-v7"
    assert result["schema"] == "agent-insights-v2"
    assert "comparisons" not in result
    assert data_response.json()["coverage"]["deterministicAnalysis"] == {
        "status": "never_run",
        "analysisId": None,
        "completedAt": None,
        "availableRuns": 0,
        "analyzedRuns": 0,
        "availableTraces": 1,
        "analyzedTraces": 0,
        "complete": False,
        "needsRefresh": False,
    }


def test_agent_only_store_reports_persisted_analysis_coverage(tmp_path):
    path = tmp_path / "agent-only-coverage.db"
    url = f"sqlite:///{path}"
    tenant = "__verdict_local__"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle(tenant, datetime(2026, 10, 11, tzinfo=timezone.utc),
                                            with_turn=True))
    storage.close()
    run_analysis(url, tenant=tenant, build=lambda: build_agent_insights_bundle(
        url, tenant=tenant, _include_input_fingerprint=True,
    ))

    async def request():
        transport = httpx.ASGITransport(app=create_app(storage=url))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.get("/api/data")

    response = asyncio.run(request())
    assert response.status_code == 200
    coverage = response.json()["coverage"]["deterministicAnalysis"]
    assert coverage["status"] == "completed"
    assert coverage["availableRuns"] == coverage["analyzedRuns"] == 1
    assert coverage["complete"] is True
    assert coverage["needsRefresh"] is False


def test_current_analysis_is_reused_after_a_newer_rollback_version(tmp_path):
    path = tmp_path / "analysis-rollback.db"
    storage_url = f"sqlite:///{path}"
    fingerprint = "b" * 64

    def build():
        return {
            "schema": "agent-insights-v2",
            "sourceActivity": [],
            "_analysisInputFingerprint": fingerprint,
        }

    first = run_analysis(storage_url, tenant="local", build=build)
    rollback_time = datetime.now(timezone.utc) + timedelta(days=1)
    storage = SQLiteStorage(str(path))
    storage.save_deterministic_analysis_run(DeterministicAnalysisRun(
        analysis_id="a" * 64,
        tenant_id="local",
        scope_key="agent-and-trace",
        cutoff=rollback_time,
        completed_at=rollback_time,
        status=AnalysisRunStatus.COMPLETED,
        analyzer_version="agent-insights-v1",
        input_fingerprint=fingerprint,
        result={"schema": "agent-insights-v1", "comparisons": []},
    ))
    storage.close()

    second = run_analysis(storage_url, tenant="local", build=build)
    current = read_latest_analysis(
        storage_url,
        tenant="local",
        empty_result={"schema": "agent-insights-v2", "sourceActivity": []},
    )

    assert second == first
    assert current == first


def test_agent_runs_can_select_an_exact_tenant_scoped_run(tmp_path):
    path = tmp_path / "runs.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 8, 31, tzinfo=timezone.utc)
    storage.replace_agent_run_bundle(_bundle("local", now))
    storage.replace_agent_run_bundle(_bundle("other", now))
    storage.close()

    selected = build_agent_runs_bundle(path, tenant="local", run_id="r-local")

    assert selected["summary"] == {"available": 1, "shown": 1}
    assert [run["runId"] for run in selected["runs"]] == ["r-local"]
    assert build_agent_runs_bundle(
        path, tenant="local", run_id="r-other"
    )["runs"] == []


def test_agent_runs_list_view_loads_only_the_selected_run(tmp_path, monkeypatch):
    path = tmp_path / "runs-list.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 8, 31, tzinfo=timezone.utc)
    for index, tenant in enumerate(("local-a", "local-b", "foreign")):
        bundle = _bundle(tenant, now)
        if tenant != "foreign":
            bundle = AgentRunBundle(
                replace(bundle.session, tenant_id="local", source_locator_hash=f"{index:064x}"),
                replace(bundle.run, tenant_id="local"),
                bundle.turns, bundle.events,
            )
        storage.replace_agent_run_bundle(bundle)
    storage.close()

    from verdict.dashboard import agent_evidence_queries
    original = agent_evidence_queries.load_bundles
    loaded = []

    def record_load(*args, **kwargs):
        loaded.append(kwargs.get("run_ids"))
        return original(*args, **kwargs)

    monkeypatch.setattr(agent_evidence_queries, "load_bundles", record_load)
    result = build_agent_runs_bundle(path, tenant="local", view="list", limit=1)
    assert len(result["runs"]) == 1
    assert set(result["runs"][0]) == {
        "runId", "sourceKind", "startedAt", "status", "agentName",
        "turnCount", "eventCount",
    }
    assert result["selectedRun"]["runId"] == result["runs"][0]["runId"]
    assert "findings" in result["selectedRun"]
    assert loaded == [(result["selectedRun"]["runId"],)]
    assert build_agent_runs_bundle(
        path, tenant="local", view="list", limit=1,
        selected_run_id="r-foreign",
    )["selectedRun"] is None
    assert build_agent_runs_bundle(
        path, tenant="local", view="list", limit=1, offset=1,
        selected_run_id=result["selectedRun"]["runId"],
    )["selectedRun"] is None
    assert "selectedRun" not in build_agent_runs_bundle(path, tenant="local", limit=1)

    async def request_list():
        transport = httpx.ASGITransport(
            app=create_app(storage=f"sqlite:///{path}", tenant_id="local")
        )
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return (
                await client.get("/api/runs?view=list&limit=1"),
                await client.get("/api/runs?view=list&selected_run_id=r-foreign"),
                await client.get("/api/runs?view=unknown"),
            )

    listed, foreign, invalid = asyncio.run(request_list())
    assert listed.status_code == 200 and listed.json() == result
    assert foreign.status_code == 200 and foreign.json()["selectedRun"] is None
    assert invalid.status_code == 400


def test_agent_runs_can_filter_multiple_affected_runs_beyond_default_page(tmp_path):
    path = tmp_path / "runs.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 8, 31, tzinfo=timezone.utc)
    for index in range(35):
        tenant = f"local-{index}"
        bundle = _bundle(tenant, now)
        storage.replace_agent_run_bundle(AgentRunBundle(
            replace(
                bundle.session,
                tenant_id="local",
                source_locator_hash=f"{index:064x}",
            ),
            replace(bundle.run, tenant_id="local"),
            bundle.turns,
            bundle.events,
        ))
    storage.close()

    selected = build_agent_runs_bundle(
        path,
        tenant="local",
        run_ids=("r-local-2", "r-local-34"),
    )

    async def request_filtered_runs():
        transport = httpx.ASGITransport(
            app=create_app(storage=f"sqlite:///{path}", tenant_id="local")
        )
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return await client.get(
                "/api/runs?run_ids=r-local-2&run_ids=r-local-34&tenant=local"
            )

    response = asyncio.run(request_filtered_runs())

    assert {run["runId"] for run in selected["runs"]} == {
        "r-local-2", "r-local-34",
    }
    assert response.status_code == 200
    assert response.json() == selected
    assert selected["summary"] == {"available": 2, "shown": 2}
    assert selected["filter"] == {
        "requested": 2, "matched": 2, "complete": True,
    }


def test_agent_runs_pages_all_runs_in_stable_newest_first_order(tmp_path):
    path = tmp_path / "runs.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 8, 31, tzinfo=timezone.utc)
    for index in range(35):
        tenant = f"local-{index}"
        bundle = _bundle(tenant, now + timedelta(minutes=index))
        storage.replace_agent_run_bundle(AgentRunBundle(
            replace(
                bundle.session,
                tenant_id="local",
                source_locator_hash=f"{index:064x}",
            ),
            replace(bundle.run, tenant_id="local"),
            bundle.turns,
            bundle.events,
        ))
    storage.close()

    first = build_agent_runs_bundle(path, tenant="local", limit=10)
    second = build_agent_runs_bundle(path, tenant="local", limit=10, offset=10)
    last = build_agent_runs_bundle(path, tenant="local", limit=10, offset=30)

    async def request_second_page():
        transport = httpx.ASGITransport(
            app=create_app(storage=f"sqlite:///{path}", tenant_id="local")
        )
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return await client.get("/api/runs?tenant=local&limit=10&offset=10")

    response = asyncio.run(request_second_page())

    assert [run["runId"] for run in first["runs"]] == [
        f"r-local-{index}" for index in range(34, 24, -1)
    ]
    assert [run["runId"] for run in second["runs"]] == [
        f"r-local-{index}" for index in range(24, 14, -1)
    ]
    assert [run["runId"] for run in last["runs"]] == [
        f"r-local-{index}" for index in range(4, -1, -1)
    ]
    assert set(run["runId"] for run in first["runs"]).isdisjoint(
        run["runId"] for run in second["runs"]
    )
    assert first["page"] == {
        "available": 35, "shown": 10, "offset": 0, "limit": 10,
        "truncated": True,
    }
    assert second["page"] == {
        "available": 35, "shown": 10, "offset": 10, "limit": 10,
        "truncated": True,
    }
    assert last["page"] == {
        "available": 35, "shown": 5, "offset": 30, "limit": 10,
        "truncated": False,
    }
    assert response.status_code == 200
    assert response.json() == second


def test_agent_runs_reject_invalid_or_filtered_offsets(tmp_path):
    path = tmp_path / "runs.db"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(
        _bundle("local", datetime(2026, 8, 31, tzinfo=timezone.utc))
    )
    storage.close()

    for offset in (-1, True, 100_001):
        try:
            build_agent_runs_bundle(path, tenant="local", offset=offset)
        except ValueError as error:
            assert str(error) == "invalid offset"
        else:  # pragma: no cover - makes the failed contract explicit
            raise AssertionError(f"offset {offset!r} was accepted")
    try:
        build_agent_runs_bundle(
            path, tenant="local", run_ids=("r-local",), offset=1,
        )
    except ValueError as error:
        assert str(error) == "offset is not supported with selected runs"
    else:  # pragma: no cover - makes the failed contract explicit
        raise AssertionError("filtered offset was accepted")

    async def request_invalid_offsets():
        transport = httpx.ASGITransport(
            app=create_app(storage=f"sqlite:///{path}")
        )
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return (
                await client.get("/api/runs?tenant=local&offset=-1"),
                await client.get("/api/runs?tenant=local&offset=100001"),
                await client.get(
                    "/api/runs?tenant=local&run_ids=r-local&offset=1"
                ),
            )

    negative, oversized, filtered = asyncio.run(request_invalid_offsets())
    assert negative.status_code == 422
    assert oversized.status_code == 422
    assert filtered.status_code == 400


def test_agent_runs_api_is_tenant_scoped_and_bounded(tmp_path):
    path = tmp_path / "runs.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 8, 31, tzinfo=timezone.utc)
    for tenant in ("a", "b"):
        storage.replace_agent_run_bundle(_bundle(tenant, now))
    storage.close()

    async def request_runs():
        transport = httpx.ASGITransport(
            app=create_app(storage=f"sqlite:///{path}", tenant_id="a")
        )
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return (
                await client.get("/api/runs?tenant=a&limit=1"),
                await client.get("/api/runs?tenant=a&limit=0"),
            )

    valid, invalid = asyncio.run(request_runs())
    assert [run["runId"] for run in valid.json()["runs"]] == ["r-a"]
    assert invalid.status_code == 422


def test_snapshot_from_the_previous_analyzer_version_is_recomputed_on_unchanged_data(tmp_path):
    """Adding result fields bumps the analyzer version so "run again" cannot
    return a snapshot that lacks them, even when the evidence is unchanged."""
    import verdict.dashboard.analysis_service as analysis_service

    storage_url = f"sqlite:///{tmp_path / 'same-data.db'}"
    storage = SQLiteStorage(str(tmp_path / "same-data.db"))
    now = datetime(2026, 9, 1, tzinfo=timezone.utc)
    tenant = "__verdict_local__"
    unchanged_fingerprint = "b" * 64
    storage.save_deterministic_analysis_run(DeterministicAnalysisRun(
        analysis_id="a" * 64,
        tenant_id=tenant,
        scope_key="agent-and-trace",
        cutoff=now,
        completed_at=now,
        status=AnalysisRunStatus.COMPLETED,
        analyzer_version="agent-insights-v2",
        input_fingerprint=unchanged_fingerprint,
        result={"schema": "agent-insights-v2", "performance": {}},
    ))
    storage.close()
    builds = []

    def build():
        builds.append(1)
        return {
            "schema": "agent-insights-v2",
            "performance": {"agentTurnListPriceUsd": 0.5},
            "_analysisInputFingerprint": unchanged_fingerprint,
        }

    result = analysis_service.run_analysis(storage_url, tenant=tenant, build=build)

    assert builds == [1]
    assert result["analysisState"]["status"] == "completed"
    assert result["analysisState"]["analyzerVersion"] == "agent-insights-v7"
    assert result["performance"]["agentTurnListPriceUsd"] == 0.5


def test_bounded_insights_fingerprint_changes_when_unscanned_evidence_arrives(tmp_path):
    now = datetime(2026, 10, 19, tzinfo=timezone.utc)
    path = tmp_path / "bounded-coverage.db"
    url = f"sqlite:///{path}"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle("local", now))
    storage.close()

    def build():
        return build_agent_insights_bundle(
            url, tenant="local", scan_limit=1, _include_input_fingerprint=True,
        )

    initial = run_analysis(url, tenant="local", build=build)
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(_bundle("foreign", now - timedelta(days=2)))
    storage.close()
    assert run_analysis(url, tenant="local", build=build)["analysisState"]["analysisId"] == initial[
        "analysisState"
    ]["analysisId"]

    storage = SQLiteStorage(str(path))
    later = _bundle("local", now + timedelta(days=1))
    storage.replace_agent_run_bundle(AgentRunBundle(
        replace(later.session, source_session_id="s-later", source_locator_hash="b" * 64),
        replace(later.run, run_id="r-later", source_session_id="s-later"),
        (), (),
    ))
    storage.close()
    changed = run_analysis(url, tenant="local", build=build)
    assert changed["scope"]["availableRuns"] == 2
    assert changed["scope"]["analyzedRuns"] == 1
    assert changed["scope"]["complete"] is False
    assert changed["analysisState"]["analysisId"] != initial["analysisState"]["analysisId"]
    assert run_analysis(url, tenant="local", build=build)["analysisState"]["analysisId"] == changed[
        "analysisState"
    ]["analysisId"]

    trace_path = tmp_path / "bounded-traces.db"
    trace_url = f"sqlite:///{trace_path}"
    storage = SQLiteStorage(str(trace_path))
    storage.insert_trace(Trace(trace_id="earlier", started_at=now, tenant_id="local"))
    storage.close()

    def build_traces():
        return build_agent_insights_bundle(
            trace_url, tenant="local", scan_limit=1, _include_input_fingerprint=True,
        )

    first_trace = run_analysis(trace_url, tenant="local", build=build_traces)
    storage = SQLiteStorage(str(trace_path))
    storage.insert_trace(Trace(trace_id="later", started_at=now + timedelta(hours=1),
                               tenant_id="local"))
    storage.close()
    changed_trace = run_analysis(trace_url, tenant="local", build=build_traces)
    assert changed_trace["scope"]["traces"] == {
        "available": 2, "analyzed": 1, "complete": False,
    }
    assert changed_trace["analysisState"]["analysisId"] != first_trace[
        "analysisState"
    ]["analysisId"]
