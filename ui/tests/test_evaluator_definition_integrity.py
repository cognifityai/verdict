"""Invalid saved definitions cannot supply current verdicts at the API boundary."""

import copy
import json
from dataclasses import replace
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from test_evaluation_reliability import (
    AuditProvider,
    audit_config,
    audit_reply,
    history_bundle,
    run_audit,
)
from test_evaluation_reliability import reliability_store as reliability_store
from verdict.dashboard.app import build_agent_session_bundle, create_app
from verdict.dashboard.control_plane import ControlStore
from verdict.dashboard.scoped_evaluation import preview_scoped
from verdict.dashboard.storage_url import is_postgres_storage
from verdict.evidence import AgentEvent, AgentEventType, ExecutionStatus
from verdict.schema import DimensionScore, Judgment, Trace, Verdict
from verdict.storage.sqlite import sqlite_path
from verdict_eval.judge import Judge, Rubric, RubricDimension
from verdict_eval.providers import FakeProvider

from packages.verdict.tests.judgment_fixtures import insert_current_judgment


def _update(url, sqlite_sql, postgres_sql, parameters):
    if is_postgres_storage(url):
        import psycopg

        with psycopg.connect(url) as connection:
            connection.execute(postgres_sql, parameters)
    else:
        import sqlite3

        with sqlite3.connect(sqlite_path(url)) as connection:
            connection.execute(sqlite_sql, parameters)


def _trace(storage):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    value = Trace(trace_id="definition-case", tenant_id="local", provider="offline",
                  started_at=now, ended_at=now, prompt_redacted="Name one polygon.",
                  response_redacted="A triangle.")
    storage.insert_trace(value)
    return value


@pytest.mark.parametrize("corruption", ["definition", "metadata", "fingerprint", "config_type", "config_null",
                                            "config_string_object", "config_empty_string", "config_false",
                                            "config_zero", "config_encoded_v2"])
def test_invalid_identity_withholds_auto_and_selected_dashboard_scores(reliability_store, corruption):
    storage, url = reliability_store
    trace = _trace(storage)
    rubric = Rubric("polygon", "1", (RubricDimension("shape", "Names a polygon."),))
    judge = Judge(FakeProvider('{"shape":{"verdict":"PASS","reasoning":"A polygon."}}'),
                  "offline", rubric)
    result = judge.judge(query=trace.prompt_redacted, response=trace.response_redacted,
                         trace_id=trace.trace_id)
    insert_current_judgment(storage, result)
    with TestClient(create_app(storage=url, tenant_id="local")) as client:
        before = client.get("/api/data", params={"report_days": 0}).json()
        assert before["scoreCoverage"]["pass"] == 1
        if corruption == "definition":
            changed = copy.deepcopy(result.evaluator_config)
            changed["definition"]["rubric"][0]["description"] = "Changed after execution."
            _update(url, "UPDATE judgments SET evaluator_config_json=? WHERE judgment_id=?",
                    "UPDATE judgments SET evaluator_config=%s::jsonb WHERE judgment_id=%s",
                    (json.dumps(changed), result.judgment_id))
        elif corruption.startswith("config_"):
            forms = {"config_type": [], "config_null": None, "config_string_object": "{}",
                     "config_empty_string": "", "config_false": False, "config_zero": 0,
                     "config_encoded_v2": json.dumps(result.evaluator_config)}
            _update(url, "UPDATE judgments SET evaluator_config_json=? WHERE judgment_id=?",
                    "UPDATE judgments SET evaluator_config=%s::jsonb WHERE judgment_id=%s",
                    (json.dumps(forms[corruption]), result.judgment_id))
        elif corruption == "metadata":
            _update(url, "UPDATE judgments SET judge_models_json=? WHERE judgment_id=?",
                    "UPDATE judgments SET judge_models=%s::jsonb WHERE judgment_id=%s",
                    (json.dumps(["different-model"]), result.judgment_id))
        else:
            _update(url, "UPDATE judgments SET evaluator_fingerprint=? WHERE judgment_id=?",
                    "UPDATE judgments SET evaluator_fingerprint=%s WHERE judgment_id=%s",
                    ("f" * 64, result.judgment_id))
        invalid = client.get("/api/data", params={"report_days": 0}).json()
        identity = invalid["evaluation"]["availableIdentities"][0]
        assert identity["definitionStatus"] == "invalid"
        assert not storage.has_completed_judgment(trace.trace_id, identity["fingerprint"])
        for parameters in ({"report_days": 0}, {"report_days": 0, "evaluator": identity["id"]}):
            response = client.get("/api/data", params=parameters)
            assert response.status_code == 200
            value = response.json()
            assert value["scoreCoverage"]["pass"] == value["scoreCoverage"]["fail"] == 0
            assert value["scoreCoverage"]["evaluable"] == 0
            assert value["scoreCoverage"]["error"] == 1
            assert value["dimensionOverall"] == []
            assert value["evaluatorHealth"] == []


@pytest.mark.parametrize("sql_null", [False, True])
def test_legacy_fingerprint_only_keeps_supported_dashboard_evidence(reliability_store, sql_null):
    storage, url = reliability_store
    trace = _trace(storage)
    old = Judgment(trace_id=trace.trace_id, evaluator_provider="offline", judge_models=["legacy"],
                   evaluator_fingerprint="b" * 64, expected_dimensions=["shape"],
                   dimensions=[DimensionScore("shape", Verdict.PASS)])
    insert_current_judgment(storage, old)
    if sql_null:
        _update(url, "UPDATE judgments SET evaluator_config_json=? WHERE judgment_id=?",
                "UPDATE judgments SET evaluator_config=%s WHERE judgment_id=%s", (None, old.judgment_id))
    assert storage.has_completed_judgment(trace.trace_id, old.evaluator_fingerprint)
    with TestClient(create_app(storage=url, tenant_id="local")) as client:
        response = client.get("/api/data", params={"report_days": 0})
        assert response.status_code == 200
        value = response.json()
        assert value["evaluation"]["selectedIdentity"]["definitionStatus"] == "fingerprint_only"
        assert value["scoreCoverage"]["pass"] == value["scoreCoverage"]["evaluable"] == 1


def test_invalid_scoped_definition_withholds_replay_api_and_export(reliability_store):
    storage, url = reliability_store
    bundle = history_bundle()
    bundle = replace(bundle, run=replace(bundle.run, session_id="definition-session"))
    storage.replace_agent_run_bundle(bundle)
    config = audit_config()
    preview = preview_scoped(storage, tenant="local", config=config, storage_url=url)
    provider = AuditProvider(audit_reply(preview["evidencePreview"], labels=("PASS", "PASS")))
    result = run_audit(storage, url, config, provider)
    assert result["status"] == "completed" and result["dimensions"][0]["verdict"] == "pass"
    assert result["turnAssessments"]
    payload = ControlStore(url).history("local", "scoped_evaluation", result["resultId"])[0]["payload"]
    payload["model"] = "different-after-execution"
    _update(url, "UPDATE product_control_documents SET payload_json=? WHERE document_id=?",
            "UPDATE product_control_documents SET payload_json=%s::jsonb WHERE document_id=%s",
            (json.dumps(payload), result["resultId"]))
    with TestClient(create_app(storage=url, tenant_id="local")) as client:
        response = client.get("/api/scoped/result/" + result["resultId"])
        assert response.status_code == 200
        replay = preview_scoped(storage, tenant="local", config=config, storage_url=url)["savedResult"]
        exported = build_agent_session_bundle(url, tenant="local", source_kind=bundle.session.source_kind,
                                               session_id=bundle.run.session_id)["evaluations"][0]
        for value in (response.json(), replay, exported):
            assert value["definitionStatus"] == "invalid"
            assert value["status"] == "error"
            assert value["dimensions"] == []
            assert not value.get("turnAssessments")
            assert not value.get("historicalFindings")
            assert not value.get("holisticAssessments")
        assert response.json()["evidenceStatus"] == "current"
    assert provider.calls == 1


@pytest.mark.parametrize("corruption", ["definition", "encoded_dimensions"])
def test_invalid_linked_trace_identity_withholds_run_event_labels(reliability_store, corruption):
    storage, url = reliability_store
    trace = _trace(storage)
    bundle = history_bundle()
    turn = bundle.turns[0]
    event = AgentEvent("linked-model", turn.turn_id, 0, turn.started_at,
                       AgentEventType.MODEL_CALL, ExecutionStatus.COMPLETED, "synthetic",
                       {"provider": "offline"}, trace_id=trace.trace_id)
    storage.replace_agent_run_bundle(replace(bundle, events=(event,)))
    judge = Judge(FakeProvider('{"shape":{"verdict":"PASS","reasoning":"A polygon."}}'),
                  "offline", Rubric("polygon", "1", (RubricDimension("shape", "Names a polygon."),)))
    result = judge.judge(query=trace.prompt_redacted, response=trace.response_redacted,
                         trace_id=trace.trace_id)
    insert_current_judgment(storage, result)
    with TestClient(create_app(storage=url, tenant_id="local")) as client:
        before = client.get("/api/runs/" + bundle.run.run_id)
        assert before.status_code == 200
        assert before.json()["events"][0]["judgment"]["dimensions"][0]["verdict"] == "pass"
        changed = copy.deepcopy(result.evaluator_config)
        changed["definition"]["system_prompt"] += " Changed after execution."
        if corruption == "definition":
            _update(url, "UPDATE judgments SET evaluator_config_json=? WHERE judgment_id=?",
                    "UPDATE judgments SET evaluator_config=%s::jsonb WHERE judgment_id=%s",
                    (json.dumps(changed), result.judgment_id))
        else:
            # A JSON string containing a list is not a stored list of scores.
            encoded = json.dumps(json.dumps([{"name": "shape", "verdict": "pass"}]))
            _update(url, "UPDATE judgments SET dimensions_json=? WHERE judgment_id=?",
                    "UPDATE judgments SET dimensions=%s::jsonb WHERE judgment_id=%s",
                    (encoded, result.judgment_id))
        response = client.get("/api/runs/" + bundle.run.run_id)
        assert response.status_code == 200
        view = response.json()["events"][0]["judgment"]
        assert view["definitionStatus"] == ("invalid" if corruption == "definition" else "exact")
        assert view["status"] == ("error" if corruption == "definition" else "completed")
        assert view["dimensions"] == []


@pytest.mark.parametrize("buffered", [False, True])
def test_completion_cache_scans_past_corruption_for_any_valid_match(reliability_store, buffered):
    from verdict.storage.buffered import BufferedStorage

    storage, url = reliability_store
    trace = _trace(storage)
    judge = Judge(FakeProvider('{"shape":{"verdict":"PASS","reasoning":"A polygon."}}'),
                  "offline", Rubric("polygon", "1", (RubricDimension("shape", "Names a polygon."),)))
    valid = judge.judge(query=trace.prompt_redacted, response=trace.response_redacted,
                        trace_id=trace.trace_id)
    target = BufferedStorage(storage) if buffered else storage
    try:
        insert_current_judgment(target, valid)
        duplicate = copy.deepcopy(valid)
        duplicate.judgment_id = "second-definition-result"
        insert_current_judgment(target, duplicate)
        assert target.has_completed_judgment(trace.trace_id, valid.evaluator_fingerprint)
        changed = copy.deepcopy(valid.evaluator_config)
        changed["definition"]["system_prompt"] += " Changed after execution."
        for index, result in enumerate((duplicate, valid)):
            _update(url, "UPDATE judgments SET evaluator_config_json=? WHERE judgment_id=?",
                    "UPDATE judgments SET evaluator_config=%s::jsonb WHERE judgment_id=%s",
                    (json.dumps(changed), result.judgment_id))
            assert target.has_completed_judgment(trace.trace_id, valid.evaluator_fingerprint) is (index == 0)
    finally:
        if buffered:
            target.close()


def test_sql_json_text_preserves_missing_null_and_string_shapes(reliability_store):
    from verdict.dashboard.query import read_connection

    _, url = reliability_store
    with read_connection(url, tuples=True) as connection:
        if is_postgres_storage(url):
            row = connection.execute("""SELECT CAST(NULL::jsonb AS TEXT),
                CAST('null'::jsonb AS TEXT), CAST('"{}"'::jsonb AS TEXT), CAST('""'::jsonb AS TEXT)""").fetchone()
        else:
            row = connection.execute("""SELECT CAST(NULL AS TEXT), CAST('null' AS TEXT),
                CAST('"{}"' AS TEXT), CAST('""' AS TEXT)""").fetchone()
    assert tuple(row) == (None, "null", '"{}"', '""')
