
import asyncio
import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest
import verdict.dashboard.app as server_module
from verdict.dashboard.app import (
    _CSP,
    _cluster_health,
    build_bundle,
    create_app,
)
from verdict.schema import (
    DimensionScore,
    DriftRun,
    DriftSignal,
    EvaluatorHealthRecord,
    Judgment,
    Trace,
    Verdict,
)
from verdict.storage import SQLiteStorage

from packages.verdict.tests.judgment_fixtures import insert_current_judgment


@pytest.mark.parametrize("old_view", [False, True])
def test_read_only_legacy_dashboard_cannot_present_unbound_results_as_current(tmp_path, old_view):
    path = tmp_path / "legacy-read.db"
    storage = SQLiteStorage(str(path))
    now = datetime.now(timezone.utc)
    storage.insert_trace(Trace(trace_id="legacy", started_at=now, ended_at=now,
                               prompt_redacted="Name one shape.", response_redacted="Circle."))
    storage.insert_judgment(Judgment(trace_id="legacy", dimensions=[
        DimensionScore(name="format", verdict=Verdict.PASS, reasoning="One shape."),
    ]))
    storage.close()
    with sqlite3.connect(path) as conn:
        conn.execute("DROP VIEW current_judgments")
        conn.execute("DROP TRIGGER invalidate_trace_evaluation")
        conn.execute("ALTER TABLE traces DROP COLUMN evaluation_fingerprint")
        if old_view:
            conn.execute("CREATE VIEW current_judgments AS SELECT * FROM judgments")
        schema_before = conn.execute("SELECT type,name,sql FROM sqlite_master ORDER BY name").fetchall()
    bundle = build_bundle(path)
    assert bundle["meta"]["totalJudged"] == 0
    assert bundle["samples"][0]["judgeStatus"] == "not_judged"
    with sqlite3.connect(path) as conn:
        assert conn.execute("SELECT COUNT(*) FROM judgments").fetchone()[0] == 1
        assert conn.execute("SELECT type,name,sql FROM sqlite_master ORDER BY name").fetchall() == schema_before


def test_trace_list_defers_long_facts_until_exact_selection(tmp_path):
    path = tmp_path / "long-trace-list.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 11, 2, tzinfo=timezone.utc)
    storage.insert_trace(Trace(
        trace_id="long", provider="synthetic", request_model="example",
        prompt_redacted="A" * 40_000 + " https://example.invalid/private",
        response_redacted="B" * 40_000,
        error="E" * 40_000, started_at=now, ended_at=now,
    ))
    storage.insert_trace(Trace(
        trace_id="short", provider="synthetic", request_model="example",
        prompt_redacted="short prompt", response_redacted="short reply",
        started_at=now + timedelta(seconds=1), ended_at=now + timedelta(seconds=1),
    ))
    storage.close()
    # A legacy row can predate persistence redaction. The read boundary must
    # redact the complete selected value before shortening it for the API.
    legacy_prompt = "A" * 7_995 + " https://example.invalid/private" + "B" * 40_000 + "\x00"
    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE traces SET prompt_redacted=? WHERE trace_id='long'",
            (legacy_prompt,),
        )

    listed = build_bundle(path)
    by_id = {sample["trace_id"]: sample for sample in listed["samples"]}
    assert by_id["short"]["deterministicFacts"]["responseCharacters"] == 11
    long = by_id["long"]
    assert long["contentCaptured"] is True
    assert long["providerStatus"] == "provider_error"
    assert long["traceState"] == "error_recorded"
    assert long["promptPreviewDeferred"] is True
    assert long["responsePreviewDeferred"] is True
    assert long["errorPreviewDeferred"] is True
    assert long["deterministicFacts"] is None
    assert "example.invalid" not in json.dumps(listed)

    selected = build_bundle(path, trace_id="long")
    exact = next(sample for sample in selected["samples"] if sample["trace_id"] == "long")
    assert exact["promptPreviewDeferred"] is False
    assert exact["responsePreviewDeferred"] is False
    assert exact["errorPreviewDeferred"] is False
    assert exact["promptPreviewTruncated"] is True
    assert exact["deterministicFacts"]["responseCharacters"] == 40_000
    assert exact["deterministicFacts"]["providerOutcome"] == "failed"

    import httpx

    async def request_exact():
        transport = httpx.ASGITransport(app=create_app(storage=f"sqlite:///{path}"))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.get("/api/data?trace_id=long")

    response = asyncio.run(request_exact())
    assert response.status_code == 200
    assert "example.invalid" not in response.text
    assert next(sample for sample in response.json()["samples"] if sample["trace_id"] == "long")[
        "deterministicFacts"
    ]["responseCharacters"] == 40_000


def test_trace_aggregate_queries_read_error_presence_without_full_text(tmp_path, monkeypatch):
    path = tmp_path / "aggregate-error.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 11, 2, tzinfo=timezone.utc)
    storage.insert_trace(Trace(
        trace_id="synthetic-error", provider="synthetic", request_model="example",
        error="E" * 40_000, started_at=now, ended_at=now,
    ))
    storage.insert_trace(Trace(
        trace_id="empty-error", provider="synthetic", request_model="example",
        error="", started_at=now + timedelta(seconds=1),
        ended_at=now + timedelta(seconds=1),
    ))
    storage.close()

    queries = []
    original_execute = server_module._SQLiteSession.execute

    def observe_query(session, query, params=()):
        queries.append(query)
        return original_execute(session, query, params)

    monkeypatch.setattr(server_module._SQLiteSession, "execute", observe_query)
    bundle = build_bundle(path)
    assert all(sample["providerStatus"] == "provider_error" for sample in bundle["samples"])
    assert bundle["managementReport"]["scope"]["errorRecordedCalls"] == 2
    assert bundle["providers"][0]["errors"] == 2
    assert bundle["providers"][0]["errorRate"] == 100.0
    provider_key = bundle["providers"][0]["key"]
    assert any(row[f"{provider_key}_err"] == 100.0 for row in bundle["tsRows"])
    aggregate_queries = [query for query in queries if "WHERE trace_id IN (" not in query and query.startswith(
        ("SELECT trace_id, provider, request_model, ",
         "SELECT provider, started_at, latency_ms, ")
    )]
    assert len(aggregate_queries) == 2
    assert all("error IS NOT NULL AS error_present" in query for query in aggregate_queries)


def test_trace_explorer_date_filters_before_paging_and_preserves_utc_boundary(tmp_path, monkeypatch):
    monkeypatch.setattr(server_module, "_now_utc", lambda: datetime(2026, 10, 18, tzinfo=timezone.utc))
    path = tmp_path / "date-filter.db"
    storage = SQLiteStorage(str(path))
    for index in range(31):
        storage.insert_trace(Trace(
            trace_id=f"older-{index:02d}", provider="unlisted-provider",
            request_model="model", prompt_redacted="prompt", response_redacted="reply",
            started_at=datetime(2026, 10, 7, 23, 59, tzinfo=timezone.utc),
            input_tokens=1, output_tokens=2,
        ))
    storage.insert_trace(Trace(
        trace_id="newer", provider="unlisted-provider", request_model="model",
        prompt_redacted="prompt", response_redacted="reply",
        started_at=datetime(2026, 10, 8, 0, 1, tzinfo=timezone.utc),
        input_tokens=5, output_tokens=6,
    ))
    for workload in ("judge", "paired_replay"):
        storage.insert_trace(Trace(
            trace_id=f"excluded-{workload}", provider="unlisted-provider",
            request_model="model", tags={"verdict.workload": workload},
            started_at=datetime(2026, 10, 7, 12, tzinfo=timezone.utc),
            input_tokens=100, output_tokens=100,
        ))
    first = build_bundle(path, trace_date="2026-10-07")
    assert first["truncation"]["resources"]["traceSamples"]["available"] == 31
    assert len(first["samples"]) == 30
    assert all(sample["started_at"].startswith("2026-10-07") for sample in first["samples"])
    second = build_bundle(path, trace_date="2026-10-07", trace_offset=30)
    assert len(second["samples"]) == 1
    assert second["samples"][0]["started_at"].startswith("2026-10-07")
    assert [sample["trace_id"] for sample in build_bundle(path, trace_date="2026-10-08")["samples"]] == ["newer"]
    reopened_with_default_period = build_bundle(path, trace_date="2026-10-07", report_days=7)
    assert reopened_with_default_period["truncation"]["resources"]["traceSamples"]["available"] == 31
    assert len(reopened_with_default_period["samples"]) == 30
    with pytest.raises(ValueError):
        build_bundle(path, trace_date="2026-02-30")

    import httpx

    async def request_dates():
        transport = httpx.ASGITransport(app=create_app(storage=f"sqlite:///{path}"))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await asyncio.gather(
                client.get("/api/data?trace_date=2026-10-07&trace_offset=30&report_days=0"),
                client.get("/api/data?trace_date=2026-02-30"),
            )

    page, invalid = asyncio.run(request_dates())
    assert page.status_code == 200
    assert [sample["trace_id"] for sample in page.json()["samples"]] == ["older-00"]
    assert page.json()["truncation"]["resources"]["traceSamples"]["available"] == 31
    assert invalid.status_code == 422

    selected = build_bundle(
        path, trace_date="2026-10-07", trace_id="older-00",
        trace_offset=0, report_days=7,
    )
    assert selected["selectedTrace"]["trace_id"] == "older-00"
    assert [sample["trace_id"] for sample in selected["samples"]] == [
        f"older-{index:02d}" for index in range(30, 0, -1)
    ]
    assert [sample["trace_id"] for sample in first["samples"]] == [
        f"older-{index:02d}" for index in range(30, 0, -1)
    ]
    outside_date = build_bundle(
        path, trace_date="2026-10-08", trace_id="older-00",
    )
    assert outside_date["selectedTrace"] is None
    assert [sample["trace_id"] for sample in outside_date["samples"]] == ["newer"]
    storage.insert_trace(Trace(
        trace_id="foreign-tenant-call", tenant_id="foreign-test",
        provider="unlisted-provider", request_model="model",
        started_at=datetime(2026, 10, 7, 12, tzinfo=timezone.utc),
        input_tokens=100, output_tokens=100,
    ))
    foreign = build_bundle(
        path, registry_tenant="__verdict_local__", trace_date="2026-10-07",
        trace_id="foreign-tenant-call",
    )
    assert foreign["selectedTrace"] is None
    assert foreign["samples"] == first["samples"]


def test_explicit_synthetic_dashboard_provenance_is_exposed_without_changing_store(tmp_path):
    import httpx

    path = tmp_path / "mixed-demo.db"
    SQLiteStorage(str(path))

    async def request_data(synthetic_demo):
        transport = httpx.ASGITransport(app=create_app(
            storage=f"sqlite:///{path}", synthetic_demo=synthetic_demo,
        ))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.get("/api/data")

    marked = asyncio.run(request_data(True))
    ordinary = asyncio.run(request_data(False))
    assert marked.status_code == ordinary.status_code == 200
    assert marked.json()["meta"]["dataProvenance"] == "synthetic"
    assert ordinary.json()["meta"]["dataProvenance"] == "unspecified"
    assert marked.json()["meta"]["totalAgentRuns"] == ordinary.json()["meta"]["totalAgentRuns"]


def _persist_drift_snapshot(storage, *signals, run_id=None, analysis_time=None):
    assert signals
    fingerprints = {signal.evaluator_fingerprint for signal in signals}
    assert len(fingerprints) == 1 and "" not in fingerprints
    fingerprint = next(iter(fingerprints))
    run_id = run_id or f"test-run-{fingerprint}-{signals[0].signal_id}"
    analysis_time = analysis_time or max(signal.detected_at for signal in signals)
    for signal in signals:
        signal.run_id = run_id
    storage.replace_drift_run(
        DriftRun(
            run_id=run_id,
            analysis_time=analysis_time,
            completed_at=analysis_time + timedelta(seconds=1),
            evaluator_fingerprint=fingerprint,
            signal_count=len(signals),
        ),
        list(signals),
    )


def test_retired_drift_rows_do_not_change_current_dashboard_and_remain_stored(tmp_path):
    import httpx

    path = tmp_path / "retired-drift.db"
    storage = SQLiteStorage(str(path))
    for provider in ("anthropic", "openai"):
        trace = Trace(
            trace_id=f"{provider}-trace",
            provider=provider,
            request_model=f"{provider}-model",
            prompt_redacted="Prompt",
            response_redacted="Response",
        )
        storage.insert_trace(trace)
        storage.insert_judgment(Judgment(
            trace_id=trace.trace_id,
            evaluator_provider="fake",
            evaluator_fingerprint="current-judge",
            expected_dimensions=["quality"],
            judge_models=["judge-model"],
            dimensions=[DimensionScore(name="quality", verdict=Verdict.PASS)],
        ))
    before = build_bundle(path)
    signal = DriftSignal(
        signal_id="retired-signal",
        cluster_id="openai",
        dimension="quality",
        evaluator_fingerprint="retired-judge",
    )
    _persist_drift_snapshot(storage, signal)
    storage.close()

    unscoped = build_bundle(path)
    assert unscoped["evaluation"] == before["evaluation"]
    assert unscoped["focusProvider"] == before["focusProvider"]
    assert unscoped["haikuDim"] == before["haikuDim"]

    async def request_data():
        transport = httpx.ASGITransport(app=create_app(storage=f"sqlite:///{path}"))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.get("/api/data")

    response = asyncio.run(request_data())
    assert response.status_code == 200
    after = response.json()
    assert after["evaluation"] == before["evaluation"]
    assert after["focusProvider"] == before["focusProvider"]
    assert after["haikuDim"] == before["haikuDim"]
    for legacy_key in ("driftSignals", "driftRun", "driftAnalysis"):
        assert legacy_key not in after
    assert "driftSignals" not in after["truncation"]["resources"]
    assert "driftStatus" not in after["evaluation"]
    assert "unattributedDriftSignals" not in after["evaluation"]

    reopened = SQLiteStorage(str(path))
    run, signals = reopened.get_latest_drift_run_snapshot("retired-judge")
    assert run.signal_count == 1
    assert [item.signal_id for item in signals] == ["retired-signal"]
    reopened.close()


def test_cluster_health_exposes_fragmentation_to_dashboard():
    health = _cluster_health([f"c{i}" for i in range(8)])

    assert health["status"] == "fragmented"
    assert health["medianClusterSize"] == 1
    assert health["messages"]


def test_cluster_health_distinguishes_low_volume_from_fragmentation():
    health = _cluster_health(["a"] * 20 + ["b"] * 20)

    assert health["status"] == "underpowered"
    assert health["clustersMeetingSampleFloor"] == 0


def test_content_security_policy_allows_only_local_scripts():
    assert "script-src 'self'" in _CSP
    assert "'unsafe-eval'" not in _CSP
    assert "cdn.tailwindcss.com" not in _CSP
    assert "cdnjs.cloudflare.com" not in _CSP
    assert "unpkg.com" not in _CSP


def test_dashboard_marks_reachable_empty_store_without_leaking_location(
    tmp_path,
    monkeypatch,
):
    import httpx

    path = tmp_path / "private-customer-host-secret.db"
    SQLiteStorage(str(path)).close()

    async def request_data():
        explicit_transport = httpx.ASGITransport(
            app=create_app(storage=f"sqlite:///{path}"),
        )
        monkeypatch.setenv("VERDICT_DB", str(path))
        environment_transport = httpx.ASGITransport(app=create_app())
        async with (
            httpx.AsyncClient(
                transport=explicit_transport,
                base_url="http://testserver",
            ) as explicit,
            httpx.AsyncClient(
                transport=environment_transport,
                base_url="http://testserver",
            ) as environment,
        ):
            return await explicit.get("/api/data"), await environment.get("/api/data")

    explicit, environment = asyncio.run(request_data())

    assert explicit.status_code == environment.status_code == 200
    assert explicit.json()["meta"]["storageBackend"] == "sqlite"
    assert explicit.json()["meta"]["totalAgentRuns"] == 0
    assert explicit.json()["meta"]["totalTraces"] == 0
    assert environment.json()["meta"]["storageBackend"] == "sqlite"
    assert "storageConfigured" not in explicit.json()["meta"]
    assert str(path) not in explicit.text
    assert path.name not in explicit.text
    assert str(path) not in environment.text


def test_dashboard_zero_counts_are_scoped_to_selected_tenant(tmp_path):
    import httpx

    path = tmp_path / "shared-tenant.db"
    storage = SQLiteStorage(str(path))
    storage.insert_trace(Trace(
        trace_id="foreign-trace-canary",
        tenant_id="tenant-b",
        provider="openai",
        request_model="gpt-4.1-mini",
    ))
    storage.close()

    async def request_data():
        transport = httpx.ASGITransport(
            app=create_app(storage=f"sqlite:///{path}", tenant_id="tenant-a"),
        )
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            return await client.get("/api/data")

    response = asyncio.run(request_data())
    assert response.status_code == 200
    assert response.json()["meta"]["storageBackend"] == "sqlite"
    assert response.json()["meta"]["totalAgentRuns"] == 0
    assert response.json()["meta"]["totalTraces"] == 0
    assert "foreign-trace-canary" not in response.text


def test_bundle_marks_unknown_cost(tmp_path):
    path = tmp_path / "verdict.db"
    storage = SQLiteStorage(str(path))
    trace = Trace(
        provider="anthropic",
        request_model="unknown-model",
        cluster_id="support",
        prompt_redacted="help",
        response_redacted="response",
        cost_usd=None,
    )
    storage.insert_trace(trace)
    storage.insert_judgment(Judgment(
        trace_id=trace.trace_id,
        evaluator_provider="fake",
        evaluator_config={"temperature": 0},
        evaluator_fingerprint="cost-test-evaluator",
        expected_dimensions=["relevance"],
        judge_models=["judge-model"],
        dimensions=[DimensionScore(name="relevance", verdict=Verdict.FAIL)],
    ))
    storage.close()

    bundle = build_bundle(path)

    assert bundle["meta"]["totalCost"] is None
    assert bundle["meta"]["totalCostStatus"] == "unavailable"


def test_dashboard_api_preserves_captured_empty_content(tmp_path):
    import httpx

    path = tmp_path / "empty-content.db"
    storage = SQLiteStorage(str(path))
    storage.insert_trace(Trace(
        trace_id="captured-empty",
        provider="anthropic",
        request_model="claude-test",
        prompt_redacted="",
        response_redacted="",
    ))
    storage.close()

    [sample] = build_bundle(path)["samples"]
    assert sample["prompt_redacted"] == ""
    assert sample["response_redacted"] == ""

    async def request_data():
        transport = httpx.ASGITransport(
            app=create_app(storage=f"sqlite:///{path}"),
        )
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            return await client.get("/api/data")

    response = asyncio.run(request_data())
    assert response.status_code == 200
    [api_sample] = response.json()["samples"]
    assert api_sample["prompt_redacted"] == ""
    assert api_sample["response_redacted"] == ""


def test_dashboard_storage_removes_padded_authorization_without_truncating_prose(
    tmp_path,
):
    path = tmp_path / "redaction-boundary.db"
    credential = "abcdefghijklmnopqrstuvwxyz012345=="
    prose = "To reset your password: open Settings and choose Security."
    storage = SQLiteStorage(str(path))
    storage.insert_trace(
        Trace(
            trace_id="redaction-boundary",
            prompt_redacted=f"Authorization: Bearer {credential}",
            response_redacted=prose,
        )
    )
    storage.close()

    [sample] = build_bundle(path)["samples"]

    assert credential not in sample["prompt_redacted"]
    assert sample["prompt_redacted"] == "Authorization: <SECRET>"
    assert sample["response_redacted"] == prose


def test_dashboard_api_paginates_application_traces_with_deterministic_ties(tmp_path):
    import httpx

    path = tmp_path / "trace-pages.db"
    storage = SQLiteStorage(str(path))
    started_at = datetime(2026, 8, 1, tzinfo=timezone.utc)
    for index in range(65):
        storage.insert_trace(Trace(
            trace_id=f"trace-{index:03d}",
            started_at=started_at,
            prompt_redacted=f"prompt {index}",
            response_redacted=f"response {index}",
        ))
    storage.insert_trace(Trace(
        trace_id="trace-judge-newest",
        started_at=started_at + timedelta(days=1),
        tags={"verdict.workload": "judge"},
    ))
    storage.close()

    async def request_pages():
        transport = httpx.ASGITransport(
            app=create_app(storage=f"sqlite:///{path}"),
        )
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            return (
                await client.get("/api/data"),
                await client.get("/api/data?trace_offset=30"),
                await client.get("/api/data?trace_offset=60"),
                await client.get("/api/data?trace_id=trace-000"),
                await client.get("/api/data?trace_id=unknown-trace"),
                await client.get("/api/data?trace_offset=-1"),
            )

    first, second, third, off_page, unknown, invalid = asyncio.run(request_pages())

    assert first.status_code == second.status_code == third.status_code == 200
    assert invalid.status_code == 422
    assert [sample["trace_id"] for sample in first.json()["samples"]] == [
        f"trace-{index:03d}" for index in range(64, 34, -1)
    ]
    assert [sample["trace_id"] for sample in second.json()["samples"]] == [
        f"trace-{index:03d}" for index in range(34, 4, -1)
    ]
    assert [sample["trace_id"] for sample in third.json()["samples"]] == [
        f"trace-{index:03d}" for index in range(4, -1, -1)
    ]
    assert len(off_page.json()["samples"]) == 30
    assert off_page.json()["samples"][-1]["trace_id"] == "trace-035"
    assert off_page.json()["selectedTrace"]["trace_id"] == "trace-000"
    assert [sample["trace_id"] for sample in unknown.json()["samples"]] == [
        f"trace-{index:03d}" for index in range(64, 34, -1)
    ]
    assert unknown.json()["selectedTrace"] is None
    assert all(
        page.json()["truncation"]["resources"]["traceSamples"]["available"] == 65
        for page in (first, second, third, off_page, unknown)
    )
    for field in (
        "meta",
        "providers",
        "clusters",
        "dimensionOverall",
        "scoreCoverage",
    ):
        assert first.json()[field] == second.json()[field] == third.json()[field]
    assert "trace-judge-newest" not in {
        sample["trace_id"]
        for page in (first, second, third)
        for sample in page.json()["samples"]
    }
    with pytest.raises(ValueError, match="non-negative integer"):
        build_bundle(path, trace_offset=0.5)


def test_trace_sample_identity_survives_redaction_for_exact_off_page_navigation(tmp_path):
    import httpx

    path = tmp_path / "trace-identity.db"
    storage = SQLiteStorage(str(path))
    trace_id = "synthetic@example.com"
    started = datetime(2026, 10, 18, tzinfo=timezone.utc)
    storage.insert_trace(Trace(
        trace_id=trace_id, provider="synthetic-provider", started_at=started,
        prompt_redacted="Contact synthetic@example.com for a token",
    ))
    for index in range(30):
        storage.insert_trace(Trace(
            trace_id=f"later-{index:02d}", provider="synthetic-provider",
            started_at=started + timedelta(seconds=index + 1),
        ))
    storage.close()

    async def request_selection():
        transport = httpx.ASGITransport(app=create_app(storage=f"sqlite:///{path}"))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return (
                await client.get("/api/data", params={"trace_offset": 30}),
                await client.get("/api/data", params={"trace_id": trace_id}),
            )

    page, selected = asyncio.run(request_selection())
    assert page.status_code == selected.status_code == 200
    [sample] = page.json()["samples"]
    assert sample["trace_id"] == trace_id
    assert "synthetic@example.com" not in sample["prompt_redacted"]
    assert selected.json()["selectedTrace"]["trace_id"] == trace_id


def test_bundle_keeps_agent_judge_and_unclassified_cost_provenance_separate(tmp_path):
    path = tmp_path / "cost-provenance.db"
    storage = SQLiteStorage(str(path))
    storage.insert_trace(Trace(
        trace_id="agent-priced",
        tags={"verdict.workload": "agent"},
        cost_usd=0.10,
    ))
    storage.insert_trace(Trace(
        trace_id="judge-priced",
        tags={"verdict.workload": "judge"},
        cost_usd=0.20,
    ))
    storage.insert_trace(Trace(
        trace_id="unknown-unpriced",
        tags={"verdict.workload": "customer-specialist"},
        cost_usd=None,
    ))
    storage.insert_trace(Trace(
        trace_id="legacy-priced",
        cost_usd=0.30,
    ))
    storage.close()

    breakdown = build_bundle(path)["meta"]["costBreakdown"]

    assert breakdown["agent"] == {
        "traces": 1,
        "pricedTraces": 1,
        "cost": 0.1,
        "status": "complete",
    }
    assert breakdown["judge"] == {
        "traces": 1,
        "pricedTraces": 1,
        "cost": 0.2,
        "status": "complete",
    }
    assert breakdown["unclassified"] == {
        "traces": 2,
        "pricedTraces": 1,
        "cost": 0.3,
        "status": "partial",
    }


def test_installed_dashboard_accepts_a_sqlite_storage_url(tmp_path):
    path = tmp_path / "installed-dashboard.db"
    storage = SQLiteStorage(str(path))
    storage.insert_trace(Trace(provider="custom-provider", request_model="custom-model"))
    storage.close()

    bundle = build_bundle(f"sqlite:///{path}")

    assert bundle["meta"]["totalTraces"] == 1
    assert bundle["providers"][0]["rawProvider"] == "custom-provider"


def test_trace_explorer_includes_metadata_only_capture(tmp_path):
    path = tmp_path / "metadata-only.db"
    storage = SQLiteStorage(str(path))
    storage.insert_trace(Trace(
        trace_id="metadata-only-trace",
        provider="openai",
        request_model="gpt-test",
        input_tokens=12,
        output_tokens=8,
        prompt_redacted=None,
        response_redacted=None,
    ))
    storage.close()

    bundle = build_bundle(path)

    assert [sample["trace_id"] for sample in bundle["samples"]] == [
        "metadata-only-trace"
    ]
    assert bundle["samples"][0]["prompt_redacted"] is None
    assert bundle["truncation"]["resources"]["traceSamples"]["available"] == 1


def test_trace_explorer_excludes_judge_only_store_without_hiding_totals(tmp_path):
    path = tmp_path / "judge-only.db"
    storage = SQLiteStorage(str(path))
    storage.insert_trace(Trace(
        trace_id="judge-trace",
        tags={"verdict.workload": "judge"},
    ))
    storage.close()

    bundle = build_bundle(path)

    assert bundle["samples"] == []
    assert bundle["meta"]["totalTraces"] == 1
    assert bundle["meta"]["costBreakdown"]["judge"]["traces"] == 1
    assert bundle["truncation"]["resources"]["traceSamples"] == {
        "available": 0,
        "shown": 0,
        "limit": 30,
    }


def test_trace_explorer_prioritizes_newest_traces_with_deterministic_ties(tmp_path):
    path = tmp_path / "newest-traces.db"
    storage = SQLiteStorage(str(path))
    started_at = datetime(2026, 8, 20, tzinfo=timezone.utc)
    for index in range(31):
        storage.insert_trace(Trace(
            trace_id=f"trace-{index:02d}",
            started_at=started_at + timedelta(hours=index),
            prompt_redacted=None if index < 15 else f"captured prompt {index}",
            response_redacted=None if index < 15 else f"captured response {index}",
            error="historical failure" if index == 0 else None,
        ))
    for trace_id, workload in (
        ("tie-a", "agent"),
        ("tie-z", "customer-specialist"),
    ):
        storage.insert_trace(Trace(
            trace_id=trace_id,
            started_at=started_at + timedelta(hours=31),
            prompt_redacted="newest captured prompt",
            response_redacted="newest captured response",
            tags={"verdict.workload": workload},
        ))
    for index in range(30):
        storage.insert_trace(Trace(
            trace_id=f"judge-{index:02d}",
            started_at=started_at + timedelta(hours=100 + index),
            tags={"verdict.workload": "judge"},
        ))
    storage.close()

    bundle = build_bundle(path)
    sample_ids = [sample["trace_id"] for sample in bundle["samples"]]

    assert sample_ids[:3] == ["tie-z", "tie-a", "trace-30"]
    assert sample_ids[-1] == "trace-03"
    assert "trace-00" not in sample_ids
    assert bundle["samples"][0]["contentCaptured"] is True
    assert bundle["samples"][-1]["contentCaptured"] is False
    assert bundle["meta"]["totalTraces"] == 63
    assert bundle["meta"]["costBreakdown"]["judge"]["traces"] == 30
    assert bundle["truncation"]["resources"]["traceSamples"] == {
        "available": 33,
        "shown": 30,
        "limit": 30,
    }


def test_dashboard_uses_neutral_identity_for_mixed_or_secret_shaped_workloads(
    tmp_path,
):
    path = tmp_path / "neutral-workload.db"
    storage = SQLiteStorage(str(path))
    for trace_id, workload in (
        ("safe", "agent"),
        ("secret-shaped", "123-45-6789"),
    ):
        storage.insert_trace(Trace(
            trace_id=trace_id,
            tags={"verdict.workload": workload},
        ))
    storage.close()

    bundle = build_bundle(path)

    assert bundle["meta"]["workload"] is None
    assert "123-45-6789" not in str(bundle)


def test_dashboard_app_can_be_mounted_below_a_host_application(tmp_path):
    import httpx
    from fastapi import FastAPI

    path = tmp_path / "mounted-dashboard.db"
    storage = SQLiteStorage(str(path))
    storage.insert_trace(Trace(provider="openai", request_model="mounted-model"))
    storage.close()

    host = FastAPI()
    host.mount(
        "/admin/verdict",
        create_app(storage=f"sqlite:///{path}"),
    )

    async def request_data():
        transport = httpx.ASGITransport(app=host)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.get("/admin/verdict/api/data")

    response = asyncio.run(request_data())

    assert response.status_code == 200
    assert response.json()["meta"]["totalTraces"] == 1


def test_mounted_dashboard_exposes_only_a_same_origin_operations_path(tmp_path):
    import httpx
    from fastapi import FastAPI

    path = tmp_path / "mounted-operations.db"
    SQLiteStorage(str(path)).close()
    host = FastAPI()
    host.mount(
        "/admin/verdict",
        create_app(
            storage=f"sqlite:///{path}",
            operations_url="/api/admin/operations",
        ),
    )

    async def request_config():
        transport = httpx.ASGITransport(app=host)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            return await client.get("/admin/verdict/api/config")

    response = asyncio.run(request_config())

    assert response.status_code == 200
    assert response.json() == {
        "operationsUrl": "/api/admin/operations",
        "tenantId": "__verdict_local__",
    }


def test_dashboard_exposes_the_fixed_operations_page_only_when_configured(tmp_path):
    import httpx

    path = tmp_path / "operations-page.db"
    SQLiteStorage(str(path)).close()

    async def request_configs():
        absent_transport = httpx.ASGITransport(
            app=create_app(storage=f"sqlite:///{path}"),
        )
        configured_transport = httpx.ASGITransport(
            app=create_app(
                storage=f"sqlite:///{path}",
                operations_page_url="/operations",
            ),
        )
        async with (
            httpx.AsyncClient(
                transport=absent_transport,
                base_url="http://testserver",
            ) as absent,
            httpx.AsyncClient(
                transport=configured_transport,
                base_url="http://testserver",
            ) as configured,
        ):
            return await absent.get("/api/config"), await configured.get("/api/config")

    absent, configured = asyncio.run(request_configs())

    assert absent.json() == {
        "operationsUrl": None,
        "tenantId": "__verdict_local__",
    }
    assert configured.json() == {
        "operationsUrl": None,
        "operationsPageUrl": "/operations",
        "tenantId": "__verdict_local__",
    }


@pytest.mark.parametrize(
    "value",
    [
        "operations",
        "/operations/",
        "/operations?view=live",
        "//attacker.example/operations",
        "https://attacker.example/operations",
        False,
    ],
)
def test_dashboard_rejects_every_nonexact_operations_page_path(tmp_path, value):
    path = tmp_path / "invalid-operations-page.db"
    SQLiteStorage(str(path)).close()

    with pytest.raises(ValueError, match="operations_page_url must be /operations"):
        create_app(
            storage=f"sqlite:///{path}",
            operations_page_url=value,
        )


def test_basic_auth_gates_a_late_mounted_operations_page_and_descendants(
    monkeypatch,
):
    import base64

    import httpx
    from fastapi import FastAPI

    monkeypatch.setenv("VERDICT_USER", "reviewer")
    monkeypatch.setenv("VERDICT_PASS", "secret")
    app = create_app(operations_page_url="/operations")
    operations = FastAPI()

    @operations.get("/")
    @operations.get("/live")
    def operations_page():
        return {"page": "operations"}

    app.mount("/operations", operations)

    async def requests():
        transport = httpx.ASGITransport(app=app)
        token = base64.b64encode(b"reviewer:secret").decode()
        headers = {"Authorization": f"Basic {token}"}
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            return (
                await client.get("/operations/"),
                await client.get("/operations/live"),
                await client.get("/operations-prefix"),
                await client.get("/operations/live", headers=headers),
            )

    root, descendant, lookalike, authenticated = asyncio.run(requests())

    assert root.status_code == 401
    assert descendant.status_code == 401
    assert lookalike.status_code == 404
    assert authenticated.status_code == 200
    assert authenticated.json() == {"page": "operations"}


def test_dashboard_rejects_cross_origin_operations_urls(tmp_path):
    path = tmp_path / "unsafe-operations.db"
    SQLiteStorage(str(path)).close()

    with pytest.raises(ValueError, match="same-origin absolute path"):
        create_app(
            storage=f"sqlite:///{path}",
            operations_url="https://attacker.example/collect",
        )


def test_dashboard_rejects_invalid_tenant_routing_identifiers(tmp_path):
    path = tmp_path / "invalid-tenant.db"
    SQLiteStorage(str(path)).close()

    with pytest.raises(ValueError, match="bounded routing identifier"):
        create_app(storage=f"sqlite:///{path}", tenant_id="customer name")


def test_dashboard_tenant_boundary_matches_registry_limit(tmp_path):
    path = tmp_path / "tenant-boundary.db"
    SQLiteStorage(str(path)).close()

    accepted = "a" * 128
    assert create_app(
        storage=f"sqlite:///{path}", tenant_id=accepted
    ).state.verdict_tenant_id == accepted

    with pytest.raises(ValueError, match="128"):
        create_app(storage=f"sqlite:///{path}", tenant_id="a" * 129)


def test_configured_dashboard_tenant_scopes_every_trace_derived_view(tmp_path):
    import httpx

    path = tmp_path / "tenant-scoped-dashboard.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 9, 11, tzinfo=timezone.utc)
    trace_a = Trace(
        trace_id="trace-a",
        tenant_id="customer-a",
        started_at=now,
        ended_at=now,
        provider="anthropic",
        request_model="model-a",
        response_model="model-a",
        service_name="service-a",
        prompt_redacted="A prompt",
        response_redacted="A response",
        input_tokens=10,
        output_tokens=5,
        latency_ms=100,
        cost_usd=0.01,
    )
    trace_b = Trace(
        trace_id="trace-b",
        tenant_id="customer-b",
        started_at=now + timedelta(seconds=1),
        ended_at=now + timedelta(seconds=1),
        provider="openai",
        request_model="model-b",
        response_model="model-b",
        service_name="service-b",
        prompt_redacted="B_PRIVATE_PROMPT",
        response_redacted="B_PRIVATE_RESPONSE",
        input_tokens=100,
        output_tokens=50,
        latency_ms=900,
        cost_usd=9.99,
    )
    for trace in (trace_a, trace_b):
        storage.insert_trace(trace)
        insert_current_judgment(storage, Judgment(
            trace_id=trace.trace_id,
            evaluator_provider="fake",
            evaluator_config={"temperature": 0},
            evaluator_fingerprint="a" * 64,
            expected_dimensions=["relevance"],
            judge_models=["shared-judge"],
            dimensions=[DimensionScore(name="relevance", verdict=Verdict.PASS)],
        ))
    _persist_drift_snapshot(storage, DriftSignal(
        signal_id="legacy-b-signal",
        cluster_id="customer-b-cluster",
        dimension="relevance",
        evaluator_fingerprint="a" * 64,
        example_trace_ids=[trace_b.trace_id],
        recommended_action="Review customer B.",
    ))
    storage.close()

    async def request_data():
        app = create_app(
            storage=f"sqlite:///{path}", tenant_id="customer-a"
        )
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return await client.get(
                "/api/data", params={"report_days": 0, "trace_id": "trace-b"}
            )

    response = asyncio.run(request_data())
    payload = response.json()

    assert response.status_code == 200
    assert payload["meta"]["totalTraces"] == 1
    assert payload["meta"]["totalJudged"] == 1
    assert payload["meta"]["totalCost"] == 0.01
    assert [sample["trace_id"] for sample in payload["samples"]] == ["trace-a"]
    assert [(item["rawProvider"], item["n"]) for item in payload["providers"]] == [
        ("anthropic", 1)
    ]
    assert payload["managementReport"]["scope"]["calls"] == 1
    assert payload["managementReport"]["applications"]["rows"][0]["name"] == "service-a"
    assert [
        identity["fingerprint"]
        for identity in payload["evaluation"]["availableIdentities"]
    ] == ["a" * 64]
    assert "driftSignals" not in payload
    assert "driftRun" not in payload
    assert "B_PRIVATE" not in json.dumps(payload)


def test_tenant_bundle_never_materializes_foreign_judgments(tmp_path, monkeypatch):
    path = tmp_path / "tenant-judgment-query.db"
    storage = SQLiteStorage(str(path))
    now = datetime(2026, 9, 11, tzinfo=timezone.utc)
    for tenant_id, trace_id in (
        ("customer-a", "trace-a"),
        ("customer-b", "trace-b"),
    ):
        storage.insert_trace(Trace(
            trace_id=trace_id,
            tenant_id=tenant_id,
            started_at=now,
            ended_at=now,
            provider="anthropic",
            request_model="model-a",
            prompt_redacted="prompt",
            response_redacted="response",
        ))
        insert_current_judgment(storage, Judgment(
            judgment_id=f"judgment-{trace_id}",
            trace_id=trace_id,
            evaluator_provider="fake",
            evaluator_fingerprint="a" * 64,
            expected_dimensions=["relevance"],
            judge_models=["shared-judge"],
            dimensions=[DimensionScore(name="relevance", verdict=Verdict.PASS)],
        ))
    storage.close()

    real_execute = server_module._SQLiteSession.execute

    class GuardedJudgmentCursor:
        def __init__(self, cursor):
            self._cursor = cursor

        def __iter__(self):
            for row in self._cursor:
                if row["trace_id"] == "trace-b":
                    raise AssertionError("foreign judgment reached the dashboard process")
                yield row

        def __getattr__(self, name):
            return getattr(self._cursor, name)

    def execute_without_foreign_judgments(session, query, params=()):
        cursor = real_execute(session, query, params)
        if "FROM judgments" in query and "WHERE trace_id=?" not in query:
            return GuardedJudgmentCursor(cursor)
        return cursor

    monkeypatch.setattr(
        server_module._SQLiteSession,
        "execute",
        execute_without_foreign_judgments,
    )

    bundle = build_bundle(path, registry_tenant="customer-a")

    assert bundle["meta"]["totalTraces"] == 1
    assert bundle["meta"]["totalJudged"] == 1


def test_local_dashboard_includes_legacy_tenantless_traces_only(tmp_path):
    import httpx

    path = tmp_path / "local-tenant-scope.db"
    storage = SQLiteStorage(str(path))
    for trace_id, tenant_id in (
        ("legacy-local", None),
        ("explicit-local", "__verdict_local__"),
        ("other-tenant", "customer-b"),
    ):
        storage.insert_trace(Trace(
            trace_id=trace_id,
            tenant_id=tenant_id,
            provider="anthropic",
            request_model="test-model",
            prompt_redacted=trace_id,
        ))
    storage.close()

    async def request_data():
        transport = httpx.ASGITransport(
            app=create_app(storage=f"sqlite:///{path}")
        )
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return await client.get("/api/data", params={"report_days": 0})

    response = asyncio.run(request_data())

    assert response.status_code == 200
    assert response.json()["meta"]["totalTraces"] == 2
    assert {item["trace_id"] for item in response.json()["samples"]} == {
        "legacy-local", "explicit-local",
    }


def test_dashboard_cli_passes_the_selected_tenant_to_the_app(
    tmp_path, monkeypatch,
):
    captured = {}

    def run(app, **kwargs):
        captured["app"] = app
        captured["kwargs"] = kwargs

    monkeypatch.setattr("uvicorn.run", run)

    status = server_module.main([
        "--storage", f"sqlite:///{tmp_path / 'tenant.db'}",
        "--tenant-id", "customer-a",
        "--port", "8123",
    ])

    assert status == 0
    assert captured["app"].state.verdict_tenant_id == "customer-a"
    assert captured["kwargs"]["port"] == 8123


def test_dashboard_cli_marks_only_explicit_synthetic_demo(tmp_path, monkeypatch):
    captured = []

    def app_factory(**kwargs):
        captured.append(kwargs)
        return object()

    monkeypatch.setattr(server_module, "create_app", app_factory)
    monkeypatch.setattr("uvicorn.run", lambda *_args, **_kwargs: None)
    store = f"sqlite:///{tmp_path / 'demo.db'}"

    assert server_module.main(["--storage", store, "--synthetic-demo"]) == 0
    assert server_module.main(["--storage", store]) == 0
    assert [call["synthetic_demo"] for call in captured] == [True, False]


@pytest.mark.parametrize("tenant_id", ["customer name", "a" * 129])
def test_dashboard_cli_rejects_an_invalid_tenant_before_starting(
    tenant_id, monkeypatch,
):
    monkeypatch.setattr(
        "uvicorn.run",
        lambda *_args, **_kwargs: pytest.fail("server must not start"),
    )

    with pytest.raises(SystemExit) as error:
        server_module.main(["--tenant-id", tenant_id])

    assert error.value.code == 2


def test_dashboard_cli_reads_the_tenant_environment_default(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setenv("VERDICT_TENANT_ID", "customer-from-env")
    monkeypatch.setattr(
        "uvicorn.run",
        lambda app, **_kwargs: captured.setdefault("app", app),
    )

    status = server_module.main([
        "--storage", f"sqlite:///{tmp_path / 'tenant.db'}",
    ])

    assert status == 0
    assert captured["app"].state.verdict_tenant_id == "customer-from-env"


def test_large_store_api_returns_a_bounded_truthful_bundle(monkeypatch, tmp_path):
    import httpx

    path = tmp_path / "large-dashboard.db"
    storage = SQLiteStorage(str(path))
    started_at = datetime(2026, 1, 1, tzinfo=timezone.utc)
    providers = ("anthropic", "openai", "google")
    for index in range(1000):
        storage.insert_trace(Trace(
            trace_id=f"large-trace-{index:04d}",
            started_at=started_at + timedelta(minutes=30 * index),
            provider=providers[index % len(providers)],
            request_model="known-model",
            cluster_id=f"cluster-{index % 20:02d}",
            prompt_redacted="safe prompt",
        ))
    storage.close()
    monkeypatch.setenv("VERDICT_DB", str(path))

    async def request_data():
        transport = httpx.ASGITransport(app=create_app())
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            return await client.get("/api/data")

    response = asyncio.run(request_data())
    payload = response.json()

    assert response.status_code == 200
    assert payload["meta"]["totalTraces"] == 1000
    assert payload["meta"]["regressionHour"] is None
    assert payload["truncation"]["applied"] is True
    assert payload["truncation"]["resources"]["latencyPoints"] == {
        "available": 1000,
        "shown": 100,
        "limit": 100,
    }
    assert len(payload["tsRows"]) == 100
    assert len(json.dumps(payload).encode("utf-8")) < 500_000


def test_redaction_budget_failure_returns_an_explicit_service_error(
    monkeypatch,
    tmp_path,
):
    import httpx

    path = tmp_path / "budget-error.db"
    storage = SQLiteStorage(str(path))
    storage.insert_trace(Trace(prompt_redacted="safe prompt"))
    storage.close()
    monkeypatch.setenv("VERDICT_DB", str(path))
    monkeypatch.setattr(server_module, "redact_structure", lambda _bundle: "<REDACTED>")

    async def request_data():
        transport = httpx.ASGITransport(app=create_app())
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            return await client.get("/api/data")

    response = asyncio.run(request_data())

    assert response.status_code == 503
    assert response.json() == {"error": "dashboard bundle limit exceeded"}


def test_bundle_reports_every_high_cardinality_presentation_axis(tmp_path):
    path = tmp_path / "high-cardinality-dashboard.db"
    storage = SQLiteStorage(str(path))
    started_at = datetime(2026, 2, 1, tzinfo=timezone.utc)
    dimensions = [f"dimension-{index:02d}" for index in range(15)]
    traces = []
    for index in range(100):
        trace = Trace(
            trace_id=f"cardinality-trace-{index:03d}",
            started_at=started_at + timedelta(minutes=30 * index),
            provider="anthropic" if index < 25 else f"custom-provider-{index:03d}",
            request_model=f"model-{index:03d}",
            cluster_id=f"cluster-{index:03d}",
            prompt_redacted="safe prompt",
        )
        traces.append(trace)
        storage.insert_trace(trace)

    insert_current_judgment(storage, Judgment(
        trace_id=traces[0].trace_id,
        evaluator_provider="fake",
        evaluator_config={"temperature": 0},
        evaluator_fingerprint="target-fingerprint",
        expected_dimensions=dimensions,
        judge_models=["a-target-judge"],
        dimensions=[
            DimensionScore(name=dimension, verdict=Verdict.PASS)
            for dimension in dimensions
        ],
    ))
    for index in range(1, 25):
        insert_current_judgment(storage, Judgment(
            trace_id=traces[index].trace_id,
            evaluator_provider="fake",
            evaluator_config={"temperature": index},
            evaluator_fingerprint=f"other-fingerprint-{index:02d}",
            expected_dimensions=["quality"],
            judge_models=[f"z-other-judge-{index:02d}"],
            dimensions=[DimensionScore(name="quality", verdict=Verdict.PASS)],
        ))
    _persist_drift_snapshot(storage, *[
        DriftSignal(
            signal_id=f"cardinality-signal-{index:03d}",
            cluster_id=f"cluster-{index:03d}",
            dimension=dimensions[index % len(dimensions)],
            evaluator_fingerprint="target-fingerprint",
        )
        for index in range(60)
    ])
    storage.close()

    unselected = build_bundle(path)
    target_identity = next(
        identity
        for identity in unselected["evaluation"]["availableIdentities"]
        if identity["fingerprint"] == "target-fingerprint"
    )
    bundle = build_bundle(path, evaluator_id=target_identity["id"])
    resources = bundle["truncation"]["resources"]

    assert bundle["truncation"]["applied"] is True
    assert resources["providers"] == {"available": 76, "shown": 8, "limit": 8}
    assert resources["providerModels"] == {"available": 25, "shown": 20, "limit": 20}
    assert resources["clusters"] == {"available": 100, "shown": 20, "limit": 20}
    assert resources["dimensions"] == {"available": 15, "shown": 12, "limit": 12}
    assert resources["evaluatorIdentities"] == {
        "available": 25,
        "shown": 20,
        "limit": 20,
    }
    assert "driftSignals" not in resources
    assert resources["traceSamples"] == {"available": 100, "shown": 30, "limit": 30}
    assert bundle["meta"]["providers"] == 76
    assert bundle["meta"]["clusters"] == 100


def test_cluster_cap_excludes_unclustered_from_both_count_and_payload(tmp_path):
    path = tmp_path / "cluster-cap-boundary.db"
    storage = SQLiteStorage(str(path))
    expected_clusters = {f"cluster-{index:02d}" for index in range(20)}
    for cluster_id in sorted(expected_clusters):
        storage.insert_trace(Trace(cluster_id=cluster_id))
    # Make the non-intent bucket large enough to displace a real cluster under
    # the old ORDER BY ... LIMIT query.
    storage.insert_trace(Trace(cluster_id="unclustered"))
    storage.insert_trace(Trace(cluster_id="unclustered"))
    storage.close()

    bundle = build_bundle(path)
    shown_clusters = {row["cluster_id"] for row in bundle["clusters"]}

    assert shown_clusters == expected_clusters
    assert bundle["truncation"]["resources"]["clusters"] == {
        "available": 20,
        "shown": 20,
        "limit": 20,
    }
    assert bundle["truncation"]["applied"] is False


def test_fragmented_single_provider_store_has_bounded_cluster_matrix(tmp_path):
    import time

    path = tmp_path / "fragmented-dashboard.db"
    storage = SQLiteStorage(str(path))
    started_at = datetime(2025, 1, 1, tzinfo=timezone.utc)
    for index in range(3000):
        trace = Trace(
            trace_id=f"fragmented-trace-{index:04d}",
            started_at=started_at + timedelta(hours=3 * index),
            provider="openai",
            request_model="known-model",
            cluster_id=f"fragmented-cluster-{index:04d}",
            prompt_redacted="safe prompt",
        )
        storage.insert_trace(trace)
        insert_current_judgment(storage, Judgment(
            trace_id=trace.trace_id,
            evaluator_provider="fake",
            evaluator_config={"temperature": 0},
            evaluator_fingerprint="fragmented-evaluator",
            expected_dimensions=["quality"],
            judge_models=["judge-model"],
            dimensions=[DimensionScore(name="quality", verdict=Verdict.PASS)],
        ))
    storage.close()

    start = time.perf_counter()
    bundle = build_bundle(path)
    elapsed = time.perf_counter() - start

    assert bundle["meta"]["clusters"] == 3000
    assert bundle["truncation"]["resources"]["clusters"] == {
        "available": 3000,
        "shown": 20,
        "limit": 20,
    }
    assert len(bundle["clusters"]) == 20
    assert len(bundle["clusterPassrate"]) == 100
    assert all(len(row) <= 21 for row in bundle["clusterPassrate"])
    assert len(json.dumps(bundle).encode("utf-8")) < 500_000
    assert elapsed < 5.0, f"bounded dashboard bundle took {elapsed:.2f}s"


def test_composite_presentation_limits_stay_below_redaction_budget(tmp_path):
    path = tmp_path / "composite-dashboard.db"
    storage = SQLiteStorage(str(path))
    started_at = datetime(2026, 3, 1, tzinfo=timezone.utc)
    dimensions = [f"dimension-{index:02d}" for index in range(12)]
    scores = [
        DimensionScore(name=dimension, verdict=Verdict.PASS)
        for dimension in dimensions
    ]
    for index in range(800):
        trace = Trace(
            trace_id=f"composite-trace-{index:04d}",
            started_at=started_at + timedelta(minutes=7.5 * index),
            provider=f"provider-{index % 8}",
            request_model="known-model",
            cluster_id=f"cluster-{index % 20:02d}",
            prompt_redacted="safe prompt",
            response_redacted="safe response",
        )
        storage.insert_trace(trace)
        insert_current_judgment(storage, Judgment(
            trace_id=trace.trace_id,
            evaluator_provider="fake",
            evaluator_config={"temperature": 0},
            evaluator_fingerprint="composite-evaluator",
            expected_dimensions=dimensions,
            judge_models=["judge-model"],
            dimensions=scores,
        ))
    _persist_drift_snapshot(storage, *[
        DriftSignal(
            signal_id=f"composite-signal-{index:03d}",
            cluster_id=f"cluster-{index % 20:02d}",
            dimension=dimensions[index % len(dimensions)],
            evaluator_fingerprint="composite-evaluator",
        )
        for index in range(40)
    ])
    storage.close()

    bundle = build_bundle(path)

    def count_nodes(value):
        if isinstance(value, dict):
            return 1 + sum(count_nodes(child) for child in value.values())
        if isinstance(value, list):
            return 1 + sum(count_nodes(child) for child in value)
        return 1

    assert len(bundle["providers"]) == 8
    assert len(bundle["dimensionOverall"]) == 12
    assert len(bundle["tsRows"]) == 100
    assert len(bundle["passrate"]) == 100
    assert len(bundle["haikuDim"]) == 100
    assert "driftSignals" not in bundle
    assert len(bundle["samples"]) == 30
    # Keep headroom below the 10,000-node redaction boundary after including
    # bounded management application/model summaries.
    assert count_nodes(bundle) < 9500


def test_bundle_builds_independent_cluster_pass_rate_series(tmp_path):
    path = tmp_path / "verdict.db"
    storage = SQLiteStorage(str(path))
    started = datetime(2026, 1, 1, tzinfo=timezone.utc)

    for hour, cluster, verdict in [
        (0, "refund", Verdict.PASS),
        (0, "shipping", Verdict.PASS),
        (1, "refund", Verdict.FAIL),
        (1, "shipping", Verdict.PASS),
    ]:
        trace = Trace(
            started_at=started + timedelta(hours=hour),
            provider="openai",
            request_model="gpt-4o-mini",
            cluster_id=cluster,
        )
        storage.insert_trace(trace)
        insert_current_judgment(storage, Judgment(
            trace_id=trace.trace_id,
            dimensions=[DimensionScore(name="quality", verdict=verdict)],
        ))
    storage.close()

    bundle = build_bundle(path)

    assert bundle["clusterPassrate"] == [
        {"hour": 0, "refund": 100.0, "shipping": 100.0},
        {"hour": 1, "refund": 0.0, "shipping": 100.0},
    ]


def test_bundle_requires_one_evaluator_identity_instead_of_mixing_rows(tmp_path):
    """P0-2: incompatible judge/rubric rows must not be pooled or last-row-wins."""
    path = tmp_path / "mixed-evaluators.db"
    storage = SQLiteStorage(str(path))
    trace = Trace(
        provider="openai",
        request_model="gpt-4o-mini",
        cluster_id="refund",
        prompt_redacted="Can I get a refund?",
        response_redacted="Yes.",
    )
    storage.insert_trace(trace)
    insert_current_judgment(storage, Judgment(
        judgment_id="old-evaluator",
        trace_id=trace.trace_id,
        rubric_name="support-quality",
        rubric_version="1",
        judge_models=["judge-model-a"],
        dimensions=[DimensionScore(name="quality", verdict=Verdict.PASS)],
    ))
    insert_current_judgment(storage, Judgment(
        judgment_id="new-evaluator",
        trace_id=trace.trace_id,
        rubric_name="support-quality",
        rubric_version="2",
        judge_models=["judge-model-b"],
        dimensions=[DimensionScore(name="quality", verdict=Verdict.UNCLEAR)],
    ))
    storage.close()

    bundle = build_bundle(path)

    assert bundle["evaluation"]["status"] == "selection_required"
    assert len(bundle["evaluation"]["availableIdentities"]) == 2
    assert bundle["dimensionOverall"] == []
    assert "judgment" not in bundle["samples"][0]
    assert bundle["samples"][0]["judgeStatus"] == "not_judged"

    old_identity = next(
        identity for identity in bundle["evaluation"]["availableIdentities"]
        if identity["models"] == ["judge-model-a"]
    )
    selected = build_bundle(path, evaluator_id=old_identity["id"])
    assert selected["evaluation"]["status"] == "selected"
    assert selected["dimensionOverall"][0]["passRate"] == 100.0
    assert selected["samples"][0]["judgment"]["judges"] == ["judge-model-a"]


def test_bundle_exposes_only_selected_evaluator_sentinel_health(tmp_path):
    path = tmp_path / "judge-health.db"
    storage = SQLiteStorage(str(path))
    trace = Trace(
        provider="openai",
        cluster_id="refund",
        prompt_redacted="Prompt",
        response_redacted="Response",
    )
    storage.insert_trace(trace)
    insert_current_judgment(storage, Judgment(
        trace_id=trace.trace_id,
        evaluator_provider="fake",
        evaluator_config={"temperature": 0},
        evaluator_fingerprint="selected-fingerprint",
        expected_dimensions=["quality"],
        judge_models=["judge-model"],
        dimensions=[DimensionScore(name="quality", verdict=Verdict.PASS)],
    ))
    storage.insert_evaluator_health(EvaluatorHealthRecord(
        evaluator_fingerprint="selected-fingerprint",
        tenant_id="__verdict_local__",
        sentinel_set_name="support-v1",
        sentinel_set_fingerprint="set-one",
        correct_examples=27,
        total_examples=30,
        example_agreement=0.9,
        example_confidence_low=0.74,
        example_confidence_high=0.97,
        correct_labels=27,
        total_labels=30,
        label_agreement=0.9,
        status="healthy",
    ))
    storage.insert_evaluator_health(EvaluatorHealthRecord(
        evaluator_fingerprint="other-fingerprint",
        tenant_id="__verdict_local__",
        sentinel_set_name="other-v1",
        sentinel_set_fingerprint="set-two",
        correct_examples=0,
        total_examples=30,
        example_agreement=0,
        example_confidence_low=0,
        example_confidence_high=0.11,
        correct_labels=0,
        total_labels=30,
        label_agreement=0,
        status="degraded",
    ))
    storage.close()

    bundle = build_bundle(path)

    assert bundle["evaluation"]["selectedIdentity"]["fingerprint"] == (
        "selected-fingerprint"
    )
    assert bundle["evaluatorHealth"] == [{
        "id": bundle["evaluatorHealth"][0]["id"],
        "evaluatedAt": bundle["evaluatorHealth"][0]["evaluatedAt"],
        "sentinelSetName": "support-v1",
        "sentinelSetFingerprint": "set-one",
        "correctExamples": 27,
        "totalExamples": 30,
        "exampleAgreement": 90.0,
        "exampleConfidenceLow": 74.0,
        "exampleConfidenceHigh": 97.0,
        "correctLabels": 27,
        "totalLabels": 30,
        "labelAgreement": 90.0,
        "status": "healthy",
        "errorCount": 0,
        "methodVersion": "2",
    }]


def test_tenant_dashboard_does_not_expose_ownerless_evaluator_health(tmp_path):
    """A shared fingerprint must not turn an unowned a20 row into tenant data."""
    import httpx

    path = tmp_path / "shared-health.db"
    storage = SQLiteStorage(str(path))
    trace = Trace(tenant_id="customer-a", provider="openai")
    storage.insert_trace(trace)
    storage.insert_judgment(Judgment(
        trace_id=trace.trace_id,
        evaluator_provider="fake",
        evaluator_fingerprint="shared-fingerprint",
        expected_dimensions=["quality"],
        judge_models=["shared-judge"],
        dimensions=[DimensionScore(name="quality", verdict=Verdict.PASS)],
    ))
    storage.insert_evaluator_health(EvaluatorHealthRecord(
        evaluator_fingerprint="shared-fingerprint",
        sentinel_set_name="TENANT_B_HEALTH_CANARY",
        sentinel_set_fingerprint="foreign-set",
    ))
    storage.close()

    async def request_data():
        transport = httpx.ASGITransport(app=create_app(
            storage=f"sqlite:///{path}", tenant_id="customer-a"
        ))
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return await client.get("/api/data")

    response = asyncio.run(request_data())
    assert response.status_code == 200
    assert response.json()["evaluatorHealth"] == []


def test_tenant_dashboard_filters_health_before_limit_with_shared_fingerprint(tmp_path):
    import httpx

    path = tmp_path / "tenant-health.db"
    storage = SQLiteStorage(str(path))
    fingerprint = "shared-fingerprint"
    for tenant_id in ("customer-a", "customer-b"):
        trace = Trace(tenant_id=tenant_id, provider="openai")
        storage.insert_trace(trace)
        insert_current_judgment(storage, Judgment(
            trace_id=trace.trace_id,
            evaluator_provider="fake",
            evaluator_fingerprint=fingerprint,
            expected_dimensions=["quality"],
            judge_models=["shared-judge"],
            dimensions=[DimensionScore(name="quality", verdict=Verdict.PASS)],
        ))
    now = datetime.now(timezone.utc)
    storage.insert_evaluator_health(EvaluatorHealthRecord(
        tenant_id="customer-a",
        evaluated_at=now,
        evaluator_fingerprint=fingerprint,
        sentinel_set_name="customer-a-set",
        sentinel_set_fingerprint="a-set",
    ))
    for index in range(35):
        storage.insert_evaluator_health(EvaluatorHealthRecord(
            tenant_id="customer-b",
            evaluated_at=now + timedelta(seconds=index + 1),
            evaluator_fingerprint=fingerprint,
            sentinel_set_name=f"customer-b-set-{index}",
            sentinel_set_fingerprint=f"b-set-{index}",
        ))
    storage.close()

    async def request_data(tenant_id):
        transport = httpx.ASGITransport(app=create_app(
            storage=f"sqlite:///{path}", tenant_id=tenant_id
        ))
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            return await client.get("/api/data")

    customer_a = asyncio.run(request_data("customer-a"))
    customer_b = asyncio.run(request_data("customer-b"))
    assert customer_a.status_code == customer_b.status_code == 200
    assert [row["sentinelSetName"] for row in customer_a.json()["evaluatorHealth"]] == [
        "customer-a-set"
    ]
    assert len(customer_b.json()["evaluatorHealth"]) == 30
    assert all(
        row["sentinelSetName"].startswith("customer-b-set-")
        for row in customer_b.json()["evaluatorHealth"]
    )
    assert [row["sentinelSetName"] for row in build_bundle(
        path, registry_tenant="customer-a"
    )["evaluatorHealth"]] == ["customer-a-set"]


def test_read_only_dashboard_hides_health_when_a20_schema_lacks_tenant_column(tmp_path):
    path = tmp_path / "old-schema-health.db"
    storage = SQLiteStorage(str(path))
    trace = Trace(tenant_id="customer-a", provider="openai")
    storage.insert_trace(trace)
    storage.insert_judgment(Judgment(
        trace_id=trace.trace_id,
        evaluator_provider="fake",
        evaluator_fingerprint="old-schema-judge",
        expected_dimensions=["quality"],
        judge_models=["shared-judge"],
        dimensions=[DimensionScore(name="quality", verdict=Verdict.PASS)],
    ))
    storage.insert_evaluator_health(EvaluatorHealthRecord(
        tenant_id="customer-a",
        evaluator_fingerprint="old-schema-judge",
        sentinel_set_name="old-schema-set",
        sentinel_set_fingerprint="old-schema-set",
    ))
    storage.close()
    with sqlite3.connect(path) as connection:
        connection.execute("ALTER TABLE evaluator_health DROP COLUMN tenant_id")

    assert build_bundle(path, registry_tenant="customer-a")["evaluatorHealth"] == []


def test_host_routed_tenant_cannot_calibrate_process_tenant_health(
    tmp_path, monkeypatch
):
    import httpx
    from fastapi import FastAPI, Request

    path = tmp_path / "host-routed-health.db"
    storage = SQLiteStorage(str(path))
    for tenant_id in ("customer-a", "customer-b"):
        trace = Trace(tenant_id=tenant_id, provider="openai")
        storage.insert_trace(trace)
        insert_current_judgment(storage, Judgment(
            trace_id=trace.trace_id,
            evaluator_provider="fake",
            evaluator_fingerprint="shared-fingerprint",
            expected_dimensions=["quality"],
            judge_models=["shared-judge"],
            dimensions=[DimensionScore(name="quality", verdict=Verdict.PASS)],
        ))
    storage.close()

    def calibration_stub(writable, *, tenant_id, **_kwargs):
        writable.insert_evaluator_health(EvaluatorHealthRecord(
            tenant_id=tenant_id,
            evaluator_fingerprint="shared-fingerprint",
            sentinel_set_name="calibration-result",
            sentinel_set_fingerprint="set",
        ))
        return {"status": "healthy"}

    monkeypatch.setattr(
        "verdict.dashboard.evaluator_lab.execute_calibration", calibration_stub
    )
    monkeypatch.setattr(
        "verdict.dashboard.evaluator_lab.preview_calibration",
        lambda **_kwargs: {"upperStaticListPriceUsd": 0.01},
    )
    host = FastAPI()

    @host.middleware("http")
    async def authorize_tenant(request: Request, call_next):
        request.state.verdict_registry_tenant = request.headers.get("x-test-tenant")
        return await call_next(request)

    host.mount("/verdict", create_app(
        storage=f"sqlite:///{path}", tenant_id="customer-a"
    ))

    async def request_data():
        transport = httpx.ASGITransport(app=host)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://testserver"
        ) as client:
            token_response = await client.get(
                "/verdict/api/setup/token", headers={"x-test-tenant": "customer-a"}
            )
            token = token_response.json()["setupToken"]
            headers_b = {"x-test-tenant": "customer-b", "x-verdict-setup": token}
            headers_a = {"x-test-tenant": "customer-a", "x-verdict-setup": token}
            foreign_token = await client.get(
                "/verdict/api/setup/token", headers=headers_b
            )
            foreign_run = await client.post(
                "/verdict/api/evaluators/calibration/run", headers=headers_b,
                json={"labelSetPath": "unused", "maxEstimatedUsd": 0.01},
            )
            own_run = await client.post(
                "/verdict/api/evaluators/calibration/run", headers=headers_a,
                json={"labelSetPath": "unused", "maxEstimatedUsd": 0.01},
            )
            own_data = await client.get("/verdict/api/data", headers=headers_a)
            foreign_data = await client.get("/verdict/api/data", headers=headers_b)
            foreign_control = await client.get("/verdict/api/control", headers=headers_b)
            foreign_monitor = await client.get("/verdict/api/monitor", headers=headers_b)
            foreign_evaluators = await client.get(
                "/verdict/api/evaluators", headers=headers_b
            )
            own_control = await client.get("/verdict/api/control", headers=headers_a)
            own_monitor = await client.get("/verdict/api/monitor", headers=headers_a)
            own_evaluators = await client.get(
                "/verdict/api/evaluators", headers=headers_a
            )
            return (
                foreign_token, foreign_run, own_run, own_data, foreign_data,
                foreign_control, foreign_monitor, foreign_evaluators,
                own_control, own_monitor, own_evaluators,
            )

    (
        foreign_token, foreign_run, own_run, own_data, foreign_data,
        foreign_control, foreign_monitor, foreign_evaluators,
        own_control, own_monitor, own_evaluators,
    ) = asyncio.run(request_data())
    assert foreign_token.status_code == 403
    assert foreign_run.status_code == 403
    assert own_run.status_code == 200
    assert [row["sentinelSetName"] for row in own_data.json()["evaluatorHealth"]] == [
        "calibration-result"
    ]
    assert foreign_data.json()["evaluatorHealth"] == []
    assert foreign_control.status_code == 403
    assert foreign_monitor.status_code == 403
    assert foreign_evaluators.status_code == 403
    assert own_control.status_code == 200
    assert own_monitor.status_code == 200
    assert own_evaluators.status_code == 200


def test_bundle_excludes_unclear_from_every_pass_rate_denominator(tmp_path):
    """P0-3: PASS / (PASS + FAIL); UNCLEAR is coverage, not failure."""
    path = tmp_path / "unclear-denominators.db"
    storage = SQLiteStorage(str(path))
    started = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for index, verdict in enumerate((Verdict.PASS, Verdict.FAIL, Verdict.UNCLEAR)):
        trace = Trace(
            trace_id=f"trace-{index}",
            started_at=started,
            ended_at=started,
            provider="openai",
            request_model="gpt-4o-mini",
            cluster_id="refund",
            prompt_redacted=f"Prompt {index}",
            response_redacted=f"Response {index}",
        )
        storage.insert_trace(trace)
        insert_current_judgment(storage, Judgment(
            trace_id=trace.trace_id,
            rubric_name="quality",
            rubric_version="1",
            judge_models=["judge-model"],
            dimensions=[
                DimensionScore(name="quality", verdict=verdict),
                DimensionScore(name="unclear_only", verdict=Verdict.UNCLEAR),
            ],
        ))
    storage.close()

    bundle = build_bundle(path)
    by_dimension = {row["dim"]: row for row in bundle["dimensionOverall"]}

    assert by_dimension["quality"] == {
        "dim": "quality",
        "passRate": 50.0,
        "pass": 1,
        "fail": 1,
        "unclear": 1,
        "tot": 3,
    }
    assert by_dimension["unclear_only"]["passRate"] is None
    assert bundle["providers"][0]["passRate"] == 50.0
    assert bundle["passrate"] == [{"hour": 0, "openai": 50.0}]
    assert bundle["clusterPassrate"] == [{"hour": 0, "refund": 50.0}]
    assert bundle["scoreCoverage"] == {
        "pass": 1, "fail": 1, "unclear": 4,
        "missing": 0, "error": 0, "evaluable": 2,
    }
    sample_by_id = {sample["trace_id"]: sample for sample in bundle["samples"]}
    assert sample_by_id["trace-0"]["providerStatus"] == "no_error_recorded"
    assert sample_by_id["trace-0"]["judgeStatus"] == "unclear"
    assert sample_by_id["trace-1"]["judgment"]["summary"]["status"] == "fail"
    assert sample_by_id["trace-1"]["judgeStatus"] == "fail"
    assert sample_by_id["trace-2"]["judgment"]["summary"]["status"] == "unclear"
    assert sample_by_id["trace-2"]["judgeStatus"] == "unclear"
    fail_only = build_bundle(path, trace_judge_status="fail")
    assert [sample["trace_id"] for sample in fail_only["samples"]] == ["trace-1"]
    exact = build_bundle(path, trace_id="trace-0")
    assert [sample["trace_id"] for sample in exact["samples"]] == [
        "trace-2", "trace-1", "trace-0",
    ]
    assert exact["samples"][-1]["deterministicFacts"] == {
        "providerOutcome": "no_error_recorded",
        "promptPresent": True,
        "responsePresent": True,
        "judgeEligible": True,
        "notEvaluableReason": None,
        "responseCharacters": 10,
        "validJson": False,
        "refusalSignature": False,
        "apologyStart": False,
        "hedgePhrases": 0,
    }


def test_bundle_uses_latest_duplicate_independent_of_insertion_order(tmp_path):
    created = datetime(2026, 1, 1, tzinfo=timezone.utc)
    outputs = []
    for filename, order in (("forward.db", ("old", "new")), ("reverse.db", ("new", "old"))):
        path = tmp_path / filename
        storage = SQLiteStorage(str(path))
        trace = Trace(
            trace_id="trace-1",
            started_at=created,
            provider="openai",
            cluster_id="refund",
            prompt_redacted="Prompt",
            response_redacted="Response",
        )
        storage.insert_trace(trace)
        judgments = {
            "old": Judgment(
                judgment_id="old",
                trace_id=trace.trace_id,
                created_at=created,
                judge_models=["judge-model"],
                dimensions=[DimensionScore(name="quality", verdict=Verdict.PASS)],
            ),
            "new": Judgment(
                judgment_id="new",
                trace_id=trace.trace_id,
                created_at=created + timedelta(seconds=1),
                judge_models=["judge-model"],
                dimensions=[DimensionScore(name="quality", verdict=Verdict.FAIL)],
            ),
        }
        for name in order:
            insert_current_judgment(storage, judgments[name])
        storage.close()
        outputs.append(build_bundle(path))

    for bundle in outputs:
        assert bundle["meta"]["totalJudged"] == 1
        assert bundle["dimensionOverall"][0] == {
            "dim": "quality", "passRate": 0.0,
            "pass": 0, "fail": 1, "unclear": 0, "tot": 1,
        }
        assert bundle["samples"][0]["judgment"]["dims"][0]["verdict"] == "fail"
    assert outputs[0]["dimensionOverall"] == outputs[1]["dimensionOverall"]


def test_bundle_preserves_unknown_provider_and_model_values_without_crashing(tmp_path):
    path = tmp_path / "extension-values.db"
    storage = SQLiteStorage(str(path))
    values = [
        ("custom-gateway", "vendor/model:beta"),
        ("custom.with.dot", "model.one"),
        ("__provider_null__", "literal-marker"),
        ("", ""),
        (None, None),
        ("vendor/模型", "model with spaces"),
        ("x" * 300, "y" * 300),
    ]
    for index, (provider, model) in enumerate(values):
        storage.insert_trace(Trace(
            trace_id=f"trace-{index}",
            provider=provider,
            request_model=model,
            cluster_id="extensions",
            prompt_redacted=f"Prompt {index}",
            response_redacted=f"Response {index}",
        ))
    storage.close()

    bundle = build_bundle(path)

    raw_providers = [provider["rawProvider"] for provider in bundle["providers"]]
    assert {
        "custom-gateway", "custom.with.dot", "__provider_null__", "", None,
        "vendor/模型", "x" * 300,
    } == set(raw_providers)
    assert all(provider["key"] for provider in bundle["providers"])
    assert all(
        provider["key"] in {"anthropic", "openai", "google"}
        or (
            provider["key"].startswith("provider_")
            and len(provider["key"]) == len("provider_") + 16
        )
        for provider in bundle["providers"]
    )
    assert len({provider["key"] for provider in bundle["providers"]}) == len(values)
    assert all(sample["providerKey"] for sample in bundle["samples"])


def test_bundle_labels_provider_aggregate_with_multiple_models_explicitly(tmp_path):
    path = tmp_path / "multiple-models.db"
    storage = SQLiteStorage(str(path))
    for model in ("model-a", "model-b"):
        storage.insert_trace(Trace(
            provider="custom-gateway",
            request_model=model,
            prompt_redacted="Prompt",
        ))
    storage.close()

    provider = build_bundle(path)["providers"][0]

    assert provider["model"] == "multiple models (2)"
    assert provider["models"] == ["model-a", "model-b"]


def test_bundle_never_reemits_content_canaries_from_storage(tmp_path):
    import json

    path = tmp_path / "redaction-boundary.db"
    storage = SQLiteStorage(str(path))
    canary = "api-secret@example.com"
    trace = Trace(
        provider="custom-gateway",
        request_model="model",
        prompt_redacted=f"Prompt {canary}",
        response_redacted=f"Response {canary}",
        error=f"Error {canary}",
        raw_messages=[{
            "role": "assistant",
            "content": [{"type": "tool_result", "content": {"email": canary}}],
        }],
    )
    storage.insert_trace(trace)
    stored = storage.get_trace(trace.trace_id)
    storage.close()

    bundle = build_bundle(path)

    assert canary not in json.dumps(bundle, sort_keys=True)
    assert canary not in repr(stored)


def test_bundle_redacts_legacy_rows_that_bypassed_current_storage_boundary(tmp_path):
    import json
    import sqlite3

    path = tmp_path / "legacy-privacy.db"
    storage = SQLiteStorage(str(path))
    trace = Trace(
        trace_id="legacy-trace",
        provider="openai",
        cluster_id="legacy",
        prompt_redacted="safe",
        response_redacted="safe",
    )
    storage.insert_trace(trace)
    storage.insert_judgment(Judgment(
        judgment_id="legacy-judgment",
        trace_id=trace.trace_id,
        judge_models=["legacy-judge"],
        dimensions=[DimensionScore(name="quality", verdict=Verdict.FAIL)],
    ))
    storage.close()

    canary = "legacy-leak@example.com"
    connection = sqlite3.connect(path)
    try:
        connection.execute(
            "UPDATE traces SET prompt_redacted=?, response_redacted=?, error=?",
            (canary, canary, canary),
        )
        connection.execute(
            "UPDATE judgments SET dimensions_json=?",
            (json.dumps([{
                "name": "quality",
                "verdict": "fail",
                "reasoning": canary,
                "judge_model": "legacy-judge",
            }]),),
        )
        connection.commit()
    finally:
        connection.close()

    bundle = build_bundle(path)

    assert canary not in json.dumps(bundle, sort_keys=True)


def test_bundle_supports_database_without_historical_drift_table(tmp_path):
    path = tmp_path / "pre-drift-schema.db"
    storage = SQLiteStorage(str(path))
    storage.insert_trace(Trace(provider="openai", prompt_redacted="Prompt"))
    storage.close()
    connection = sqlite3.connect(path)
    try:
        connection.execute("DROP TABLE drift_signals")
        connection.commit()
    finally:
        connection.close()

    bundle = build_bundle(path)

    assert bundle["meta"]["totalTraces"] == 1
    assert "driftSignals" not in bundle


def test_nameless_historical_dimension_remains_unclear_in_trace_summary(tmp_path):
    import json

    path = tmp_path / "nameless-dimension.db"
    storage = SQLiteStorage(str(path))
    trace = Trace(
        trace_id="trace-nameless",
        provider="openai",
        cluster_id="support",
        prompt_redacted="Prompt",
    )
    storage.insert_trace(trace)
    insert_current_judgment(storage, Judgment(
        judgment_id="judgment-nameless",
        trace_id=trace.trace_id,
        evaluator_provider="fake",
        evaluator_fingerprint="nameless-evaluator",
        evaluator_config={"temperature": 0},
        expected_dimensions=["quality"],
        judge_models=["judge"],
        dimensions=[DimensionScore(name="quality", verdict=Verdict.PASS)],
    ))
    storage.close()
    connection = sqlite3.connect(path)
    try:
        connection.execute(
            "UPDATE judgments SET dimensions_json=? WHERE judgment_id=?",
            (json.dumps([
                {"name": "quality", "verdict": "pass"},
                {"name": "", "verdict": "pass"},
            ]), "judgment-nameless"),
        )
        connection.commit()
    finally:
        connection.close()

    bundle = build_bundle(path)
    [sample] = bundle["samples"]

    assert bundle["scoreCoverage"]["unclear"] == 1
    assert sample["judgment"]["summary"] == {
        "status": "unclear",
        "pass": 1,
        "fail": 0,
        "unclear": 1,
        "missing": 0,
        "passRate": 100.0,
    }
    assert sample["judgment"]["dims"] == [{
        "name": "quality", "verdict": "pass", "reasoning": "",
    }]


def test_bundle_normalizes_mixed_naive_and_aware_historical_timestamps(tmp_path):
    path = tmp_path / "mixed-timestamps.db"
    storage = SQLiteStorage(str(path))
    storage.insert_trace(Trace(
        trace_id="legacy-naive",
        started_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        provider="openai",
        prompt_redacted="Legacy",
    ))
    storage.insert_trace(Trace(
        trace_id="current-aware",
        started_at=datetime(2026, 1, 1, 1, tzinfo=timezone.utc),
        provider="openai",
        prompt_redacted="Current",
    ))
    storage.close()
    connection = sqlite3.connect(path)
    try:
        connection.execute(
            "UPDATE traces SET started_at = ? WHERE trace_id = ?",
            ("2026-01-01T00:00:00", "legacy-naive"),
        )
        connection.commit()
    finally:
        connection.close()

    bundle = build_bundle(path)

    assert bundle["meta"]["durationHours"] == 1
    assert bundle["meta"]["runStart"] == "2026-01-01T00:00:00+00:00"
    assert {
        sample["trace_id"]: sample["started_at"] for sample in bundle["samples"]
    }["legacy-naive"] == "2026-01-01T00:00:00+00:00"
    assert {sample["trace_id"] for sample in bundle["samples"]} == {
        "legacy-naive", "current-aware",
    }


def test_bundle_treats_malformed_historical_latency_as_unavailable(tmp_path):
    path = tmp_path / "malformed-latency.db"
    storage = SQLiteStorage(str(path))
    storage.insert_trace(Trace(
        trace_id="bad-latency",
        provider="openai",
        prompt_redacted="Prompt",
        latency_ms=12.5,
    ))
    storage.close()
    connection = sqlite3.connect(path)
    try:
        connection.execute(
            "UPDATE traces SET latency_ms = ? WHERE trace_id = ?",
            ("not-a-number", "bad-latency"),
        )
        connection.commit()
    finally:
        connection.close()

    bundle = build_bundle(path)

    assert bundle["providers"][0]["avgLatency"] == 0.0
    assert bundle["samples"][0]["latency_ms"] is None


def test_bundle_preserves_subsecond_latency_in_provider_and_series_views(tmp_path):
    path = tmp_path / "subsecond-latency.db"
    storage = SQLiteStorage(str(path))
    storage.insert_trace(Trace(
        trace_id="one-millisecond",
        started_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        provider="openai",
        prompt_redacted="Prompt",
        latency_ms=1,
    ))
    storage.close()

    bundle = build_bundle(path)

    assert bundle["providers"][0]["avgLatency"] == 0.001
    assert bundle["tsRows"][0]["openai_lat"] == 0.001


def test_bundle_handles_sqlite_file_without_verdict_tables(tmp_path):
    path = tmp_path / "empty-schema.db"
    sqlite3.connect(path).close()

    bundle = build_bundle(path)

    assert bundle["meta"]["totalTraces"] == 0
    assert bundle["evaluation"]["status"] == "empty"


def test_bundle_handles_historical_database_without_judgments_table(tmp_path):
    path = tmp_path / "traces-only.db"
    connection = sqlite3.connect(path)
    try:
        connection.execute(
            """CREATE TABLE traces (
                trace_id TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                provider TEXT,
                request_model TEXT,
                cluster_id TEXT,
                latency_ms REAL,
                input_tokens INTEGER,
                output_tokens INTEGER,
                cost_usd REAL,
                error TEXT,
                prompt_redacted TEXT,
                response_redacted TEXT,
                finish_reason TEXT
            )"""
        )
        connection.execute(
            """INSERT INTO traces (
                trace_id, started_at, provider, request_model, prompt_redacted
            ) VALUES (?, ?, ?, ?, ?)""",
            ("legacy", "2026-01-01T00:00:00", "openai", "legacy-model", "Prompt"),
        )
        connection.commit()
    finally:
        connection.close()

    bundle = build_bundle(path)
    assert bundle["meta"]["monitorEligibleCalls"] == 0

    assert bundle["meta"]["totalTraces"] == 1
    assert bundle["evaluation"]["status"] == "empty"


def test_mixed_provider_chart_selects_real_series_despite_retired_signal(tmp_path):
    path = tmp_path / "mixed-provider-focus.db"
    storage = SQLiteStorage(str(path))
    started = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for index, provider in enumerate(("anthropic", "openai")):
        trace = Trace(
            trace_id=f"trace-{provider}",
            started_at=started + timedelta(hours=index),
            provider=provider,
            cluster_id="mixed-support",
            prompt_redacted="Prompt",
        )
        storage.insert_trace(trace)
        insert_current_judgment(storage, Judgment(
            trace_id=trace.trace_id,
            evaluator_provider="fake",
            evaluator_fingerprint="mixed-evaluator",
            evaluator_config={"temperature": 0},
            expected_dimensions=["relevance"],
            judge_models=["judge"],
            dimensions=[DimensionScore(name="relevance", verdict=Verdict.PASS)],
        ))
    _persist_drift_snapshot(storage, DriftSignal(
        cluster_id="mixed-support",
        dimension="relevance",
        evaluator_fingerprint="mixed-evaluator",
    ))
    storage.close()

    bundle = build_bundle(path)

    assert "driftSignals" not in bundle
    assert bundle["focusProvider"] == "anthropic"
    assert bundle["focusProviderLabel"] == "anthropic"
    assert any(row["relevance"] == 100.0 for row in bundle["haikuDim"])


def test_custom_rubric_dimension_populates_focused_dimension_series(tmp_path):
    path = tmp_path / "custom-dimension-focus.db"
    storage = SQLiteStorage(str(path))
    trace = Trace(
        trace_id="custom-dimension",
        provider="openai",
        cluster_id="agent",
        prompt_redacted="Prompt",
    )
    storage.insert_trace(trace)
    insert_current_judgment(storage, Judgment(
        trace_id=trace.trace_id,
        evaluator_provider="fake",
        evaluator_fingerprint="custom-dimension-evaluator",
        evaluator_config={"temperature": 0},
        expected_dimensions=["action_correctness"],
        judge_models=["judge"],
        dimensions=[DimensionScore(
            name="action_correctness",
            verdict=Verdict.PASS,
        )],
    ))
    storage.close()

    bundle = build_bundle(path)

    assert bundle["dimensionOverall"][0]["dim"] == "action_correctness"
    assert bundle["haikuDim"] == [{"hour": 0, "action_correctness": 100.0}]


def test_multi_provider_bundle_omits_unused_cluster_time_series(tmp_path):
    path = tmp_path / "multi-provider-clusters.db"
    storage = SQLiteStorage(str(path))
    for provider, cluster in (("openai", "refund"), ("anthropic", "shipping")):
        trace = Trace(provider=provider, cluster_id=cluster)
        storage.insert_trace(trace)
        storage.insert_judgment(Judgment(
            trace_id=trace.trace_id,
            dimensions=[DimensionScore(name="quality", verdict=Verdict.PASS)],
        ))
    storage.close()

    bundle = build_bundle(path)

    assert len(bundle["providers"]) == 2
    assert bundle["clusterPassrate"] == []


def test_time_series_size_is_bounded_by_observed_bins_not_elapsed_wall_time(tmp_path):
    path = tmp_path / "sparse-years.db"
    storage = SQLiteStorage(str(path))
    for trace_id, started_at, verdict in (
        ("old", datetime(2000, 1, 1, tzinfo=timezone.utc), Verdict.PASS),
        ("new", datetime(2026, 1, 1, tzinfo=timezone.utc), Verdict.FAIL),
    ):
        storage.insert_trace(Trace(
            trace_id=trace_id,
            started_at=started_at,
            provider="openai",
            cluster_id="support",
        ))
        insert_current_judgment(storage, Judgment(
            trace_id=trace_id,
            dimensions=[DimensionScore(name="quality", verdict=verdict)],
        ))
    storage.close()

    bundle = build_bundle(path)

    assert len(bundle["tsRows"]) == 2
    assert len(bundle["passrate"]) == 2
    assert len(bundle["clusterPassrate"]) == 2


def test_dashboard_reads_pre_cluster_schema_without_503_or_mutating_it(tmp_path):
    import httpx

    path = tmp_path / "legacy-dashboard.db"
    connection = sqlite3.connect(path)
    connection.executescript(
        """
        CREATE TABLE traces (
            trace_id TEXT PRIMARY KEY, started_at TEXT NOT NULL,
            provider TEXT, operation TEXT, request_model TEXT, response_model TEXT,
            input_tokens INTEGER, output_tokens INTEGER, temperature REAL,
            max_tokens INTEGER, finish_reason TEXT, error TEXT, latency_ms REAL,
            prompt_redacted TEXT, response_redacted TEXT, raw_messages_json TEXT,
            tenant_id TEXT, session_id TEXT, user_id_hash TEXT,
            tags_json TEXT, cost_usd REAL
        );
        INSERT INTO traces (
            trace_id, started_at, provider, request_model, prompt_redacted
        ) VALUES (
            'legacy', '2026-01-01T00:00:00+00:00', 'openai', 'legacy-model', 'Prompt'
        );
        """
    )
    connection.close()

    before = path.read_bytes()
    bundle = build_bundle(path)

    assert bundle["meta"]["totalTraces"] == 1
    assert bundle["clusters"] == []
    assert bundle["samples"][0]["cluster_id"] is None
    assert path.read_bytes() == before

    async def request_historical_data():
        transport = httpx.ASGITransport(app=create_app(storage=f"sqlite:///{path}"))
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            data = await client.get("/api/data?trace_id=legacy&report_days=0")
            monitor = await client.get("/api/monitor")
            return data, monitor

    data, monitor = asyncio.run(request_historical_data())
    assert data.status_code == 200
    assert [sample["trace_id"] for sample in data.json()["samples"]] == ["legacy"]
    assert data.json()["monitor"]["state"] == "not_configured"
    assert monitor.status_code == 200
    assert monitor.json()["state"] == "not_configured"
    assert path.read_bytes() == before


def test_custom_provider_late_trace_is_selected_using_chart_safe_key(tmp_path):
    path = tmp_path / "custom-provider-late.db"
    storage = SQLiteStorage(str(path))
    started = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for index in range(45):
        storage.insert_trace(Trace(
            trace_id=f"early-{index:02d}",
            started_at=started + timedelta(minutes=index),
            provider="openai",
            cluster_id="other",
            prompt_redacted="Early",
        ))
    late = Trace(
        trace_id="late-custom",
        started_at=started + timedelta(hours=5),
        provider="custom-gateway",
        cluster_id="custom-cluster",
        prompt_redacted="Late custom",
    )
    storage.insert_trace(late)
    storage.insert_judgment(Judgment(
        trace_id=late.trace_id,
        evaluator_provider="fake",
        evaluator_fingerprint="custom-evaluator",
        evaluator_config={"temperature": 0},
        expected_dimensions=["relevance"],
        judge_models=["judge"],
        dimensions=[DimensionScore(name="relevance", verdict=Verdict.FAIL)],
    ))
    _persist_drift_snapshot(storage, DriftSignal(
        cluster_id="custom-cluster",
        dimension="relevance",
        evaluator_fingerprint="custom-evaluator",
    ))
    storage.close()

    bundle = build_bundle(path)

    assert "driftSignals" not in bundle
    assert "late-custom" in {sample["trace_id"] for sample in bundle["samples"]}


def test_authenticated_cors_preflight_reaches_cors_middleware(monkeypatch):
    import httpx

    monkeypatch.setenv("VERDICT_USER", "reviewer")
    monkeypatch.setenv("VERDICT_PASS", "secret")
    monkeypatch.setenv("VERDICT_CORS_ORIGINS", "https://review.example")
    async def request_preflight():
        transport = httpx.ASGITransport(app=create_app())
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:
            return await client.options(
                "/api/data",
                headers={
                    "Origin": "https://review.example",
                    "Access-Control-Request-Method": "GET",
                },
            )

    response = asyncio.run(request_preflight())

    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == "https://review.example"


def test_basic_auth_gates_dashboard_shells_and_data_but_not_health(monkeypatch):
    import base64

    import httpx

    monkeypatch.setenv("VERDICT_USER", "reviewer")
    monkeypatch.setenv("VERDICT_PASS", "secret")
    app = create_app()

    async def requests():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            token = base64.b64encode(b"reviewer:secret").decode()
            return (
                await client.get("/"),
                await client.get("/api/health"),
                await client.get("/dashboard"),
                await client.get("/api/data"),
                await client.get("/api/registry"),
                await client.get("/dashboard", headers={"Authorization": f"Basic {token}"}),
                await client.get("/docs"),
                await client.get("/redoc"),
                await client.get("/openapi.json"),
                await client.get("/openapi.json", headers={"Authorization": f"Basic {token}"}),
            )

    landing, health, dashboard, data, registry, authenticated, docs, redoc, schema, authorized_schema = asyncio.run(requests())

    assert landing.status_code == 401
    assert health.status_code == 200
    assert dashboard.status_code == 401
    assert data.status_code == 401
    assert registry.status_code == 401
    assert dashboard.headers["www-authenticate"] == 'Basic realm="Verdict"'
    assert landing.headers["www-authenticate"] == 'Basic realm="Verdict"'
    assert authenticated.status_code == 200
    assert docs.status_code == redoc.status_code == schema.status_code == 401
    assert authorized_schema.status_code == 200


def test_basic_auth_covers_every_dashboard_api_route_even_with_setup_capability(
    tmp_path, monkeypatch,
):
    import re

    from fastapi.testclient import TestClient

    monkeypatch.setenv("VERDICT_USER", "reviewer")
    monkeypatch.setenv("VERDICT_PASS", "synthetic-password")
    app = create_app(storage=str(tmp_path / "empty.db"))
    client = TestClient(app)
    authenticated = ("reviewer", "synthetic-password")
    token_response = client.get("/api/setup/token", auth=authenticated)
    assert token_response.status_code == 200
    setup_token = token_response.json()["setupToken"]

    for route in app.routes:
        path = getattr(route, "path", "")
        if not path.startswith("/api/") or path == "/api/health":
            continue
        concrete_path = re.sub(r"\{[^/]+\}", "synthetic", path)
        response = client.get(concrete_path, headers={"X-Verdict-Setup": setup_token})
        assert response.status_code == 401, path

    assert client.get("/api/health").status_code == 200


@pytest.mark.parametrize("prefix", ["/verdict", "/nested/verdict"])
def test_basic_auth_covers_dashboard_mounted_under_a_host_prefix(
    tmp_path, monkeypatch, prefix,
):
    import re

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    monkeypatch.setenv("VERDICT_USER", "reviewer")
    monkeypatch.setenv("VERDICT_PASS", "synthetic-password")
    dashboard = create_app(
        storage=str(tmp_path / "mounted.db"), operations_page_url="/operations",
    )
    operations = FastAPI()

    @operations.get("/live")
    def operations_page():
        return {"page": "operations"}

    dashboard.mount("/operations", operations)
    host = FastAPI()
    host.mount(prefix, dashboard)
    client = TestClient(host)
    auth = ("reviewer", "synthetic-password")

    for path in (f"{prefix}/", f"{prefix}/dashboard", f"{prefix}/operations/live"):
        assert client.get(path).status_code == 401, path
    for route in dashboard.routes:
        path = getattr(route, "path", "")
        if not path.startswith("/api/") or path == "/api/health":
            continue
        concrete_path = re.sub(r"\{[^/]+\}", "synthetic", path)
        assert client.get(f"{prefix}{concrete_path}").status_code == 401, path

    token_response = client.get(f"{prefix}/api/setup/token", auth=auth)
    assert token_response.status_code == 200
    setup_token = token_response.json()["setupToken"]
    assert client.get(
        f"{prefix}/api/explain/spans/synthetic",
        headers={"X-Verdict-Setup": setup_token},
    ).status_code == 401
    assert client.get(f"{prefix}/api/health").status_code == 200
    assert client.get(f"{prefix}/operations/live", auth=auth).status_code == 200


def test_basic_auth_compares_both_credentials_without_username_short_circuit(monkeypatch):
    import base64
    import secrets

    import httpx

    calls = []
    real_compare = secrets.compare_digest

    def counting_compare(left, right):
        calls.append((left, right))
        return real_compare(left, right)

    monkeypatch.setenv("VERDICT_USER", "reviewer")
    monkeypatch.setenv("VERDICT_PASS", "secret")
    monkeypatch.setattr(secrets, "compare_digest", counting_compare)
    app = create_app()

    async def request():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            token = base64.b64encode(b"wrong:also-wrong").decode()
            return await client.get(
                "/dashboard", headers={"Authorization": f"Basic {token}"}
            )

    response = asyncio.run(request())

    assert response.status_code == 401
    assert calls == [("wrong", "reviewer"), ("also-wrong", "secret")]


def test_missing_sqlite_store_reports_a_first_run_state_without_the_path(tmp_path):
    from fastapi.testclient import TestClient

    missing = tmp_path / "not-created-yet" / "verdict.db"
    client = TestClient(create_app(storage=str(missing)))

    response = client.get("/api/data")

    assert response.status_code == 503
    assert response.json() == {"error": "data unavailable", "state": "store_not_created"}
    assert str(tmp_path) not in response.text
    assert not missing.exists()
    monitor = client.get("/api/monitor")
    assert monitor.status_code == 200
    assert monitor.json()["state"] == "not_configured"
    assert not missing.exists()


def test_unreadable_sqlite_store_is_not_reported_as_a_first_run_state(tmp_path):
    from fastapi.testclient import TestClient

    corrupt = tmp_path / "verdict.db"
    corrupt.write_bytes(b"this is not a sqlite database" * 64)
    client = TestClient(create_app(storage=str(corrupt)))

    response = client.get("/api/data")

    assert response.status_code == 503
    assert response.json() == {"error": "data unavailable"}
