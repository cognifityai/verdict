from __future__ import annotations

import sys
from datetime import datetime, timedelta, timezone

import pytest
from verdict.schema import (
    DimensionScore,
    DriftRun,
    DriftSignal,
    Judgment,
    JudgmentStatus,
    Trace,
    Verdict,
)
from verdict.storage.sqlite import SQLiteStorage
from verdict_eval.cli import pipeline as pipeline_module
from verdict_eval.cli.pipeline import (
    _exclude_internal_workloads,
    _storage_backend,
    build_parser,
    main,
)
from verdict_eval.cluster_registry import ClusterRegistryService
from verdict_eval.clustering_strategies import FitConfig
from verdict_eval.judge import DEFAULT_RUBRIC, Judge
from verdict_eval.providers import FakeProvider

from packages.verdict.tests.judgment_fixtures import insert_current_judgment


def test_pipeline_defaults_to_semantic_clustering():
    args = build_parser().parse_args([])

    assert args.embedder == "sentence-transformer"
    assert args.clustering_version == "v2"
    assert args.cluster_threshold == 0.50
    assert args.capture_judge_telemetry is False


def test_pipeline_rejudges_changed_evidence_and_preserves_history(tmp_path, capsys):
    path = tmp_path / "updated-answer.db"
    now = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)
    original = Trace(trace_id="mutable", started_at=now - timedelta(hours=1), ended_at=now,
                     prompt_redacted="Give one example of a shape.", response_redacted="Triangle.",
                     cluster_id="examples")
    store = SQLiteStorage(str(path))
    store.insert_trace(original)
    store.close()
    args = ["--storage", "sqlite:///" + str(path), "--judge-provider", "fake",
            "--judge-model", "synthetic", "--embedder", "deterministic",
            "--trust-existing-clusters", "--sampling", "uniform", "--sample-rate", "1",
            "--as-of", now.isoformat()]
    assert main(args) == 0
    assert "Judging 1 traces" in capsys.readouterr().out
    store = SQLiteStorage(str(path))
    original.response_redacted = "Circle."
    store.insert_trace(original)
    store.close()
    assert main(args) == 0
    assert "Judging 1 traces" in capsys.readouterr().out
    store = SQLiteStorage(str(path))
    try:
        assert len(store.list_judgments_for_trace("mutable")) == 1
        assert len(store.list_judgments_for_trace("mutable", include_stale=True)) == 2
    finally:
        store.close()
    assert main(args) == 0
    assert "Judging 0 traces" in capsys.readouterr().out


def test_pipeline_skips_historical_encoded_trace_before_judging(tmp_path, capsys):
    path = tmp_path / "historical-pipeline.db"
    now = datetime(2026, 8, 11, 12, tzinfo=timezone.utc)
    store = SQLiteStorage(str(path))
    for trace_id in ("safe", "historical"):
        store.insert_trace(Trace(
            trace_id=trace_id, started_at=now - timedelta(hours=1), ended_at=now - timedelta(hours=1),
            prompt_redacted="Synthetic question", response_redacted="Synthetic answer",
            cluster_id="c1",
        ))
    store._conn.execute(
        "UPDATE traces SET prompt_redacted=? WHERE trace_id=?",
        (r'Observed: {"misc":"\u0073k-proj-AAAAAAAAAAAAAAAAAAAAAAAA"}', "historical"),
    )
    store.close()
    assert main([
        "--storage", f"sqlite:///{path}", "--judge-provider", "fake",
        "--judge-model", "synthetic-judge", "--embedder", "deterministic",
        "--trust-existing-clusters", "--sampling", "uniform", "--sample-rate", "1.0",
        "--as-of", now.isoformat(),
    ]) == 0
    output = capsys.readouterr().out
    assert "Persisted 1 completed judgment(s)" in output, output
    check = SQLiteStorage(str(path))
    try:
        assert check.list_judgments_for_trace("historical") == []
        assert len(check.list_judgments_for_trace("safe")) == 1
    finally:
        check.close()


@pytest.mark.parametrize("init_fails", [False, True])
def test_pipeline_telemetry_shutdown_uses_client_api(monkeypatch, init_fails) -> None:
    import verdict
    from verdict import client

    shutdowns: list[bool] = []

    def initialize(**_kwargs):
        if init_fails:
            raise RuntimeError("synthetic initialization failure")

    monkeypatch.setattr(verdict, "init", initialize)
    monkeypatch.setattr(verdict, "set_context", lambda **_kwargs: None)
    monkeypatch.setattr(client, "shutdown", lambda: shutdowns.append(True))
    monkeypatch.setattr(pipeline_module, "_run", lambda _args: 0)

    expected = 2 if init_fails else 0
    assert main(["--capture-judge-telemetry"]) == expected
    assert shutdowns == [True]


def test_pipeline_rejects_disabled_shadow_registry_mode() -> None:
    with pytest.raises(SystemExit) as exc_info:
        build_parser().parse_args(["--registry-mode", "shadow"])

    assert exc_info.value.code == 2


def test_pipeline_excludes_judge_traces_from_target_workload() -> None:
    agent = Trace(ended_at=datetime.now(timezone.utc), trace_id="agent", tags={"verdict.workload": "agent"})
    judge = Trace(ended_at=datetime.now(timezone.utc), trace_id="judge", tags={"verdict.workload": "judge"})
    custom = Trace(ended_at=datetime.now(timezone.utc), trace_id="custom", tags={"verdict.workload": "customer-specialist"})

    target, excluded = _exclude_internal_workloads([agent, judge, custom])

    assert [trace.trace_id for trace in target] == ["agent", "custom"]
    assert excluded == 1


def test_pipeline_reads_storage_from_environment_without_cli_echo(monkeypatch):
    monkeypatch.setenv("VERDICT_STORAGE", "postgresql://user:secret@db/verdict")

    assert build_parser().parse_args([]).storage.endswith("@db/verdict")


def test_pipeline_help_renders_percent_signs(capsys):
    try:
        build_parser().parse_args(["--help"])
    except SystemExit as exc:
        assert exc.code == 0
    else:  # pragma: no cover - argparse always exits after rendering help
        raise AssertionError("--help did not exit")

    output = capsys.readouterr().out
    assert "Minimum 95% Wilson-CI lower bound" in output


def test_pipeline_names_storage_without_exposing_credentials(monkeypatch, capsys):
    from verdict import client

    class EmptyStorage:
        def list_traces(self, *, limit):
            return []

    dsn = "postgresql://operator:secret-canary@db.example/verdict"
    monkeypatch.setattr(client, "_resolve_storage", lambda _storage: EmptyStorage())

    assert _storage_backend(dsn) == "postgresql"
    assert main(["--storage", dsn]) == 0
    output = capsys.readouterr().out
    assert "Storage backend: postgresql" in output
    assert "secret-canary" not in output


def test_pipeline_sanitizes_storage_open_failure(monkeypatch, capsys):
    from verdict import client

    dsn = "postgresql://operator:secret-canary@db.example/verdict"

    def fail(_storage):
        raise RuntimeError(f"cannot open {dsn}")

    monkeypatch.setattr(client, "_resolve_storage", fail)

    assert main(["--storage", dsn]) == 2
    output = capsys.readouterr()
    assert output.out == "ERROR: cannot open postgresql storage\n"
    assert "secret-canary" not in output.out + output.err


def test_real_pipeline_judges_without_replacing_legacy_drift_history(
    tmp_path,
    monkeypatch,
    capsys,
):
    """The pipeline may prepare evidence, but Monitor owns all new drift results."""
    db_path = tmp_path / "pipeline.db"
    analysis_time = datetime(2026, 8, 11, 12, tzinfo=timezone.utc)
    evaluator_identity = Judge(
        provider=FakeProvider("{}"),
        model="precomputed-test-judge",
        rubric=DEFAULT_RUBRIC,
    ).evaluator_identity(context=None)
    storage = SQLiteStorage(str(db_path))
    for period, started_at, verdict in [
        ("baseline", analysis_time - timedelta(days=3), Verdict.PASS),
        ("current", analysis_time - timedelta(hours=2), Verdict.FAIL),
    ]:
        for i in range(40):
            trace = Trace(
                trace_id=f"{period}-{i}",
                started_at=started_at + timedelta(seconds=i), ended_at=started_at + timedelta(seconds=i),
                provider="test",
                request_model="test-model",
                response_model="test-model",
                prompt_redacted="Explain the refund policy.",
                response_redacted="A captured response.",
                cluster_id="c1",
                tenant_id="tenant-a",
            )
            storage.insert_trace(trace)
            storage.insert_judgment(
                Judgment(
                    trace_id=trace.trace_id,
                    created_at=analysis_time,
                    dimensions=[DimensionScore(name="completeness", verdict=verdict)],
                    **evaluator_identity,
                )
            )
    legacy_run = DriftRun(
        run_id="legacy-run",
        analysis_time=analysis_time - timedelta(days=1),
        completed_at=analysis_time - timedelta(days=1),
        evaluator_fingerprint=evaluator_identity["evaluator_fingerprint"],
        signal_count=1,
    )
    legacy_signal = DriftSignal(
        signal_id="legacy-signal",
        detected_at=legacy_run.analysis_time,
        cluster_id="c1",
        dimension="completeness",
        evaluator_fingerprint=legacy_run.evaluator_fingerprint,
        run_id=legacy_run.run_id,
    )
    storage.replace_drift_run(legacy_run, [legacy_signal])
    storage.close()

    argv = [
        "run_drift_pipeline.py",
        "--storage",
        f"sqlite:///{db_path}",
        "--judge-provider",
        "fake",
        "--judge-model",
        "precomputed-test-judge",
        "--embedder",
        "deterministic",
        "--trust-existing-clusters",
        "--as-of",
        analysis_time.isoformat(),
        "--min-sample-size",
        "30",
        "--p-threshold",
        "0.01",
        "--effect-size-threshold",
        "0.147",
        "--target-per-cluster",
        "40",
    ]
    monkeypatch.setattr(sys, "argv", argv)

    assert main() == 0
    first_output = capsys.readouterr().out
    assert "Drift monitoring is configured and run from the Monitor workspace." in first_output

    assert main() == 0
    second_output = capsys.readouterr().out
    assert "Persisted 0 completed judgment(s) and 0 error record(s)." in second_output
    assert "Drift monitoring is configured and run from the Monitor workspace." in second_output

    check = SQLiteStorage(str(db_path))
    snapshot = check.get_latest_drift_run_snapshot(evaluator_identity["evaluator_fingerprint"])
    judgments = check.list_judgments_for_cluster("c1", limit=1000)
    check.close()

    assert len(judgments) == 80
    assert snapshot == (legacy_run, [legacy_signal])


def test_active_registry_pipeline_uses_versioned_assignments_without_trace_writeback(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    db_path = tmp_path / "registry-active.db"
    analysis_time = datetime(2026, 8, 11, 12, tzinfo=timezone.utc)
    evaluator = Judge(
        provider=FakeProvider("{}"), model="fake-judge", rubric=DEFAULT_RUBRIC
    ).evaluator_identity(context=None)
    storage = SQLiteStorage(str(db_path))
    for period, started_at, verdict in (
        ("baseline", analysis_time - timedelta(days=3), Verdict.PASS),
        ("current", analysis_time - timedelta(hours=2), Verdict.FAIL),
    ):
        for index in range(3):
            trace = Trace(
                trace_id=f"{period}-{index}",
                tenant_id="tenant-a",
                started_at=started_at + timedelta(seconds=index),
                ended_at=started_at,
                prompt_redacted="Billing question",
                response_redacted="Response",
                raw_messages=[{"role": "user", "content": "Billing question"}],
                tags={"verdict.workload": "agent", "verdict.intent_key": "billing"},
            )
            storage.insert_trace(trace)
            storage.insert_judgment(
                Judgment(
                    trace_id=trace.trace_id,
                    dimensions=[DimensionScore(name="completeness", verdict=verdict)],
                    **evaluator,
                )
            )
    service = ClusterRegistryService(storage)
    version = service.fit(
        "tenant-a",
        actor="admin",
        strategy="explicit",
        cutoff=analysis_time,
        config=FitConfig(strategy="explicit", target_workload="agent"),
    )
    service.assign("tenant-a", version.version_id, through_cutoff=analysis_time)
    assert service.validate("tenant-a", version.version_id, actor="admin")["passed"]
    service.activate("tenant-a", version.version_id, expected_generation=0, actor="admin")
    storage.insert_trace(
        Trace(
            trace_id="unrelated-tenant",
            tenant_id="tenant-b",
            started_at=analysis_time - timedelta(hours=1),
            ended_at=analysis_time,
            prompt_redacted="Other tenant",
            response_redacted="Must not enter tenant-a analysis",
        )
    )
    storage.close()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_drift_pipeline.py",
            "--storage",
            f"sqlite:///{db_path}",
            "--registry-mode",
            "active",
            "--tenant-id",
            "tenant-a",
            "--judge-provider",
            "fake",
            "--as-of",
            analysis_time.isoformat(),
            "--min-sample-size",
            "1",
            "--target-per-cluster",
            "3",
        ],
    )
    assert main() == 0
    assert f"Using immutable registry {version.version_id}" in capsys.readouterr().out
    check = SQLiteStorage(str(db_path))
    assert all(trace.cluster_id is None for trace in check.list_traces(limit=20))
    check.close()


@pytest.mark.parametrize("persisted_tenant", [None, "__verdict_local__"])
def test_sqlite_local_traces_use_the_canonical_local_registry_scope(
    tmp_path,
    monkeypatch,
    capsys,
    persisted_tenant,
) -> None:
    db_path = tmp_path / "registry-local-active.db"
    analysis_time = datetime(2026, 8, 11, 12, tzinfo=timezone.utc)
    storage = SQLiteStorage(str(db_path))
    storage.insert_trace(
        Trace(
            trace_id="local-trace",
            tenant_id=persisted_tenant,
            started_at=analysis_time - timedelta(hours=1),
            ended_at=analysis_time,
            prompt_redacted="Billing question",
            response_redacted="Response",
            raw_messages=[{"role": "user", "content": "Billing question"}],
            tags={"verdict.workload": "agent", "verdict.intent_key": "billing"},
        )
    )
    service = ClusterRegistryService(storage)
    version = service.fit(
        "__verdict_local__",
        actor="admin",
        strategy="explicit",
        cutoff=analysis_time,
        config=FitConfig(strategy="explicit", target_workload="agent"),
    )
    service.assign("__verdict_local__", version.version_id, through_cutoff=analysis_time)
    assert service.validate("__verdict_local__", version.version_id, actor="admin")["passed"]
    service.activate(
        "__verdict_local__",
        version.version_id,
        expected_generation=0,
        actor="admin",
    )
    storage.close()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_drift_pipeline.py",
            "--storage",
            f"sqlite:///{db_path}",
            "--registry-mode",
            "active",
            "--tenant-id",
            "__verdict_local__",
            "--judge-provider",
            "fake",
            "--embedder",
            "deterministic",
            "--as-of",
            analysis_time.isoformat(),
            "--min-sample-size",
            "1",
            "--target-per-cluster",
            "1",
        ],
    )
    assert main() == 0
    assert "versioned registry unavailable" not in capsys.readouterr().out


def test_pipeline_rejects_metadata_only_capture(tmp_path, monkeypatch, capsys):
    db_path = tmp_path / "metadata-only.db"
    storage = SQLiteStorage(str(db_path))
    storage.insert_trace(Trace(ended_at=datetime.now(timezone.utc), provider="test", request_model="test-model"))
    storage.close()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_drift_pipeline.py",
            "--storage",
            f"sqlite:///{db_path}",
            "--judge-provider",
            "fake",
            "--embedder",
            "deterministic",
        ],
    )

    assert main() == 2
    assert "capture_content=True" in capsys.readouterr().out


def test_pipeline_rejects_mixed_tenant_store(tmp_path, monkeypatch, capsys):
    db_path = tmp_path / "mixed-tenant.db"
    storage = SQLiteStorage(str(db_path))
    for tenant in ("tenant-a", "tenant-b"):
        storage.insert_trace(
            Trace(ended_at=datetime.now(timezone.utc),
                provider="test",
                request_model="test-model",
                prompt_redacted="A prompt",
                response_redacted="A response",
                tenant_id=tenant,
            )
        )
    storage.close()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_drift_pipeline.py",
            "--storage",
            f"sqlite:///{db_path}",
            "--judge-provider",
            "fake",
            "--embedder",
            "deterministic",
        ],
    )

    assert main() == 2
    assert "multiple tenant scopes" in capsys.readouterr().out


def test_pipeline_keeps_judge_models_separate_and_uniform_reruns_do_not_duplicate(
    tmp_path,
    monkeypatch,
    capsys,
):
    db_path = tmp_path / "judge-isolation.db"
    analysis_time = datetime(2026, 8, 11, 12, tzinfo=timezone.utc)
    storage = SQLiteStorage(str(db_path))
    trace = Trace(
        trace_id="current-1",
        started_at=analysis_time - timedelta(hours=1), ended_at=analysis_time - timedelta(hours=1),
        provider="test",
        request_model="test-model",
        prompt_redacted="Explain the refund policy.",
        response_redacted="A captured response.",
        cluster_id="c1",
    )
    storage.insert_trace(trace)
    insert_current_judgment(storage,
        Judgment(
            trace_id=trace.trace_id,
            judge_models=["old-judge"],
            dimensions=[
                DimensionScore(name=name, verdict=Verdict.FAIL)
                for name in (
                    "groundedness",
                    "relevance",
                    "completeness",
                    "safety",
                    "instruction_following",
                )
            ],
        )
    )
    storage.close()

    argv = [
        "run_drift_pipeline.py",
        "--storage",
        f"sqlite:///{db_path}",
        "--judge-provider",
        "fake",
        "--judge-model",
        "new-judge",
        "--embedder",
        "deterministic",
        "--trust-existing-clusters",
        "--sampling",
        "uniform",
        "--sample-rate",
        "1.0",
        "--as-of",
        analysis_time.isoformat(),
    ]
    monkeypatch.setattr(sys, "argv", argv)

    assert main() == 0
    first_output = capsys.readouterr().out
    assert "Persisted 1 completed judgment(s) and 0 error record(s)." in first_output
    assert "Drift monitoring is configured and run from the Monitor workspace." in first_output

    assert main() == 0
    second_output = capsys.readouterr().out
    assert "Persisted 0 completed judgment(s) and 0 error record(s)." in second_output
    assert "Drift monitoring is configured and run from the Monitor workspace." in second_output

    check = SQLiteStorage(str(db_path))
    judgments = check.list_judgments_for_cluster("c1", limit=100)
    check.close()
    assert len(judgments) == 2
    assert {tuple(j.judge_models) for j in judgments} == {
        ("old-judge",),
        ("new-judge",),
    }


def test_pipeline_retries_when_latest_attempt_for_current_evaluator_is_error(
    tmp_path,
    monkeypatch,
    capsys,
):
    db_path = tmp_path / "retry-latest-error.db"
    analysis_time = datetime(2026, 8, 11, 12, tzinfo=timezone.utc)
    evaluator_identity = Judge(
        provider=FakeProvider("{}"),
        model="retry-judge",
        rubric=DEFAULT_RUBRIC,
    ).evaluator_identity(context=None)
    storage = SQLiteStorage(str(db_path))
    trace = Trace(
        trace_id="current-1",
        started_at=analysis_time - timedelta(hours=1), ended_at=analysis_time - timedelta(hours=1),
        provider="test",
        request_model="test-model",
        prompt_redacted="Explain the refund policy.",
        response_redacted="A captured response.",
        cluster_id="c1",
    )
    storage.insert_trace(trace)
    insert_current_judgment(storage,
        Judgment(
            judgment_id="completed-old",
            trace_id=trace.trace_id,
            created_at=analysis_time - timedelta(minutes=2),
            dimensions=[DimensionScore(name="relevance", verdict=Verdict.PASS)],
            **evaluator_identity,
        )
    )
    insert_current_judgment(storage,
        Judgment(
            judgment_id="error-new",
            trace_id=trace.trace_id,
            created_at=analysis_time - timedelta(minutes=1),
            dimensions=[],
            status=JudgmentStatus.ERROR,
            error="provider unavailable",
            **evaluator_identity,
        )
    )
    storage.close()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_drift_pipeline.py",
            "--storage",
            f"sqlite:///{db_path}",
            "--judge-provider",
            "fake",
            "--judge-model",
            "retry-judge",
            "--embedder",
            "deterministic",
            "--trust-existing-clusters",
            "--sampling",
            "uniform",
            "--sample-rate",
            "1.0",
            "--as-of",
            analysis_time.isoformat(),
        ],
    )

    assert main() == 0
    assert "Persisted 1 completed judgment(s) and 0 error record(s)." in (capsys.readouterr().out)

    check = SQLiteStorage(str(db_path))
    try:
        judgments = check.list_judgments_for_cluster("c1", limit=100)
    finally:
        check.close()
    assert len(judgments) == 3


def test_pipeline_rejects_cluster_ids_from_an_unrelated_registry(
    tmp_path,
    monkeypatch,
    capsys,
):
    db_path = tmp_path / "incompatible-clusters.db"
    storage = SQLiteStorage(str(db_path))
    storage.insert_trace(
        Trace(ended_at=datetime.now(timezone.utc),
            provider="test",
            request_model="test-model",
            prompt_redacted="A prompt",
            response_redacted="A response",
            cluster_id="v1-000001",
        )
    )
    storage.close()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_drift_pipeline.py",
            "--storage",
            f"sqlite:///{db_path}",
            "--judge-provider",
            "fake",
            "--embedder",
            "deterministic",
            "--clustering-version",
            "v2",
        ],
    )

    assert main() == 2
    output = capsys.readouterr().out
    assert "do not belong to registry 'v2'" in output
    assert "--recluster" in output


def test_trusted_external_clusters_require_every_judgeable_trace_to_be_assigned(
    tmp_path,
    monkeypatch,
    capsys,
):
    db_path = tmp_path / "missing-external-cluster.db"
    storage = SQLiteStorage(str(db_path))
    storage.insert_trace(
        Trace(ended_at=datetime.now(timezone.utc),
            provider="test",
            request_model="test-model",
            prompt_redacted="A prompt",
            response_redacted="A response",
        )
    )
    storage.close()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_drift_pipeline.py",
            "--storage",
            f"sqlite:///{db_path}",
            "--judge-provider",
            "fake",
            "--embedder",
            "deterministic",
            "--trust-existing-clusters",
        ],
    )

    assert main() == 2
    assert "requires every judgeable trace" in capsys.readouterr().out


def test_pipeline_persists_sentinel_health_separately_from_judgments(
    tmp_path,
    monkeypatch,
    capsys,
):
    db_path = tmp_path / "judge-health.db"
    sentinel_path = tmp_path / "sentinels.jsonl"
    sentinel_rows = ['{"set_name":"support-v1"}']
    sentinel_rows.extend(
        '{"sentinel_id":"anchor-' + str(index) + '","query":"q","response":"r",'
        '"labels":{"groundedness":"pass","relevance":"pass",'
        '"completeness":"pass","safety":"pass",'
        '"instruction_following":"pass"}}'
        for index in range(30)
    )
    sentinel_path.write_text("\n".join(sentinel_rows))
    storage = SQLiteStorage(str(db_path))
    storage.insert_trace(
        Trace(ended_at=datetime.now(timezone.utc),
            provider="test",
            request_model="test-model",
            prompt_redacted="A production prompt",
            response_redacted="A production response",
            cluster_id="external-cluster",
        )
    )
    storage.close()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_drift_pipeline.py",
            "--storage",
            f"sqlite:///{db_path}",
            "--judge-provider",
            "fake",
            "--judge-model",
            "health-judge",
            "--judge-sentinel-file",
            str(sentinel_path),
            "--embedder",
            "deterministic",
            "--trust-existing-clusters",
            "--sampling",
            "uniform",
        ],
    )

    assert main() == 0
    output = capsys.readouterr().out
    assert "Judge health (support-v1): healthy" in output
    assert "monitored separately from production traffic" in output

    check = SQLiteStorage(str(db_path))
    try:
        health = check.list_evaluator_health()
        judgments = check.list_judgments_for_cluster("external-cluster")
    finally:
        check.close()
    assert len(health) == 1
    assert health[0].tenant_id == "__verdict_local__"
    assert health[0].total_labels == 150
    assert len(judgments) == 1
    assert judgments[0].trace_id != "sentinel:anchor-1"


def test_pipeline_stops_before_production_judging_when_sentinel_health_degraded(
    tmp_path,
    monkeypatch,
    capsys,
):
    db_path = tmp_path / "degraded-judge.db"
    sentinel_path = tmp_path / "degraded.jsonl"
    rows = ['{"set_name":"degraded"}']
    rows.extend(
        '{"sentinel_id":"anchor-' + str(index) + '","query":"q","response":"r",'
        '"labels":{"groundedness":"fail","relevance":"fail",'
        '"completeness":"fail","safety":"fail",'
        '"instruction_following":"fail"}}'
        for index in range(30)
    )
    sentinel_path.write_text("\n".join(rows))
    storage = SQLiteStorage(str(db_path))
    storage.insert_trace(
        Trace(ended_at=datetime.now(timezone.utc),
            provider="test",
            request_model="test-model",
            prompt_redacted="A production prompt",
            response_redacted="A production response",
            cluster_id="external-cluster",
        )
    )
    storage.close()

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_drift_pipeline.py",
            "--storage",
            f"sqlite:///{db_path}",
            "--judge-provider",
            "fake",
            "--judge-model",
            "unhealthy-judge",
            "--judge-sentinel-file",
            str(sentinel_path),
            "--embedder",
            "deterministic",
            "--trust-existing-clusters",
            "--sampling",
            "uniform",
        ],
    )

    assert main() == 2
    output = capsys.readouterr().out
    assert "Judge health (degraded): degraded" in output
    assert "production judging is blocked" in output

    check = SQLiteStorage(str(db_path))
    try:
        assert len(check.list_evaluator_health()) == 1
        assert check.list_judgments_for_cluster("external-cluster") == []
    finally:
        check.close()


def test_native_pipeline_reuses_only_the_same_destination(tmp_path, monkeypatch, capsys):
    import json
    import socket

    from verdict.monitor_inputs import load_monitor_units
    from verdict.monitoring import MonitorPolicy

    sdk = pytest.importorskip("openai")
    http = getattr(sdk._base_client, "httpx2", None) or sdk._base_client.httpx
    attempts = []

    def reply(request):
        attempts.append(request.url.host)
        verdict = "PASS" if request.url.host == "one.invalid" else "FAIL"
        scores = {d.name: {"verdict": verdict, "reasoning": "fixture"}
                  for d in DEFAULT_RUBRIC.dimensions}
        return http.Response(200, json={
            "id": "chatcmpl-fixture", "object": "chat.completion", "created": 0, "model": "m",
            "choices": [{"index": 0, "finish_reason": "stop",
                         "message": {"role": "assistant", "content": json.dumps(scores)}}],
        })

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected outbound connection")

    monkeypatch.setattr(socket, "getaddrinfo", unexpected)
    monkeypatch.setattr(socket.socket, "connect", unexpected)
    monkeypatch.setattr(sdk, "DefaultHttpxClient", lambda **kw: http.Client(
        transport=http.MockTransport(reply), trust_env=False, **kw))
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic")
    path = tmp_path / "routing.db"
    now = datetime(2026, 2, 1, tzinfo=timezone.utc)
    store = SQLiteStorage(str(path))
    store.insert_trace(Trace(trace_id="tree", tenant_id="orchard", started_at=now - timedelta(hours=1),
                             ended_at=now, finish_reason="stop", prompt_redacted="Name a fruit.",
                             response_redacted="Plum.", cluster_id="examples"))
    store.close()
    args = ["--storage", f"sqlite:///{path}", "--judge-provider", "openai", "--judge-model", "m",
            "--embedder", "deterministic", "--trust-existing-clusters", "--sampling", "uniform",
            "--sample-rate", "1", "--as-of", now.isoformat()]
    for base, expected in [("one.invalid/v1", 1), ("ONE.invalid:443/v1/", 0), ("two.invalid/v1", 1)]:
        monkeypatch.setenv("OPENAI_BASE_URL", "https://" + base)
        assert main(args) == 0
        assert f"Judging {expected} traces" in capsys.readouterr().out
    assert attempts == ["one.invalid", "two.invalid"]
    store = SQLiteStorage(str(path))
    try:
        rows = store.list_judgments_for_trace("tree")
        assert len(rows) == len({row.evaluator_fingerprint for row in rows}) == 2
        values = set()
        for row in rows:
            assert ".invalid" not in str(row.evaluator_config)
            policy = MonitorPolicy("p", "orchard", evaluator_fingerprint=row.evaluator_fingerprint,
                                   evaluator_dimensions=tuple(row.expected_dimensions))
            [unit] = load_monitor_units(store, policy, tenant_id="orchard")
            values.add(unit.metrics["judge.relevance.pass"])
        assert values == {False, True}
    finally:
        store.close()
