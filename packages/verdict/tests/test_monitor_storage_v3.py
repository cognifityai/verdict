
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from threading import Barrier, Thread

import pytest
from verdict.monitor_inputs import load_monitor_units
from verdict.monitoring import (
    AnalysisUnitRecord,
    MonitorPolicy,
    MonitorStatus,
    compare_manifest,
    monitor_requires_rebootstrap,
    plan_historical_manifest,
    plan_prospective_manifest,
)
from verdict.schema import DimensionScore, Judgment, JudgmentStatus, Trace, Verdict
from verdict.storage import BufferedStorage, InMemoryStorage, SQLiteStorage

from packages.verdict.tests.judgment_fixtures import insert_current_judgment

NOW = datetime(2026, 8, 31, tzinfo=timezone.utc)


@pytest.fixture(params=["memory", "sqlite", "buffered"])
def storage(request, tmp_path):
    if request.param == "memory":
        value = InMemoryStorage()
    elif request.param == "buffered":
        value = BufferedStorage(InMemoryStorage())
    else:
        value = SQLiteStorage(str(tmp_path / "monitor.db"))
    try:
        yield value
    finally:
        value.close()


def _policy(policy_id="p1", effect=0.1):
    return MonitorPolicy(policy_id, "tenant:app", reference_ratio=0.5,
                         minimum_reference=2, minimum_current=2,
                         minimum_effect=effect)


def _snapshot(policy):
    units = tuple(
        AnalysisUnitRecord(f"u-{index}", NOW + timedelta(minutes=index),
                           {"failed": index >= 3})
        for index in range(6)
    )
    manifest = plan_historical_manifest(units, policy, cutoff=NOW + timedelta(hours=1))
    return manifest, compare_manifest(units, manifest, policy)


def test_candidate_activation_is_atomic_and_optimistic(storage) -> None:
    first, second = _policy(), _policy("p2")
    storage.save_monitor_policy(first)
    storage.save_monitor_policy(second)

    assert storage.get_active_monitor_policy("tenant:app") is None
    assert storage.activate_monitor_policy(
        "tenant:app", "p1", expected_active_policy_id=None
    ) == first
    assert storage.get_active_monitor_policy("tenant:app") == first
    assert storage.get_latest_monitor_candidate("tenant:app") is None
    assert storage.get_monitor_policy("p2") == (second, "retired")
    assert storage.activate_monitor_policy(
        "tenant:app", "p2", expected_active_policy_id="p1"
    ) == second
    assert storage.get_monitor_policy("p1") == (first, "retired")
    assert storage.get_monitor_policy("p2") == (second, "active")
    assert storage.get_latest_monitor_candidate("tenant:app") is None
    with pytest.raises(ValueError, match="active policy changed"):
        storage.activate_monitor_policy(
            "tenant:app", "p1", expected_active_policy_id="missing"
        )


def test_policy_identity_is_immutable(storage) -> None:
    storage.save_monitor_policy(_policy())
    storage.save_monitor_policy(_policy())

    with pytest.raises(ValueError, match="different definition"):
        storage.save_monitor_policy(_policy(effect=0.4))


def test_policy_without_initial_snapshot_is_not_a_visible_candidate(storage) -> None:
    policy = _policy()

    storage.save_monitor_policy(policy)

    assert storage.get_monitor_policy(policy.policy_id) == (policy, "candidate")
    assert storage.get_latest_monitor_candidate(policy.scope_key) is None


@pytest.mark.parametrize("analysis_unit", ["turn", "run", "session"])
def test_storage_rejects_new_non_trace_monitor_policies(
    storage,
    analysis_unit: str,
) -> None:
    policy = replace(_policy(), analysis_unit=analysis_unit)

    with pytest.raises(ValueError, match="only the trace analysis unit"):
        storage.save_monitor_policy(policy)

    assert storage.get_monitor_policy(policy.policy_id) is None

    manifest, comparison = _snapshot(_policy())
    with pytest.raises(ValueError, match="only the trace analysis unit"):
        storage.save_monitor_candidate(policy, manifest, comparison)

    assert storage.get_monitor_policy(policy.policy_id) is None


@pytest.mark.parametrize("analysis_unit", ["turn", "run", "session"])
def test_published_non_trace_monitor_policies_require_rebootstrap(
    analysis_unit: str,
) -> None:
    trace_policy = _policy()
    manifest, _comparison = _snapshot(trace_policy)
    policy = replace(trace_policy, analysis_unit=analysis_unit)
    claimed_manifest = replace(
        manifest,
        policy_fingerprint=policy.fingerprint,
    )

    assert monitor_requires_rebootstrap(policy, claimed_manifest) is True


@pytest.mark.parametrize("analysis_unit", ["turn", "run", "session"])
def test_non_trace_monitor_projection_fails_before_storage_read(
    analysis_unit: str,
) -> None:
    class StorageReadMustNotRun:
        def list_traces(self, **_kwargs):
            raise AssertionError("storage read must not run")

    policy = replace(_policy(), analysis_unit=analysis_unit)

    with pytest.raises(ValueError, match="only the trace analysis unit"):
        load_monitor_units(
            StorageReadMustNotRun(),
            policy,
            tenant_id="tenant",
        )


@pytest.mark.parametrize("analysis_unit", ["turn", "session"])
def test_non_trace_monitor_direct_calculations_are_rejected(
    analysis_unit: str,
) -> None:
    trace_policy = _policy()
    units = tuple(
        AnalysisUnitRecord(
            f"unit-{index}",
            NOW + timedelta(minutes=index),
            {"failed": index >= 3},
        )
        for index in range(6)
    )
    trace_manifest = plan_historical_manifest(
        units,
        trace_policy,
        cutoff=NOW + timedelta(hours=1),
    )
    policy = replace(trace_policy, analysis_unit=analysis_unit)
    claimed_manifest = replace(
        trace_manifest,
        policy_fingerprint=policy.fingerprint,
    )

    with pytest.raises(ValueError, match="only the trace analysis unit"):
        plan_historical_manifest(
            units,
            policy,
            cutoff=NOW + timedelta(hours=1),
        )
    with pytest.raises(ValueError, match="only the trace analysis unit"):
        plan_prospective_manifest(claimed_manifest, (), policy)
    with pytest.raises(ValueError, match="only the trace analysis unit"):
        compare_manifest(units, claimed_manifest, policy)


def test_candidate_policy_and_initial_snapshot_are_saved_together(storage) -> None:
    policy = _policy()
    manifest, comparison = _snapshot(policy)

    storage.save_monitor_candidate(policy, manifest, comparison)

    assert storage.get_latest_monitor_candidate(policy.scope_key) == policy
    assert storage.get_initial_monitor_snapshot(policy.policy_id) == (
        manifest, comparison,
    )


def test_invalid_candidate_does_not_leave_a_partial_policy(storage) -> None:
    policy = _policy()
    other = _policy("other", effect=0.4)
    manifest, comparison = _snapshot(other)

    with pytest.raises(ValueError, match="does not match policy"):
        storage.save_monitor_candidate(policy, manifest, comparison)

    assert storage.get_monitor_policy(policy.policy_id) is None
    assert storage.get_latest_monitor_candidate(policy.scope_key) is None


def test_monitor_snapshot_is_idempotent_and_bound_to_policy(storage) -> None:
    policy = _policy()
    storage.save_monitor_policy(policy)
    manifest, comparison = _snapshot(policy)

    storage.save_monitor_snapshot(policy.policy_id, manifest, comparison)
    storage.save_monitor_snapshot(policy.policy_id, manifest, comparison)

    assert storage.get_latest_monitor_snapshot(policy.policy_id) == (manifest, comparison)
    with pytest.raises(ValueError, match="unknown policy"):
        storage.save_monitor_snapshot("missing", manifest, comparison)


def test_successor_write_rejects_stale_parent_and_retired_policy(storage) -> None:
    first, replacement = _policy(), _policy("replacement")
    manifest, comparison = _snapshot(first)
    storage.save_monitor_candidate(first, manifest, comparison)
    storage.activate_monitor_policy(
        first.scope_key, first.policy_id, expected_active_policy_id=None,
    )
    successor = plan_prospective_manifest(manifest, (), first)
    successor_result = compare_manifest((), successor, first)

    storage.save_monitor_successor(
        first.policy_id, manifest.snapshot_id, successor, successor_result,
        expected_state="active",
    )
    with pytest.raises(ValueError, match="snapshot changed"):
        storage.save_monitor_successor(
            first.policy_id, manifest.snapshot_id, successor, successor_result,
            expected_state="active",
        )

    replacement_manifest, replacement_comparison = _snapshot(replacement)
    storage.save_monitor_candidate(
        replacement, replacement_manifest, replacement_comparison,
    )
    storage.activate_monitor_policy(
        replacement.scope_key, replacement.policy_id,
        expected_active_policy_id=first.policy_id,
    )
    with pytest.raises(ValueError, match="policy is not active"):
        storage.save_monitor_successor(
            first.policy_id, successor.snapshot_id,
            plan_prospective_manifest(successor, (), first), successor_result,
            expected_state="active",
        )


def test_sqlite_concurrent_successors_have_one_winner(tmp_path) -> None:
    path = tmp_path / "concurrent-monitor.db"
    initial = SQLiteStorage(str(path))
    policy = _policy()
    manifest, comparison = _snapshot(policy)
    initial.save_monitor_candidate(policy, manifest, comparison)
    initial.activate_monitor_policy(
        policy.scope_key, policy.policy_id, expected_active_policy_id=None,
    )
    initial.close()
    successor = plan_prospective_manifest(manifest, (), policy)
    successor_result = compare_manifest((), successor, policy)
    barrier = Barrier(2)
    outcomes = []

    def save() -> None:
        storage = SQLiteStorage(str(path))
        try:
            barrier.wait()
            storage.save_monitor_successor(
                policy.policy_id, manifest.snapshot_id, successor, successor_result,
                expected_state="active",
            )
        except ValueError:
            outcomes.append("conflict")
        else:
            outcomes.append("saved")
        finally:
            storage.close()

    threads = [Thread(target=save) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert sorted(outcomes) == ["conflict", "saved"]
    verifier = SQLiteStorage(str(path))
    try:
        assert verifier.get_latest_monitor_snapshot(policy.policy_id) == (
            successor, successor_result,
        )
    finally:
        verifier.close()


def test_snapshot_content_cannot_change_under_same_identity(storage) -> None:
    policy = _policy()
    storage.save_monitor_policy(policy)
    manifest, comparison = _snapshot(policy)
    storage.save_monitor_snapshot(policy.policy_id, manifest, comparison)

    changed = replace(comparison, unseen_group_share=0.5)
    with pytest.raises(ValueError, match="different content"):
        storage.save_monitor_snapshot(policy.policy_id, manifest, changed)


def test_snapshot_cannot_be_attached_to_a_different_policy(storage) -> None:
    first, second = _policy(), _policy("p2", effect=0.4)
    storage.save_monitor_policy(first)
    storage.save_monitor_policy(second)
    manifest, comparison = _snapshot(first)

    with pytest.raises(ValueError, match="does not match policy"):
        storage.save_monitor_snapshot(second.policy_id, manifest, comparison)


def test_latest_snapshot_is_the_last_saved_when_event_cutoff_does_not_advance(storage) -> None:
    policy = _policy()
    storage.save_monitor_policy(policy)
    manifest, comparison = _snapshot(policy)
    storage.save_monitor_snapshot(policy.policy_id, manifest, comparison)

    collecting = plan_prospective_manifest(manifest, (), policy)
    collecting_result = compare_manifest((), collecting, policy)
    assert collecting.cutoff == manifest.cutoff
    storage.save_monitor_snapshot(policy.policy_id, collecting, collecting_result)

    assert storage.get_latest_monitor_snapshot(policy.policy_id) == (
        collecting, collecting_result,
    )
    assert storage.get_initial_monitor_snapshot(policy.policy_id) == (
        manifest, comparison,
    )


def test_prior_alert_remains_queryable_after_later_insufficient_snapshot(storage) -> None:
    policy = _policy()
    storage.save_monitor_policy(policy)
    manifest, comparison = _snapshot(policy)
    alert = replace(comparison, status=MonitorStatus.ALERT)
    storage.save_monitor_snapshot(policy.policy_id, manifest, alert)
    collecting = plan_prospective_manifest(manifest, (), policy)
    storage.save_monitor_snapshot(
        policy.policy_id, collecting, compare_manifest((), collecting, policy)
    )

    assert storage.get_latest_monitor_snapshot(policy.policy_id)[0] == collecting
    assert storage.get_latest_monitor_alert(policy.policy_id) == (manifest, alert)


def test_sqlite_snapshot_size_violation_is_loud_and_preserves_previous_row(
    tmp_path, monkeypatch,
) -> None:
    storage = SQLiteStorage(str(tmp_path / "bounded.db"))
    policy = _policy()
    storage.save_monitor_policy(policy)
    manifest, comparison = _snapshot(policy)
    storage.save_monitor_snapshot(policy.policy_id, manifest, comparison)
    monkeypatch.setattr(
        "verdict.storage.sqlite.monitor_snapshot_to_json",
        lambda *_args: "x" * (4_194_304 + 1),
    )

    with pytest.raises(ValueError, match="4 MiB"):
        storage.save_monitor_snapshot(policy.policy_id, manifest, comparison)

    assert storage.get_latest_monitor_snapshot(policy.policy_id) == (
        manifest, comparison,
    )
    storage.close()


def test_oversized_candidate_is_rejected_before_any_policy_mutation(storage) -> None:
    policy = _policy()
    units = tuple(
        AnalysisUnitRecord(
            f"unit-{index:05d}-" + "x" * 240,
            NOW + timedelta(microseconds=index),
            {"failed": False},
        )
        for index in range(8_500)
    )
    manifest = plan_historical_manifest(
        units, policy, cutoff=NOW + timedelta(hours=1),
    )
    comparison = compare_manifest(units, manifest, policy)

    with pytest.raises(ValueError, match="4 MiB"):
        storage.save_monitor_candidate(policy, manifest, comparison)

    assert storage.get_monitor_policy(policy.policy_id) is None


def test_latest_evaluator_judgments_are_tenant_scoped_and_completion_is_absorbing(
    storage,
) -> None:
    fingerprint = "a" * 64
    for trace_id, tenant in (("local", "tenant-a"), ("foreign", "tenant-b")):
        storage.insert_trace(Trace(trace_id=trace_id, tenant_id=tenant, started_at=NOW))
    insert_current_judgment(storage, Judgment(
        judgment_id="old", trace_id="local", created_at=NOW,
        evaluator_provider="anthropic", judge_models=["judge"],
        evaluator_fingerprint=fingerprint, expected_dimensions=["quality"],
        dimensions=[DimensionScore("quality", Verdict.PASS)],
    ))
    insert_current_judgment(storage, Judgment(
        judgment_id="new", trace_id="local", created_at=NOW + timedelta(seconds=1),
        evaluator_provider="anthropic", judge_models=["judge"],
        evaluator_fingerprint=fingerprint, expected_dimensions=["quality"],
        status=JudgmentStatus.ERROR, error="latest attempt failed",
    ))
    insert_current_judgment(storage, Judgment(
        judgment_id="other-evaluator", trace_id="local",
        created_at=NOW + timedelta(seconds=2), evaluator_provider="anthropic",
        judge_models=["other"], evaluator_fingerprint="b" * 64,
        expected_dimensions=["quality"],
        dimensions=[DimensionScore("quality", Verdict.FAIL)],
    ))
    insert_current_judgment(storage, Judgment(
        judgment_id="foreign-tenant", trace_id="foreign",
        created_at=NOW + timedelta(seconds=3), evaluator_provider="anthropic",
        judge_models=["judge"], evaluator_fingerprint=fingerprint,
        expected_dimensions=["quality"],
        dimensions=[DimensionScore("quality", Verdict.FAIL)],
    ))

    rows = storage.list_latest_judgments_for_evaluator(
        "tenant-a", fingerprint, limit=10,
    )

    assert [row.judgment_id for row in rows] == ["old"]
    assert rows[0].status is JudgmentStatus.COMPLETED


def test_run_units_are_historical_only() -> None:
    trace_policy = _policy()
    units = tuple(
        AnalysisUnitRecord(f"run-{index}", NOW + timedelta(minutes=index),
                           {"run_failed": index >= 3})
        for index in range(6)
    )
    policy = replace(trace_policy, analysis_unit="run")
    manifest = plan_historical_manifest(units, policy, cutoff=NOW + timedelta(hours=1))
    comparison = compare_manifest(units, manifest, policy)
    assert comparison.metrics[0].metric == "run_failed"

    with pytest.raises(ValueError, match="only the trace analysis unit"):
        plan_prospective_manifest(manifest, units, policy)
    assert monitor_requires_rebootstrap(policy, manifest) is True
    for invalid in (
        replace(policy, grouping_mode="provider_model"),
        replace(trace_policy, grouping_mode="agent"),
    ):
        with pytest.raises(ValueError):
            plan_historical_manifest(units, invalid, cutoff=NOW + timedelta(hours=1))
