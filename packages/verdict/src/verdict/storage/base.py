"""Storage port — every adapter implements this Protocol.

Critically: this is a Protocol, not an ABC. Adapters need not inherit; they
just need to provide the methods. This keeps the port lightweight and avoids
import cycles.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from datetime import datetime
from typing import Protocol, runtime_checkable

from verdict.agent_judgment import AgentTurnJudgment, TurnEvidence
from verdict.analysis_records import (
    DeterministicAnalysisRun,
    NotificationDeliveryAttempt,
)
from verdict.evidence import AgentCaptureBatch, AgentRunBundle, AgentTurn
from verdict.monitoring import CohortManifest, MonitorComparison, MonitorPolicy
from verdict.run_monitoring import RunMonitorFacts
from verdict.schema import (
    DriftRun,
    DriftSignal,
    EvaluatorHealthRecord,
    Judgment,
    JudgmentStatus,
    SpanRecord,
    Trace,
)
from verdict.session_monitoring import (
    AgentTurnEvaluatorIdentityPage,
    LogicalSessionEvidence,
)


def _validate_drift_run_snapshot(
    run: DriftRun,
    signals: list[DriftSignal],
) -> None:
    """Validate a completed run before any adapter mutates durable state."""
    if run.signal_count != len(signals):
        raise ValueError("drift run signal_count does not match the provided signal list")
    signal_ids: set[str] = set()
    for signal in signals:
        if signal.run_id != run.run_id:
            raise ValueError("every drift signal must reference the owning run_id")
        if signal.evaluator_fingerprint != run.evaluator_fingerprint:
            raise ValueError("every drift signal must match the run evaluator_fingerprint")
        if signal.signal_id in signal_ids:
            raise ValueError("drift run contains duplicate signal_id values")
        signal_ids.add(signal.signal_id)


def _validate_agent_bundle_query(tenant_id: str, limit: int) -> None:
    if not isinstance(tenant_id, str) or not tenant_id or "\x00" in tenant_id:
        raise ValueError("tenant_id must be bounded text")
    try:
        tenant_size = len(tenant_id.encode("utf-8"))
    except UnicodeError as exc:
        raise ValueError("tenant_id must be bounded text") from exc
    if tenant_size > 256:
        raise ValueError("tenant_id must be bounded text")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 1000:
        raise ValueError("limit must be between 1 and 1000")


def _validate_agent_bundle_run_id(run_id: str) -> None:
    if not isinstance(run_id, str) or not run_id or "\x00" in run_id:
        raise ValueError("run_id must be bounded text")
    try:
        run_size = len(run_id.encode("utf-8"))
    except UnicodeError as exc:
        raise ValueError("run_id must be bounded text") from exc
    if run_size > 256:
        raise ValueError("run_id must be bounded text")


def _validate_evaluator_judgment_query(
    tenant_id: str,
    evaluator_fingerprint: str,
    limit: int,
) -> None:
    if (
        not isinstance(tenant_id, str)
        or not tenant_id
        or "\x00" in tenant_id
        or len(tenant_id.encode("utf-8")) > 256
    ):
        raise ValueError("tenant_id must be bounded text")
    if (
        not isinstance(evaluator_fingerprint, str)
        or len(evaluator_fingerprint) != 64
        or any(character not in "0123456789abcdef" for character in evaluator_fingerprint)
    ):
        raise ValueError("evaluator_fingerprint must be a SHA-256 digest")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 100_001:
        raise ValueError("limit must be between 1 and 100001")


def _validate_turn_judgment_page(
    tenant_id: str, evaluator_fingerprint: str, limit: int,
    after: tuple[str, str] | None,
) -> None:
    _validate_evaluator_judgment_query(tenant_id, evaluator_fingerprint, limit)
    if limit > 1_000:
        raise ValueError("limit must be between 1 and 1000")
    if after is not None and (
        not isinstance(after, tuple) or len(after) != 2
        or any(not isinstance(value, str) or not value or "\x00" in value
               or len(value.encode("utf-8")) > 256 for value in after)
    ):
        raise ValueError("invalid Turn judgment cursor")


def _judgment_page_after(after: tuple[str, str] | None) -> tuple[str, str, str]:
    """Keyset parameters; the empty string sorts before every bounded ID."""
    run_id, turn_id = after or ("", "")
    return run_id, run_id, turn_id


@runtime_checkable
class Storage(Protocol):
    """Persistent backing store for Traces, Judgments, and DriftSignals.

    All methods are sync for v0. An AsyncStorage Protocol may follow.
    """

    def insert_trace(self, trace: Trace) -> None: ...

    def save_conversation(self, conversation: dict) -> None: ...

    def save_conversation_assessment(self, assessment: dict) -> bool: ...

    def list_conversation_assessments(
        self, tenant_id: str, conversation_id: str, evaluator_fingerprint: str, *, limit: int = 1_000
    ) -> list[dict]: ...

    def get_conversation(self, tenant_id: str, conversation_id: str) -> dict | None: ...

    def list_conversations(
        self, tenant_id: str, *, after: str | None = None, limit: int = 20
    ) -> tuple[list[dict], str | None]: ...

    def load_conversation_comparison_rows(self, query: dict, *, limit: int) -> list[dict]: ...

    def load_matched_conversation_rows(self, query: dict, *, limit: int) -> list[dict]: ...

    def delete_conversation(self, tenant_id: str, conversation_id: str) -> None: ...

    def replace_agent_capture(
        self,
        bundle: AgentRunBundle,
        traces: tuple[Trace, ...] = (),
    ) -> None: ...

    def append_agent_capture(
        self,
        batch: AgentCaptureBatch,
        traces: tuple[Trace, ...] = (),
    ) -> None: ...

    def replace_agent_run_bundle(self, bundle: AgentRunBundle) -> None: ...

    def list_local_recent_fact_positions(
        self, tenant_id: str, run_id: str,
    ) -> tuple[tuple[int, int, int, str], ...]: ...

    def list_agent_turn_evaluation_candidates(
        self, tenant_id: str, evaluator_fingerprint: str, *, limit: int = 100,
        before: tuple[datetime, str, str] | None = None,
        tool_evidence: bool = False,
        next_message: bool = False,
    ) -> tuple[
        list[tuple[AgentTurn, JudgmentStatus | None] |
             tuple[AgentTurn, JudgmentStatus | None, TurnEvidence]], bool,
    ]:
        """List bounded candidates; the third item is the one requested projection."""

    def save_agent_turn_judgment_if_current(self, judgment: AgentTurnJudgment) -> str: ...

    def get_agent_turn_evaluation_candidate(
        self, tenant_id: str, run_id: str, turn_id: str, evaluator_fingerprint: str,
        *, tool_evidence: bool = False, next_message: bool = False,
    ) -> (tuple[AgentTurn, JudgmentStatus | None] |
          tuple[AgentTurn, JudgmentStatus | None, TurnEvidence] | None): ...

    def agent_turn_judge_guard(
        self, tenant_id: str, run_id: str, turn_id: str, evaluator_fingerprint: str,
    ) -> AbstractContextManager[bool]: ...

    def get_agent_run_bundle(
        self,
        tenant_id: str,
        run_id: str,
    ) -> AgentRunBundle | None: ...

    def list_agent_run_bundles(
        self,
        tenant_id: str,
        *,
        limit: int = 100,
    ) -> list[AgentRunBundle]: ...

    def load_run_monitor_facts(self, tenant_id: str) -> list[RunMonitorFacts]: ...

    def load_logical_session_monitor_evidence(
        self,
        tenant_id: str,
        *,
        evaluator_fingerprint: str | None = None,
        tool_evidence_mode: str | None = None,
    ) -> LogicalSessionEvidence:
        """Load session evidence; ``tool_evidence_mode`` names any Turn evidence mode."""

    def list_agent_turn_judgments(
        self, tenant_id: str, evaluator_fingerprint: str, *, limit: int = 500,
        after: tuple[str, str] | None = None,
    ) -> tuple[list[AgentTurnJudgment], tuple[str, str] | None]:
        """Page one evaluator's stored Turn results by (run_id, turn_id).

        Malformed slots are dropped from the page, never from the cursor: the
        cursor follows the last stored row, and is ``None`` after the last page.
        Whether a result is current for its Turn's evidence is what
        ``list_agent_turn_evaluation_candidates`` reports.
        """

    def list_agent_turn_evaluator_identities(
        self,
        tenant_id: str,
        *,
        limit: int = 100,
    ) -> AgentTurnEvaluatorIdentityPage: ...

    def has_agent_run_source_kind(self, tenant_id: str, source_kind: str) -> bool: ...

    def save_deterministic_analysis_run(
        self,
        run: DeterministicAnalysisRun,
    ) -> None: ...

    def get_latest_deterministic_analysis_run(
        self,
        tenant_id: str,
        scope_key: str,
        *,
        analyzer_version: str | None = None,
    ) -> DeterministicAnalysisRun | None: ...

    def save_notification_delivery_attempt(
        self,
        attempt: NotificationDeliveryAttempt,
    ) -> None: ...

    def list_notification_delivery_attempts(
        self,
        notification_id: str,
        destination_fingerprint: str,
        *,
        limit: int = 100,
    ) -> list[NotificationDeliveryAttempt]: ...

    def notification_was_delivered(
        self,
        notification_id: str,
        destination_fingerprint: str,
    ) -> bool: ...

    def list_notification_delivery_attempts_for_tenant(
        self,
        tenant_id: str,
        *,
        limit: int = 100,
    ) -> list[NotificationDeliveryAttempt]: ...

    def save_monitor_policy(self, policy: MonitorPolicy) -> None: ...

    def save_monitor_candidate(
        self,
        policy: MonitorPolicy,
        manifest: CohortManifest,
        comparison: MonitorComparison,
    ) -> None: ...

    def get_monitor_policy(self, policy_id: str) -> tuple[MonitorPolicy, str] | None: ...

    def get_active_monitor_policy(self, scope_key: str) -> MonitorPolicy | None: ...

    def get_latest_monitor_candidate(self, scope_key: str) -> MonitorPolicy | None: ...

    def activate_monitor_policy(
        self, scope_key: str, policy_id: str, *, expected_active_policy_id: str | None
    ) -> MonitorPolicy: ...

    def save_monitor_snapshot(
        self, policy_id: str, manifest: CohortManifest, comparison: MonitorComparison
    ) -> None: ...

    def save_monitor_successor(
        self,
        policy_id: str,
        expected_snapshot_id: str,
        manifest: CohortManifest,
        comparison: MonitorComparison,
        *,
        expected_state: str,
    ) -> None: ...

    def get_latest_monitor_snapshot(
        self, policy_id: str
    ) -> tuple[CohortManifest, MonitorComparison] | None: ...

    def get_initial_monitor_snapshot(
        self, policy_id: str
    ) -> tuple[CohortManifest, MonitorComparison] | None: ...

    def get_latest_monitor_alert(
        self, policy_id: str
    ) -> tuple[CohortManifest, MonitorComparison] | None: ...

    def get_trace(self, trace_id: str) -> Trace | None: ...

    def trace_exists(self, trace_id: str) -> bool: ...

    def list_traces(
        self,
        *,
        tenant_id: str | None = None,
        cluster_id: str | None = None,
        limit: int = 100,
    ) -> list[Trace]: ...

    def delete_trace(self, trace_id: str) -> None: ...

    def prune_before(self, cutoff_iso: str) -> int: ...

    def insert_judgment(self, judgment: Judgment) -> None: ...

    def list_judgments_for_trace(
        self,
        trace_id: str,
        *,
        limit: int = 100,
        include_stale: bool = False,
    ) -> list[Judgment]: ...

    def list_latest_judgments_for_evaluator(
        self,
        tenant_id: str,
        evaluator_fingerprint: str,
        *,
        limit: int = 100_000,
    ) -> list[Judgment]: ...

    def has_completed_judgment(
        self,
        trace_id: str,
        evaluator_fingerprint: str,
    ) -> bool: ...

    def list_judgments_for_cluster(
        self,
        cluster_id: str,
        *,
        since_iso: str | None = None,
        limit: int = 1000,
    ) -> list[Judgment]: ...

    def insert_evaluator_health(self, record: EvaluatorHealthRecord) -> None: ...

    def list_evaluator_health(
        self,
        *,
        evaluator_fingerprint: str | None = None,
        tenant_id: str | None = None,
        limit: int = 100,
    ) -> list[EvaluatorHealthRecord]: ...

    def insert_drift_signal(self, signal: DriftSignal) -> None: ...

    def replace_drift_run(
        self,
        run: DriftRun,
        signals: list[DriftSignal],
    ) -> None: ...

    def get_latest_drift_run_snapshot(
        self,
        evaluator_fingerprint: str,
    ) -> tuple[DriftRun, list[DriftSignal]] | None: ...

    def delete_drift_signals_between(
        self,
        start: datetime,
        end: datetime,
        *,
        evaluator_fingerprint: str | None = None,
    ) -> None: ...

    def list_drift_signals(self, *, limit: int = 100) -> list[DriftSignal]: ...

    # -- Cluster registry --------------------------------------------------
    # Persists the StableIntentClusterer registry (a JSON blob) keyed by a
    # clustering_version, so cluster IDs stay stable across runs instead of
    # being recomputed from scratch each time.

    def save_cluster_registry(self, version: str, payload_json: str) -> None: ...

    def load_cluster_registry(self, version: str) -> str | None: ...

    # -- Spans (manual @trace / span persistence) --------------------------

    def insert_span(self, span: SpanRecord) -> None: ...

    def list_spans(
        self,
        *,
        trace_id: str | None = None,
        limit: int = 100,
        tenant_id: str | None = None,
        span_id: str | None = None,
    ) -> list[SpanRecord]: ...

    def close(self) -> None: ...
