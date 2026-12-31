"""In-memory storage — the second adapter, used in tests.

The existence of this adapter is what makes Storage a real abstraction.
If we only had SQLiteStorage, the port wouldn't be exercised by alternative
implementations and would slowly couple to SQLite semantics.
"""

from __future__ import annotations

import copy
import json
import threading
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from verdict.agent_judgment import (
    MAX_TOOL_EVIDENCE_EVENTS,
    NEXT_MESSAGE_MODE,
    TOOL_EVIDENCE_MODE,
    TURN_EVIDENCE_MODES,
    AgentTurnJudgment,
    NextUserMessage,
    RunPlacement,
    classify_tool_origin,
    next_user_messages,
    requested_turn_evidence_mode,
    sanitized_turn_judgment,
    tool_counts_from_rows,
    trusted_turn_judgment,
    turn_evidence_fingerprint,
    turn_evidence_mode,
    turn_evidence_reason,
    turn_judgment_write_decision,
    validate_turn_scan,
)
from verdict.analysis_records import (
    DeliveryOutcome,
    DeterministicAnalysisRun,
    NotificationDeliveryAttempt,
    analysis_run_from_json,
    analysis_run_to_json,
    notification_attempt_from_json,
    notification_attempt_to_json,
    validate_delivery_query,
)
from verdict.evidence import (
    AgentCaptureBatch,
    AgentEvent,
    AgentRun,
    AgentRunBundle,
    AgentTurn,
    SourceSession,
)
from verdict.local_recent_facts import (
    LocalFullProjection,
    LocalRecentFact,
    require_all_retained_facts,
    trace_evidence_fingerprint,
    validate_full_projection,
    validate_historical_facts,
    validate_recent_facts,
)
from verdict.local_source_revision import (
    LocalSourceRevision,
    _revision_fields,
    local_scope_partial,
    same_recent_window,
    same_turn_usage,
    snapshot_input_peak,
    validate_recent_window_json,
    verified_merge_source,
    verify_retained_local_evidence,
    verify_source_revision,
)
from verdict.monitoring import (
    CohortManifest,
    MonitorComparison,
    MonitorPolicy,
    MonitorStateConflict,
    monitor_policy_from_json,
    monitor_policy_to_json,
    monitor_snapshot_from_json,
    monitor_snapshot_to_json,
    validate_monitor_analysis_unit,
)
from verdict.normalized_evidence import (
    _LegacyLocalTextUpgrade,
    _prepare_legacy_local_text_upgrade,
    _prepare_linked_traces,
    merge_agent_event,
    merge_agent_run,
    merge_agent_turn,
    merge_capture_trace,
    merge_source_session,
    normalize_bundle_timestamps,
    prepare_agent_capture,
    prepare_agent_capture_batch,
    require_same_tenant_linked_traces,
)
from verdict.redaction import (
    sanitize_judgment,
    sanitize_span,
    sanitize_trace,
)
from verdict.run_monitoring import RunMonitorFacts
from verdict.schema import (
    ActiveClusterRegistry,
    ClusterIdentity,
    ClusterRegistryCluster,
    ClusterRegistryEvent,
    ClusterRegistryVersion,
    ClusterTraceCandidate,
    DriftRun,
    DriftSignal,
    EvaluatorHealthRecord,
    Judgment,
    JudgmentStatus,
    SpanRecord,
    Trace,
    TraceClusterAssignment,
    cluster_candidate_digest,
    populate_trace_analysis_fields,
)
from verdict.schema import trace_tenant_matches as _trace_tenant_matches
from verdict.session_monitoring import (
    MAX_AGENT_EVALUATOR_IDENTITY_CANDIDATES,
    MAX_LOGICAL_SESSION_MONITOR_EVENTS,
    MAX_LOGICAL_SESSION_MONITOR_JUDGMENT_BYTES,
    MAX_LOGICAL_SESSION_MONITOR_RUNS,
    MAX_LOGICAL_SESSION_MONITOR_TURN_TEXT_BYTES,
    MAX_LOGICAL_SESSION_MONITOR_TURNS,
    AgentTurnEvaluatorIdentityPage,
    LogicalSessionEvidence,
    LogicalSessionRunEvidence,
    logical_session_turn_evidence,
)
from verdict.storage.base import (
    _judgment_page_after,
    _validate_agent_bundle_query,
    _validate_agent_bundle_run_id,
    _validate_drift_run_snapshot,
    _validate_evaluator_judgment_query,
    _validate_turn_judgment_page,
)
from verdict.storage.run_monitor_facts import run_monitor_facts_from_records
from verdict.trace_facts import (
    response_admits_judgment,
    response_marker_updates,
    trace_evaluation_fingerprint,
    trace_evaluation_owner_prefix,
)


def _run_placement(run) -> RunPlacement:
    return RunPlacement(run.session_id, run.parent_run_id, run.started_at)


class InMemoryStorage:
    """Process-local, non-persistent storage. Loses everything on close()."""

    def __init__(self) -> None:
        self._traces: dict[str, Trace] = {}
        self._conversations: dict[tuple[str, str], tuple[str, str]] = {}
        self._conversation_assessments: dict[tuple[str, str, str, int], str] = {}
        self._import_sources: dict[tuple[str, str], SourceSession] = {}
        self._local_source_revisions: dict[tuple[str, str], LocalSourceRevision] = {}
        self._local_recent_windows: dict[tuple[str, str], dict[str, object]] = {}
        self._local_recent_facts: dict[
            tuple[str, str, str], tuple[LocalRecentFact, str]
        ] = {}
        self._local_input_peaks: dict[tuple[str, str], dict[str, int]] = {}
        self._local_tail_turns: dict[tuple[str, str, str], AgentTurn] = {}
        self._local_projection_complete: set[tuple[str, str]] = set()
        self._local_recent_trace_evidence: dict[str, str] = {}
        self._local_scan_attempts: dict[tuple[str, str, str, str], dict[str, object]] = {}
        self._agent_runs: dict[tuple[str, str], AgentRun] = {}
        self._agent_turns: dict[tuple[str, str, str], AgentTurn] = {}
        self._agent_turn_judgments: dict[tuple[str, str, str, str], str] = {}
        self._agent_turn_judgment_times: dict[
            tuple[str, str, str, str], datetime
        ] = {}
        self._agent_turn_judgment_order: dict[
            str, list[tuple[str, str, str, str]]
        ] = {}
        self._agent_events: dict[tuple[str, str, str], AgentEvent] = {}
        self._agent_evidence_lock = threading.RLock()
        self._analysis_runs: dict[str, str] = {}
        self._analysis_inputs: dict[tuple[str, str, str, str, str], str] = {}
        self._notification_attempts: dict[str, str] = {}
        self._analysis_lock = threading.RLock()
        self._monitor_policies: dict[str, tuple[str, str]] = {}
        self._active_monitor_policies: dict[str, str] = {}
        self._monitor_snapshots: dict[tuple[str, str], str] = {}
        self._monitor_lock = threading.RLock()
        self._judgments: dict[str, Judgment] = {}
        self._evaluator_health: dict[str, EvaluatorHealthRecord] = {}
        self._evaluator_health_lock = threading.Lock()
        self._drift_runs: dict[str, DriftRun] = {}
        self._signals: dict[str, DriftSignal] = {}
        self._drift_lock = threading.RLock()
        self._cluster_registries: dict[str, str] = {}
        self._cluster_identities: dict[tuple[str, str], ClusterIdentity] = {}
        self._cluster_versions: dict[tuple[str, str], ClusterRegistryVersion] = {}
        self._cluster_version_clusters: dict[tuple[str, str, str], ClusterRegistryCluster] = {}
        self._trace_cluster_assignments: dict[tuple[str, str, str], TraceClusterAssignment] = {}
        self._active_cluster_registries: dict[str, ActiveClusterRegistry] = {}
        self._cluster_registry_events: dict[tuple[str, str], ClusterRegistryEvent] = {}
        self._cluster_v2_lock = threading.RLock()
        self._cluster_snapshot = threading.local()
        self._spans: dict[str, SpanRecord] = {}

    def insert_trace(self, trace: Trace) -> None:
        sanitize_trace(trace)
        populate_trace_analysis_fields(trace)
        # Match the SQL adapters' UPSERT semantics: a re-write that carries no
        # cluster_id (None) must not clobber an already-assigned one. The
        # clusterer assigns cluster_id after the trace is first written, and a
        # later content/usage update would otherwise erase it. (COALESCE parity
        # with sqlite/postgres ON CONFLICT.)
        with self._cluster_v2_lock:
            existing = self._traces.get(trace.trace_id)
            if existing is not None:
                if (existing.tenant_id or "__verdict_local__") != (
                    trace.tenant_id or "__verdict_local__"
                ):
                    raise ValueError("trace identity belongs to another tenant")
                for name in (
                    "started_at",
                    "provider",
                    "operation",
                    "request_model",
                    "temperature",
                    "max_tokens",
                    "raw_messages",
                    "tenant_id",
                    "session_id",
                    "user_id_hash",
                    "analysis_started_at_us",
                    "analysis_started_at_state",
                    "analysis_raw_messages_utf8_bytes",
                    "analysis_raw_messages_state",
                ):
                    setattr(trace, name, copy.deepcopy(getattr(existing, name)))
                trace.tags = {**copy.deepcopy(existing.tags), **response_marker_updates(trace.tags)}
                if trace.cluster_id is None and existing.cluster_id is not None:
                    trace.cluster_id = existing.cluster_id
                if trace.parent_span_id is None and existing.parent_span_id is not None:
                    trace.parent_span_id = existing.parent_span_id
            self._traces[trace.trace_id] = copy.deepcopy(trace)

    def _agent_bundle(self, tenant_id: str, run_id: str) -> AgentRunBundle | None:
        run = self._agent_runs.get((tenant_id, run_id))
        if run is None:
            return None
        source = self._import_sources[(tenant_id, run.source_session_id)]
        turns = tuple(
            sorted(
                (
                    turn
                    for (scope, owner_run_id, _turn_id), turn in self._agent_turns.items()
                    if scope == tenant_id and owner_run_id == run_id
                ),
                key=lambda item: (item.sequence, item.turn_id),
            )
        )
        turn_ids = {turn.turn_id for turn in turns}
        events = tuple(
            sorted(
                (
                    event
                    for (scope, owner_run_id, _event_id), event in self._agent_events.items()
                    if scope == tenant_id and owner_run_id == run_id and event.turn_id in turn_ids
                ),
                key=lambda item: (item.turn_id, item.sequence, item.event_id),
            )
        )
        return copy.deepcopy(AgentRunBundle(source, run, turns, events))

    def replace_agent_capture(
        self,
        bundle: AgentRunBundle,
        traces: tuple[Trace, ...] = (),
    ) -> None:
        sanitized, capture_traces, linked_trace_ids = prepare_agent_capture(bundle, traces)
        self._store_agent_capture(sanitized, capture_traces, linked_trace_ids, None)

    def list_local_scan_attempts(
        self, tenant_id: str, source_kind: str, source_scope: str,
    ) -> dict[str, str]:
        with self._agent_evidence_lock:
            return {
                locator: str(row["started_at"])
                for (tenant, kind, scope, locator), row in self._local_scan_attempts.items()
                if (tenant, kind, scope) == (tenant_id, source_kind, source_scope)
            }

    def claim_local_scan_attempt(
        self, tenant_id: str, source_kind: str, source_scope: str,
        locator_hash: str, started_at: str, observed_size: int,
        observed_mtime_ns: int,
    ) -> int:
        key = (tenant_id, source_kind, source_scope, locator_hash)
        with self._agent_evidence_lock:
            generation = int(self._local_scan_attempts.get(key, {}).get("generation", 0)) + 1
            self._local_scan_attempts[key] = {
                "generation": generation, "started_at": started_at,
                "observed_size": observed_size, "observed_mtime_ns": observed_mtime_ns,
                "outcome_code": None,
            }
            return generation

    def finish_local_scan_attempt(
        self, tenant_id: str, source_kind: str, source_scope: str,
        locator_hash: str, generation: int, finished_at: str,
        outcome_code: str, accepted_revision: str | None,
        projection_complete: bool, source_line_complete: bool,
    ) -> bool:
        key = (tenant_id, source_kind, source_scope, locator_hash)
        with self._agent_evidence_lock:
            row = self._local_scan_attempts.get(key)
            if row is None or row["generation"] != generation:
                return False
            row.update({
                "finished_at": finished_at, "outcome_code": outcome_code,
                "accepted_revision": accepted_revision,
                "projection_complete": projection_complete,
                "source_line_complete": source_line_complete,
            })
            return True

    def _replace_local_agent_capture(
        self,
        bundle: AgentRunBundle,
        traces: tuple[Trace, ...],
        legacy_text_upgrade: _LegacyLocalTextUpgrade | None,
        *,
        source_revision: LocalSourceRevision | None = None,
        source_path: Path | None = None,
        recent_window_json: str | None = None,
        recent_facts=(),
        historical_facts=(),
        full_projection=None,
        recent_traces=(),
        input_peaks: dict[str, int] | None = None,
        automatic_turn_ids: tuple[str, ...] = (),
    ) -> None:
        sanitized, capture_traces, linked_trace_ids = prepare_agent_capture(bundle, traces)
        prepared_recent, recent_ids = _prepare_linked_traces(
            tuple(fact.event for fact in (*recent_facts, *historical_facts,
                                          *(full_projection.facts if full_projection else ()))),
            recent_traces,
        )
        if linked_trace_ids & recent_ids:
            raise ValueError("local recent fact duplicates a prefix Trace")
        upgrade = (
            _prepare_legacy_local_text_upgrade(sanitized, capture_traces, legacy_text_upgrade)
            if legacy_text_upgrade is not None else None
        )
        self._store_agent_capture(
            sanitized, capture_traces + prepared_recent, linked_trace_ids | recent_ids, upgrade,
            local_revision=source_revision, local_path=source_path,
            recent_window_json=recent_window_json,
            recent_facts=recent_facts, historical_facts=historical_facts,
            full_projection=full_projection,
            input_peaks=input_peaks, automatic_turn_ids=automatic_turn_ids,
        )

    def append_agent_capture(
        self,
        batch: AgentCaptureBatch,
        traces: tuple[Trace, ...] = (),
    ) -> None:
        sanitized, capture_traces, linked_trace_ids = prepare_agent_capture_batch(batch, traces)
        self._store_agent_capture(sanitized, capture_traces, linked_trace_ids, None)

    def _store_agent_capture(
        self,
        capture: AgentRunBundle | AgentCaptureBatch,
        capture_traces: tuple[Trace, ...],
        linked_trace_ids: frozenset[str],
        text_compatibility: _LegacyLocalTextUpgrade | None,
        *,
        local_revision: LocalSourceRevision | None = None,
        local_path: Path | None = None,
        recent_window_json: str | None = None,
        recent_facts: tuple[LocalRecentFact, ...] = (),
        historical_facts: tuple[LocalRecentFact, ...] = (),
        full_projection: LocalFullProjection | None = None,
        input_peaks: dict[str, int] | None = None,
        automatic_turn_ids: tuple[str, ...] = (),
    ) -> None:
        window = (validate_recent_window_json(
            recent_window_json, run_id=capture.run.run_id, revision=local_revision,
        ) if local_revision is not None else None)
        if recent_window_json is not None and window is None:
            raise ValueError("local source revision is required for recent window")
        validate_recent_facts(
            recent_facts, window, frozenset(event.event_id for event in capture.events),
        )
        validate_historical_facts(
            recent_facts, historical_facts,
            frozenset(event.event_id for event in capture.events),
        )
        validate_full_projection(full_projection, capture, recent_facts,
                                 historical_facts, local_revision)
        all_recent_facts = (*recent_facts, *historical_facts,
                            *(full_projection.facts if full_projection else ()))
        automatic_ids = frozenset(automatic_turn_ids)
        if automatic_ids and (
            local_revision is None or capture.session.source_kind != "claude-code"
            or any(
                turn.user_request_redacted is not None
                for turn in (*capture.turns,
                             *(full_projection.tail_turns if full_projection else ()))
                if turn.turn_id in automatic_ids
            )
        ):
            raise ValueError("invalid automatic Turn reclassification")
        automatic_trace_ids = {
            event.trace_id
            for event in (*capture.events, *(fact.event for fact in all_recent_facts))
            if event.turn_id in automatic_ids and event.trace_id is not None
        }
        with self._agent_evidence_lock:
            capture = normalize_bundle_timestamps(capture)
            tenant_id = capture.run.tenant_id
            source_key = (tenant_id, capture.session.source_session_id)
            old_synthetic: set[tuple[str, str, str]] = set()
            local_source = None
            if local_revision is not None:
                require_all_retained_facts(
                    {event_id for scope, run, event_id in self._local_recent_facts
                     if scope == tenant_id and run == capture.run.run_id},
                    recent_facts, historical_facts,
                )
                if local_path is None or not isinstance(capture, AgentRunBundle):
                    raise ValueError("local source path is required")
                prior = self._local_source_revisions.get(source_key)
                rewritten, verified_prefix = verify_source_revision(
                    local_path, local_revision, prior,
                )
                local_source = verified_merge_source(
                    capture.session.source_kind, local_revision, prior,
                    rewritten=rewritten, existing=source_key in self._import_sources,
                )
                if source_key in self._import_sources and (
                    prior is None or rewritten or capture.session.source_kind == "claude-code"
                ):
                    verify_retained_local_evidence(
                        self._agent_bundle(tenant_id, capture.run.run_id), capture,
                        verified_prefix=verified_prefix,
                        require_recorded_content=rewritten, local_source=local_source,
                        legacy_turn_previews=(
                            text_compatibility.turn_previews
                            if text_compatibility is not None else None
                        ),
                        automatic_turn_ids=automatic_ids,
                    )
                current_limits = {event.event_id for event in capture.events
                                  if event.provenance == "verdict:capture_limit"}
                old_synthetic = {
                    key for key, value in self._agent_events.items()
                    if key[0] == tenant_id and key[1] == capture.run.run_id
                    and (value.provenance == "verdict:partial_source_line"
                         or (value.provenance == "verdict:capture_limit"
                             and value.event_id not in current_limits))
                }
            projected_trace_ids = {trace.trace_id for trace in capture_traces}
            stored_automatic_traces = {
                event.trace_id
                for (scope, run, _), event in self._agent_events.items()
                if scope == tenant_id and run == capture.run.run_id
                and event.turn_id in automatic_ids and event.trace_id is not None
            } | {
                fact.event.trace_id
                for (scope, run, _), (fact, _) in self._local_recent_facts.items()
                if scope == tenant_id and run == capture.run.run_id
                and fact.event.turn_id in automatic_ids
                and fact.event.trace_id is not None
            }
            if stored_automatic_traces - projected_trace_ids:
                raise ValueError("local_source_reprojection_required")
            with self._cluster_v2_lock:
                for trace_id in automatic_trace_ids:
                    current = self._traces.get(trace_id)
                    if current is None or current.prompt_redacted is None:
                        continue
                    assigned = any(
                        scope == tenant_id and candidate_trace_id == trace_id
                        for scope, _version, candidate_trace_id
                        in self._trace_cluster_assignments
                    )
                    if current.cluster_id is not None or assigned:
                        raise ValueError("local_source_registry_conflict")
            prepared_traces = [
                merge_capture_trace(
                    self._traces.get(trace.trace_id),
                    trace,
                    local_source=local_source,
                    clear_local_request=trace.trace_id in automatic_trace_ids,
                    legacy_preview=(
                        text_compatibility.trace_previews.get(trace.trace_id)
                        if text_compatibility is not None else None
                    ),
                )
                for trace in capture_traces
            ]
            source = merge_source_session(self._import_sources.get(source_key), capture.session)
            run_key = (tenant_id, capture.run.run_id)
            run = merge_agent_run(self._agent_runs.get(run_key), capture.run)
            turns = [
                merge_agent_turn(
                    self._agent_turns.get((tenant_id, run.run_id, turn.turn_id)),
                    turn,
                    local_source=local_source,
                    legacy_preview=(
                        text_compatibility.turn_previews.get(turn.turn_id)
                        if text_compatibility is not None else None
                    ),
                    clear_local_request=turn.turn_id in automatic_ids,
                )
                for turn in capture.turns
            ]
            events = [
                merge_agent_event(
                    self._agent_events.get((tenant_id, run.run_id, event.event_id)), event,
                    local_source=local_source,
                )
                for event in capture.events
            ]
            merged_recent: list[tuple[LocalRecentFact, str]] = []
            for fact in all_recent_facts:
                key = (tenant_id, run.run_id, fact.event.event_id)
                prior_fact = self._local_recent_facts.get(key)
                if prior_fact is not None and (
                    prior_fact[0].source_ordinal != fact.source_ordinal
                    or prior_fact[0].turn_sequence != fact.turn_sequence
                ):
                    raise ValueError("local recent fact source identity changed")
                merged_recent.append((
                    replace(fact, event=merge_agent_event(
                        prior_fact[0].event if prior_fact is not None else None, fact.event,
                        local_source=local_source,
                    )),
                    prior_fact[1] if prior_fact is not None else local_revision.full_sha256,
                ))
            locator_owner = next(
                (
                    value.source_session_id
                    for (scope, _source_id), value in self._import_sources.items()
                    if scope == tenant_id
                    and value.source_kind == source.source_kind
                    and value.source_locator_hash == source.source_locator_hash
                ),
                source.source_session_id,
            )
            if locator_owner != source.source_session_id:
                raise ValueError("import source identity facts cannot be replaced")
            for turn in turns:
                owner = next(
                    (
                        value.turn_id
                        for (scope, owner_run_id, _turn_id), value in self._agent_turns.items()
                        if scope == tenant_id
                        and owner_run_id == run.run_id
                        and value.sequence == turn.sequence
                    ),
                    turn.turn_id,
                )
                if owner != turn.turn_id:
                    raise ValueError("turn sequence cannot be reassigned")
            for event in events:
                owner = next(
                    (
                        value.event_id
                        for key, value in self._agent_events.items()
                        if key[0] == tenant_id
                        and key[1] == run.run_id
                        and key not in old_synthetic
                        and value.turn_id == event.turn_id
                        and value.sequence == event.sequence
                    ),
                    event.event_id,
                )
                if owner != event.event_id:
                    raise ValueError("event sequence cannot be reassigned")
                if event.trace_id is not None:
                    trace_owner = next(
                        (
                            value.event_id
                            for key, value in self._agent_events.items()
                            if key[0] == tenant_id and key not in old_synthetic
                            and value.trace_id == event.trace_id
                        ),
                        event.event_id,
                    )
                    if trace_owner != event.event_id:
                        raise ValueError("Trace is already linked to another AgentEvent")
                if event.producer_id and event.producer_sequence is not None:
                    producer_owner = next(
                        (
                            value.event_id
                            for key, value in self._agent_events.items()
                            if key[0] == tenant_id
                            and key[1] == run.run_id
                            and key not in old_synthetic
                            and value.producer_id == event.producer_id
                            and value.producer_sequence == event.producer_sequence
                        ),
                        event.event_id,
                    )
                    if producer_owner != event.event_id:
                        raise ValueError("producer sequence cannot be reassigned")
            prepared_by_id = {trace.trace_id: trace for trace in prepared_traces}
            trace_tenants = {
                trace_id: prepared_by_id[trace_id].tenant_id
                if trace_id in prepared_by_id
                else self._traces[trace_id].tenant_id
                for trace_id in linked_trace_ids
                if trace_id in prepared_by_id or trace_id in self._traces
            }
            require_same_tenant_linked_traces(tenant_id, tuple(linked_trace_ids), trace_tenants)
            with self._cluster_v2_lock:
                for trace in prepared_traces:
                    self._traces[trace.trace_id] = trace
                    if (trace.trace_id in automatic_trace_ids
                            or any(fact.event.trace_id == trace.trace_id
                                   for fact in all_recent_facts)):
                        self._local_recent_trace_evidence[trace.trace_id] = (
                            trace_evidence_fingerprint(trace)
                        )
            for key in old_synthetic:
                self._agent_events.pop(key, None)
            self._import_sources[source_key] = copy.deepcopy(source)
            if local_revision is not None:
                self._local_source_revisions[source_key] = LocalSourceRevision(**_revision_fields(local_revision))
                self._local_input_peaks[run_key] = {
                    turn.turn_id: peak
                    for turn, merged in zip(capture.turns, turns, strict=True)
                    if (peak := snapshot_input_peak(input_peaks, turn, merged)) is not None
                }
                self._local_tail_turns = {
                    key: value for key, value in self._local_tail_turns.items()
                    if key[:2] != run_key
                }
                self._local_projection_complete.discard(run_key)
                if full_projection is not None:
                    self._local_tail_turns.update({
                        (tenant_id, run.run_id, turn.turn_id): copy.deepcopy(turn)
                        for turn in full_projection.tail_turns
                    })
                    self._local_projection_complete.add(run_key)
                if window is not None and not same_recent_window(
                    self._local_recent_windows.get(run_key), window,
                ):
                    self._local_recent_windows[run_key] = copy.deepcopy(window)
                elif (window is None and self._local_recent_windows.get(run_key, {}).get("schema")
                      == "local-recent-window-v2"):
                    self._local_recent_windows.pop(run_key, None)
            elif run_key in self._local_input_peaks:
                for turn in turns:
                    previous = self._agent_turns.get((tenant_id, run.run_id, turn.turn_id))
                    if not same_turn_usage(previous, turn):
                        self._local_input_peaks[run_key].pop(turn.turn_id, None)
            self._agent_runs[run_key] = copy.deepcopy(run)
            self._agent_turns.update(
                {(tenant_id, run.run_id, turn.turn_id): copy.deepcopy(turn) for turn in turns}
            )
            self._agent_events.update(
                {(tenant_id, run.run_id, event.event_id): copy.deepcopy(event) for event in events}
            )
            self._local_recent_facts.update({
                (tenant_id, run.run_id, fact.event.event_id): (copy.deepcopy(fact), first_seen)
                for fact, first_seen in merged_recent
            })

    def replace_agent_run_bundle(self, bundle: AgentRunBundle) -> None:
        self.replace_agent_capture(bundle)

    def _turn_tool_counts(self, tenant_id: str, run_id: str, turn_id: str):
        events = sorted(
            (event for (scope, run, _), event in self._agent_events.items()
             if (scope, run, event.turn_id) == (tenant_id, run_id, turn_id)),
            key=lambda event: (event.sequence, event.event_id),
        )[:MAX_TOOL_EVIDENCE_EVENTS + 1]
        return tool_counts_from_rows([
            (
                event.event_type.value,
                event.status.value,
                event.attributes.get("is_error"),
                classify_tool_origin(event.attributes),
            )
            for event in events
        ])

    def _turn_evidence(self, mode: str | None, tenant_id: str, run_id: str, turn_id: str):
        if mode == TOOL_EVIDENCE_MODE:
            return self._turn_tool_counts(tenant_id, run_id, turn_id)
        if mode == NEXT_MESSAGE_MODE:
            run = self._agent_runs.get((tenant_id, run_id))
            session_id = None if run is None else run.session_id
            runs = {
                owner: _run_placement(candidate)
                for (scope, owner), candidate in self._agent_runs.items()
                if scope == tenant_id and (
                    owner == run_id
                    or (session_id is not None and candidate.session_id == session_id)
                )
            }
            turns = [
                turn for (scope, owner, _), turn in self._agent_turns.items()
                if scope == tenant_id and owner in runs
            ]
            return next_user_messages(turns, runs).get((run_id, turn_id), NextUserMessage())
        return None

    def _turn_source_partial(
        self, tenant_id: str, turn: AgentTurn, *, last_sequence: int | None = None,
        first_capture_limit: int | None = None,
    ) -> bool:
        if first_capture_limit is None:
            first_capture_limit = min(
                (marker_turn.sequence for (scope, owner, _), event in self._agent_events.items()
                 if scope == tenant_id and owner == turn.run_id
                 and event.provenance == "verdict:capture_limit"
                 if (marker_turn := self._agent_turns.get(
                     (tenant_id, turn.run_id, event.turn_id))) is not None),
                default=-1,
            )
        if first_capture_limit >= 0 and turn.sequence >= first_capture_limit:
            return True
        run = self._agent_runs.get((tenant_id, turn.run_id))
        if run is None:
            return True
        source = self._import_sources.get((tenant_id, run.source_session_id))
        if source is None:
            return True
        revision = self._local_source_revisions.get((tenant_id, run.source_session_id))
        if last_sequence is None:
            last_sequence = max(
                (item.sequence for (scope, owner, _), item in self._agent_turns.items()
                 if scope == tenant_id and owner == turn.run_id),
                default=turn.sequence,
            )
        return local_scope_partial(
            source.source_kind, revision, last_sequence, turn.sequence,
        )

    def list_agent_turn_evaluation_candidates(
        self, tenant_id: str, evaluator_fingerprint: str, *, limit: int = 100,
        before: tuple[datetime, str, str] | None = None,
        tool_evidence: bool = False,
        next_message: bool = False,
    ) -> tuple[list[tuple[AgentTurn, JudgmentStatus | None]], bool]:
        validate_turn_scan(tenant_id, evaluator_fingerprint, limit, before)
        mode = requested_turn_evidence_mode(
            tool_evidence=tool_evidence, next_message=next_message,
        )
        with self._agent_evidence_lock:
            last_sequences: dict[str, int] = {}
            first_limits: dict[str, int] = {}
            for (scope, owner, _), turn in self._agent_turns.items():
                if scope == tenant_id:
                    last_sequences[owner] = max(last_sequences.get(owner, -1), turn.sequence)
            for (scope, owner, _), event in self._agent_events.items():
                if scope != tenant_id or event.provenance != "verdict:capture_limit":
                    continue
                marker_turn = self._agent_turns.get((tenant_id, owner, event.turn_id))
                if marker_turn is not None:
                    first_limits[owner] = min(
                        first_limits.get(owner, marker_turn.sequence), marker_turn.sequence,
                    )
            turns = [turn for (scope, _, _), turn in self._agent_turns.items()
                     if scope == tenant_id and not self._turn_source_partial(
                         tenant_id, turn, last_sequence=last_sequences[turn.run_id],
                         first_capture_limit=first_limits.get(turn.run_id, -1),
                     )
                     and (before is None or
                     (turn.started_at, turn.run_id, turn.turn_id) < before)]
            turns.sort(key=lambda turn: (turn.started_at, turn.run_id, turn.turn_id), reverse=True)
            items = []
            for turn in turns[:limit]:
                counts = self._turn_evidence(mode, tenant_id, turn.run_id, turn.turn_id)
                raw = self._agent_turn_judgments.get((tenant_id, turn.run_id, turn.turn_id, evaluator_fingerprint))
                judgment = trusted_turn_judgment(
                    raw, tenant_id=tenant_id, run_id=turn.run_id, turn_id=turn.turn_id,
                    evaluator_fingerprint=evaluator_fingerprint,
                )
                if judgment is not None and turn_evidence_mode(judgment.evaluator_config) != mode:
                    judgment = None
                current = (judgment is not None and turn_evidence_reason(turn) is None
                           and (counts is None or counts.unavailable_reason is None)
                           and judgment.evidence_fingerprint == turn_evidence_fingerprint(turn, counts))
                item = (copy.deepcopy(turn), judgment.status if current else None)
                items.append((*item, counts) if mode else item)
        return items, len(turns) > limit

    def save_agent_turn_judgment_if_current(self, judgment: AgentTurnJudgment) -> str:
        judgment, payload = sanitized_turn_judgment(judgment)
        key = (judgment.tenant_id, judgment.run_id, judgment.turn_id, judgment.evaluator_fingerprint)
        with self._agent_evidence_lock:
            current_turn = self._agent_turns.get(key[:3])
            if current_turn is None or self._turn_source_partial(judgment.tenant_id, current_turn):
                return "stale"
            prior = self._agent_turn_judgments.get(key)
            tool_counts = self._turn_evidence(
                turn_evidence_mode(judgment.evaluator_config), *key[:3],
            )
            decision = turn_judgment_write_decision(
                current_turn, judgment,
                trusted_turn_judgment(
                    prior, tenant_id=judgment.tenant_id, run_id=judgment.run_id,
                    turn_id=judgment.turn_id,
                    evaluator_fingerprint=judgment.evaluator_fingerprint,
                ),
                tool_counts,
            )
            if decision == "saved":
                self._agent_turn_judgments[key] = payload
                self._agent_turn_judgment_times[key] = judgment.evaluated_at
                order = self._agent_turn_judgment_order.setdefault(
                    judgment.tenant_id,
                    [],
                )
                if key not in order:
                    order.append(key)
                order.sort(key=lambda item: (item[3], item[1], item[2]))
                order.sort(
                    key=self._agent_turn_judgment_times.__getitem__,
                    reverse=True,
                )
            return decision

    def get_agent_turn_evaluation_candidate(
        self, tenant_id: str, run_id: str, turn_id: str, evaluator_fingerprint: str,
        *, tool_evidence: bool = False, next_message: bool = False,
    ) -> tuple | None:
        validate_turn_scan(tenant_id, evaluator_fingerprint, 1, None)
        mode = requested_turn_evidence_mode(
            tool_evidence=tool_evidence, next_message=next_message,
        )
        with self._agent_evidence_lock:
            turn = self._agent_turns.get((tenant_id, run_id, turn_id))
            if turn is None or self._turn_source_partial(tenant_id, turn):
                return None
            counts = self._turn_evidence(mode, tenant_id, run_id, turn_id)
            raw = self._agent_turn_judgments.get((tenant_id, run_id, turn_id, evaluator_fingerprint))
            judgment = trusted_turn_judgment(
                raw, tenant_id=tenant_id, run_id=run_id, turn_id=turn_id,
                evaluator_fingerprint=evaluator_fingerprint,
            )
            if judgment is not None and turn_evidence_mode(judgment.evaluator_config) != mode:
                judgment = None
            current = (judgment is not None and turn_evidence_reason(turn) is None
                       and (counts is None or counts.unavailable_reason is None)
                       and judgment.evidence_fingerprint == turn_evidence_fingerprint(turn, counts))
            item = (copy.deepcopy(turn), judgment.status if current else None)
            return (*item, counts) if mode else item

    @contextmanager
    def agent_turn_judge_guard(self, tenant_id, run_id, turn_id, evaluator_fingerprint):
        # In-memory evidence is process-local. The evaluator's process lock
        # serializes local calls; no durable cross-process lock is meaningful.
        yield True

    def get_agent_run_bundle(
        self,
        tenant_id: str,
        run_id: str,
    ) -> AgentRunBundle | None:
        _validate_agent_bundle_query(tenant_id, 1)
        _validate_agent_bundle_run_id(run_id)
        with self._agent_evidence_lock:
            return self._agent_bundle(tenant_id, run_id)

    def get_agent_capture_snapshot(
        self, tenant_id: str, run_id: str,
    ) -> tuple[AgentRunBundle | None, LocalSourceRevision | None]:
        _validate_agent_bundle_query(tenant_id, 1)
        _validate_agent_bundle_run_id(run_id)
        with self._agent_evidence_lock:
            bundle = self._agent_bundle(tenant_id, run_id)
            revision = (
                self._local_source_revisions.get((tenant_id, bundle.session.source_session_id))
                if bundle is not None else None
            )
            return bundle, revision

    def get_recent_local_events(self, tenant_id: str, run_id: str) -> dict | None:
        with self._agent_evidence_lock:
            window = self._local_recent_windows.get((tenant_id, run_id))
            return copy.deepcopy(window) if window is not None else None

    def list_local_recent_fact_positions(
        self, tenant_id: str, run_id: str,
    ) -> tuple[tuple[int, int, int, str], ...]:
        with self._agent_evidence_lock:
            return tuple(sorted(
                (fact.source_ordinal, fact.turn_sequence, fact.event.sequence,
                 fact.event.event_id)
                for (scope, run, _), (fact, _) in self._local_recent_facts.items()
                if scope == tenant_id and run == run_id
            ))

    def list_agent_run_bundles(
        self,
        tenant_id: str,
        *,
        limit: int = 100,
    ) -> list[AgentRunBundle]:
        _validate_agent_bundle_query(tenant_id, limit)
        with self._agent_evidence_lock:
            bundles = [
                bundle
                for (scope, run_id), _run in self._agent_runs.items()
                if scope == tenant_id
                if (bundle := self._agent_bundle(tenant_id, run_id)) is not None
            ]
        bundles.sort(key=lambda bundle: (bundle.run.started_at, bundle.run.run_id), reverse=True)
        return bundles[:limit]

    def load_run_monitor_facts(self, tenant_id: str) -> list[RunMonitorFacts]:
        _validate_agent_bundle_query(tenant_id, 1)
        with self._agent_evidence_lock:
            return run_monitor_facts_from_records(
                (run for (scope, _), run in self._agent_runs.items() if scope == tenant_id),
                (
                    (run_id, event)
                    for (scope, run_id, _), event in self._agent_events.items()
                    if scope == tenant_id
                ),
                (turn for (scope, _, _), turn in self._agent_turns.items() if scope == tenant_id),
                {
                    source_id: (source.source_kind,
                                self._local_source_revisions.get((scope, source_id)))
                    for (scope, source_id), source in self._import_sources.items()
                    if scope == tenant_id
                },
            )

    def load_logical_session_monitor_evidence(
        self,
        tenant_id: str,
        *,
        evaluator_fingerprint: str | None = None,
        tool_evidence_mode: str | None = None,
    ) -> LogicalSessionEvidence:
        _validate_agent_bundle_query(tenant_id, 1)
        if tool_evidence_mode not in {None, *TURN_EVIDENCE_MODES} or (
            tool_evidence_mode is not None and evaluator_fingerprint is None
        ):
            raise ValueError("invalid logical-session Turn evidence mode")
        if evaluator_fingerprint is not None:
            _validate_evaluator_judgment_query(
                tenant_id, evaluator_fingerprint, MAX_LOGICAL_SESSION_MONITOR_RUNS,
            )
        with self._agent_evidence_lock:
            run_ids = [
                run_id for scope, run_id in self._agent_runs if scope == tenant_id
            ]
            if len(run_ids) > MAX_LOGICAL_SESSION_MONITOR_RUNS:
                raise ValueError("logical-session preview exceeds bounded run limit")
            run_id_set = set(run_ids)
            turns = [
                turn
                for (scope, run_id, _turn_id), turn in self._agent_turns.items()
                if scope == tenant_id and run_id in run_id_set
            ]
            if len(turns) > MAX_LOGICAL_SESSION_MONITOR_TURNS:
                raise ValueError("logical-session preview exceeds bounded Turn limit")
            if evaluator_fingerprint is not None and sum(
                len((turn.user_request_redacted or "").encode("utf-8"))
                + len((turn.final_response_redacted or "").encode("utf-8"))
                for turn in turns
            ) > MAX_LOGICAL_SESSION_MONITOR_TURN_TEXT_BYTES:
                raise ValueError("logical-session preview exceeds bounded Turn text limit")
            tool_counts = {}
            if tool_evidence_mode == NEXT_MESSAGE_MODE:
                tool_counts = next_user_messages(turns, {
                    run_id: _run_placement(self._agent_runs[(tenant_id, run_id)])
                    for run_id in run_ids
                })
            elif tool_evidence_mode is not None:
                events = [
                    (run_id, event)
                    for (scope, run_id, _event_id), event in self._agent_events.items()
                    if scope == tenant_id and run_id in run_id_set
                ]
                if len(events) > MAX_LOGICAL_SESSION_MONITOR_EVENTS:
                    raise ValueError("logical-session preview exceeds bounded event limit")
                rows_by_turn: dict[tuple[str, str], list[tuple]] = {}
                for run_id, event in events:
                    rows_by_turn.setdefault((run_id, event.turn_id), []).append((
                        event.event_type.value,
                        event.status.value,
                        event.attributes.get("is_error"),
                        classify_tool_origin(event.attributes),
                    ))
                tool_counts = {
                    key: tool_counts_from_rows(rows) for key, rows in rows_by_turn.items()
                }
            turns_by_run: dict[str, list[AgentTurn]] = {}
            for turn in turns:
                turns_by_run.setdefault(turn.run_id, []).append(turn)
            runs = []
            for run_id in run_ids:
                run = self._agent_runs[(tenant_id, run_id)]
                runs.append(LogicalSessionRunEvidence(
                    run_id=run.run_id,
                    tenant_id=run.tenant_id,
                    session_id=run.session_id,
                    started_at=run.started_at,
                    status=run.status,
                    turns=tuple(
                        logical_session_turn_evidence(
                            turn,
                            calculate_evidence=evaluator_fingerprint is not None,
                            tool_counts=(
                                tool_counts.get((turn.run_id, turn.turn_id))
                                if tool_evidence_mode is not None else None
                            ),
                        )
                        for turn in sorted(
                            turns_by_run.get(run_id, ()),
                            key=lambda item: (item.sequence, item.turn_id),
                        )
                    ),
                ))
            judgments = []
            if evaluator_fingerprint is not None:
                matching = [
                    (run_id, turn_id, fingerprint, raw)
                    for (scope, run_id, turn_id, fingerprint), raw in (
                        self._agent_turn_judgments.items()
                    )
                    if scope == tenant_id and run_id in run_id_set
                    and fingerprint == evaluator_fingerprint
                ]
                if len(matching) > MAX_LOGICAL_SESSION_MONITOR_TURNS:
                    raise ValueError("logical-session preview exceeds bounded judgment limit")
                if sum(len(raw.encode("utf-8")) for *_, raw in matching) > (
                    MAX_LOGICAL_SESSION_MONITOR_JUDGMENT_BYTES
                ):
                    raise ValueError("logical-session preview exceeds bounded judgment limit")
                for run_id, turn_id, fingerprint, raw in matching:
                    judgment = trusted_turn_judgment(
                        raw,
                        tenant_id=tenant_id,
                        run_id=run_id,
                        turn_id=turn_id,
                        evaluator_fingerprint=fingerprint,
                    )
                    if judgment is not None:
                        judgments.append(judgment)
        runs.sort(key=lambda run: (run.started_at, run.run_id))
        judgments.sort(key=lambda judgment: (
            judgment.evaluated_at, judgment.run_id, judgment.turn_id,
        ))
        return LogicalSessionEvidence(tuple(runs), tuple(copy.deepcopy(judgments)))

    def list_agent_turn_judgments(
        self, tenant_id: str, evaluator_fingerprint: str, *, limit: int = 500,
        after: tuple[str, str] | None = None,
    ) -> tuple[list[AgentTurnJudgment], tuple[str, str] | None]:
        _validate_turn_judgment_page(tenant_id, evaluator_fingerprint, limit, after)
        start = _judgment_page_after(after)[1:]
        with self._agent_evidence_lock:
            keys = sorted(
                (run_id, turn_id)
                for (scope, run_id, turn_id, fingerprint) in self._agent_turn_judgments
                if scope == tenant_id and fingerprint == evaluator_fingerprint
                and (run_id, turn_id) > start
            )[:limit]
            raws = [
                (key, self._agent_turn_judgments[(tenant_id, *key, evaluator_fingerprint)])
                for key in keys
            ]
        return [
            judgment for (run_id, turn_id), raw in raws
            if (judgment := trusted_turn_judgment(
                raw, tenant_id=tenant_id, run_id=run_id, turn_id=turn_id,
                evaluator_fingerprint=evaluator_fingerprint,
            )) is not None
        ], (keys[-1] if len(keys) == limit else None)

    def list_agent_turn_evaluator_identities(
        self,
        tenant_id: str,
        *,
        limit: int = 100,
    ) -> AgentTurnEvaluatorIdentityPage:
        _validate_agent_bundle_query(tenant_id, limit)
        latest: dict[str, AgentTurnJudgment] = {}
        with self._agent_evidence_lock:
            keys = self._agent_turn_judgment_order.get(tenant_id, ())
            slots = [
                (key, self._agent_turn_judgments[key])
                for key in keys[:MAX_AGENT_EVALUATOR_IDENTITY_CANDIDATES + 1]
            ]
            truncated = len(slots) > MAX_AGENT_EVALUATOR_IDENTITY_CANDIDATES
            for (_scope, run_id, turn_id, fingerprint), raw in (
                slots[:MAX_AGENT_EVALUATOR_IDENTITY_CANDIDATES]
            ):
                judgment = trusted_turn_judgment(
                    raw,
                    tenant_id=tenant_id,
                    run_id=run_id,
                    turn_id=turn_id,
                    evaluator_fingerprint=fingerprint,
                )
                if judgment is None:
                    continue
                if fingerprint not in latest:
                    latest[fingerprint] = judgment
        candidates = tuple(copy.deepcopy(item) for item in latest.values())
        return AgentTurnEvaluatorIdentityPage(candidates[:limit], truncated)

    def has_agent_run_source_kind(self, tenant_id: str, source_kind: str) -> bool:
        _validate_agent_bundle_query(tenant_id, 1)
        if not isinstance(source_kind, str) or not source_kind or len(source_kind) > 64:
            raise ValueError("invalid source kind")
        with self._agent_evidence_lock:
            return any(
                scope == tenant_id and source.source_kind == source_kind
                for (scope, _source_id), source in self._import_sources.items()
            )

    def save_deterministic_analysis_run(self, run: DeterministicAnalysisRun) -> None:
        payload = analysis_run_to_json(run)
        input_key = (
            run.tenant_id,
            run.scope_key,
            run.analyzer_version,
            run.input_fingerprint,
            run.status.value,
        )
        with self._analysis_lock:
            existing = self._analysis_runs.get(run.analysis_id)
            if existing is not None and existing != payload:
                raise ValueError("analysis identity has different content")
            prior_id = self._analysis_inputs.get(input_key)
            if prior_id is not None:
                prior = analysis_run_from_json(self._analysis_runs[prior_id])
                if prior.result != run.result or prior.cutoff != run.cutoff:
                    raise ValueError("analysis input produced different content")
                return
            self._analysis_runs[run.analysis_id] = payload
            self._analysis_inputs[input_key] = run.analysis_id

    def get_latest_deterministic_analysis_run(
        self,
        tenant_id: str,
        scope_key: str,
        *,
        analyzer_version: str | None = None,
    ) -> DeterministicAnalysisRun | None:
        with self._analysis_lock:
            matches = []
            for payload in self._analysis_runs.values():
                parsed = analysis_run_from_json(payload)
                if (
                    parsed.tenant_id == tenant_id
                    and parsed.scope_key == scope_key
                    and (
                        analyzer_version is None
                        or parsed.analyzer_version == analyzer_version
                    )
                ):
                    matches.append(parsed)
        return (
            max(matches, key=lambda value: (value.completed_at, value.analysis_id))
            if matches
            else None
        )

    def save_notification_delivery_attempt(
        self,
        attempt: NotificationDeliveryAttempt,
    ) -> None:
        payload = notification_attempt_to_json(attempt)
        with self._analysis_lock:
            existing = self._notification_attempts.get(attempt.attempt_id)
            if existing is not None and existing != payload:
                raise ValueError("notification attempt identity has different content")
            self._notification_attempts.setdefault(attempt.attempt_id, payload)

    def list_notification_delivery_attempts(
        self,
        notification_id: str,
        destination_fingerprint: str,
        *,
        limit: int = 100,
    ) -> list[NotificationDeliveryAttempt]:
        validate_delivery_query(notification_id, destination_fingerprint, limit)
        with self._analysis_lock:
            attempts = [
                notification_attempt_from_json(payload)
                for payload in self._notification_attempts.values()
            ]
        attempts = [
            value
            for value in attempts
            if value.notification_id == notification_id
            and value.destination_fingerprint == destination_fingerprint
        ]
        attempts.sort(key=lambda value: (value.attempted_at, value.attempt_id), reverse=True)
        return attempts[:limit]

    def notification_was_delivered(
        self,
        notification_id: str,
        destination_fingerprint: str,
    ) -> bool:
        return any(
            attempt.outcome is DeliveryOutcome.DELIVERED
            for attempt in self.list_notification_delivery_attempts(
                notification_id,
                destination_fingerprint,
                limit=1000,
            )
        )

    def list_notification_delivery_attempts_for_tenant(
        self,
        tenant_id: str,
        *,
        limit: int = 100,
    ) -> list[NotificationDeliveryAttempt]:
        _validate_agent_bundle_query(tenant_id, limit)
        with self._analysis_lock:
            attempts = [
                notification_attempt_from_json(payload)
                for payload in self._notification_attempts.values()
            ]
        attempts = [attempt for attempt in attempts if attempt.tenant_id == tenant_id]
        attempts.sort(key=lambda value: (value.attempted_at, value.attempt_id), reverse=True)
        return attempts[:limit]

    def save_monitor_policy(self, policy: MonitorPolicy) -> None:
        validate_monitor_analysis_unit(policy)
        payload = monitor_policy_to_json(policy)
        with self._monitor_lock:
            existing = self._monitor_policies.get(policy.policy_id)
            if existing is not None and existing[0] != payload:
                raise ValueError("monitor policy identity has a different definition")
            self._monitor_policies.setdefault(policy.policy_id, (payload, "candidate"))

    def save_monitor_candidate(
        self,
        policy: MonitorPolicy,
        manifest: CohortManifest,
        comparison: MonitorComparison,
    ) -> None:
        validate_monitor_analysis_unit(policy)
        policy_payload = monitor_policy_to_json(policy)
        snapshot_payload = monitor_snapshot_to_json(manifest, comparison)
        snapshot_key = (policy.policy_id, manifest.snapshot_id)
        with self._monitor_lock:
            existing_policy = self._monitor_policies.get(policy.policy_id)
            if existing_policy is not None and existing_policy[0] != policy_payload:
                raise ValueError("monitor policy identity has a different definition")
            if policy.fingerprint != manifest.policy_fingerprint:
                raise ValueError("monitor snapshot does not match policy")
            existing_snapshot = self._monitor_snapshots.get(snapshot_key)
            if existing_snapshot is not None and existing_snapshot != snapshot_payload:
                raise ValueError("monitor snapshot identity has different content")
            self._monitor_policies.setdefault(policy.policy_id, (policy_payload, "candidate"))
            self._monitor_snapshots.setdefault(snapshot_key, snapshot_payload)

    def get_monitor_policy(self, policy_id: str) -> tuple[MonitorPolicy, str] | None:
        with self._monitor_lock:
            stored = self._monitor_policies.get(policy_id)
        return (monitor_policy_from_json(stored[0]), stored[1]) if stored else None

    def get_active_monitor_policy(self, scope_key: str) -> MonitorPolicy | None:
        with self._monitor_lock:
            policy_id = self._active_monitor_policies.get(scope_key)
            stored = self._monitor_policies.get(policy_id) if policy_id else None
        return monitor_policy_from_json(stored[0]) if stored else None

    def get_latest_monitor_candidate(self, scope_key: str) -> MonitorPolicy | None:
        with self._monitor_lock:
            policies_with_snapshots = {
                policy_id for policy_id, _snapshot_id in self._monitor_snapshots
            }
            for payload, state in reversed(self._monitor_policies.values()):
                policy = monitor_policy_from_json(payload)
                if (
                    state == "candidate"
                    and policy.scope_key == scope_key
                    and policy.policy_id in policies_with_snapshots
                ):
                    return policy
        return None

    def activate_monitor_policy(
        self, scope_key: str, policy_id: str, *, expected_active_policy_id: str | None
    ) -> MonitorPolicy:
        with self._monitor_lock:
            current = self._active_monitor_policies.get(scope_key)
            if current != expected_active_policy_id:
                raise ValueError("active policy changed")
            stored = self._monitor_policies.get(policy_id)
            if stored is None:
                raise ValueError("unknown monitor policy")
            target = monitor_policy_from_json(stored[0])
            if target.scope_key != scope_key:
                raise ValueError("unknown monitor policy")
            validate_monitor_analysis_unit(target)
            for other_id, (payload, state) in list(self._monitor_policies.items()):
                policy = monitor_policy_from_json(payload)
                if (
                    other_id != policy_id
                    and policy.scope_key == scope_key
                    and state in {"active", "candidate"}
                ):
                    self._monitor_policies[other_id] = (payload, "retired")
            self._monitor_policies[policy_id] = (stored[0], "active")
            self._active_monitor_policies[scope_key] = policy_id
            return target

    def save_monitor_snapshot(
        self, policy_id: str, manifest: CohortManifest, comparison: MonitorComparison
    ) -> None:
        payload = monitor_snapshot_to_json(manifest, comparison)
        with self._monitor_lock:
            stored_policy = self._monitor_policies.get(policy_id)
            if stored_policy is None:
                raise ValueError("unknown policy")
            policy = monitor_policy_from_json(stored_policy[0])
            validate_monitor_analysis_unit(policy)
            if policy.fingerprint != manifest.policy_fingerprint:
                raise ValueError("monitor snapshot does not match policy")
            key = (policy_id, manifest.snapshot_id)
            existing = self._monitor_snapshots.get(key)
            if existing is not None and existing != payload:
                raise ValueError("monitor snapshot identity has different content")
            self._monitor_snapshots.setdefault(key, payload)

    def save_monitor_successor(
        self,
        policy_id: str,
        expected_snapshot_id: str,
        manifest: CohortManifest,
        comparison: MonitorComparison,
        *,
        expected_state: str,
    ) -> None:
        if expected_state not in {"active", "candidate"}:
            raise ValueError("monitor expected state is invalid")
        with self._monitor_lock:
            stored = self._monitor_policies.get(policy_id)
            if stored is None or stored[1] != expected_state:
                raise MonitorStateConflict(f"monitor policy is not {expected_state}")
            policy = monitor_policy_from_json(stored[0])
            if (
                expected_state == "active"
                and self._active_monitor_policies.get(policy.scope_key) != policy_id
            ):
                raise MonitorStateConflict("monitor policy is not active")
            heads = [
                snapshot_id
                for stored_policy, snapshot_id in self._monitor_snapshots
                if stored_policy == policy_id
            ]
            if not heads or heads[-1] != expected_snapshot_id:
                raise MonitorStateConflict("monitor snapshot changed")
            self.save_monitor_snapshot(policy_id, manifest, comparison)

    def get_latest_monitor_snapshot(
        self, policy_id: str
    ) -> tuple[CohortManifest, MonitorComparison] | None:
        with self._monitor_lock:
            rows = [
                payload
                for (stored_policy, _snapshot), payload in self._monitor_snapshots.items()
                if stored_policy == policy_id
            ]
        return monitor_snapshot_from_json(rows[-1]) if rows else None

    def get_initial_monitor_snapshot(
        self, policy_id: str
    ) -> tuple[CohortManifest, MonitorComparison] | None:
        with self._monitor_lock:
            rows = [
                payload
                for (stored_policy, _snapshot), payload in self._monitor_snapshots.items()
                if stored_policy == policy_id
            ]
        return monitor_snapshot_from_json(rows[0]) if rows else None

    def get_latest_monitor_alert(
        self, policy_id: str
    ) -> tuple[CohortManifest, MonitorComparison] | None:
        with self._monitor_lock:
            rows = [
                payload
                for (stored_policy, _snapshot), payload in self._monitor_snapshots.items()
                if stored_policy == policy_id
            ]
        for payload in reversed(rows):
            snapshot = monitor_snapshot_from_json(payload)
            if snapshot[1].status.value == "alert":
                return snapshot
        return None

    def get_trace(self, trace_id: str) -> Trace | None:
        return copy.deepcopy(self._traces.get(trace_id))

    def trace_exists(self, trace_id: str) -> bool:
        return trace_id in self._traces

    def trace_owner(self, trace_id: str) -> str | None:
        trace = self._traces.get(trace_id)
        return (trace.tenant_id or "__verdict_local__") if trace is not None else None

    def list_traces(
        self,
        *,
        tenant_id: str | None = None,
        cluster_id: str | None = None,
        limit: int = 100,
    ) -> list[Trace]:
        out = []
        for t in self._traces.values():
            if tenant_id is not None and not _trace_tenant_matches(t.tenant_id, tenant_id):
                continue
            if cluster_id is not None and t.cluster_id != cluster_id:
                continue
            out.append(t)
        out.sort(key=lambda t: t.started_at, reverse=True)
        return copy.deepcopy(out[:limit])

    def delete_trace(self, trace_id: str) -> None:
        # Registry activation holds this lock while proving candidate coverage.
        # Make source-row removal participate in the same atomic boundary.
        with self._agent_evidence_lock, self._cluster_v2_lock:
            self._traces.pop(trace_id, None)
            self._agent_events = {
                key: replace(event, trace_id=None) if event.trace_id == trace_id else event
                for key, event in self._agent_events.items()
            }
        retained_parent_span_ids = {
            parent_span_id
            for trace in self._traces.values()
            if (parent_span_id := trace.parent_span_id) is not None
        }
        self._judgments = {jid: j for jid, j in self._judgments.items() if j.trace_id != trace_id}
        for sid, record in self._spans.items():
            if record.trace_id == trace_id and sid in retained_parent_span_ids:
                record.trace_id = None
        self._spans = {
            sid: s
            for sid, s in self._spans.items()
            if s.trace_id != trace_id or sid in retained_parent_span_ids
        }

    def save_conversation(self, conversation: dict) -> None:
        from datetime import timezone

        from verdict.conversations import _json, validate_conversation

        value = validate_conversation(conversation)
        identity = (value["tenant_id"], value["id"])
        retention_at = value["event_at"] or datetime.now(timezone.utc).isoformat()
        with self._agent_evidence_lock:
            previous = self._conversations.get(identity)
            if previous is not None:
                retention_at = min(retention_at, previous[1])
                if json.loads(previous[0])["revision"] != value["revision"]:
                    self._conversation_assessments = {
                        key: payload for key, payload in self._conversation_assessments.items()
                        if key[:2] != identity
                    }
            self._conversations[identity] = (_json(value), retention_at)

    def save_conversation_assessment(self, assessment: dict) -> bool:
        from verdict.conversation_assessments import should_store_assessment, validate_assessment
        from verdict.conversations import _json

        if not isinstance(assessment, dict):
            raise ValueError("invalid conversation assessment")
        identity = (assessment.get("tenant_id"), assessment.get("conversation_id"))
        with self._agent_evidence_lock:
            row = self._conversations.get(identity)
            if row is None:
                raise ValueError("conversation assessment revision unavailable")
            value = validate_assessment(assessment, json.loads(row[0]))
            key = (*identity, value["evaluator_fingerprint"], -1 if value["target_position"] is None else value["target_position"])
            old = self._conversation_assessments.get(key)
            if not should_store_assessment(json.loads(old) if old else None, value):
                return False
            self._conversation_assessments[key] = _json(value)
            return True

    def list_conversation_assessments(
        self, tenant_id: str, conversation_id: str, evaluator_fingerprint: str, *, limit: int = 1_000
    ) -> list[dict]:
        from verdict.conversation_assessments import validate_assessment_query

        validate_assessment_query(tenant_id, conversation_id, evaluator_fingerprint, limit)
        with self._agent_evidence_lock:
            keys = sorted(
                key for key in self._conversation_assessments
                if key[:3] == (tenant_id, conversation_id, evaluator_fingerprint)
            )[:limit]
            return [json.loads(self._conversation_assessments[key]) for key in keys]

    def load_conversation_comparison_rows(self, query: dict, *, limit: int) -> list[dict]:
        from verdict.conversation_monitoring import validate_storage_query

        value = validate_storage_query(query, limit)
        rows = []
        with self._agent_evidence_lock:
            for (tenant_id, conversation_id), (payload, _) in self._conversations.items():
                if tenant_id != value["tenant_id"]:
                    continue
                snapshot = json.loads(payload)
                event_at = snapshot["event_at"]
                if event_at is None or not (
                    value["reference_start"] <= event_at < value["reference_end"]
                    or value["current_start"] <= event_at < value["current_end"]
                ):
                    continue
                assessment_json = self._conversation_assessments.get((
                    tenant_id, conversation_id, value["evaluator_fingerprint"], -1,
                ))
                assessment = json.loads(assessment_json) if assessment_json else None
                if assessment is not None and assessment["revision"] != snapshot["revision"]:
                    assessment = None
                from verdict.conversation_assessments import evaluation_targets

                _, ineligible_reason = evaluation_targets(snapshot, {"target": "conversation"})
                definition = next((dimension for dimension in assessment["rubric"]["dimensions"]
                                   if dimension["name"] == value["dimension"]), None) if assessment else None
                rows.append({
                    "id": conversation_id, "event_at": event_at,
                    "revision": snapshot["revision"],
                    "labels": snapshot.get("labels"),
                    "ineligible_reason": ineligible_reason,
                    "assessment_status": assessment["status"] if assessment else None,
                    "rubric_target": assessment["rubric"]["target"] if assessment else None,
                    "dimension_type": definition["type"] if definition else None,
                    "dimension_state": assessment["dimensions"].get(value["dimension"], {}).get("state")
                    if assessment else None,
                })
        return sorted(rows, key=lambda row: (row["event_at"], row["id"]))[:limit]

    def load_matched_conversation_rows(self, query: dict, *, limit: int) -> list[dict]:
        from verdict.conversation_assessments import evaluation_targets
        from verdict.matched_conversations import validate_storage_query

        value = validate_storage_query(query, limit)
        rows = []
        with self._agent_evidence_lock:
            for (tenant_id, conversation_id), (payload, _) in self._conversations.items():
                if tenant_id != value["tenant_id"]:
                    continue
                snapshot = json.loads(payload)
                event_at = snapshot["event_at"]
                if event_at is None or not value["window_start"] <= event_at < value["window_end"]:
                    continue
                labels = snapshot.get("labels") or {}
                if labels.get(value["variant_key"]) not in (value["left_variant"], value["right_variant"]):
                    continue
                assessment_json = self._conversation_assessments.get((
                    tenant_id, conversation_id, value["evaluator_fingerprint"], -1,
                ))
                assessment = json.loads(assessment_json) if assessment_json else None
                if assessment is not None and assessment["revision"] != snapshot["revision"]:
                    assessment = None
                _, reason = evaluation_targets(snapshot, {"target": "conversation"})
                definition = next((dimension for dimension in assessment["rubric"]["dimensions"]
                                   if dimension["name"] == value["dimension"]), None) if assessment else None
                result = assessment["dimensions"].get(value["dimension"], {}) if assessment else {}
                lower = definition.get("min") if definition else None
                upper = definition.get("max") if definition else None
                rows.append({
                    "id": conversation_id, "event_at": event_at, "revision": snapshot["revision"],
                    "labels": labels, "end_status": snapshot["end_status"], "ineligible_reason": reason,
                    "assessment_status": assessment["status"] if assessment else None,
                    "rubric_target": assessment["rubric"]["target"] if assessment else None,
                    "dimension_type": definition["type"] if definition else None,
                    "dimension_direction": definition.get("direction") if definition else None,
                    "dimension_min": lower,
                    "dimension_min_type": "number" if type(lower) in (int, float) else type(lower).__name__,
                    "dimension_max": upper,
                    "dimension_max_type": "number" if type(upper) in (int, float) else type(upper).__name__,
                    "dimension_state": result.get("state"), "dimension_score": result.get("score"),
                    "dimension_score_type": (
                        "boolean" if type(result.get("score")) is bool else
                        "number" if type(result.get("score")) in (int, float) else
                        "string" if isinstance(result.get("score"), str) else None
                    ),
                })
        return sorted(rows, key=lambda row: (row["event_at"], row["id"]))[:limit]

    def get_conversation(self, tenant_id: str, conversation_id: str) -> dict | None:
        from verdict.conversations import validate_conversation_query

        validate_conversation_query(tenant_id, 1, conversation_id)
        with self._agent_evidence_lock:
            row = self._conversations.get((tenant_id, conversation_id))
            if row is None:
                return None
            value = json.loads(row[0])
            value["retention_at"] = row[1]
            return value

    def list_conversations(
        self, tenant_id: str, *, after: str | None = None, limit: int = 20
    ) -> tuple[list[dict], str | None]:
        from verdict.conversations import validate_conversation_query

        validate_conversation_query(tenant_id, limit, after)
        with self._agent_evidence_lock:
            keys = sorted(
                key for key in self._conversations
                if key[0] == tenant_id and (after is None or key[1] > after)
            )[: limit + 1]
            page = []
            for key in keys[:limit]:
                payload, retention_at = self._conversations[key]
                value = json.loads(payload)
                value["retention_at"] = retention_at
                page.append(value)
        return page, page[-1]["id"] if len(keys) > limit else None

    def delete_conversation(self, tenant_id: str, conversation_id: str) -> None:
        from verdict.conversations import validate_conversation_query

        validate_conversation_query(tenant_id, 1, conversation_id)
        with self._agent_evidence_lock:
            self._conversations.pop((tenant_id, conversation_id), None)
            self._conversation_assessments = {
                key: payload for key, payload in self._conversation_assessments.items()
                if key[:2] != (tenant_id, conversation_id)
            }

    def prune_before(self, cutoff_iso: str) -> int:
        from verdict.conversations import retention_cutoff

        conversation_cutoff = retention_cutoff(cutoff_iso)
        with self._agent_evidence_lock, self._cluster_v2_lock:
            self._conversations = {
                key: row for key, row in self._conversations.items() if row[1] >= conversation_cutoff
            }
            retained = set(self._conversations)
            self._conversation_assessments = {
                key: payload for key, payload in self._conversation_assessments.items()
                if key[:2] in retained
            }
            doomed = [
                tid
                for tid, trace in self._traces.items()
                if trace.started_at.isoformat() < cutoff_iso
            ]
            doomed_set = set(doomed)
            for tid in doomed:
                self._traces.pop(tid, None)
            self._agent_events = {
                key: replace(event, trace_id=None) if event.trace_id in doomed_set else event
                for key, event in self._agent_events.items()
            }
        retained_parent_span_ids = {
            parent_span_id
            for trace in self._traces.values()
            if (parent_span_id := trace.parent_span_id) is not None
        }
        self._judgments = {
            jid: judgment
            for jid, judgment in self._judgments.items()
            if judgment.trace_id not in doomed_set
        }
        for span_id, record in self._spans.items():
            if record.trace_id in doomed_set and span_id in retained_parent_span_ids:
                record.trace_id = None
        self._spans = {
            span_id: record
            for span_id, record in self._spans.items()
            if not (
                span_id not in retained_parent_span_ids
                and (
                    record.trace_id in doomed_set
                    or (
                        record.started_at.isoformat() < cutoff_iso
                        and (record.trace_id is None or record.trace_id not in self._traces)
                    )
                )
            )
        }
        return len(doomed)

    def insert_judgment(self, judgment: Judgment) -> None:
        sanitize_judgment(judgment)
        self._judgments[judgment.judgment_id] = copy.deepcopy(judgment)

    def _current_judgment(self, judgment: Judgment) -> bool:
        current = self._traces.get(judgment.trace_id)
        return current is not None and (
            response_admits_judgment(tags=current.tags, finish_reason=current.finish_reason)
            and judgment.evaluated_trace_fingerprint == trace_evaluation_fingerprint(current)
        )

    def list_judgments_for_cluster(
        self,
        cluster_id: str,
        *,
        since_iso: str | None = None,
        limit: int = 1000,
    ) -> list[Judgment]:
        out = []
        for j in self._judgments.values():
            if not self._current_judgment(j):
                continue
            trace = self._traces.get(j.trace_id)
            if trace is None or trace.cluster_id != cluster_id:
                continue
            if since_iso and j.created_at.isoformat() < since_iso:
                continue
            out.append(j)
            if len(out) >= limit:
                break
        return copy.deepcopy(out)

    def list_judgments_for_trace(
        self,
        trace_id: str,
        *,
        limit: int = 100,
        include_stale: bool = False,
    ) -> list[Judgment]:
        if not isinstance(trace_id, str) or not trace_id or not 1 <= limit <= 10_000:
            raise ValueError("invalid trace judgment query")
        trace = self._traces.get(trace_id)
        if trace is None:
            return []
        prefix = trace_evaluation_owner_prefix(trace.tenant_id)
        return copy.deepcopy(sorted(
            (item for item in self._judgments.values()
             if item.trace_id == trace_id and (
                 (include_stale and (item.evaluated_trace_fingerprint or "").startswith(prefix))
                 or self._current_judgment(item))),
            key=lambda item: (item.created_at, item.judgment_id),
            reverse=True,
        )[:limit])

    def list_latest_judgments_for_evaluator(
        self,
        tenant_id: str,
        evaluator_fingerprint: str,
        *,
        limit: int = 100_000,
    ) -> list[Judgment]:
        _validate_evaluator_judgment_query(tenant_id, evaluator_fingerprint, limit)
        latest: dict[str, Judgment] = {}
        for judgment in self._judgments.values():
            if not self._current_judgment(judgment):
                continue
            trace = self._traces.get(judgment.trace_id)
            if (
                trace is None
                or not _trace_tenant_matches(trace.tenant_id, tenant_id)
                or judgment.evaluator_fingerprint != evaluator_fingerprint
            ):
                continue
            previous = latest.get(judgment.trace_id)
            if previous is None or (
                judgment.status is JudgmentStatus.COMPLETED,
                judgment.created_at,
                judgment.judgment_id,
            ) > (
                previous.status is JudgmentStatus.COMPLETED,
                previous.created_at,
                previous.judgment_id,
            ):
                latest[judgment.trace_id] = judgment
        return copy.deepcopy(sorted(
            latest.values(),
            key=lambda item: (item.created_at, item.judgment_id),
            reverse=True,
        )[:limit])

    def has_completed_judgment(
        self,
        trace_id: str,
        evaluator_fingerprint: str,
    ) -> bool:
        from verdict.evaluator_identity import validate_identity

        for item in self._judgments.values():
            if (item.trace_id != trace_id or item.evaluator_fingerprint != evaluator_fingerprint
                    or item.status is not JudgmentStatus.COMPLETED or not self._current_judgment(item)):
                continue
            try:
                validate_identity(vars(item))
            except ValueError:
                continue
            return True
        return False

    def insert_evaluator_health(self, record: EvaluatorHealthRecord) -> None:
        snapshot = replace(record)
        with self._evaluator_health_lock:
            existing = self._evaluator_health.get(snapshot.health_id)
            if existing is not None and existing.tenant_id != snapshot.tenant_id:
                return
            self._evaluator_health[snapshot.health_id] = snapshot

    def list_evaluator_health(
        self,
        *,
        evaluator_fingerprint: str | None = None,
        tenant_id: str | None = None,
        limit: int = 100,
    ) -> list[EvaluatorHealthRecord]:
        with self._evaluator_health_lock:
            snapshot = [replace(record) for record in self._evaluator_health.values()]
        records = sorted(
            snapshot,
            key=lambda record: record.evaluated_at,
            reverse=True,
        )
        if evaluator_fingerprint is not None:
            records = [
                record
                for record in records
                if record.evaluator_fingerprint == evaluator_fingerprint
            ]
        if tenant_id is not None:
            records = [record for record in records if record.tenant_id == tenant_id]
        return records[:limit]

    def insert_drift_signal(self, signal: DriftSignal) -> None:
        with self._drift_lock:
            self._signals[signal.signal_id] = signal

    def replace_drift_run(
        self,
        run: DriftRun,
        signals: list[DriftSignal],
    ) -> None:
        _validate_drift_run_snapshot(run, signals)
        with self._drift_lock:
            existing = self._drift_runs.get(run.run_id)
            if existing is not None and existing.evaluator_fingerprint != run.evaluator_fingerprint:
                raise ValueError("run_id already belongs to another evaluator")
            signal_ids = {signal.signal_id for signal in signals}
            for signal_id in signal_ids:
                existing_signal = self._signals.get(signal_id)
                if (
                    existing_signal is not None
                    and existing_signal.run_id
                    and existing_signal.run_id != run.run_id
                ):
                    raise ValueError("signal_id already belongs to another drift run")
            replacement_signals = {
                signal_id: signal
                for signal_id, signal in self._signals.items()
                if signal.run_id != run.run_id
            }
            replacement_signals.update(
                {signal.signal_id: copy.deepcopy(signal) for signal in signals}
            )
            self._signals = replacement_signals
            self._drift_runs[run.run_id] = copy.deepcopy(run)

    def get_latest_drift_run_snapshot(
        self,
        evaluator_fingerprint: str,
    ) -> tuple[DriftRun, list[DriftSignal]] | None:
        with self._drift_lock:
            candidates = [
                run
                for run in self._drift_runs.values()
                if run.evaluator_fingerprint == evaluator_fingerprint
            ]
            if not candidates:
                return None
            latest = max(
                candidates,
                key=lambda run: (run.analysis_time, run.completed_at, run.run_id),
            )
            signals = sorted(
                (signal for signal in self._signals.values() if signal.run_id == latest.run_id),
                key=lambda signal: signal.signal_id,
            )
            if len(signals) != latest.signal_count:
                raise RuntimeError("stored drift run signal_count is inconsistent")
            return copy.deepcopy(latest), copy.deepcopy(signals)

    def delete_drift_signals_between(
        self,
        start: datetime,
        end: datetime,
        *,
        evaluator_fingerprint: str | None = None,
    ) -> None:
        with self._drift_lock:

            def matches(signal: DriftSignal) -> bool:
                return start <= signal.detected_at < end and (
                    evaluator_fingerprint is None
                    or signal.evaluator_fingerprint == evaluator_fingerprint
                )

            # A completed run is one immutable snapshot. If any attributed
            # signal matches the deletion window, remove that whole snapshot;
            # deleting only part of it would make signal_count untruthful.
            matched_run_ids = {
                signal.run_id
                for signal in self._signals.values()
                if signal.run_id and matches(signal)
            }
            self._signals = {
                signal_id: signal
                for signal_id, signal in self._signals.items()
                if not (signal.run_id in matched_run_ids or (not signal.run_id and matches(signal)))
            }
            for run_id in matched_run_ids:
                self._drift_runs.pop(run_id, None)

    def list_drift_signals(self, *, limit: int = 100) -> list[DriftSignal]:
        with self._drift_lock:
            items = sorted(self._signals.values(), key=lambda s: s.detected_at, reverse=True)
            return items[:limit]

    def insert_span(self, span: SpanRecord) -> None:
        sanitize_span(span)
        with self._cluster_v2_lock:
            current = self._spans.get(span.span_id)
            if current is not None and (current.tenant_id or "__verdict_local__") != (
                span.tenant_id or "__verdict_local__"
            ):
                raise ValueError("span identity belongs to another tenant")
            self._spans[span.span_id] = span

    def list_spans(self, *, trace_id: str | None = None, limit: int = 100,
                   tenant_id: str | None = None, span_id: str | None = None) -> list[SpanRecord]:
        items = sorted(self._spans.values(), key=lambda s: s.started_at, reverse=True)
        out = []
        for s in items:
            if trace_id is not None and s.trace_id != trace_id:
                continue
            if tenant_id is not None and s.tenant_id != tenant_id:
                continue
            if span_id is not None and s.span_id != span_id:
                continue
            out.append(s)
            if len(out) >= limit:
                break
        return out

    def save_cluster_registry(self, version: str, payload_json: str) -> None:
        self._cluster_registries[version] = payload_json

    def load_cluster_registry(self, version: str) -> str | None:
        return self._cluster_registries.get(version)

    def insert_cluster_preview(
        self,
        version: ClusterRegistryVersion,
        identities: list[ClusterIdentity],
        clusters: list[ClusterRegistryCluster],
        assignments: list[TraceClusterAssignment],
    ) -> None:
        tenant = version.tenant_id
        version_key = (tenant, version.version_id)
        with self._agent_evidence_lock, self._cluster_v2_lock:
            if version_key in self._cluster_versions:
                raise ValueError("cluster registry version already exists")
            candidate_identities = copy.deepcopy(self._cluster_identities)
            candidate_clusters = copy.deepcopy(self._cluster_version_clusters)
            candidate_assignments = copy.deepcopy(self._trace_cluster_assignments)
            for identity in identities:
                if identity.tenant_id != tenant or identity.lifecycle != "provisional":
                    raise ValueError("cluster preview tenant mismatch")
                key = (tenant, identity.cluster_id)
                existing = candidate_identities.get(key)
                explicit_owner = next(
                    (
                        item
                        for (scope, _), item in candidate_identities.items()
                        if scope == tenant
                        and identity.explicit_key is not None
                        and item.explicit_key == identity.explicit_key
                    ),
                    None,
                )
                if explicit_owner is not None and explicit_owner.cluster_id != identity.cluster_id:
                    raise ValueError("cluster identity conflict")
                if existing is not None and (
                    existing.kind != identity.kind or existing.explicit_key != identity.explicit_key
                ):
                    raise ValueError("cluster identity conflict")
                candidate_identities.setdefault(key, copy.deepcopy(identity))
            for cluster in clusters:
                if cluster.tenant_id != tenant or cluster.version_id != version.version_id:
                    raise ValueError("cluster preview version mismatch")
                identity = candidate_identities.get((tenant, cluster.cluster_id))
                if identity is None or identity.kind != cluster.kind:
                    raise ValueError("cluster preview identity mismatch")
                candidate_clusters[(tenant, version.version_id, cluster.cluster_id)] = (
                    copy.deepcopy(cluster)
                )
            for assignment in assignments:
                trace = self._traces.get(assignment.trace_id)
                if (trace is not None and trace.tenant_id == tenant
                        and assignment.trace_id in self._local_recent_trace_evidence
                        and trace.prompt_redacted is None):
                    raise ValueError("local_source_registry_conflict")
                self._validate_preview_assignment(
                    tenant, version.version_id, assignment, candidate_clusters
                )
                candidate_assignments[(tenant, version.version_id, assignment.trace_id)] = (
                    copy.deepcopy(assignment)
                )
            self._cluster_identities = candidate_identities
            self._cluster_version_clusters = candidate_clusters
            self._trace_cluster_assignments = candidate_assignments
            self._cluster_versions[version_key] = copy.deepcopy(version)
            self._active_cluster_registries.setdefault(tenant, ActiveClusterRegistry(tenant))

    @staticmethod
    def _validate_preview_assignment(
        tenant: str,
        version_id: str,
        assignment: TraceClusterAssignment,
        clusters: dict[tuple[str, str, str], ClusterRegistryCluster],
    ) -> None:
        if assignment.tenant_id != tenant or assignment.version_id != version_id:
            raise ValueError("cluster assignment scope mismatch")
        if assignment.status == "assigned":
            cluster = clusters.get((tenant, version_id, assignment.cluster_id or ""))
            if cluster is None or cluster.kind != assignment.cluster_kind:
                raise ValueError("cluster assignment target mismatch")

    def get_cluster_registry_version(
        self,
        authorized_tenant: str,
        version_id: str,
    ) -> ClusterRegistryVersion | None:
        with self._cluster_v2_lock:
            value = self._cluster_versions.get((authorized_tenant, version_id))
            return copy.deepcopy(value)

    def list_cluster_registry_clusters(
        self,
        authorized_tenant: str,
        version_id: str,
    ) -> list[ClusterRegistryCluster]:
        with self._cluster_v2_lock:
            return copy.deepcopy(
                sorted(
                    (
                        cluster
                        for (tenant, version, _), cluster in self._cluster_version_clusters.items()
                        if tenant == authorized_tenant and version == version_id
                    ),
                    key=lambda cluster: cluster.cluster_id,
                )
            )

    def insert_trace_cluster_assignments(
        self,
        authorized_tenant: str,
        assignments: list[TraceClusterAssignment],
    ) -> None:
        with self._agent_evidence_lock, self._cluster_v2_lock:
            candidate = copy.deepcopy(self._trace_cluster_assignments)
            for assignment in assignments:
                trace = self._traces.get(assignment.trace_id)
                if (trace is not None and trace.tenant_id == authorized_tenant
                        and assignment.trace_id in self._local_recent_trace_evidence
                        and trace.prompt_redacted is None):
                    raise ValueError("local_source_registry_conflict")
                if assignment.tenant_id != authorized_tenant:
                    raise ValueError("cluster assignment tenant mismatch")
                if (authorized_tenant, assignment.version_id) not in self._cluster_versions:
                    raise ValueError("unknown cluster registry version")
                self._validate_preview_assignment(
                    authorized_tenant,
                    assignment.version_id,
                    assignment,
                    self._cluster_version_clusters,
                )
                key = (authorized_tenant, assignment.version_id, assignment.trace_id)
                existing = candidate.get(key)
                if existing is not None and existing != assignment:
                    raise ValueError("immutable assignment conflict")
                candidate[key] = copy.deepcopy(assignment)
            self._trace_cluster_assignments = candidate

    def list_trace_cluster_assignments(
        self,
        authorized_tenant: str,
        version_id: str,
        *,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[TraceClusterAssignment]:
        if limit is not None and (type(limit) is not int or limit <= 0):
            raise ValueError("assignment limit must be a positive integer")
        if type(offset) is not int or offset < 0 or (offset and limit is None):
            raise ValueError("assignment offset requires a limit")
        with self._cluster_v2_lock:
            rows = sorted(
                (
                    assignment
                    for (
                        tenant,
                        version,
                        _,
                    ), assignment in self._trace_cluster_assignments.items()
                    if tenant == authorized_tenant and version == version_id
                ),
                key=lambda assignment: assignment.trace_id,
            )
            return copy.deepcopy(rows if limit is None else rows[offset : offset + limit])

    def list_judgments_for_registry_cluster(
        self,
        authorized_tenant: str,
        version_id: str,
        cluster_id: str,
        *,
        limit: int = 1_000,
    ) -> list[Judgment]:
        trace_ids = {
            item.trace_id
            for (tenant, version, _), item in self._trace_cluster_assignments.items()
            if tenant == authorized_tenant
            and version == version_id
            and item.status == "assigned"
            and item.cluster_id == cluster_id
        }
        rows = sorted(
            (item for item in self._judgments.values()
             if item.trace_id in trace_ids and self._current_judgment(item)),
            key=lambda item: item.created_at,
            reverse=True,
        )
        return copy.deepcopy(rows[:limit])

    def insert_cluster_registry_event(self, event: ClusterRegistryEvent) -> None:
        with self._cluster_v2_lock:
            key = (event.tenant_id, event.event_id)
            existing = self._cluster_registry_events.get(key)
            if existing is not None and existing != event:
                raise ValueError("immutable cluster event conflict")
            self._cluster_registry_events[key] = copy.deepcopy(event)

    def list_cluster_registry_events(
        self,
        authorized_tenant: str,
        version_id: str | None = None,
        *,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[ClusterRegistryEvent]:
        if limit is not None and (type(limit) is not int or limit <= 0):
            raise ValueError("event limit must be a positive integer")
        if type(offset) is not int or offset < 0 or (offset and limit is None):
            raise ValueError("event offset requires a limit")
        with self._cluster_v2_lock:
            events = [
                event
                for (tenant, _), event in self._cluster_registry_events.items()
                if tenant == authorized_tenant
                and (
                    version_id is None
                    or event.from_version_id == version_id
                    or event.to_version_id == version_id
                )
            ]
            rows = sorted(events, key=lambda event: (event.created_at, event.event_id))
            return copy.deepcopy(rows if limit is None else rows[offset : offset + limit])

    def get_active_cluster_registry(
        self,
        authorized_tenant: str,
    ) -> ActiveClusterRegistry:
        with self._cluster_v2_lock:
            value = self._active_cluster_registries.setdefault(
                authorized_tenant, ActiveClusterRegistry(authorized_tenant)
            )
            return copy.deepcopy(value)

    def activate_cluster_registry(
        self,
        authorized_tenant: str,
        version_id: str,
        *,
        expected_generation: int,
        actor: str,
        action: str,
        expected_candidate_digest: str,
    ) -> ActiveClusterRegistry:
        if action not in {"activated", "rolled_back"}:
            raise ValueError("activation action is invalid")
        with self._agent_evidence_lock, self._cluster_v2_lock:
            pointer = self._active_cluster_registries.setdefault(
                authorized_tenant, ActiveClusterRegistry(authorized_tenant)
            )
            if pointer.generation != expected_generation:
                raise ValueError("cluster registry generation conflict")
            version = self._cluster_versions.get((authorized_tenant, version_id))
            if version is None:
                raise ValueError("unknown cluster registry version")
            if action == "activated" and version.parent_version_id != pointer.version_id:
                raise ValueError("cluster registry parent conflict")
            validations = [
                event
                for event in self.list_cluster_registry_events(authorized_tenant, version_id)
                if event.to_version_id == version_id
                and event.action in {"validated", "validation_failed"}
            ]
            if not validations or validations[-1].action != "validated":
                raise ValueError("cluster registry version is not validated")
            clusters = self.list_cluster_registry_clusters(authorized_tenant, version_id)
            config = json.loads(version.fit_definition_json).get("config", {})
            candidate_ids = [
                assignment.trace_id
                for (
                    tenant,
                    candidate_version,
                    _,
                ), assignment in self._trace_cluster_assignments.items()
                if tenant == authorized_tenant
                and candidate_version == version_id
                and assignment.origin == "fit"
            ]
            if (
                len(candidate_ids) > config.get("max_fit_candidates", 50_000)
                or cluster_candidate_digest(candidate_ids) != expected_candidate_digest
            ):
                raise ValueError("cluster registry coverage changed")
            model_fingerprint = (
                json.loads(version.fit_definition_json).get("model_fingerprint") or None
            )
            target_ids = {cluster.cluster_id for cluster in clusters}
            counts = {"explicit": 0, "semantic": 0}
            for (tenant, cluster_id), identity in self._cluster_identities.items():
                if tenant == authorized_tenant and (
                    identity.lifecycle == "active" or cluster_id in target_ids
                ):
                    counts[identity.kind] += 1
            if counts["explicit"] > config.get(
                "max_explicit_identities_per_tenant", 10_000
            ) or counts["semantic"] > config.get("max_semantic_identities_per_tenant", 5_000):
                raise ValueError("identity_limit")
            updated_identities = copy.deepcopy(self._cluster_identities)
            for cluster in clusters:
                identity = updated_identities[(authorized_tenant, cluster.cluster_id)]
                identity.lifecycle = "active"
                identity.last_version_id = version_id
                identity.last_model_fingerprint = model_fingerprint
                identity.last_centroid = copy.deepcopy(cluster.centroid)
                identity.updated_at = datetime.now(version.cutoff.tzinfo)
                identity.updated_by = actor
            for cluster in clusters:
                identity = updated_identities[(authorized_tenant, cluster.cluster_id)]
                if not (
                    identity.lifecycle == "active"
                    and identity.kind == cluster.kind
                    and identity.last_version_id == version_id
                    and identity.last_model_fingerprint == model_fingerprint
                    and identity.last_centroid == cluster.centroid
                ):
                    raise ValueError("cluster activation identity invariant failed")
            now = datetime.now(version.cutoff.tzinfo)
            new_pointer = ActiveClusterRegistry(
                authorized_tenant,
                version_id,
                expected_generation + 1,
                now,
                actor,
            )
            event = ClusterRegistryEvent(
                tenant_id=authorized_tenant,
                action=action,
                from_version_id=pointer.version_id,
                to_version_id=version_id,
                pointer_generation=new_pointer.generation,
                created_at=now,
                actor=actor,
            )
            self._cluster_registry_events[(authorized_tenant, event.event_id)] = event
            self._active_cluster_registries[authorized_tenant] = new_pointer
            self._cluster_identities = updated_identities
            return copy.deepcopy(new_pointer)

    def rename_cluster_identity(
        self, authorized_tenant: str, cluster_id: str, display_name: str, *, actor: str
    ) -> None:
        with self._cluster_v2_lock:
            key = (authorized_tenant, cluster_id)
            identity = self._cluster_identities.get(key)
            if identity is None:
                raise ValueError("unknown cluster identity")
            event = ClusterRegistryEvent(
                authorized_tenant,
                action="renamed",
                actor=actor,
                details_json=json.dumps({"cluster_id": cluster_id}, sort_keys=True),
            )
            updated = copy.deepcopy(identity)
            updated.display_name = display_name
            updated.updated_at = event.created_at
            updated.updated_by = actor
            self._cluster_registry_events[(authorized_tenant, event.event_id)] = event
            self._cluster_identities[key] = updated

    def list_cluster_identities(
        self,
        authorized_tenant: str,
        *,
        cluster_ids: list[str] | None = None,
        limit: int | None = None,
        offset: int = 0,
    ) -> list[ClusterIdentity]:
        if limit is not None and (type(limit) is not int or limit <= 0):
            raise ValueError("identity limit must be a positive integer")
        if type(offset) is not int or offset < 0 or (offset and limit is None):
            raise ValueError("identity offset requires a limit")
        selected_ids = None if cluster_ids is None else set(cluster_ids)
        with self._cluster_v2_lock:
            rows = sorted(
                (
                    identity
                    for (tenant, cluster_id), identity in self._cluster_identities.items()
                    if tenant == authorized_tenant
                    and (selected_ids is None or cluster_id in selected_ids)
                ),
                key=lambda identity: identity.cluster_id,
            )
            return copy.deepcopy(rows if limit is None else rows[offset : offset + limit])

    @staticmethod
    def _routing_projection(
        value: object,
        *,
        present: bool,
    ) -> tuple[str, int | None, str | None]:
        if not present:
            return "missing", None, None
        if value is None:
            return "null", None, None
        if isinstance(value, str):
            encoded = value.encode("utf-8", "surrogatepass")
            return "string", len(encoded), value if len(encoded) <= 64 else None
        if isinstance(value, bool):
            return "boolean", None, None
        if isinstance(value, (int, float)):
            return "number", None, None
        if isinstance(value, list):
            return "array", None, None
        return "object", None, None

    def list_cluster_trace_candidates(
        self,
        authorized_tenant: str,
        start_us: int,
        cutoff_us: int,
        *,
        target_workload: str | None,
        limit: int,
        missing_version_id: str | None = None,
    ) -> list[ClusterTraceCandidate]:
        rows: list[ClusterTraceCandidate] = []
        traces = getattr(self._cluster_snapshot, "traces", self._traces)
        for trace in traces.values():
            if (
                not _trace_tenant_matches(trace.tenant_id, authorized_tenant)
                or trace.ended_at is None
                or trace.analysis_started_at_state != "valid"
                or trace.analysis_started_at_us is None
                or not start_us <= trace.analysis_started_at_us < cutoff_us
            ):
                continue
            if (
                missing_version_id is not None
                and (
                    authorized_tenant,
                    missing_version_id,
                    trace.trace_id,
                )
                in self._trace_cluster_assignments
            ):
                continue
            workload = self._routing_projection(
                trace.tags.get("verdict.workload"),
                present="verdict.workload" in trace.tags,
            )
            if target_workload is not None and workload[2] != target_workload:
                continue
            if target_workload is None and workload[2] in {"judge", "paired_replay"}:
                continue
            intent = self._routing_projection(
                trace.tags.get("verdict.intent_key"),
                present="verdict.intent_key" in trace.tags,
            )
            trace_bytes = trace.trace_id.encode("utf-8", "surrogatepass")
            rows.append(
                ClusterTraceCandidate(
                    len(trace_bytes),
                    trace.trace_id if len(trace_bytes) <= 256 else None,
                    authorized_tenant,
                    trace.analysis_started_at_us,
                    workload[0],
                    workload[1],
                    workload[2],
                    intent[0],
                    intent[1],
                    intent[2],
                    trace.analysis_raw_messages_state,
                    trace.analysis_raw_messages_utf8_bytes,
                )
            )
        rows.sort(key=lambda row: (row.started_at_us, row.trace_id or ""))
        return rows[:limit]

    def cluster_trace_time_bounds(
        self,
        authorized_tenant: str,
        *,
        target_workload: str | None,
    ) -> tuple[int, int | None, int | None]:
        traces = getattr(self._cluster_snapshot, "traces", self._traces)
        times: list[int] = []
        for trace in traces.values():
            if (
                not _trace_tenant_matches(trace.tenant_id, authorized_tenant)
                or trace.ended_at is None
                or trace.analysis_started_at_state != "valid"
                or trace.analysis_started_at_us is None
            ):
                continue
            workload = self._routing_projection(
                trace.tags.get("verdict.workload"),
                present="verdict.workload" in trace.tags,
            )[2]
            if target_workload is not None and workload != target_workload:
                continue
            if target_workload is None and workload in {"judge", "paired_replay"}:
                continue
            times.append(trace.analysis_started_at_us)
        return (len(times), min(times) if times else None, max(times) if times else None)

    def get_cluster_trace_messages(
        self,
        authorized_tenant: str,
        trace_ids: list[str],
    ) -> dict[str, list[dict] | None]:
        traces = getattr(self._cluster_snapshot, "traces", self._traces)
        return {
            trace_id: copy.deepcopy(trace.raw_messages)
            for trace_id in trace_ids
            if (trace := traces.get(trace_id)) is not None
            and _trace_tenant_matches(trace.tenant_id, authorized_tenant)
            and trace.analysis_raw_messages_state == "valid"
        }

    def count_pending_analysis_rows(self, authorized_tenant: str) -> int:
        traces = getattr(self._cluster_snapshot, "traces", self._traces)
        return sum(
            1
            for trace in traces.values()
            if _trace_tenant_matches(trace.tenant_id, authorized_tenant)
            and (
                trace.analysis_started_at_state == "pending"
                or trace.analysis_raw_messages_state == "pending"
            )
        )

    @contextmanager
    def cluster_analysis_snapshot(self):
        previous = getattr(self._cluster_snapshot, "traces", None)
        with self._cluster_v2_lock:
            self._cluster_snapshot.traces = copy.deepcopy(self._traces)
        try:
            yield self
        finally:
            if previous is None:
                del self._cluster_snapshot.traces
            else:
                self._cluster_snapshot.traces = previous

    def normalize_cluster_trace_analysis(
        self, authorized_tenant: str, *, limit: int = 10_000
    ) -> int:
        if not 1 <= limit <= 10_000:
            raise ValueError("normalization limit must be in [1,10000]")
        pending = [
            trace
            for trace in self._traces.values()
            if _trace_tenant_matches(trace.tenant_id, authorized_tenant)
            and (
                trace.analysis_started_at_state == "pending"
                or trace.analysis_raw_messages_state == "pending"
            )
        ]
        pending.sort(key=lambda trace: trace.trace_id)
        for trace in pending[:limit]:
            populate_trace_analysis_fields(trace)
        return min(len(pending), limit)

    def close(self) -> None:
        self._traces.clear()
        self._import_sources.clear()
        self._local_source_revisions.clear()
        self._local_recent_windows.clear()
        self._agent_runs.clear()
        self._agent_turns.clear()
        self._agent_events.clear()
        self._agent_turn_judgments.clear()
        self._agent_turn_judgment_times.clear()
        self._agent_turn_judgment_order.clear()
        self._judgments.clear()
        with self._evaluator_health_lock:
            self._evaluator_health.clear()
        self._signals.clear()
        self._drift_runs.clear()
        self._analysis_runs.clear()
        self._analysis_inputs.clear()
        self._notification_attempts.clear()
        self._cluster_registries.clear()
        self._cluster_identities.clear()
        self._cluster_versions.clear()
        self._cluster_version_clusters.clear()
        self._trace_cluster_assignments.clear()
        self._active_cluster_registries.clear()
        self._cluster_registry_events.clear()
        self._spans.clear()
