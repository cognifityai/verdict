"""SQLite storage adapter — durable, single-file, zero external deps.

For v0 this is the primary storage backend. Postgres lives behind the same
Storage Protocol and will be added when we need multi-process access.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

from verdict.agent_judgment import (
    NEXT_MESSAGE_MODE,
    TOOL_EVIDENCE_MODE,
    TURN_EVIDENCE_MODES,
    AgentTurnJudgment,
    RunPlacement,
    TurnEvidence,
    TurnToolCounts,
    next_user_messages,
    requested_turn_evidence_mode,
    sanitized_turn_judgment,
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
from verdict.delivery_queue import (
    DeliveryQueueItem,
    NotificationIntent,
    intent_from_json,
    intent_to_json,
    validate_delivery_cursor,
)
from verdict.evidence import (
    AgentCaptureBatch,
    AgentRunBundle,
    AgentTurn,
    ExecutionStatus,
    agent_run_bundle_from_json,
)
from verdict.local_recent_facts import (
    LocalFullProjection,
    LocalRecentFact,
    require_all_retained_facts,
    tail_turn_json,
    trace_evidence_fingerprint,
    validate_full_projection,
    validate_historical_facts,
    validate_recent_facts,
)
from verdict.local_source_revision import (
    LocalSourceRevision,
    revision_from_row,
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
    LEGACY_AGENT_WRITER_ERROR,
    LEGACY_AGENT_WRITER_MIGRATION,
    _LegacyLocalTextUpgrade,
    _prepare_legacy_local_text_upgrade,
    _prepare_linked_traces,
    agent_event_from_row,
    agent_run_from_row,
    agent_turn_from_row,
    bundle_from_normalized_rows,
    detach_missing_trace_links,
    merge_agent_event,
    merge_agent_run,
    merge_agent_turn,
    merge_capture_trace,
    merge_source_session,
    normalize_bundle_timestamps,
    prepare_agent_capture,
    prepare_agent_capture_batch,
    require_same_tenant_linked_traces,
    source_session_from_row,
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
    DimensionScore,
    DriftDirection,
    DriftRun,
    DriftSignal,
    EvaluatorHealthRecord,
    EvaluatorHealthStatus,
    Judgment,
    JudgmentStatus,
    Operation,
    SpanRecord,
    Trace,
    TraceClusterAssignment,
    Verdict,
    cluster_candidate_digest,
    populate_trace_analysis_fields,
)
from verdict.session_monitoring import (
    MAX_AGENT_EVALUATOR_IDENTITY_CANDIDATES,
    MAX_LOGICAL_SESSION_MONITOR_EVENTS,
    MAX_LOGICAL_SESSION_MONITOR_JUDGMENT_BYTES,
    MAX_LOGICAL_SESSION_MONITOR_RUNS,
    MAX_LOGICAL_SESSION_MONITOR_TURN_TEXT_BYTES,
    MAX_LOGICAL_SESSION_MONITOR_TURNS,
    TEXT_STRIP_CHARACTERS,
    AgentTurnEvaluatorIdentityPage,
    LogicalSessionEvidence,
    LogicalSessionRunEvidence,
    LogicalSessionTurnEvidence,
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
from verdict.storage.run_monitor_facts import read_run_monitor_facts
from verdict.storage.turn_tool_evidence import (
    read_turn_evidence,
    read_turn_evidence_batch,
    tool_origin_aggregate_sql,
)
from verdict.trace_facts import (
    TERMINAL_REASON_SQL,
    response_marker_updates,
    trace_evaluation_fingerprint,
    trace_evaluation_owner_prefix,
)


def _trace_tenant_clause(requested: str, column: str = "tenant_id") -> str:
    return (
        f"({column} IS NULL OR {column}='' OR {column}=?)"
        if requested == "__verdict_local__" else f"{column}=?"
    )


_EVALUABLE_LOCAL_TURN = (
    "(s.source_kind NOT IN ('codex','claude-code') OR "
    "(s.local_full_bytes IS NOT NULL AND "
    "(s.local_partial_line=0 OR EXISTS ("
    "SELECT 1 FROM agent_turns newer WHERE newer.tenant_id=t.tenant_id "
    "AND newer.run_id=t.run_id AND newer.sequence>t.sequence)))) "
    "AND NOT EXISTS (SELECT 1 FROM agent_events marker_event "
    "JOIN agent_turns marker_turn ON marker_turn.tenant_id=marker_event.tenant_id "
    "AND marker_turn.run_id=marker_event.run_id "
    "AND marker_turn.turn_id=marker_event.turn_id "
    "WHERE marker_event.tenant_id=t.tenant_id AND marker_event.run_id=t.run_id "
    "AND marker_event.provenance='verdict:capture_limit' "
    "AND marker_turn.sequence<=t.sequence)"
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversation_snapshots (
    tenant_id TEXT NOT NULL, conversation_id TEXT NOT NULL,
    retention_at TEXT NOT NULL, payload TEXT NOT NULL,
    PRIMARY KEY (tenant_id, conversation_id)
);
CREATE INDEX IF NOT EXISTS conversation_retention ON conversation_snapshots(retention_at);
CREATE INDEX IF NOT EXISTS conversation_event_window ON conversation_snapshots
    (tenant_id, json_extract(payload, '$.event_at'), conversation_id);
CREATE TABLE IF NOT EXISTS conversation_assessments (
    tenant_id TEXT NOT NULL, conversation_id TEXT NOT NULL,
    evaluator_fingerprint TEXT NOT NULL, target_position INTEGER NOT NULL,
    revision TEXT NOT NULL, payload TEXT NOT NULL,
    PRIMARY KEY (tenant_id, conversation_id, evaluator_fingerprint, target_position),
    FOREIGN KEY (tenant_id, conversation_id)
      REFERENCES conversation_snapshots(tenant_id, conversation_id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS traces (
    trace_id TEXT PRIMARY KEY,
    parent_span_id TEXT,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    provider TEXT,
    operation TEXT,
    request_model TEXT,
    response_model TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    temperature REAL,
    max_tokens INTEGER,
    finish_reason TEXT,
    error TEXT,
    latency_ms REAL,
    prompt_redacted TEXT,
    response_redacted TEXT,
    raw_messages_json TEXT,
    tenant_id TEXT,
    session_id TEXT,
    user_id_hash TEXT,
    cluster_id TEXT,
    tags_json TEXT,
    cost_usd REAL,
    analysis_started_at_us INTEGER,
    analysis_started_at_state TEXT NOT NULL DEFAULT 'pending',
    analysis_raw_messages_utf8_bytes INTEGER,
    analysis_raw_messages_state TEXT NOT NULL DEFAULT 'pending',
    service_name TEXT NOT NULL DEFAULT '',
    environment TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_traces_cluster ON traces(cluster_id);
CREATE INDEX IF NOT EXISTS idx_traces_tenant ON traces(tenant_id);
CREATE INDEX IF NOT EXISTS idx_traces_started ON traces(started_at);
CREATE INDEX IF NOT EXISTS idx_traces_tenant_started_completed_v2
    ON traces(tenant_id,analysis_started_at_us,trace_id)
    WHERE ended_at IS NOT NULL AND analysis_started_at_state='valid';
CREATE INDEX IF NOT EXISTS idx_traces_tenant_workload_started_completed_v2
    ON traces(
      tenant_id,
      (CASE WHEN json_valid(tags_json)
        AND json_type(tags_json,'$."verdict.workload"')='text'
        AND length(CAST(json_extract(tags_json,'$."verdict.workload"') AS BLOB))
            BETWEEN 1 AND 64
       THEN json_extract(tags_json,'$."verdict.workload"') END),
      analysis_started_at_us,trace_id)
    WHERE ended_at IS NOT NULL AND analysis_started_at_state='valid';
CREATE INDEX IF NOT EXISTS idx_traces_tenant_analysis_pending_v2
    ON traces(tenant_id,trace_id)
    WHERE analysis_started_at_state='pending'
       OR analysis_raw_messages_state='pending';

CREATE TABLE IF NOT EXISTS agent_run_bundles (
    tenant_id TEXT NOT NULL CHECK(length(CAST(tenant_id AS BLOB)) BETWEEN 1 AND 256),
    run_id TEXT NOT NULL CHECK(length(CAST(run_id AS BLOB)) BETWEEN 1 AND 256),
    source_session_id TEXT NOT NULL
        CHECK(length(CAST(source_session_id AS BLOB)) BETWEEN 1 AND 256),
    source_kind TEXT NOT NULL CHECK(length(CAST(source_kind AS BLOB)) BETWEEN 1 AND 256),
    started_at TEXT NOT NULL,
    ended_at TEXT,
    status TEXT NOT NULL CHECK(status IN (
        'completed','failed','timed_out','cancelled','unknown')),
    content_hash TEXT NOT NULL CHECK(length(content_hash)=64),
    payload_json TEXT NOT NULL
        CHECK(length(CAST(payload_json AS BLOB)) BETWEEN 2 AND 4194304),
    updated_at TEXT NOT NULL,
    PRIMARY KEY (tenant_id, run_id)
);
CREATE INDEX IF NOT EXISTS idx_agent_run_bundles_tenant_started
    ON agent_run_bundles(tenant_id, started_at DESC, run_id);

CREATE TABLE IF NOT EXISTS import_sources (
    tenant_id TEXT NOT NULL CHECK(length(CAST(tenant_id AS BLOB)) BETWEEN 1 AND 256),
    source_session_id TEXT NOT NULL
        CHECK(length(CAST(source_session_id AS BLOB)) BETWEEN 1 AND 256),
    source_kind TEXT NOT NULL CHECK(length(CAST(source_kind AS BLOB)) BETWEEN 1 AND 256),
    source_locator_hash TEXT NOT NULL CHECK(length(source_locator_hash)=64),
    started_at TEXT NOT NULL,
    observed_at TEXT NOT NULL,
    ended_at TEXT,
    local_full_bytes INTEGER,
    local_full_sha256 TEXT,
    local_prefix_bytes INTEGER,
    local_prefix_sha256 TEXT,
    local_partial_line INTEGER,
    local_source_turn_count INTEGER,
    local_source_event_count INTEGER,
    local_v1_turn_count INTEGER,
    local_v1_event_count INTEGER,
    local_projection_complete INTEGER,
    local_min_turn_at TEXT,
    local_max_turn_at TEXT,
    PRIMARY KEY (tenant_id, source_session_id),
    UNIQUE (tenant_id, source_kind, source_locator_hash)
);

CREATE TABLE IF NOT EXISTS agent_runs (
    tenant_id TEXT NOT NULL CHECK(length(CAST(tenant_id AS BLOB)) BETWEEN 1 AND 256),
    run_id TEXT NOT NULL CHECK(length(CAST(run_id AS BLOB)) BETWEEN 1 AND 256),
    source_session_id TEXT NOT NULL
        CHECK(length(CAST(source_session_id AS BLOB)) BETWEEN 1 AND 256),
    started_at TEXT NOT NULL,
    ended_at TEXT,
    status TEXT NOT NULL CHECK(status IN (
        'completed','failed','timed_out','cancelled','unknown')),
    agent_name TEXT NOT NULL DEFAULT '',
    agent_version TEXT NOT NULL DEFAULT '',
    configuration_fingerprint TEXT NOT NULL DEFAULT '',
    session_id TEXT,
    parent_run_id TEXT,
    service_name TEXT NOT NULL DEFAULT '',
    environment TEXT NOT NULL DEFAULT '',
    instance_id TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (tenant_id, run_id),
    FOREIGN KEY (tenant_id, source_session_id)
        REFERENCES import_sources(tenant_id, source_session_id)
);
CREATE INDEX IF NOT EXISTS idx_agent_runs_tenant_started
    ON agent_runs(tenant_id, started_at DESC, run_id DESC);
CREATE INDEX IF NOT EXISTS idx_agent_runs_tenant_ended
    ON agent_runs(tenant_id, ended_at DESC, run_id DESC)
    WHERE ended_at IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_agent_runs_tenant_agent_started
    ON agent_runs(tenant_id, agent_name, agent_version, started_at DESC, run_id DESC);
CREATE INDEX IF NOT EXISTS idx_agent_runs_tenant_session
    ON agent_runs(tenant_id, session_id, started_at, run_id) WHERE session_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_agent_runs_tenant_parent
    ON agent_runs(tenant_id, parent_run_id) WHERE parent_run_id IS NOT NULL;

CREATE TABLE IF NOT EXISTS agent_turns (
    tenant_id TEXT NOT NULL,
    turn_id TEXT NOT NULL CHECK(length(CAST(turn_id AS BLOB)) BETWEEN 1 AND 256),
    run_id TEXT NOT NULL CHECK(length(CAST(run_id AS BLOB)) BETWEEN 1 AND 256),
    sequence INTEGER NOT NULL CHECK(sequence >= 0),
    started_at TEXT NOT NULL,
    ended_at TEXT,
    status TEXT NOT NULL CHECK(status IN (
        'completed','failed','timed_out','cancelled','unknown')),
    user_request_redacted TEXT,
    final_response_redacted TEXT,
    request_state TEXT NOT NULL CHECK(request_state IN (
        'present','missing','not_captured','not_applicable')),
    response_state TEXT NOT NULL CHECK(response_state IN (
        'present','missing','not_captured','not_applicable')),
    input_tokens INTEGER CHECK(input_tokens IS NULL OR input_tokens >= 0),
    cached_input_tokens INTEGER CHECK(cached_input_tokens IS NULL OR cached_input_tokens >= 0),
    cache_write_input_tokens INTEGER
        CHECK(cache_write_input_tokens IS NULL OR cache_write_input_tokens >= 0),
    output_tokens INTEGER CHECK(output_tokens IS NULL OR output_tokens >= 0),
    reasoning_output_tokens INTEGER
        CHECK(reasoning_output_tokens IS NULL OR reasoning_output_tokens >= 0),
    total_tokens INTEGER CHECK(total_tokens IS NULL OR total_tokens >= 0),
    token_usage_basis TEXT CHECK(token_usage_basis IS NULL OR token_usage_basis IN (
        'codex_turn_delta','claude_provider_response_sum')),
    request_truncated INTEGER NOT NULL DEFAULT 0 CHECK(request_truncated IN (0,1)),
    response_truncated INTEGER NOT NULL DEFAULT 0 CHECK(response_truncated IN (0,1)),
    progress_redacted TEXT,
    local_peak_input_tokens INTEGER CHECK(local_peak_input_tokens IS NULL OR
        (typeof(local_peak_input_tokens) = 'integer' AND local_peak_input_tokens BETWEEN 0 AND 9007199254740991)),
    PRIMARY KEY (tenant_id, run_id, turn_id),
    UNIQUE (tenant_id, run_id, sequence),
    FOREIGN KEY (tenant_id, run_id) REFERENCES agent_runs(tenant_id, run_id)
        ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_agent_turns_run
    ON agent_turns(tenant_id, run_id, sequence, turn_id);
CREATE INDEX IF NOT EXISTS idx_agent_turns_evaluation_scan
    ON agent_turns(tenant_id, started_at DESC, run_id DESC, turn_id DESC);

CREATE TABLE IF NOT EXISTS agent_turn_judgments (
    tenant_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    turn_id TEXT NOT NULL,
    evaluator_fingerprint TEXT NOT NULL CHECK(length(evaluator_fingerprint)=64),
    evidence_fingerprint TEXT NOT NULL CHECK(length(evidence_fingerprint)=64),
    status TEXT NOT NULL CHECK(status IN ('completed','error')),
    evaluated_at TEXT NOT NULL,
    result_json TEXT NOT NULL CHECK(length(CAST(result_json AS BLOB)) <= 65536),
    PRIMARY KEY (tenant_id, run_id, turn_id, evaluator_fingerprint),
    FOREIGN KEY (tenant_id, run_id, turn_id)
        REFERENCES agent_turns(tenant_id, run_id, turn_id) ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_agent_turn_judgments_tenant_evaluated
    ON agent_turn_judgments(
        tenant_id, evaluated_at DESC, evaluator_fingerprint, run_id, turn_id
    );

CREATE TABLE IF NOT EXISTS agent_events (
    tenant_id TEXT NOT NULL,
    event_id TEXT NOT NULL CHECK(length(CAST(event_id AS BLOB)) BETWEEN 1 AND 256),
    run_id TEXT NOT NULL CHECK(length(CAST(run_id AS BLOB)) BETWEEN 1 AND 256),
    turn_id TEXT NOT NULL CHECK(length(CAST(turn_id AS BLOB)) BETWEEN 1 AND 256),
    sequence INTEGER NOT NULL CHECK(sequence >= 0),
    occurred_at TEXT NOT NULL,
    event_type TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN (
        'completed','failed','timed_out','cancelled','unknown')),
    provenance TEXT NOT NULL,
    attributes_json TEXT NOT NULL CHECK(length(CAST(attributes_json AS BLOB)) <= 16384),
    privacy_classification TEXT NOT NULL CHECK(privacy_classification IN (
        'metadata','redacted','omitted')),
    omission_reason TEXT,
    trace_id TEXT,
    producer_id TEXT NOT NULL DEFAULT '',
    producer_sequence INTEGER,
    parent_event_id TEXT,
    PRIMARY KEY (tenant_id, run_id, event_id),
    UNIQUE (tenant_id, run_id, turn_id, sequence),
    FOREIGN KEY (tenant_id, run_id, turn_id)
        REFERENCES agent_turns(tenant_id, run_id, turn_id)
        ON DELETE CASCADE,
    FOREIGN KEY (trace_id) REFERENCES traces(trace_id) ON DELETE SET NULL
);
CREATE INDEX IF NOT EXISTS idx_agent_events_run_time
    ON agent_events(tenant_id, run_id, occurred_at, event_id);
CREATE INDEX IF NOT EXISTS idx_agent_events_tenant_time
    ON agent_events(tenant_id, occurred_at, run_id, event_id);
CREATE INDEX IF NOT EXISTS idx_agent_events_turn
    ON agent_events(tenant_id, run_id, turn_id, sequence, event_id);
CREATE TABLE IF NOT EXISTS local_recent_events (
    tenant_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    source_prefix_bytes INTEGER NOT NULL CHECK(source_prefix_bytes >= 0),
    source_prefix_sha256 TEXT NOT NULL CHECK(length(source_prefix_sha256) = 64),
    captured_at TEXT NOT NULL,
    sample_json TEXT NOT NULL CHECK(length(CAST(sample_json AS BLOB)) <= 1048576),
    PRIMARY KEY (tenant_id, run_id),
    FOREIGN KEY (tenant_id, run_id) REFERENCES agent_runs(tenant_id, run_id)
        ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS local_recent_event_facts (
    tenant_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    turn_id TEXT NOT NULL,
    source_ordinal INTEGER NOT NULL CHECK(source_ordinal >= 0),
    turn_sequence INTEGER NOT NULL CHECK(turn_sequence >= 0),
    sequence INTEGER NOT NULL CHECK(sequence >= 0),
    occurred_at TEXT NOT NULL,
    event_type TEXT NOT NULL,
    status TEXT NOT NULL,
    provenance TEXT NOT NULL,
    attributes_json TEXT NOT NULL,
    privacy_classification TEXT NOT NULL,
    omission_reason TEXT,
    trace_id TEXT,
    first_seen_revision TEXT NOT NULL CHECK(length(first_seen_revision) = 64),
    PRIMARY KEY (tenant_id,run_id,event_id),
    UNIQUE (tenant_id,run_id,source_ordinal),
    UNIQUE (tenant_id,run_id,turn_id,sequence),
    FOREIGN KEY (tenant_id,run_id) REFERENCES agent_runs(tenant_id,run_id)
        ON DELETE CASCADE,
    FOREIGN KEY (trace_id) REFERENCES traces(trace_id) ON DELETE SET NULL
);
CREATE TABLE IF NOT EXISTS local_tail_turn_facts (
    tenant_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    turn_id TEXT NOT NULL,
    sequence INTEGER NOT NULL CHECK(sequence >= 0),
    started_at TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (tenant_id,run_id,turn_id),
    UNIQUE (tenant_id,run_id,sequence),
    FOREIGN KEY (tenant_id,run_id) REFERENCES agent_runs(tenant_id,run_id)
        ON DELETE CASCADE
);
CREATE INDEX IF NOT EXISTS idx_local_tail_turns_time
    ON local_tail_turn_facts(tenant_id,started_at,run_id,sequence);
CREATE TABLE IF NOT EXISTS local_source_scan_attempts (
    tenant_id TEXT NOT NULL,
    source_kind TEXT NOT NULL,
    source_scope TEXT NOT NULL CHECK(length(source_scope)=64),
    source_locator_hash TEXT NOT NULL CHECK(length(source_locator_hash)=64),
    generation INTEGER NOT NULL CHECK(generation >= 1),
    started_at TEXT NOT NULL,
    finished_at TEXT,
    outcome_code TEXT,
    observed_size INTEGER CHECK(observed_size IS NULL OR observed_size >= 0),
    observed_mtime_ns INTEGER,
    accepted_revision TEXT,
    projection_complete INTEGER,
    source_line_complete INTEGER,
    PRIMARY KEY (tenant_id,source_kind,source_scope,source_locator_hash)
);
CREATE INDEX IF NOT EXISTS idx_local_recent_facts_tenant_time
    ON local_recent_event_facts(tenant_id,occurred_at,run_id,event_id);
CREATE TABLE IF NOT EXISTS local_recent_trace_evidence (
    trace_id TEXT PRIMARY KEY REFERENCES traces(trace_id) ON DELETE CASCADE,
    tenant_id TEXT NOT NULL,
    evidence_fingerprint TEXT NOT NULL CHECK(length(evidence_fingerprint)=64)
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_agent_events_trace
    ON agent_events(tenant_id, trace_id) WHERE trace_id IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS idx_agent_events_producer_sequence
    ON agent_events(tenant_id, run_id, producer_id, producer_sequence)
    WHERE producer_id<>'' AND producer_sequence IS NOT NULL;

CREATE TABLE IF NOT EXISTS verdict_schema_migrations (
    name TEXT PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evidence_revisions (
    tenant_id TEXT PRIMARY KEY,
    revision INTEGER NOT NULL CHECK(revision >= 0)
);

CREATE TABLE IF NOT EXISTS deterministic_analysis_runs (
    analysis_id TEXT PRIMARY KEY CHECK(length(analysis_id)=64),
    tenant_id TEXT NOT NULL CHECK(length(CAST(tenant_id AS BLOB)) BETWEEN 1 AND 256),
    scope_key TEXT NOT NULL CHECK(length(CAST(scope_key AS BLOB)) BETWEEN 1 AND 512),
    cutoff TEXT NOT NULL,
    completed_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('completed','error')),
    analyzer_version TEXT NOT NULL
        CHECK(length(CAST(analyzer_version AS BLOB)) BETWEEN 1 AND 128),
    input_fingerprint TEXT NOT NULL CHECK(length(input_fingerprint)=64),
    verified_revision INTEGER,
    payload_json TEXT NOT NULL
        CHECK(length(CAST(payload_json AS BLOB)) BETWEEN 2 AND 4194304),
    UNIQUE(tenant_id, scope_key, analyzer_version, input_fingerprint, status)
);
CREATE INDEX IF NOT EXISTS idx_analysis_runs_tenant_scope_latest
    ON deterministic_analysis_runs(tenant_id, scope_key, completed_at DESC, analysis_id DESC);

CREATE TABLE IF NOT EXISTS deterministic_analysis_current (
    tenant_id TEXT NOT NULL,
    scope_key TEXT NOT NULL,
    analyzer_version TEXT NOT NULL,
    analysis_id TEXT NOT NULL REFERENCES deterministic_analysis_runs(analysis_id) ON DELETE CASCADE,
    PRIMARY KEY (tenant_id, scope_key, analyzer_version)
);

CREATE TABLE IF NOT EXISTS notification_delivery_attempts (
    attempt_id TEXT PRIMARY KEY CHECK(length(attempt_id)=64),
    notification_id TEXT NOT NULL CHECK(length(notification_id)=64),
    tenant_id TEXT NOT NULL CHECK(length(CAST(tenant_id AS BLOB)) BETWEEN 1 AND 256),
    destination_fingerprint TEXT NOT NULL CHECK(length(destination_fingerprint)=64),
    attempted_at TEXT NOT NULL,
    outcome TEXT NOT NULL CHECK(outcome IN ('delivered','failed')),
    payload_json TEXT NOT NULL
        CHECK(length(CAST(payload_json AS BLOB)) BETWEEN 2 AND 4194304)
);
CREATE INDEX IF NOT EXISTS idx_notification_attempts_lookup
    ON notification_delivery_attempts(
        notification_id, destination_fingerprint, attempted_at DESC, attempt_id DESC
    );

CREATE TABLE IF NOT EXISTS notification_delivery_queue (
    intent_id TEXT PRIMARY KEY CHECK(length(intent_id)=64),
    tenant_id TEXT NOT NULL CHECK(length(CAST(tenant_id AS BLOB)) BETWEEN 1 AND 256),
    source_kind TEXT NOT NULL CHECK(source_kind IN ('analysis','monitor')),
    source_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN
        ('pending','unbound','failed','delivered','blocked','exhausted','superseded')),
    destination_fingerprint TEXT,
    attempt_count INTEGER NOT NULL DEFAULT 0 CHECK(attempt_count>=0),
    next_due_at TEXT,
    next_probe_at TEXT,
    last_error_code TEXT,
    superseded_by_id TEXT,
    payload_json TEXT NOT NULL CHECK(length(CAST(payload_json AS BLOB)) BETWEEN 2 AND 4194304)
);
CREATE INDEX IF NOT EXISTS idx_notification_queue_due
    ON notification_delivery_queue(tenant_id,status,next_due_at,intent_id);
CREATE INDEX IF NOT EXISTS idx_notification_queue_probe
    ON notification_delivery_queue(tenant_id,status,next_probe_at,intent_id);

CREATE TABLE IF NOT EXISTS monitor_policies (
    policy_id TEXT PRIMARY KEY CHECK(length(CAST(policy_id AS BLOB)) BETWEEN 1 AND 256),
    scope_key TEXT NOT NULL CHECK(length(CAST(scope_key AS BLOB)) BETWEEN 1 AND 512),
    state TEXT NOT NULL CHECK(state IN ('candidate','active','retired')),
    content_hash TEXT NOT NULL CHECK(length(content_hash)=64),
    payload_json TEXT NOT NULL CHECK(length(CAST(payload_json AS BLOB)) BETWEEN 2 AND 262144),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_monitor_policies_one_active
    ON monitor_policies(scope_key) WHERE state='active';

CREATE TABLE IF NOT EXISTS monitor_snapshots (
    snapshot_id TEXT PRIMARY KEY CHECK(length(snapshot_id)=64),
    policy_id TEXT NOT NULL REFERENCES monitor_policies(policy_id),
    cutoff TEXT NOT NULL,
    content_hash TEXT NOT NULL CHECK(length(content_hash)=64),
    payload_json TEXT NOT NULL CHECK(length(CAST(payload_json AS BLOB)) BETWEEN 2 AND 4194304),
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_monitor_snapshots_latest
    ON monitor_snapshots(policy_id, cutoff DESC, snapshot_id DESC);

CREATE TABLE IF NOT EXISTS judgments (
    judgment_id TEXT PRIMARY KEY,
    trace_id TEXT NOT NULL,
    rubric_name TEXT,
    rubric_version TEXT,
    created_at TEXT NOT NULL,
    judge_models_json TEXT,
    dimensions_json TEXT,
    position_swap_consistent INTEGER,
    evaluator_provider TEXT,
    evaluator_config_json TEXT,
    evaluator_fingerprint TEXT,
    expected_dimensions_json TEXT,
    status TEXT DEFAULT 'completed',
    error TEXT,
    local_recent_evidence_fingerprint TEXT,
    FOREIGN KEY (trace_id) REFERENCES traces(trace_id)
);
CREATE INDEX IF NOT EXISTS idx_judgments_trace ON judgments(trace_id);
CREATE INDEX IF NOT EXISTS idx_judgments_created ON judgments(created_at);

CREATE TABLE IF NOT EXISTS evaluator_health (
    health_id TEXT PRIMARY KEY,
    evaluated_at TEXT NOT NULL,
    evaluator_fingerprint TEXT NOT NULL,
    tenant_id TEXT,
    sentinel_set_name TEXT,
    sentinel_set_fingerprint TEXT NOT NULL,
    correct_examples INTEGER NOT NULL,
    total_examples INTEGER NOT NULL,
    example_agreement REAL,
    example_confidence_low REAL,
    example_confidence_high REAL,
    correct_labels INTEGER NOT NULL,
    total_labels INTEGER NOT NULL,
    label_agreement REAL,
    status TEXT NOT NULL,
    error_count INTEGER NOT NULL DEFAULT 0,
    method_version TEXT NOT NULL DEFAULT '2'
);
CREATE INDEX IF NOT EXISTS idx_evaluator_health_identity
    ON evaluator_health(evaluator_fingerprint, evaluated_at);

CREATE TABLE IF NOT EXISTS drift_runs (
    run_id TEXT PRIMARY KEY,
    analysis_time TEXT NOT NULL,
    completed_at TEXT NOT NULL,
    evaluator_fingerprint TEXT NOT NULL,
    signal_count INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_drift_runs_latest
    ON drift_runs(evaluator_fingerprint, analysis_time, completed_at, run_id);

CREATE TABLE IF NOT EXISTS drift_signals (
    signal_id TEXT PRIMARY KEY,
    detected_at TEXT NOT NULL,
    cluster_id TEXT,
    dimension TEXT,
    direction TEXT,
    evaluator_fingerprint TEXT,
    run_id TEXT,
    statistic_name TEXT,
    statistic_value REAL,
    p_value REAL,
    p_value_adjusted REAL,
    effect_size_cohens_d REAL,
    effect_size_cliffs_delta REAL DEFAULT 0.0,
    wasserstein_distance REAL DEFAULT 0.0,
    psi REAL DEFAULT 0.0,
    sample_size_current INTEGER,
    sample_size_baseline INTEGER,
    contributing_layers_json TEXT,
    example_trace_ids_json TEXT,
    recommended_action TEXT
);
-- Migrate older databases that lack the new effect-size columns
-- (SQLite ignores errors from duplicate-column ALTERs via separate execs)
CREATE INDEX IF NOT EXISTS idx_signals_detected ON drift_signals(detected_at);
CREATE INDEX IF NOT EXISTS idx_signals_cluster_dim ON drift_signals(cluster_id, dimension);
CREATE INDEX IF NOT EXISTS idx_signals_run ON drift_signals(run_id);

CREATE TABLE IF NOT EXISTS cluster_registries (
    version TEXT PRIMARY KEY,
    payload_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS cluster_identities (
    tenant_id TEXT NOT NULL CHECK(length(CAST(tenant_id AS BLOB)) BETWEEN 1 AND 128),
    cluster_id TEXT NOT NULL CHECK(length(CAST(cluster_id AS BLOB)) BETWEEN 1 AND 64),
    kind TEXT NOT NULL CHECK(kind IN ('explicit','semantic')),
    lifecycle TEXT NOT NULL CHECK(lifecycle IN ('provisional','active')),
    explicit_key TEXT CHECK(explicit_key IS NULL OR
        length(CAST(explicit_key AS BLOB)) BETWEEN 1 AND 64),
    display_name TEXT NOT NULL CHECK(length(CAST(display_name AS BLOB)) BETWEEN 1 AND 256),
    last_model_fingerprint TEXT,
    last_centroid_json TEXT CHECK(last_centroid_json IS NULL OR
        length(CAST(last_centroid_json AS BLOB)) <= 65536),
    last_version_id TEXT,
    created_at TEXT NOT NULL,
    created_by TEXT NOT NULL CHECK(length(CAST(created_by AS BLOB)) <= 256),
    updated_at TEXT NOT NULL,
    updated_by TEXT NOT NULL CHECK(length(CAST(updated_by AS BLOB)) <= 256),
    PRIMARY KEY (tenant_id, cluster_id),
    UNIQUE (tenant_id, cluster_id, kind),
    UNIQUE (tenant_id, explicit_key),
    CHECK ((kind='explicit' AND explicit_key IS NOT NULL) OR
           (kind='semantic' AND explicit_key IS NULL))
);

CREATE TABLE IF NOT EXISTS cluster_registry_versions (
    tenant_id TEXT NOT NULL CHECK(length(CAST(tenant_id AS BLOB)) BETWEEN 1 AND 128),
    version_id TEXT NOT NULL CHECK(length(CAST(version_id AS BLOB)) BETWEEN 1 AND 64),
    parent_version_id TEXT,
    strategy TEXT NOT NULL CHECK(strategy IN ('explicit','semantic','hybrid')),
    cutoff TEXT NOT NULL,
    lookback_days INTEGER NOT NULL CHECK(lookback_days > 0),
    fit_definition_json TEXT NOT NULL CHECK(length(CAST(fit_definition_json AS BLOB)) <= 65536),
    fit_definition_fingerprint TEXT NOT NULL,
    preview_report_json TEXT NOT NULL CHECK(length(CAST(preview_report_json AS BLOB)) <= 1048576),
    created_at TEXT NOT NULL,
    created_by TEXT NOT NULL CHECK(length(CAST(created_by AS BLOB)) <= 256),
    PRIMARY KEY (tenant_id, version_id),
    FOREIGN KEY (tenant_id, parent_version_id)
        REFERENCES cluster_registry_versions(tenant_id, version_id)
);

CREATE TABLE IF NOT EXISTS cluster_registry_clusters (
    tenant_id TEXT NOT NULL,
    version_id TEXT NOT NULL,
    cluster_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK(kind IN ('explicit','semantic')),
    centroid_json TEXT CHECK(centroid_json IS NULL OR length(CAST(centroid_json AS BLOB)) <= 65536),
    radius REAL,
    member_count INTEGER NOT NULL CHECK(member_count >= 0),
    outlier_count INTEGER NOT NULL CHECK(outlier_count >= 0),
    PRIMARY KEY (tenant_id, version_id, cluster_id),
    UNIQUE (tenant_id, version_id, cluster_id, kind),
    FOREIGN KEY (tenant_id, version_id)
        REFERENCES cluster_registry_versions(tenant_id, version_id),
    FOREIGN KEY (tenant_id, cluster_id, kind)
        REFERENCES cluster_identities(tenant_id, cluster_id, kind),
    CHECK ((kind='explicit' AND centroid_json IS NULL AND radius IS NULL) OR
           (kind='semantic' AND centroid_json IS NOT NULL AND radius BETWEEN 0 AND 2))
);

CREATE TABLE IF NOT EXISTS trace_cluster_assignments (
    tenant_id TEXT NOT NULL,
    version_id TEXT NOT NULL,
    trace_id TEXT NOT NULL CHECK(length(CAST(trace_id AS BLOB)) BETWEEN 1 AND 256),
    origin TEXT NOT NULL CHECK(origin IN ('fit','incremental')),
    status TEXT NOT NULL CHECK(status IN ('assigned','outlier','ineligible')),
    cluster_id TEXT,
    cluster_kind TEXT,
    reason TEXT,
    distance REAL,
    assigned_at TEXT NOT NULL,
    PRIMARY KEY (tenant_id, version_id, trace_id),
    UNIQUE (tenant_id, version_id, trace_id, cluster_id),
    FOREIGN KEY (tenant_id, version_id)
        REFERENCES cluster_registry_versions(tenant_id, version_id),
    FOREIGN KEY (tenant_id, version_id, cluster_id, cluster_kind)
        REFERENCES cluster_registry_clusters(tenant_id, version_id, cluster_id, kind),
    CHECK (
        (status='assigned' AND cluster_id IS NOT NULL AND
         cluster_kind IN ('explicit','semantic') AND reason IS NULL AND
         ((cluster_kind='explicit' AND distance IS NULL) OR
          (cluster_kind='semantic' AND distance IS NOT NULL AND distance BETWEEN 0 AND 2))) OR
        (status='outlier' AND cluster_id IS NULL AND cluster_kind IS NULL AND
         reason IN ('distance','explicit_key_not_in_version','semantic_fit_too_small') AND
         ((reason='distance' AND distance IS NOT NULL AND distance BETWEEN 0 AND 2) OR
          (reason<>'distance' AND distance IS NULL))) OR
        (status='ineligible' AND cluster_id IS NULL AND cluster_kind IS NULL AND
         distance IS NULL AND reason IN (
           'invalid_workload','unsafe_workload','missing_intent_key',
           'invalid_intent_key','unsafe_intent_key','content_not_captured',
           'raw_messages_oversize','malformed_messages','no_supported_user_text',
           'text_too_short','text_too_long','redaction_error'))
    )
);

CREATE TABLE IF NOT EXISTS active_cluster_registry (
    tenant_id TEXT PRIMARY KEY CHECK(length(CAST(tenant_id AS BLOB)) BETWEEN 1 AND 128),
    version_id TEXT,
    generation INTEGER NOT NULL DEFAULT 0 CHECK(generation >= 0),
    activated_at TEXT,
    activated_by TEXT,
    FOREIGN KEY (tenant_id, version_id)
        REFERENCES cluster_registry_versions(tenant_id, version_id)
);

CREATE TABLE IF NOT EXISTS cluster_registry_events (
    tenant_id TEXT NOT NULL CHECK(length(CAST(tenant_id AS BLOB)) BETWEEN 1 AND 128),
    event_id TEXT NOT NULL CHECK(length(CAST(event_id AS BLOB)) BETWEEN 1 AND 64),
    action TEXT NOT NULL CHECK(action IN (
        'validated','validation_failed','activated','rolled_back','renamed')),
    from_version_id TEXT,
    to_version_id TEXT,
    pointer_generation INTEGER CHECK(pointer_generation IS NULL OR pointer_generation >= 0),
    created_at TEXT NOT NULL,
    actor TEXT NOT NULL CHECK(length(CAST(actor AS BLOB)) <= 256),
    details_json TEXT NOT NULL CHECK(length(CAST(details_json AS BLOB)) <= 1048576),
    PRIMARY KEY (tenant_id, event_id),
    FOREIGN KEY (tenant_id, from_version_id)
        REFERENCES cluster_registry_versions(tenant_id, version_id),
    FOREIGN KEY (tenant_id, to_version_id)
        REFERENCES cluster_registry_versions(tenant_id, version_id)
);
CREATE INDEX IF NOT EXISTS idx_cluster_events_version
    ON cluster_registry_events(tenant_id, to_version_id, created_at, event_id);

CREATE TRIGGER IF NOT EXISTS immutable_cluster_versions_update
BEFORE UPDATE ON cluster_registry_versions BEGIN
    SELECT RAISE(ABORT, 'cluster registry version is immutable');
END;
CREATE TRIGGER IF NOT EXISTS immutable_cluster_versions_delete
BEFORE DELETE ON cluster_registry_versions BEGIN
    SELECT RAISE(ABORT, 'cluster registry version is immutable');
END;
CREATE TRIGGER IF NOT EXISTS immutable_registry_clusters_update
BEFORE UPDATE ON cluster_registry_clusters BEGIN
    SELECT RAISE(ABORT, 'cluster registry cluster is immutable');
END;
CREATE TRIGGER IF NOT EXISTS immutable_registry_clusters_delete
BEFORE DELETE ON cluster_registry_clusters BEGIN
    SELECT RAISE(ABORT, 'cluster registry cluster is immutable');
END;
CREATE TRIGGER IF NOT EXISTS immutable_cluster_assignments_update
BEFORE UPDATE ON trace_cluster_assignments BEGIN
    SELECT RAISE(ABORT, 'trace cluster assignment is immutable');
END;
CREATE TRIGGER IF NOT EXISTS immutable_cluster_assignments_delete
BEFORE DELETE ON trace_cluster_assignments BEGIN
    SELECT RAISE(ABORT, 'trace cluster assignment is immutable');
END;
CREATE TRIGGER IF NOT EXISTS immutable_cluster_events_update
BEFORE UPDATE ON cluster_registry_events BEGIN
    SELECT RAISE(ABORT, 'cluster registry event is immutable');
END;
CREATE TRIGGER IF NOT EXISTS immutable_cluster_events_delete
BEFORE DELETE ON cluster_registry_events BEGIN
    SELECT RAISE(ABORT, 'cluster registry event is immutable');
END;
CREATE TRIGGER IF NOT EXISTS guarded_cluster_identity_update
BEFORE UPDATE ON cluster_identities
WHEN NEW.tenant_id<>OLD.tenant_id OR NEW.cluster_id<>OLD.cluster_id OR
     NEW.kind<>OLD.kind OR NEW.explicit_key IS NOT OLD.explicit_key OR
     NEW.created_at<>OLD.created_at OR NEW.created_by<>OLD.created_by OR
     (OLD.lifecycle='active' AND NEW.lifecycle<>'active')
BEGIN
    SELECT RAISE(ABORT, 'cluster identity immutable field changed');
END;

CREATE TABLE IF NOT EXISTS spans (
    span_id TEXT PRIMARY KEY,
    name TEXT,
    trace_id TEXT,
    tenant_id TEXT,
    parent_name TEXT,
    started_at TEXT NOT NULL,
    ended_at TEXT,
    duration_ms REAL,
    attributes_json TEXT,
    error TEXT
);
CREATE INDEX IF NOT EXISTS idx_spans_trace ON spans(trace_id);
CREATE INDEX IF NOT EXISTS idx_spans_started ON spans(started_at);

"""


def _iso(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    # Normalize timezone-naive datetimes to UTC before serializing so every
    # stored timestamp carries the same UTC offset. Without this, equal instants
    # carrying different offsets string-sort inconsistently in ORDER BY clauses.
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat()


def _parse_iso(s: str | None) -> datetime | None:
    return datetime.fromisoformat(s) if s else None


def _analysis_row(row: sqlite3.Row) -> DeterministicAnalysisRun:
    return replace(
        analysis_run_from_json(row["payload_json"]),
        verified_revision=row["verified_revision"],
    )


def sqlite_path(path: str) -> Path:
    """Resolve the file used by SQLite storage, dashboard reads, and cycle locks."""
    if path.startswith("sqlite:///"):
        path = path[len("sqlite:///") :]
    elif "://" in path:
        raise ValueError(f"Expected a SQLite path or sqlite:/// URL, got {path!r}")
    if not path:
        raise ValueError("SQLite path cannot be empty")
    return Path(path) if path == ":memory:" else Path(path).expanduser().resolve()


class SQLiteStorage:
    """Durable single-file storage. Thread-safe via a single connection + lock."""

    def __init__(self, path: str, *, _read_only: bool = False) -> None:
        path = str(sqlite_path(path))
        if not _read_only:
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._judge_lock_path = (
            None if path == ":memory:" else str(Path(path).resolve()) + ".judge-lock"
        )
        self._lock = threading.RLock()
        if _read_only:
            path = Path(path).as_uri() + "?mode=ro" if Path(path).exists() else ":memory:"
        self._conn = sqlite3.connect(path, uri=_read_only, check_same_thread=False, isolation_level=None)
        # Set row_factory once on the shared connection rather than mutating it
        # per read call (shared-mutable-state smell). All reads expect sqlite3.Row.
        self._conn.row_factory = sqlite3.Row
        if _read_only:
            self._conn.execute("PRAGMA query_only=ON")
            return
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=NORMAL")
        # Enforce the judgments->traces foreign key. SQLite defaults FK
        # enforcement OFF per-connection, so without this the FK declared in
        # the schema is inert (orphan judgments could be inserted).
        self._conn.execute("PRAGMA foreign_keys=ON")
        with self._lock:
            # Migrate columns used by CREATE INDEX statements *before* running
            # the full idempotent schema. Otherwise an older table makes
            # executescript abort at the index and none of the later tables or
            # migrations are created.
            existing_tables = {
                row[0]
                for row in self._conn.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table'"
                ).fetchall()
            }
            if "traces" in existing_tables:
                trace_columns = {row[1] for row in self._conn.execute("PRAGMA table_info(traces)")}
                for column, ddl in (
                    ("cluster_id", "TEXT"),
                    ("parent_span_id", "TEXT"),
                    ("analysis_started_at_us", "INTEGER"),
                    ("analysis_started_at_state", "TEXT NOT NULL DEFAULT 'pending'"),
                    ("analysis_raw_messages_utf8_bytes", "INTEGER"),
                    ("analysis_raw_messages_state", "TEXT NOT NULL DEFAULT 'pending'"),
                    ("service_name", "TEXT NOT NULL DEFAULT ''"),
                    ("environment", "TEXT NOT NULL DEFAULT ''"),
                ):
                    if column not in trace_columns:
                        self._conn.execute(f"ALTER TABLE traces ADD COLUMN {column} {ddl}")
            if "spans" in existing_tables:
                span_columns = {row[1] for row in self._conn.execute("PRAGMA table_info(spans)")}
                if "parent_name" not in span_columns:
                    self._conn.execute("ALTER TABLE spans ADD COLUMN parent_name TEXT")
                if "tenant_id" not in span_columns:
                    self._conn.execute("ALTER TABLE spans ADD COLUMN tenant_id TEXT")
            if "drift_signals" in existing_tables:
                drift_columns = {
                    row[1] for row in self._conn.execute("PRAGMA table_info(drift_signals)")
                }
                if "run_id" not in drift_columns:
                    self._conn.execute("ALTER TABLE drift_signals ADD COLUMN run_id TEXT")
            self._conn.executescript(_SCHEMA)
            if "verified_revision" not in {
                row[1] for row in self._conn.execute(
                    "PRAGMA table_info(deterministic_analysis_runs)"
                )
            }:
                self._conn.execute(
                    "ALTER TABLE deterministic_analysis_runs ADD COLUMN verified_revision INTEGER"
                )
            # A terminal insert or successful recheck selects the current
            # attempt in the same atomic statement as its stored record.
            for operation, name in (
                ("INSERT", "insert"),
                ("UPDATE OF verified_revision", "verify"),
            ):
                self._conn.execute(
                    f"""CREATE TRIGGER IF NOT EXISTS verdict_analysis_{name}_current
                    AFTER {operation} ON deterministic_analysis_runs BEGIN
                      INSERT INTO deterministic_analysis_current
                        (tenant_id,scope_key,analyzer_version,analysis_id)
                      VALUES (NEW.tenant_id,NEW.scope_key,NEW.analyzer_version,NEW.analysis_id)
                      ON CONFLICT(tenant_id,scope_key,analyzer_version) DO UPDATE
                      SET analysis_id=excluded.analysis_id;
                    END"""  # nosec B608 -- operation and name are fixed above
                )
            # One revision per tenant advances with the evidence transaction,
            # including same-ID rewrites and retention deletes. Child changes
            # are written in the same transaction as the parent run UPSERT.
            for table in ("traces", "agent_runs"):
                for operation in ("INSERT", "UPDATE", "DELETE"):
                    row = "OLD" if operation == "DELETE" else "NEW"
                    tenant = (
                        f"COALESCE(NULLIF({row}.tenant_id,''),'__verdict_local__')"
                        if table == "traces" else f"{row}.tenant_id"
                    )
                    self._conn.execute(
                        f"""CREATE TRIGGER IF NOT EXISTS verdict_{table}_{operation.lower()}_revision
                        AFTER {operation} ON {table} BEGIN
                          INSERT INTO evidence_revisions(tenant_id,revision)
                          VALUES ({tenant},1)
                          ON CONFLICT(tenant_id) DO UPDATE
                          SET revision=evidence_revisions.revision+1;
                        END"""  # nosec B608 -- table, operation, and row are fixed above
                    )
                self._conn.execute(
                    f"""CREATE TRIGGER IF NOT EXISTS verdict_{table}_tenant_immutable
                    BEFORE UPDATE OF tenant_id ON {table}
                    WHEN OLD.tenant_id IS NOT NEW.tenant_id BEGIN
                      SELECT RAISE(ABORT, 'evidence tenant identity is immutable');
                    END"""  # nosec B608 -- table is fixed above
                )
            source_columns = {
                row[1] for row in self._conn.execute("PRAGMA table_info(import_sources)")
            }
            for column, ddl in (
                ("local_full_bytes", "INTEGER"),
                ("local_full_sha256", "TEXT"),
                ("local_prefix_bytes", "INTEGER"),
                ("local_prefix_sha256", "TEXT"),
                ("local_partial_line", "INTEGER"),
                ("local_source_turn_count", "INTEGER"),
                ("local_source_event_count", "INTEGER"),
                ("local_v1_turn_count", "INTEGER"),
                ("local_v1_event_count", "INTEGER"),
                ("local_projection_complete", "INTEGER"),
                ("local_min_turn_at", "TEXT"),
                ("local_max_turn_at", "TEXT"),
            ):
                if column not in source_columns:
                    self._conn.execute(f"ALTER TABLE import_sources ADD COLUMN {column} {ddl}")
            agent_turn_columns = {
                row[1] for row in self._conn.execute("PRAGMA table_info(agent_turns)")
            }
            for column, ddl in (
                ("input_tokens", "INTEGER CHECK(input_tokens IS NULL OR input_tokens >= 0)"),
                (
                    "cached_input_tokens",
                    "INTEGER CHECK(cached_input_tokens IS NULL OR cached_input_tokens >= 0)",
                ),
                (
                    "cache_write_input_tokens",
                    "INTEGER CHECK(cache_write_input_tokens IS NULL OR cache_write_input_tokens >= 0)",
                ),
                ("output_tokens", "INTEGER CHECK(output_tokens IS NULL OR output_tokens >= 0)"),
                (
                    "reasoning_output_tokens",
                    "INTEGER CHECK(reasoning_output_tokens IS NULL OR reasoning_output_tokens >= 0)",
                ),
                ("total_tokens", "INTEGER CHECK(total_tokens IS NULL OR total_tokens >= 0)"),
                (
                    "token_usage_basis",
                    "TEXT CHECK(token_usage_basis IS NULL OR token_usage_basis IN "
                    "('codex_turn_delta','claude_provider_response_sum'))",
                ),
                (
                    "request_truncated",
                    "INTEGER NOT NULL DEFAULT 0 CHECK(request_truncated IN (0,1))",
                ),
                (
                    "response_truncated",
                    "INTEGER NOT NULL DEFAULT 0 CHECK(response_truncated IN (0,1))",
                ),
                ("progress_redacted", "TEXT"),
                ("local_peak_input_tokens", "INTEGER CHECK(local_peak_input_tokens IS NULL OR "
                 "(typeof(local_peak_input_tokens) = 'integer' AND "
                 "local_peak_input_tokens BETWEEN 0 AND 9007199254740991))"),
            ):
                if column not in agent_turn_columns:
                    self._conn.execute(f"ALTER TABLE agent_turns ADD COLUMN {column} {ddl}")
            try:
                self._conn.execute("ALTER TABLE traces ADD COLUMN parent_span_id TEXT")
            except sqlite3.OperationalError:
                pass
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_traces_parent_span ON traces(parent_span_id)"
            )
            # Idempotent column-add for in-place migration of older DBs
            for col, ddl in [
                ("effect_size_cliffs_delta", "REAL DEFAULT 0.0"),
                ("wasserstein_distance", "REAL DEFAULT 0.0"),
                ("psi", "REAL DEFAULT 0.0"),
                ("evaluator_fingerprint", "TEXT"),
                ("run_id", "TEXT"),
            ]:
                try:
                    self._conn.execute(f"ALTER TABLE drift_signals ADD COLUMN {col} {ddl}")
                except sqlite3.OperationalError:
                    # Column already exists — fine
                    pass
            for col, ddl in [
                ("evaluator_provider", "TEXT"),
                ("evaluator_config_json", "TEXT"),
                ("evaluator_fingerprint", "TEXT"),
                ("expected_dimensions_json", "TEXT"),
                ("status", "TEXT DEFAULT 'completed'"),
                ("error", "TEXT"),
                ("local_recent_evidence_fingerprint", "TEXT"),
            ]:
                try:
                    self._conn.execute(f"ALTER TABLE judgments ADD COLUMN {col} {ddl}")
                except sqlite3.OperationalError:
                    pass
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if "evaluation_fingerprint" not in {
                    row[1] for row in self._conn.execute("PRAGMA table_info(traces)")
                }:
                    self._conn.execute("ALTER TABLE traces ADD COLUMN evaluation_fingerprint TEXT")
                last_trace_id = None
                while True:
                    after = "" if last_trace_id is None else "AND trace_id>? "
                    rows = self._conn.execute(
                        "SELECT trace_id,tenant_id,prompt_redacted,response_redacted,error,ended_at "
                        "FROM traces WHERE evaluation_fingerprint IS NULL " +
                        after + "ORDER BY trace_id LIMIT 256",
                        () if last_trace_id is None else (last_trace_id,),
                    ).fetchall()
                    if not rows:
                        break
                    self._conn.executemany(
                        "UPDATE traces SET evaluation_fingerprint=? WHERE trace_id=?",
                        [(trace_evaluation_fingerprint(Trace(
                            trace_id=row[0], tenant_id=row[1], prompt_redacted=row[2],
                            response_redacted=row[3], error=row[4], ended_at=_parse_iso(row[5]),
                        )), row[0]) for row in rows],
                    )
                    last_trace_id = rows[-1][0]
                self._conn.execute("DROP VIEW IF EXISTS current_judgments")
                self._conn.execute(
                    f"""CREATE VIEW current_judgments AS
                    SELECT j.*, 1 AS response_checked_v3 FROM judgments j
                    JOIN traces t ON t.trace_id=j.trace_id
                    WHERE j.local_recent_evidence_fingerprint=t.evaluation_fingerprint
                    AND CASE WHEN t.tags_json IS NULL THEN
                        (t.finish_reason IS NULL OR lower(trim(t.finish_reason)) IN ({TERMINAL_REASON_SQL}))
                    WHEN json_valid(t.tags_json) THEN
                        json_type(t.tags_json)='object' AND (
                            (t.finish_reason IS NULL
                             AND json_type(t.tags_json,'$."verdict.stream_completion"') IS NULL
                             AND json_type(t.tags_json,'$."verdict.response_tool_calls"') IS NULL)
                            OR (lower(trim(t.finish_reason)) IN ({TERMINAL_REASON_SQL})
                                AND (json_type(t.tags_json,'$."verdict.stream_completion"') IS NULL
                                     OR json_extract(t.tags_json,'$."verdict.stream_completion"')='complete'))
                        )
                    ELSE 0 END"""
                )
                self._conn.execute("""CREATE TRIGGER IF NOT EXISTS invalidate_trace_evaluation
                    AFTER UPDATE OF prompt_redacted,response_redacted,error,ended_at,tenant_id ON traces
                    WHEN NEW.evaluation_fingerprint IS OLD.evaluation_fingerprint AND (
                        NEW.prompt_redacted IS NOT OLD.prompt_redacted OR
                        NEW.response_redacted IS NOT OLD.response_redacted OR
                        NEW.error IS NOT OLD.error OR
                        (NEW.ended_at IS NULL) <> (OLD.ended_at IS NULL) OR
                        COALESCE(NULLIF(NEW.tenant_id,''),'__verdict_local__') <>
                        COALESCE(NULLIF(OLD.tenant_id,''),'__verdict_local__'))
                    BEGIN UPDATE traces SET evaluation_fingerprint=NULL
                        WHERE trace_id=NEW.trace_id; END""")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")
            for col, ddl in [
                ("tenant_id", "TEXT"),
                ("correct_examples", "INTEGER NOT NULL DEFAULT 0"),
                ("total_examples", "INTEGER NOT NULL DEFAULT 0"),
                ("example_agreement", "REAL"),
                ("example_confidence_low", "REAL"),
                ("example_confidence_high", "REAL"),
                ("label_agreement", "REAL"),
                ("method_version", "TEXT NOT NULL DEFAULT '1'"),
            ]:
                try:
                    self._conn.execute(f"ALTER TABLE evaluator_health ADD COLUMN {col} {ddl}")
                except sqlite3.OperationalError:
                    pass
            self._migrate_agent_run_bundles()

    def _migrate_agent_run_bundles(self) -> None:
        migration_name = "normalize_agent_evidence_v1"
        applied = {
            row["name"]
            for row in self._conn.execute(
                "SELECT name FROM verdict_schema_migrations WHERE name IN (?, ?)",
                (migration_name, LEGACY_AGENT_WRITER_MIGRATION),
            )
        }
        if applied == {migration_name, LEGACY_AGENT_WRITER_MIGRATION}:
            return
        orphaned_legacy_write = False
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            applied = {
                row["name"]
                for row in self._conn.execute(
                    "SELECT name FROM verdict_schema_migrations WHERE name IN (?, ?)",
                    (migration_name, LEGACY_AGENT_WRITER_MIGRATION),
                )
            }
            if migration_name not in applied:
                legacy_rows = self._conn.execute(
                    "SELECT payload_json, content_hash FROM agent_run_bundles "
                    "ORDER BY tenant_id, run_id"
                ).fetchall()
                for row in legacy_rows:
                    bundle = agent_run_bundle_from_json(row["payload_json"])
                    if bundle.content_hash != row["content_hash"]:
                        raise RuntimeError("stored agent run bundle content hash is inconsistent")
                    linked_ids = tuple(
                        event.trace_id for event in bundle.events if event.trace_id is not None
                    )
                    available_ids: set[str] = set()
                    if linked_ids:
                        placeholders = ",".join("?" for _ in linked_ids)
                        available_ids = {
                            result["trace_id"]
                            for result in self._conn.execute(
                                "SELECT trace_id FROM traces WHERE trace_id IN ("
                                + placeholders
                                + ")",  # nosec B608 -- placeholders only
                                linked_ids,
                            )
                        }
                    bundle = detach_missing_trace_links(bundle, available_ids)
                    self._write_normalized_bundle(bundle)
                self._conn.execute(
                    "INSERT INTO verdict_schema_migrations(name,applied_at) VALUES (?,?)",
                    (migration_name, _iso(datetime.now(timezone.utc))),
                )
            if LEGACY_AGENT_WRITER_MIGRATION not in applied:
                for operation in ("INSERT", "UPDATE"):
                    trigger = f"reject_legacy_agent_run_bundle_{operation.lower()}"
                    self._conn.execute(
                        f"""CREATE TRIGGER IF NOT EXISTS {trigger}
                        BEFORE {operation} ON agent_run_bundles
                        BEGIN
                            SELECT RAISE(ABORT, '{LEGACY_AGENT_WRITER_ERROR}');
                        END"""  # nosec B608 -- fixed names and compile-time message
                    )
                orphaned_legacy_write = (
                    self._conn.execute(
                        """SELECT 1 FROM agent_run_bundles b
                       LEFT JOIN agent_runs r
                         ON r.tenant_id=b.tenant_id AND r.run_id=b.run_id
                       WHERE r.run_id IS NULL LIMIT 1"""
                    ).fetchone()
                    is not None
                )
            if not orphaned_legacy_write:
                self._conn.execute(
                    "INSERT OR IGNORE INTO verdict_schema_migrations(name,applied_at) VALUES (?,?)",
                    (
                        LEGACY_AGENT_WRITER_MIGRATION,
                        _iso(datetime.now(timezone.utc)),
                    ),
                )
            self._conn.commit()
        except BaseException:
            self._conn.rollback()
            raise
        if orphaned_legacy_write:
            self._conn.close()
            raise RuntimeError(LEGACY_AGENT_WRITER_ERROR)

    def _write_normalized_bundle(
        self,
        bundle: AgentRunBundle | AgentCaptureBatch,
        text_compatibility: _LegacyLocalTextUpgrade | None = None,
        *,
        local_source: str | None = None,
        input_peaks: dict[str, int] | None = None,
        automatic_turn_ids: frozenset[str] = frozenset(),
    ) -> None:
        bundle = normalize_bundle_timestamps(bundle)
        tenant_id = bundle.run.tenant_id
        row = self._conn.execute(
            "SELECT * FROM import_sources WHERE tenant_id=? AND source_session_id=?",
            (tenant_id, bundle.session.source_session_id),
        ).fetchone()
        source = merge_source_session(
            source_session_from_row(dict(row)) if row is not None else None,
            bundle.session,
        )
        row = self._conn.execute(
            "SELECT * FROM agent_runs WHERE tenant_id=? AND run_id=?",
            (tenant_id, bundle.run.run_id),
        ).fetchone()
        run = merge_agent_run(
            agent_run_from_row(dict(row)) if row is not None else None,
            bundle.run,
        )
        turns = list(bundle.turns)
        if turns:
            placeholders = ",".join("?" for _ in turns)
            rows = self._conn.execute(
                f"SELECT * FROM agent_turns WHERE tenant_id=? AND run_id=? "
                f"AND turn_id IN ({placeholders})",  # nosec B608
                (tenant_id, bundle.run.run_id, *(turn.turn_id for turn in turns)),
            ).fetchall()
            current_turns = {row["turn_id"]: agent_turn_from_row(dict(row)) for row in rows}
            turns = [
                merge_agent_turn(
                    current_turns.get(turn.turn_id),
                    turn,
                    local_source=local_source,
                    clear_local_request=turn.turn_id in automatic_turn_ids,
                    legacy_preview=(
                        text_compatibility.turn_previews.get(turn.turn_id)
                        if text_compatibility is not None else None
                    ),
                )
                for turn in turns
            ]
        events = list(bundle.events)
        if events:
            placeholders = ",".join("?" for _ in events)
            rows = self._conn.execute(
                f"SELECT * FROM agent_events WHERE tenant_id=? AND run_id=? "
                f"AND event_id IN ({placeholders})",  # nosec B608
                (tenant_id, bundle.run.run_id, *(event.event_id for event in events)),
            ).fetchall()
            current_events = {row["event_id"]: agent_event_from_row(dict(row)) for row in rows}
            events = [
                merge_agent_event(current_events.get(event.event_id), event, local_source=local_source)
                for event in events
            ]
        now = _iso(datetime.now(timezone.utc))
        self._conn.execute(
            """INSERT INTO import_sources (
                tenant_id, source_session_id, source_kind, source_locator_hash,
                started_at, observed_at, ended_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(tenant_id, source_session_id) DO UPDATE SET
                source_kind=excluded.source_kind,
                source_locator_hash=excluded.source_locator_hash,
                started_at=excluded.started_at,
                observed_at=excluded.observed_at,
                ended_at=excluded.ended_at""",
            (
                source.tenant_id,
                source.source_session_id,
                source.source_kind,
                source.source_locator_hash,
                _iso(source.started_at),
                _iso(source.observed_at),
                _iso(source.ended_at),
            ),
        )
        self._conn.execute(
            """INSERT INTO agent_runs (
                tenant_id, run_id, source_session_id, started_at, ended_at,
                status, agent_name, agent_version, configuration_fingerprint,
                session_id, parent_run_id, service_name, environment, instance_id,
                updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(tenant_id, run_id) DO UPDATE SET
                source_session_id=excluded.source_session_id,
                started_at=excluded.started_at,
                ended_at=excluded.ended_at,
                status=excluded.status,
                agent_name=excluded.agent_name,
                agent_version=excluded.agent_version,
                configuration_fingerprint=excluded.configuration_fingerprint,
                session_id=excluded.session_id,
                parent_run_id=excluded.parent_run_id,
                service_name=excluded.service_name,
                environment=excluded.environment,
                instance_id=excluded.instance_id,
                updated_at=excluded.updated_at""",
            (
                run.tenant_id,
                run.run_id,
                run.source_session_id,
                _iso(run.started_at),
                _iso(run.ended_at),
                run.status.value,
                run.agent_name,
                run.agent_version,
                run.configuration_fingerprint,
                run.session_id,
                run.parent_run_id,
                run.service_name,
                run.environment,
                run.instance_id,
                now,
            ),
        )
        self._conn.executemany(
            """INSERT INTO agent_turns (
                tenant_id, turn_id, run_id, sequence, started_at, ended_at,
                status, user_request_redacted, final_response_redacted,
                request_state, response_state, input_tokens, cached_input_tokens,
                cache_write_input_tokens, output_tokens, reasoning_output_tokens,
                total_tokens, token_usage_basis, request_truncated, response_truncated,
                progress_redacted, local_peak_input_tokens
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(tenant_id, run_id, turn_id) DO UPDATE SET
                ended_at=excluded.ended_at,
                status=excluded.status,
                user_request_redacted=excluded.user_request_redacted,
                final_response_redacted=excluded.final_response_redacted,
                request_state=excluded.request_state,
                response_state=excluded.response_state,
                input_tokens=excluded.input_tokens,
                cached_input_tokens=excluded.cached_input_tokens,
                cache_write_input_tokens=excluded.cache_write_input_tokens,
                output_tokens=excluded.output_tokens,
                reasoning_output_tokens=excluded.reasoning_output_tokens,
                total_tokens=excluded.total_tokens,
                token_usage_basis=excluded.token_usage_basis,
                request_truncated=excluded.request_truncated,
                response_truncated=excluded.response_truncated,
                progress_redacted=excluded.progress_redacted,
                local_peak_input_tokens=CASE WHEN ? THEN excluded.local_peak_input_tokens
                       ELSE agent_turns.local_peak_input_tokens END""",
            [
                (
                    run.tenant_id,
                    turn.turn_id,
                    turn.run_id,
                    turn.sequence,
                    _iso(turn.started_at),
                    _iso(turn.ended_at),
                    turn.status.value,
                    turn.user_request_redacted,
                    turn.final_response_redacted,
                    turn.request_state.value,
                    turn.response_state.value,
                    turn.input_tokens,
                    turn.cached_input_tokens,
                    turn.cache_write_input_tokens,
                    turn.output_tokens,
                    turn.reasoning_output_tokens,
                    turn.total_tokens,
                    turn.token_usage_basis,
                    int(turn.request_truncated),
                    int(turn.response_truncated),
                    turn.progress_redacted,
                    snapshot_input_peak(input_peaks, incoming, turn),
                    input_peaks is not None or not same_turn_usage(
                        current_turns.get(turn.turn_id), turn,
                    ),
                )
                for incoming, turn in zip(bundle.turns, turns, strict=True)
            ],
        )
        turn_run_ids = {turn.turn_id: turn.run_id for turn in turns}
        self._conn.executemany(
            """INSERT INTO agent_events (
                tenant_id, event_id, run_id, turn_id, sequence, occurred_at,
                event_type, status, provenance, attributes_json,
                privacy_classification, omission_reason, trace_id,
                producer_id, producer_sequence, parent_event_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(tenant_id, run_id, event_id) DO UPDATE SET
                status=excluded.status,
                attributes_json=excluded.attributes_json,
                privacy_classification=excluded.privacy_classification,
                omission_reason=excluded.omission_reason,
                trace_id=excluded.trace_id,
                producer_id=excluded.producer_id,
                producer_sequence=excluded.producer_sequence,
                parent_event_id=excluded.parent_event_id""",
            [
                (
                    run.tenant_id,
                    event.event_id,
                    turn_run_ids[event.turn_id],
                    event.turn_id,
                    event.sequence,
                    _iso(event.occurred_at),
                    event.event_type.value,
                    event.status.value,
                    event.provenance,
                    json.dumps(
                        event.attributes,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                    ),
                    event.privacy_classification.value,
                    event.omission_reason,
                    event.trace_id,
                    event.producer_id,
                    event.producer_sequence,
                    event.parent_event_id,
                )
                for event in events
            ],
        )

    def _read_normalized_bundles(
        self,
        tenant_id: str,
        run_ids: tuple[str, ...],
    ) -> list[AgentRunBundle]:
        if not run_ids:
            return []
        placeholders = ",".join("?" for _ in run_ids)
        params = (tenant_id, *run_ids)
        run_rows = self._conn.execute(
            f"""SELECT r.*,
                       s.source_kind AS source_kind,
                       s.source_locator_hash AS source_locator_hash,
                       s.started_at AS source_started_at,
                       s.observed_at AS source_observed_at,
                       s.ended_at AS source_ended_at
                FROM agent_runs r
                JOIN import_sources s
                  ON s.tenant_id=r.tenant_id
                 AND s.source_session_id=r.source_session_id
                WHERE r.tenant_id=? AND r.run_id IN ({placeholders})""",
            params,
        ).fetchall()
        turn_rows = self._conn.execute(
            f"""SELECT * FROM agent_turns
                WHERE tenant_id=? AND run_id IN ({placeholders})
                ORDER BY run_id,sequence,turn_id""",
            params,
        ).fetchall()
        event_rows = self._conn.execute(
            f"""SELECT * FROM agent_events
                WHERE tenant_id=? AND run_id IN ({placeholders})
                ORDER BY run_id,turn_id,sequence,event_id""",
            params,
        ).fetchall()
        turns_by_run: dict[str, list[dict[str, object]]] = {}
        for row in turn_rows:
            turns_by_run.setdefault(row["run_id"], []).append(dict(row))
        events_by_run: dict[str, list[dict[str, object]]] = {}
        for row in event_rows:
            events_by_run.setdefault(row["run_id"], []).append(dict(row))
        by_id: dict[str, AgentRunBundle] = {}
        for row in run_rows:
            run = dict(row)
            source = {
                "tenant_id": row["tenant_id"],
                "source_session_id": row["source_session_id"],
                "source_kind": row["source_kind"],
                "source_locator_hash": row["source_locator_hash"],
                "started_at": row["source_started_at"],
                "observed_at": row["source_observed_at"],
                "ended_at": row["source_ended_at"],
            }
            run_id = row["run_id"]
            by_id[run_id] = bundle_from_normalized_rows(
                source,
                run,
                turns_by_run.get(run_id, ()),
                events_by_run.get(run_id, ()),
            )
        return [by_id[run_id] for run_id in run_ids if run_id in by_id]

    # -- Traces ------------------------------------------------------------

    def insert_trace(self, trace: Trace) -> None:
        sanitize_trace(trace)
        populate_trace_analysis_fields(trace)
        with self._lock:
            # SQLite UPSERT with an explicit column list. Mirrors the Postgres
            # adapter's ON CONFLICT DO UPDATE SET exactly so re-writes behave
            # identically across backends. The previous INSERT OR REPLACE did a
            # delete-then-reinsert, which WIPED any column not present on the
            # re-written row (notably cluster_id, assigned later by the intent
            # clusterer). COALESCE(excluded.cluster_id, traces.cluster_id) keeps
            # an already-assigned cluster_id when a later write carries NULL.
            written = self._conn.execute(
                """INSERT INTO traces (
                    trace_id, parent_span_id, started_at, ended_at, provider, operation,
                    request_model, response_model, input_tokens, output_tokens,
                    temperature, max_tokens, finish_reason, error, latency_ms,
                    prompt_redacted, response_redacted, raw_messages_json,
                    tenant_id, session_id, user_id_hash, cluster_id,
                    tags_json, cost_usd, evaluation_fingerprint, analysis_started_at_us,
                    analysis_started_at_state, analysis_raw_messages_utf8_bytes,
                    analysis_raw_messages_state, service_name, environment
                ) VALUES (
                    :trace_id, :parent_span_id, :started_at, :ended_at, :provider, :operation,
                    :request_model, :response_model, :input_tokens, :output_tokens,
                    :temperature, :max_tokens, :finish_reason, :error, :latency_ms,
                    :prompt_redacted, :response_redacted, :raw_messages_json,
                    :tenant_id, :session_id, :user_id_hash, :cluster_id,
                    :tags_json, :cost_usd, :evaluation_fingerprint, :analysis_started_at_us,
                    :analysis_started_at_state, :analysis_raw_messages_utf8_bytes,
                    :analysis_raw_messages_state, :service_name, :environment
                ) ON CONFLICT(trace_id) DO UPDATE SET
                    ended_at          = excluded.ended_at,
                    response_model    = excluded.response_model,
                    input_tokens      = excluded.input_tokens,
                    output_tokens     = excluded.output_tokens,
                    finish_reason     = excluded.finish_reason,
                    tags_json = CASE
                        WHEN :response_markers='{}' THEN traces.tags_json
                        WHEN traces.tags_json IS NULL THEN :response_markers
                        WHEN json_valid(traces.tags_json) THEN CASE
                            WHEN json_type(traces.tags_json)='object'
                            THEN json_patch(traces.tags_json, :response_markers)
                            ELSE traces.tags_json END
                        ELSE traces.tags_json END,
                    error             = excluded.error,
                    latency_ms        = excluded.latency_ms,
                    prompt_redacted   = excluded.prompt_redacted,
                    response_redacted = excluded.response_redacted,
                    parent_span_id    = COALESCE(
                        excluded.parent_span_id, traces.parent_span_id
                    ),
                    cluster_id        = COALESCE(excluded.cluster_id, traces.cluster_id),
                    cost_usd          = excluded.cost_usd,
                    evaluation_fingerprint = excluded.evaluation_fingerprint
                WHERE COALESCE(NULLIF(traces.tenant_id,''),'__verdict_local__') =
                      COALESCE(NULLIF(excluded.tenant_id,''),'__verdict_local__')""",
                {
                    "trace_id": trace.trace_id,
                    "evaluation_fingerprint": trace_evaluation_fingerprint(trace),
                    "parent_span_id": trace.parent_span_id,
                    "started_at": _iso(trace.started_at),
                    "ended_at": _iso(trace.ended_at),
                    "provider": trace.provider,
                    "operation": trace.operation.value,
                    "request_model": trace.request_model,
                    "response_model": trace.response_model,
                    "input_tokens": trace.input_tokens,
                    "output_tokens": trace.output_tokens,
                    "temperature": trace.temperature,
                    "max_tokens": trace.max_tokens,
                    "finish_reason": trace.finish_reason,
                    "error": trace.error,
                    "latency_ms": trace.latency_ms,
                    "prompt_redacted": trace.prompt_redacted,
                    "response_redacted": trace.response_redacted,
                    "raw_messages_json": json.dumps(trace.raw_messages)
                    if trace.raw_messages
                    else None,
                    "tenant_id": trace.tenant_id,
                    "session_id": trace.session_id,
                    "user_id_hash": trace.user_id_hash,
                    "cluster_id": trace.cluster_id,
                    "tags_json": json.dumps(trace.tags),
                    "response_markers": json.dumps(response_marker_updates(trace.tags)),
                    "cost_usd": trace.cost_usd,
                    "analysis_started_at_us": trace.analysis_started_at_us,
                    "analysis_started_at_state": trace.analysis_started_at_state,
                    "analysis_raw_messages_utf8_bytes": (trace.analysis_raw_messages_utf8_bytes),
                    "analysis_raw_messages_state": trace.analysis_raw_messages_state,
                    "service_name": trace.service_name,
                    "environment": trace.environment,
                },
            )
            if written.rowcount != 1:
                raise ValueError("trace identity belongs to another tenant")

    def _row_to_trace(self, row: sqlite3.Row) -> Trace:
        return Trace(
            trace_id=row["trace_id"],
            parent_span_id=row["parent_span_id"],
            started_at=_parse_iso(row["started_at"]) or datetime.now(timezone.utc),
            ended_at=_parse_iso(row["ended_at"]),
            provider=row["provider"] or "",
            operation=Operation(row["operation"] or "chat"),
            request_model=row["request_model"] or "",
            response_model=row["response_model"] or "",
            input_tokens=row["input_tokens"],
            output_tokens=row["output_tokens"],
            temperature=row["temperature"],
            max_tokens=row["max_tokens"],
            finish_reason=row["finish_reason"],
            error=row["error"],
            latency_ms=row["latency_ms"],
            prompt_redacted=row["prompt_redacted"],
            response_redacted=row["response_redacted"],
            raw_messages=json.loads(row["raw_messages_json"]) if row["raw_messages_json"] else None,
            tenant_id=row["tenant_id"],
            session_id=row["session_id"],
            user_id_hash=row["user_id_hash"],
            cluster_id=row["cluster_id"],
            tags=json.loads(row["tags_json"]) if row["tags_json"] else {},
            cost_usd=row["cost_usd"],
            analysis_started_at_us=row["analysis_started_at_us"],
            analysis_started_at_state=row["analysis_started_at_state"],
            analysis_raw_messages_utf8_bytes=row["analysis_raw_messages_utf8_bytes"],
            analysis_raw_messages_state=row["analysis_raw_messages_state"],
            service_name=row["service_name"],
            environment=row["environment"],
        )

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
        """One bounded root query for fair ordering; keys are hashed locators."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT source_locator_hash,started_at FROM local_source_scan_attempts "
                "WHERE tenant_id=? AND source_kind=? AND source_scope=?",
                (tenant_id, source_kind, source_scope),
            ).fetchall()
        return {row["source_locator_hash"]: row["started_at"] for row in rows}

    def local_scan_attempt_summary(self, tenant_id: str) -> list[tuple[str | None, int, str]]:
        """Return grouped latest per-file outcomes without paths or locator hashes."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT outcome_code,COUNT(*) AS n,MAX(started_at) AS latest "
                "FROM local_source_scan_attempts WHERE tenant_id=? GROUP BY outcome_code",
                (tenant_id,),
            ).fetchall()
        return [(row["outcome_code"], int(row["n"]), row["latest"]) for row in rows]

    def claim_local_scan_attempt(
        self, tenant_id: str, source_kind: str, source_scope: str,
        locator_hash: str, started_at: str, observed_size: int,
        observed_mtime_ns: int,
    ) -> int:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "INSERT INTO local_source_scan_attempts "
                    "(tenant_id,source_kind,source_scope,source_locator_hash,generation,"
                    "started_at,observed_size,observed_mtime_ns) "
                    "VALUES (?,?,?,?,1,?,?,?) ON CONFLICT "
                    "(tenant_id,source_kind,source_scope,source_locator_hash) "
                    "DO UPDATE SET generation=generation+1,started_at=excluded.started_at,"
                    "finished_at=NULL,outcome_code=NULL,"
                    "observed_size=excluded.observed_size,"
                    "observed_mtime_ns=excluded.observed_mtime_ns,"
                    "accepted_revision=NULL,projection_complete=NULL,source_line_complete=NULL",
                    (tenant_id, source_kind, source_scope, locator_hash, started_at,
                     observed_size, observed_mtime_ns),
                )
                row = self._conn.execute(
                    "SELECT generation FROM local_source_scan_attempts WHERE "
                    "tenant_id=? AND source_kind=? AND source_scope=? AND source_locator_hash=?",
                    (tenant_id, source_kind, source_scope, locator_hash),
                ).fetchone()
                self._conn.execute("COMMIT")
                return int(row["generation"])
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def finish_local_scan_attempt(
        self, tenant_id: str, source_kind: str, source_scope: str,
        locator_hash: str, generation: int, finished_at: str,
        outcome_code: str, accepted_revision: str | None,
        projection_complete: bool, source_line_complete: bool,
    ) -> bool:
        with self._lock:
            updated = self._conn.execute(
                "UPDATE local_source_scan_attempts SET finished_at=?,outcome_code=?,"
                "accepted_revision=?,projection_complete=?,source_line_complete=? "
                "WHERE tenant_id=? AND source_kind=? AND source_scope=? "
                "AND source_locator_hash=? AND generation=?",
                (finished_at, outcome_code, accepted_revision,
                 int(projection_complete), int(source_line_complete),
                 tenant_id, source_kind, source_scope, locator_hash, generation),
            )
        return updated.rowcount == 1

    def _replace_local_agent_capture(
        self,
        bundle: AgentRunBundle,
        traces: tuple[Trace, ...],
        legacy_text_upgrade: _LegacyLocalTextUpgrade | None,
        *,
        source_revision: LocalSourceRevision | None = None,
        source_path: Path | None = None,
        recent_window_json: str | None = None,
        recent_facts: tuple[LocalRecentFact, ...] = (),
        historical_facts: tuple[LocalRecentFact, ...] = (),
        full_projection: LocalFullProjection | None = None,
        recent_traces: tuple[Trace, ...] = (),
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
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                local_source = None
                if local_revision is not None:
                    if local_path is None or not isinstance(capture, AgentRunBundle):
                        raise ValueError("local source path is required")
                    source_row = self._conn.execute(
                        "SELECT * FROM import_sources WHERE tenant_id=? AND source_session_id=?",
                        (capture.run.tenant_id, capture.session.source_session_id),
                    ).fetchone()
                    prior = revision_from_row(source_row)
                    rewritten, verified_prefix = verify_source_revision(
                        local_path, local_revision, prior,
                    )
                    retained = self._conn.execute(
                        "SELECT event_id FROM local_recent_event_facts "
                        "WHERE tenant_id=? AND run_id=?",
                        (capture.run.tenant_id, capture.run.run_id),
                    ).fetchall()
                    require_all_retained_facts(
                        {row["event_id"] for row in retained},
                        recent_facts, historical_facts,
                    )
                    local_source = verified_merge_source(
                        capture.session.source_kind, local_revision, prior,
                        rewritten=rewritten, existing=source_row is not None,
                    )
                    if source_row is not None and (
                        prior is None or rewritten or capture.session.source_kind == "claude-code"
                    ):
                        previous = self._read_normalized_bundles(
                            capture.run.tenant_id, (capture.run.run_id,),
                        )
                        verify_retained_local_evidence(
                            previous[0] if previous else None, capture,
                            verified_prefix=verified_prefix,
                            require_recorded_content=rewritten, local_source=local_source,
                            legacy_turn_previews=(
                                text_compatibility.turn_previews
                                if text_compatibility is not None else None
                            ),
                            automatic_turn_ids=frozenset(automatic_turn_ids),
                        )
                    self._conn.execute(
                        "DELETE FROM agent_events WHERE tenant_id=? AND run_id=? "
                        "AND provenance='verdict:partial_source_line'",
                        (capture.run.tenant_id, capture.run.run_id),
                    )
                    current_limits = {
                        event.event_id for event in capture.events
                        if event.provenance == "verdict:capture_limit"
                    }
                    prior_limits = self._conn.execute(
                        "SELECT event_id FROM agent_events WHERE tenant_id=? AND run_id=? "
                        "AND provenance='verdict:capture_limit'",
                        (capture.run.tenant_id, capture.run.run_id),
                    ).fetchall()
                    for prior_limit in prior_limits:
                        if prior_limit["event_id"] not in current_limits:
                            self._conn.execute(
                                "DELETE FROM agent_events WHERE tenant_id=? AND run_id=? "
                                "AND event_id=?",
                                (capture.run.tenant_id, capture.run.run_id,
                                 prior_limit["event_id"]),
                            )
                if automatic_ids:
                    prior_links = self._conn.execute(
                        "SELECT turn_id,trace_id FROM agent_events "
                        "WHERE tenant_id=? AND run_id=? AND trace_id IS NOT NULL "
                        "UNION ALL SELECT turn_id,trace_id FROM local_recent_event_facts "
                        "WHERE tenant_id=? AND run_id=? AND trace_id IS NOT NULL",
                        (capture.run.tenant_id, capture.run.run_id,
                         capture.run.tenant_id, capture.run.run_id),
                    ).fetchall()
                    projected_trace_ids = {trace.trace_id for trace in capture_traces}
                    if any(
                        row["turn_id"] in automatic_ids
                        and row["trace_id"] not in projected_trace_ids
                        for row in prior_links
                    ):
                        raise ValueError("local_source_reprojection_required")
                prepared_traces = []
                message_updates: set[str] = set()
                for trace in capture_traces:
                    row = self._conn.execute(
                        "SELECT * FROM traces WHERE trace_id=?", (trace.trace_id,)
                    ).fetchone()
                    current = self._row_to_trace(row) if row else None
                    if (current is not None and current.prompt_redacted is not None
                            and trace.trace_id in automatic_trace_ids):
                        assignment = self._conn.execute(
                            "SELECT 1 FROM trace_cluster_assignments "
                            "WHERE tenant_id=? AND trace_id=? LIMIT 1",
                            (capture.run.tenant_id, trace.trace_id),
                        ).fetchone()
                        if current.cluster_id is not None or assignment is not None:
                            raise ValueError("local_source_registry_conflict")
                    prepared = merge_capture_trace(
                        current,
                        trace,
                        local_source=local_source,
                        clear_local_request=trace.trace_id in automatic_trace_ids,
                        legacy_preview=(
                            text_compatibility.trace_previews.get(trace.trace_id)
                            if text_compatibility is not None else None
                        ),
                    )
                    prepared_traces.append(prepared)
                    if current is not None and current.raw_messages != prepared.raw_messages:
                        message_updates.add(prepared.trace_id)
                for trace in prepared_traces:
                    self.insert_trace(trace)
                    if trace.trace_id in message_updates:
                        self._conn.execute(
                            """UPDATE traces SET
                               raw_messages_json=?,
                               analysis_raw_messages_utf8_bytes=?,
                               analysis_raw_messages_state=?
                               WHERE trace_id=?""",
                            (
                                json.dumps(trace.raw_messages),
                                trace.analysis_raw_messages_utf8_bytes,
                                trace.analysis_raw_messages_state,
                                trace.trace_id,
                            ),
                        )
                recent_trace_ids = {
                    fact.event.trace_id for fact in all_recent_facts
                    if fact.event.trace_id is not None
                }
                for trace in prepared_traces:
                    if trace.trace_id in recent_trace_ids | automatic_trace_ids:
                        self._conn.execute(
                            "INSERT INTO local_recent_trace_evidence "
                            "(trace_id,tenant_id,evidence_fingerprint) VALUES (?,?,?) "
                            "ON CONFLICT(trace_id) DO UPDATE SET "
                            "evidence_fingerprint=excluded.evidence_fingerprint",
                            (trace.trace_id, capture.run.tenant_id,
                             trace_evidence_fingerprint(trace)),
                        )
                linked_ids = tuple(sorted(linked_trace_ids))
                if linked_ids:
                    placeholders = ",".join("?" for _ in linked_ids)
                    rows = self._conn.execute(
                        f"SELECT trace_id,tenant_id FROM traces WHERE trace_id IN ({placeholders})",
                        linked_ids,
                    ).fetchall()
                    tenants = {row["trace_id"]: row["tenant_id"] for row in rows}
                    require_same_tenant_linked_traces(capture.run.tenant_id, linked_ids, tenants)
                self._write_normalized_bundle(
                    capture, text_compatibility,
                    input_peaks=input_peaks if local_revision is not None else None,
                    local_source=local_source,
                    automatic_turn_ids=frozenset(automatic_turn_ids),
                )
                if local_revision is not None:
                    self._conn.execute(
                        "DELETE FROM local_tail_turn_facts WHERE tenant_id=? AND run_id=?",
                        (capture.run.tenant_id, capture.run.run_id),
                    )
                    if full_projection is not None:
                        self._conn.executemany(
                            "INSERT INTO local_tail_turn_facts "
                            "(tenant_id,run_id,turn_id,sequence,started_at,payload_json) "
                            "VALUES (?,?,?,?,?,?)",
                            [(capture.run.tenant_id, capture.run.run_id, turn.turn_id,
                              turn.sequence, _iso(turn.started_at), tail_turn_json(turn))
                             for turn in full_projection.tail_turns],
                        )
                    for fact in all_recent_facts:
                        prior_fact = self._conn.execute(
                            "SELECT * FROM local_recent_event_facts WHERE tenant_id=? "
                            "AND run_id=? AND event_id=?",
                            (capture.run.tenant_id, capture.run.run_id, fact.event.event_id),
                        ).fetchone()
                        if prior_fact is not None and (
                            prior_fact["source_ordinal"] != fact.source_ordinal
                            or prior_fact["turn_sequence"] != fact.turn_sequence
                        ):
                            raise ValueError("local recent fact source identity changed")
                        old_event = (
                            agent_event_from_row(dict(prior_fact)) if prior_fact is not None
                            else None
                        )
                        event = merge_agent_event(old_event, fact.event, local_source=local_source)
                        first_seen = (
                            prior_fact["first_seen_revision"] if prior_fact is not None
                            else local_revision.full_sha256
                        )
                        self._conn.execute(
                            "INSERT INTO local_recent_event_facts "
                            "(tenant_id,run_id,event_id,turn_id,source_ordinal,turn_sequence,"
                            "sequence,occurred_at,event_type,status,provenance,attributes_json,"
                            "privacy_classification,omission_reason,trace_id,first_seen_revision) "
                            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
                            "ON CONFLICT(tenant_id,run_id,event_id) DO UPDATE SET "
                            "status=excluded.status,attributes_json=excluded.attributes_json,"
                            "privacy_classification=excluded.privacy_classification,"
                            "omission_reason=excluded.omission_reason,trace_id=excluded.trace_id",
                            (capture.run.tenant_id, capture.run.run_id, event.event_id,
                             event.turn_id, fact.source_ordinal, fact.turn_sequence,
                             event.sequence, _iso(event.occurred_at), event.event_type.value,
                             event.status.value, event.provenance,
                             json.dumps(event.attributes, ensure_ascii=False),
                             event.privacy_classification.value, event.omission_reason,
                             event.trace_id, first_seen),
                        )
                    self._conn.execute(
                        "UPDATE import_sources SET local_full_bytes=?,local_full_sha256=?,"
                        "local_prefix_bytes=?,local_prefix_sha256=?,local_partial_line=?,"
                        "local_source_turn_count=?,local_source_event_count=?,"
                        "local_v1_turn_count=?,local_v1_event_count=?,"
                        "local_projection_complete=?,"
                        "local_min_turn_at=?,local_max_turn_at=? "
                        "WHERE tenant_id=? AND source_session_id=?",
                        (local_revision.full_bytes, local_revision.full_sha256,
                         local_revision.complete_prefix_bytes,
                         local_revision.complete_prefix_sha256,
                         int(local_revision.partial_final_line),
                         local_revision.source_turn_count, local_revision.source_event_count,
                         local_revision.v1_turn_count, local_revision.v1_event_count,
                         int(full_projection is not None),
                         local_revision.min_turn_at, local_revision.max_turn_at,
                         capture.run.tenant_id,
                         capture.session.source_session_id),
                    )
                    if window is not None:
                        old_window = self._conn.execute(
                            "SELECT sample_json FROM local_recent_events "
                            "WHERE tenant_id=? AND run_id=?",
                            (capture.run.tenant_id, capture.run.run_id),
                        ).fetchone()
                        if not (old_window is not None and same_recent_window(
                            json.loads(old_window["sample_json"]), window,
                        )):
                            self._conn.execute(
                            "INSERT INTO local_recent_events "
                            "(tenant_id,run_id,source_prefix_bytes,source_prefix_sha256,"
                            "captured_at,sample_json) VALUES (?,?,?,?,?,?) "
                            "ON CONFLICT(tenant_id,run_id) DO UPDATE SET "
                            "source_prefix_bytes=excluded.source_prefix_bytes,"
                            "source_prefix_sha256=excluded.source_prefix_sha256,"
                            "captured_at=excluded.captured_at,sample_json=excluded.sample_json",
                            (capture.run.tenant_id, capture.run.run_id,
                             local_revision.full_bytes, local_revision.full_sha256,
                             window["capturedAt"], recent_window_json),
                            )
                    else:
                        old_window = self._conn.execute(
                            "SELECT sample_json FROM local_recent_events "
                            "WHERE tenant_id=? AND run_id=?",
                            (capture.run.tenant_id, capture.run.run_id),
                        ).fetchone()
                        if (old_window is not None and
                                json.loads(old_window["sample_json"]).get("schema")
                                == "local-recent-window-v2"):
                            self._conn.execute(
                                "DELETE FROM local_recent_events WHERE tenant_id=? AND run_id=?",
                                (capture.run.tenant_id, capture.run.run_id),
                            )
                self._conn.commit()
            except sqlite3.IntegrityError as exc:
                self._conn.rollback()
                raise ValueError("agent capture conflicts with existing evidence") from exc
            except BaseException:
                self._conn.rollback()
                raise

    def replace_agent_run_bundle(self, bundle: AgentRunBundle) -> None:
        self.replace_agent_capture(bundle)

    def save_recent_local_events(
        self, tenant_id: str, run_id: str, sample_json: str,
        source_prefix_bytes: int, source_prefix_sha256: str,
        prefix_digest: Callable[[int], str],
    ) -> bool:
        """Preserve the legacy inspection writer without replacing atomic V2 windows."""
        if (not 0 <= source_prefix_bytes <= 2**63 - 1
                or len(source_prefix_sha256) != 64
                or len(sample_json.encode("utf-8")) > 1048576):
            raise ValueError("recent_sample_limit")
        candidate = json.loads(sample_json)
        if not isinstance(candidate, dict) or candidate.get("schema") != "local-recent-events-v1":
            raise ValueError("recent_sample_superseded")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if prefix_digest(source_prefix_bytes) != source_prefix_sha256:
                    raise ValueError("recent_sample_source_changed")
                prior = self._conn.execute(
                    "SELECT source_prefix_bytes,source_prefix_sha256,sample_json "
                    "FROM local_recent_events WHERE tenant_id=? AND run_id=?",
                    (tenant_id, run_id),
                ).fetchone()
                if prior is not None:
                    if json.loads(prior["sample_json"]).get("schema") == "local-recent-window-v2":
                        raise ValueError("recent_sample_superseded")
                    old_bytes = prior["source_prefix_bytes"]
                    if (source_prefix_bytes < old_bytes
                            or prefix_digest(old_bytes) != prior["source_prefix_sha256"]
                            or (source_prefix_bytes == old_bytes
                                and source_prefix_sha256 != prior["source_prefix_sha256"])):
                        raise ValueError("recent_sample_source_conflict")
                    if source_prefix_bytes == old_bytes:
                        self._conn.commit()
                        return False
                self._conn.execute(
                    "INSERT INTO local_recent_events "
                    "(tenant_id,run_id,source_prefix_bytes,source_prefix_sha256,captured_at,sample_json) "
                    "VALUES (?,?,?,?,?,?) ON CONFLICT(tenant_id,run_id) DO UPDATE SET "
                    "source_prefix_bytes=excluded.source_prefix_bytes,"
                    "source_prefix_sha256=excluded.source_prefix_sha256,"
                    "captured_at=excluded.captured_at,sample_json=excluded.sample_json",
                    (tenant_id, run_id, source_prefix_bytes, source_prefix_sha256,
                     json.loads(sample_json)["capturedAt"], sample_json),
                )
                self._conn.commit()
                return True
            except BaseException:
                self._conn.rollback()
                raise

    def get_recent_local_events(self, tenant_id: str, run_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT sample_json FROM local_recent_events WHERE tenant_id=? AND run_id=?",
                (tenant_id, run_id),
            ).fetchone()
        return json.loads(row["sample_json"]) if row is not None else None

    def list_local_recent_fact_positions(
        self, tenant_id: str, run_id: str,
    ) -> tuple[tuple[int, int, int, str], ...]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT source_ordinal,turn_sequence,sequence,event_id "
                "FROM local_recent_event_facts WHERE tenant_id=? AND run_id=? "
                "ORDER BY source_ordinal", (tenant_id, run_id),
            ).fetchall()
        return tuple((row[0], row[1], row[2], row[3]) for row in rows)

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
        cursor_clause = "AND (t.started_at,t.run_id,t.turn_id) < (?,?,?)" if before else ""
        params = [evaluator_fingerprint, tenant_id]
        if before:
            params.extend([before[0].isoformat(), before[1], before[2]])
        params.append(limit + 1)
        with self._lock:
            if mode:
                self._conn.execute("BEGIN")
            try:
                rows = self._conn.execute(
                "SELECT t.*, j.evidence_fingerprint AS judgment_evidence,"
                "j.status AS judgment_status,j.result_json AS judgment_json FROM agent_turns t "
                "JOIN agent_runs r ON r.tenant_id=t.tenant_id AND r.run_id=t.run_id "
                "JOIN import_sources s ON s.tenant_id=r.tenant_id "
                "AND s.source_session_id=r.source_session_id "
                "LEFT JOIN agent_turn_judgments j ON j.tenant_id=t.tenant_id "
                "AND j.run_id=t.run_id AND j.turn_id=t.turn_id "
                "AND j.evaluator_fingerprint=? WHERE t.tenant_id=? "
                "AND (" + _EVALUABLE_LOCAL_TURN + ") "
                + cursor_clause + " ORDER BY t.started_at DESC,t.run_id DESC,t.turn_id DESC LIMIT ?",
                params,
                ).fetchall()
                counts_by_turn = read_turn_evidence_batch(
                    self._conn.cursor(), mode, postgres=False, tenant_id=tenant_id,
                    turn_keys=[(row["run_id"], row["turn_id"]) for row in rows[:limit]],
                )
                items = []
                for row in rows[:limit]:
                    turn = agent_turn_from_row(dict(row))
                    counts = counts_by_turn[(turn.run_id, turn.turn_id)] if mode else None
                    current = (row["judgment_evidence"] == turn_evidence_fingerprint(turn, counts)
                               and turn_evidence_reason(turn) is None
                               and (counts is None or counts.unavailable_reason is None))
                    trusted = trusted_turn_judgment(
                        row["judgment_json"] if current else None,
                        tenant_id=tenant_id, run_id=turn.run_id, turn_id=turn.turn_id,
                        evaluator_fingerprint=evaluator_fingerprint,
                        evidence_fingerprint=row["judgment_evidence"], status=row["judgment_status"],
                    )
                    if trusted is not None and turn_evidence_mode(trusted.evaluator_config) != mode:
                        trusted = None
                    item = (turn, trusted.status if trusted else None)
                    items.append((*item, counts) if mode else item)
            finally:
                if mode:
                    self._conn.rollback()
        return items, len(rows) > limit

    def save_agent_turn_judgment_if_current(self, judgment: AgentTurnJudgment) -> str:
        judgment, payload = sanitized_turn_judgment(judgment)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT t.* FROM agent_turns t "
                    "JOIN agent_runs r ON r.tenant_id=t.tenant_id AND r.run_id=t.run_id "
                    "JOIN import_sources s ON s.tenant_id=r.tenant_id "
                    "AND s.source_session_id=r.source_session_id "
                    "WHERE t.tenant_id=? AND t.run_id=? AND t.turn_id=? AND ("
                    + _EVALUABLE_LOCAL_TURN + ")",
                    (judgment.tenant_id, judgment.run_id, judgment.turn_id),
                ).fetchone()
                previous = self._conn.execute(
                    "SELECT result_json,evidence_fingerprint,status FROM agent_turn_judgments WHERE tenant_id=? "
                    "AND run_id=? AND turn_id=? AND evaluator_fingerprint=?",
                    (judgment.tenant_id, judgment.run_id, judgment.turn_id, judgment.evaluator_fingerprint),
                ).fetchone()
                tool_counts = read_turn_evidence(
                    self._conn.cursor(), turn_evidence_mode(judgment.evaluator_config),
                    postgres=False, tenant_id=judgment.tenant_id,
                    run_id=judgment.run_id, turn_id=judgment.turn_id,
                )
                decision = turn_judgment_write_decision(
                    agent_turn_from_row(dict(row)) if row else None,
                    judgment,
                    trusted_turn_judgment(
                        previous["result_json"] if previous else None,
                        tenant_id=judgment.tenant_id, run_id=judgment.run_id,
                        turn_id=judgment.turn_id,
                        evaluator_fingerprint=judgment.evaluator_fingerprint,
                        evidence_fingerprint=previous["evidence_fingerprint"] if previous else None,
                        status=previous["status"] if previous else None,
                    ),
                    tool_counts,
                )
                if decision == "saved":
                    self._conn.execute(
                        "INSERT INTO agent_turn_judgments (tenant_id,run_id,turn_id,evaluator_fingerprint,"
                        "evidence_fingerprint,status,evaluated_at,result_json) VALUES (?,?,?,?,?,?,?,?) "
                        "ON CONFLICT (tenant_id,run_id,turn_id,evaluator_fingerprint) DO UPDATE SET "
                        "evidence_fingerprint=excluded.evidence_fingerprint,status=excluded.status,"
                        "evaluated_at=excluded.evaluated_at,result_json=excluded.result_json",
                        (judgment.tenant_id, judgment.run_id, judgment.turn_id,
                         judgment.evaluator_fingerprint, judgment.evidence_fingerprint,
                         judgment.status.value, _iso(judgment.evaluated_at), payload),
                    )
                self._conn.commit()
                return decision
            except BaseException:
                self._conn.rollback()
                raise

    def get_agent_turn_evaluation_candidate(
        self, tenant_id: str, run_id: str, turn_id: str, evaluator_fingerprint: str,
        *, tool_evidence: bool = False, next_message: bool = False,
    ) -> tuple | None:
        validate_turn_scan(tenant_id, evaluator_fingerprint, 1, None)
        mode = requested_turn_evidence_mode(
            tool_evidence=tool_evidence, next_message=next_message,
        )
        with self._lock:
            if mode:
                self._conn.execute("BEGIN")
            try:
                row = self._conn.execute(
                    "SELECT t.*,j.evidence_fingerprint AS judgment_evidence,"
                    "j.status AS judgment_status,j.result_json AS judgment_json FROM agent_turns t "
                    "JOIN agent_runs r ON r.tenant_id=t.tenant_id AND r.run_id=t.run_id "
                    "JOIN import_sources s ON s.tenant_id=r.tenant_id "
                    "AND s.source_session_id=r.source_session_id "
                    "LEFT JOIN agent_turn_judgments j ON j.tenant_id=t.tenant_id "
                    "AND j.run_id=t.run_id AND j.turn_id=t.turn_id "
                    "AND j.evaluator_fingerprint=? WHERE t.tenant_id=? AND t.run_id=? AND t.turn_id=? "
                    "AND (" + _EVALUABLE_LOCAL_TURN + ")",
                    (evaluator_fingerprint, tenant_id, run_id, turn_id),
                ).fetchone()
                if row is None:
                    return None
                turn = agent_turn_from_row(dict(row))
                counts = read_turn_evidence(
                    self._conn.cursor(), mode, postgres=False, tenant_id=tenant_id,
                    run_id=run_id, turn_id=turn_id,
                )
                current = (row["judgment_evidence"] == turn_evidence_fingerprint(turn, counts)
                           and turn_evidence_reason(turn) is None
                           and (counts is None or counts.unavailable_reason is None))
                trusted = trusted_turn_judgment(
                    row["judgment_json"] if current else None,
                    tenant_id=tenant_id, run_id=run_id, turn_id=turn_id,
                    evaluator_fingerprint=evaluator_fingerprint,
                    evidence_fingerprint=row["judgment_evidence"], status=row["judgment_status"],
                )
                if trusted is not None and turn_evidence_mode(trusted.evaluator_config) != mode:
                    trusted = None
                item = (turn, trusted.status if trusted else None)
                return (*item, counts) if mode else item
            finally:
                if mode:
                    self._conn.rollback()

    @contextmanager
    def agent_turn_judge_guard(self, tenant_id, run_id, turn_id, evaluator_fingerprint):
        if self._judge_lock_path is None:
            # A :memory: database cannot be shared with another process.
            yield True
            return
        # Separate lock database: an in-flight remote call never holds a write
        # transaction on the evidence database and cannot block capture there.
        lock = sqlite3.connect(self._judge_lock_path, timeout=0, isolation_level=None)
        acquired = False
        try:
            try:
                lock.execute("BEGIN IMMEDIATE")
                acquired = True
            except sqlite3.OperationalError as exc:
                if "locked" not in str(exc).lower():
                    raise
            yield acquired
        finally:
            if acquired:
                lock.rollback()
            lock.close()

    def get_agent_run_bundle(
        self,
        tenant_id: str,
        run_id: str,
    ) -> AgentRunBundle | None:
        bundle, _revision = self.get_agent_capture_snapshot(tenant_id, run_id)
        return bundle

    def get_agent_capture_snapshot(
        self, tenant_id: str, run_id: str,
    ) -> tuple[AgentRunBundle | None, LocalSourceRevision | None]:
        """Read local coverage and normalized evidence from one SQLite snapshot."""
        _validate_agent_bundle_query(tenant_id, 1)
        _validate_agent_bundle_run_id(run_id)
        with self._lock:
            self._conn.execute("SAVEPOINT verdict_agent_capture_snapshot")
            try:
                bundles = self._read_normalized_bundles(tenant_id, (run_id,))
                row = self._conn.execute(
                    "SELECT s.* FROM import_sources s JOIN agent_runs r "
                    "ON r.tenant_id=s.tenant_id AND r.source_session_id=s.source_session_id "
                    "WHERE r.tenant_id=? AND r.run_id=?",
                    (tenant_id, run_id),
                ).fetchone()
                revision = revision_from_row(row)
                self._conn.execute("RELEASE SAVEPOINT verdict_agent_capture_snapshot")
            except BaseException:
                self._conn.execute("ROLLBACK TO SAVEPOINT verdict_agent_capture_snapshot")
                self._conn.execute("RELEASE SAVEPOINT verdict_agent_capture_snapshot")
                raise
        return (bundles[0] if bundles else None), revision

    def list_agent_run_bundles(
        self,
        tenant_id: str,
        *,
        limit: int = 100,
    ) -> list[AgentRunBundle]:
        _validate_agent_bundle_query(tenant_id, limit)
        with self._lock:
            rows = self._conn.execute(
                """SELECT run_id FROM agent_runs
                   WHERE tenant_id=? ORDER BY started_at DESC, run_id DESC LIMIT ?""",
                (tenant_id, limit),
            ).fetchall()
            return self._read_normalized_bundles(
                tenant_id,
                tuple(row["run_id"] for row in rows),
            )

    def load_run_monitor_facts(self, tenant_id: str) -> list[RunMonitorFacts]:
        _validate_agent_bundle_query(tenant_id, 1)
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                return read_run_monitor_facts(self._conn, postgres=False, tenant_id=tenant_id)
            finally:
                self._conn.rollback()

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
                tenant_id, evaluator_fingerprint, MAX_LOGICAL_SESSION_MONITOR_TURNS,
            )
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                run_rows = self._conn.execute(
                    "SELECT run_id,tenant_id,session_id,parent_run_id,started_at,status "
                    "FROM agent_runs WHERE tenant_id=? "
                    "ORDER BY started_at,run_id LIMIT ?",
                    (tenant_id, MAX_LOGICAL_SESSION_MONITOR_RUNS + 1),
                ).fetchall()
                if len(run_rows) > MAX_LOGICAL_SESSION_MONITOR_RUNS:
                    raise ValueError("logical-session preview exceeds bounded run limit")
                turn_bound_fields = (
                    "COUNT(*),COALESCE(SUM("
                    "length(CAST(COALESCE(t.user_request_redacted,'') AS BLOB))+"
                    "length(CAST(COALESCE(t.final_response_redacted,'') AS BLOB))),0)"
                    if evaluator_fingerprint is not None else "COUNT(*),0"
                )
                turn_bounds = self._conn.execute(
                    "WITH selected AS (SELECT run_id FROM agent_runs WHERE tenant_id=? "
                    "ORDER BY started_at,run_id LIMIT ?) SELECT " + turn_bound_fields +
                    " FROM agent_turns t JOIN selected s ON s.run_id=t.run_id "
                    "WHERE t.tenant_id=?",
                    (tenant_id, MAX_LOGICAL_SESSION_MONITOR_RUNS, tenant_id),
                ).fetchone()
                if turn_bounds[0] > MAX_LOGICAL_SESSION_MONITOR_TURNS:
                    raise ValueError("logical-session preview exceeds bounded Turn limit")
                if evaluator_fingerprint is not None and (
                    turn_bounds[1] > MAX_LOGICAL_SESSION_MONITOR_TURN_TEXT_BYTES
                ):
                    raise ValueError("logical-session preview exceeds bounded Turn text limit")
                turn_evidence: dict[tuple[str, str], TurnEvidence] = {}
                if tool_evidence_mode == TOOL_EVIDENCE_MODE:
                    event_total = self._conn.execute(
                        "WITH selected AS (SELECT run_id FROM agent_runs WHERE tenant_id=? "
                        "ORDER BY started_at,run_id LIMIT ?) "
                        "SELECT COUNT(*) FROM agent_events e JOIN selected s "
                        "ON s.run_id=e.run_id WHERE e.tenant_id=?",
                        (tenant_id, MAX_LOGICAL_SESSION_MONITOR_RUNS, tenant_id),
                    ).fetchone()[0]
                    if event_total > MAX_LOGICAL_SESSION_MONITOR_EVENTS:
                        raise ValueError("logical-session preview exceeds bounded event limit")
                    origin_aggregates = tool_origin_aggregate_sql(
                        postgres=False, prefix="e."
                    )
                    rows = self._conn.execute(
                        "WITH selected AS (SELECT run_id FROM agent_runs WHERE tenant_id=? "
                        "ORDER BY started_at,run_id LIMIT ?) "
                        "SELECT e.run_id,e.turn_id,COUNT(*) AS event_count,"
                        "SUM(CASE WHEN e.event_type='tool_call' THEN 1 ELSE 0 END) AS calls,"
                        "SUM(CASE WHEN e.event_type='tool_result' THEN 1 ELSE 0 END) AS results,"
                        "SUM(CASE WHEN e.event_type='tool_result' AND ("
                        "COALESCE(CASE WHEN json_valid(e.attributes_json) THEN "
                        "json_type(e.attributes_json,'$.is_error')='true' "
                        "ELSE 0 END,0) OR "
                        "e.status IN ('failed','timed_out','cancelled')) THEN 1 ELSE 0 END) "
                        "AS error_results,"
                        "SUM(CASE WHEN e.event_type='tool_result' AND NOT ("
                        "COALESCE(CASE WHEN json_valid(e.attributes_json) THEN "
                        "json_type(e.attributes_json,'$.is_error')='true' "
                        "ELSE 0 END,0) OR "
                        "e.status IN ('failed','timed_out','cancelled')) AND ("
                        "COALESCE(CASE WHEN json_valid(e.attributes_json) THEN "
                        "json_type(e.attributes_json,'$.is_error') ELSE '' END,'')"
                        "<>'false' OR "
                        "e.status<>'completed') THEN 1 ELSE 0 END) AS unknown_results,"
                        f"{origin_aggregates} "
                        "FROM agent_events e JOIN selected s ON s.run_id=e.run_id "
                        "WHERE e.tenant_id=? GROUP BY e.run_id,e.turn_id",
                        (tenant_id, MAX_LOGICAL_SESSION_MONITOR_RUNS, tenant_id),
                    ).fetchall()
                    turn_evidence = {
                        (row["run_id"], row["turn_id"]): TurnToolCounts(
                            event_count=row["event_count"], calls=row["calls"],
                            results=row["results"], error_results=row["error_results"],
                            unknown_results=row["unknown_results"],
                            mcp_calls=row["mcp_calls"],
                            application_calls=row["application_calls"],
                            provider_hosted_calls=row["provider_hosted_calls"],
                            origin_not_captured_calls=row["origin_not_captured_calls"],
                            origin_unusable_calls=row["origin_unusable_calls"],
                        )
                        for row in rows
                    }
                if evaluator_fingerprint is None:
                    turn_rows = self._conn.execute(
                        "WITH selected AS (SELECT run_id FROM agent_runs WHERE tenant_id=? "
                        "ORDER BY started_at,run_id LIMIT ?) "
                        "SELECT t.run_id,t.turn_id,t.status,"
                        "CASE WHEN t.response_state='present' AND "
                        "length(trim(COALESCE(t.final_response_redacted,''),?))>0 "
                        "THEN 1 ELSE 0 END AS final_output_present "
                        "FROM agent_turns t JOIN selected s ON s.run_id=t.run_id "
                        "WHERE t.tenant_id=? ORDER BY t.run_id,t.sequence,t.turn_id",
                        (
                            tenant_id,
                            MAX_LOGICAL_SESSION_MONITOR_RUNS,
                            TEXT_STRIP_CHARACTERS,
                            tenant_id,
                        ),
                    ).fetchall()
                else:
                    turn_rows = self._conn.execute(
                        "WITH selected AS (SELECT run_id FROM agent_runs WHERE tenant_id=? "
                        "ORDER BY started_at,run_id LIMIT ?) "
                        "SELECT t.run_id,t.turn_id,t.sequence,t.started_at,t.ended_at,t.status,"
                        "t.user_request_redacted,t.final_response_redacted,t.request_state,"
                        "t.response_state,t.request_truncated,t.response_truncated "
                        "FROM agent_turns t JOIN selected s ON s.run_id=t.run_id "
                        "WHERE t.tenant_id=? ORDER BY t.run_id,t.sequence,t.turn_id",
                        (tenant_id, MAX_LOGICAL_SESSION_MONITOR_RUNS, tenant_id),
                    ).fetchall()
                if tool_evidence_mode == NEXT_MESSAGE_MODE:
                    turn_evidence = next_user_messages(
                        (agent_turn_from_row(dict(row)) for row in turn_rows),
                        {
                            row["run_id"]: RunPlacement(
                                row["session_id"], row["parent_run_id"],
                                _parse_iso(row["started_at"]),
                            )
                            for row in run_rows
                        },
                    )
                turns_by_run: dict[str, list[LogicalSessionTurnEvidence]] = {}
                for row in turn_rows:
                    if evaluator_fingerprint is None:
                        projected = LogicalSessionTurnEvidence(
                            run_id=row["run_id"], turn_id=row["turn_id"],
                            status=ExecutionStatus(row["status"]),
                            final_output_present=bool(row["final_output_present"]),
                        )
                    else:
                        turn = agent_turn_from_row(dict(row))
                        projected = logical_session_turn_evidence(
                            turn,
                            calculate_evidence=True,
                            tool_counts=(
                                turn_evidence.get((turn.run_id, turn.turn_id))
                                if tool_evidence_mode is not None else None
                            ),
                        )
                    turns_by_run.setdefault(projected.run_id, []).append(projected)
                runs = [
                    LogicalSessionRunEvidence(
                        run_id=row["run_id"], tenant_id=row["tenant_id"],
                        session_id=row["session_id"], started_at=_parse_iso(row["started_at"]),
                        status=ExecutionStatus(row["status"]),
                        turns=tuple(turns_by_run.get(row["run_id"], ())),
                    )
                    for row in run_rows
                ]
                judgments = []
                if evaluator_fingerprint is not None:
                    judgment_bounds = self._conn.execute(
                        "WITH selected AS (SELECT run_id FROM agent_runs WHERE tenant_id=? "
                        "ORDER BY started_at,run_id LIMIT ?) "
                        "SELECT COUNT(*),COALESCE(SUM(length(CAST(j.result_json AS BLOB))),0) "
                        "FROM agent_turn_judgments j JOIN selected s ON s.run_id=j.run_id "
                        "WHERE j.tenant_id=? AND j.evaluator_fingerprint=?",
                        (
                            tenant_id,
                            MAX_LOGICAL_SESSION_MONITOR_RUNS,
                            tenant_id,
                            evaluator_fingerprint,
                        ),
                    ).fetchone()
                    if judgment_bounds[0] > MAX_LOGICAL_SESSION_MONITOR_TURNS:
                        raise ValueError("logical-session preview exceeds bounded judgment limit")
                    if judgment_bounds[1] > MAX_LOGICAL_SESSION_MONITOR_JUDGMENT_BYTES:
                        raise ValueError("logical-session preview exceeds bounded judgment limit")
                    rows = self._conn.execute(
                        "WITH selected AS (SELECT run_id FROM agent_runs WHERE tenant_id=? "
                        "ORDER BY started_at,run_id LIMIT ?) "
                        "SELECT j.* FROM agent_turn_judgments j JOIN selected s "
                        "ON s.run_id=j.run_id WHERE j.tenant_id=? "
                        "AND j.evaluator_fingerprint=? "
                        "ORDER BY j.evaluated_at,j.run_id,j.turn_id",
                        (
                            tenant_id,
                            MAX_LOGICAL_SESSION_MONITOR_RUNS,
                            tenant_id,
                            evaluator_fingerprint,
                        ),
                    ).fetchall()
                    for row in rows:
                        judgment = trusted_turn_judgment(
                            row["result_json"],
                            tenant_id=tenant_id,
                            run_id=row["run_id"],
                            turn_id=row["turn_id"],
                            evaluator_fingerprint=evaluator_fingerprint,
                            evidence_fingerprint=row["evidence_fingerprint"],
                            status=row["status"],
                        )
                        if judgment is not None:
                            judgments.append(judgment)
            finally:
                self._conn.rollback()
        return LogicalSessionEvidence(tuple(runs), tuple(judgments))

    def list_agent_turn_judgments(
        self, tenant_id: str, evaluator_fingerprint: str, *, limit: int = 500,
        after: tuple[str, str] | None = None,
    ) -> tuple[list[AgentTurnJudgment], tuple[str, str] | None]:
        _validate_turn_judgment_page(tenant_id, evaluator_fingerprint, limit, after)
        with self._lock:
            rows = self._conn.execute(
                "SELECT run_id,turn_id,evidence_fingerprint,status,result_json "
                "FROM agent_turn_judgments WHERE tenant_id=? AND evaluator_fingerprint=? "
                "AND (run_id>? OR (run_id=? AND turn_id>?)) ORDER BY run_id,turn_id LIMIT ?",
                (tenant_id, evaluator_fingerprint, *_judgment_page_after(after), limit),
            ).fetchall()
        return [
            judgment for row in rows
            if (judgment := trusted_turn_judgment(
                row["result_json"], tenant_id=tenant_id, run_id=row["run_id"],
                turn_id=row["turn_id"], evaluator_fingerprint=evaluator_fingerprint,
                evidence_fingerprint=row["evidence_fingerprint"], status=row["status"],
            )) is not None
        ], ((rows[-1]["run_id"], rows[-1]["turn_id"]) if len(rows) == limit else None)

    def list_agent_turn_evaluator_identities(
        self,
        tenant_id: str,
        *,
        limit: int = 100,
    ) -> AgentTurnEvaluatorIdentityPage:
        _validate_agent_bundle_query(tenant_id, limit)
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM agent_turn_judgments WHERE tenant_id=? "
                "ORDER BY evaluated_at DESC,evaluator_fingerprint,run_id,turn_id LIMIT ?",
                (tenant_id, MAX_AGENT_EVALUATOR_IDENTITY_CANDIDATES + 1),
            ).fetchall()
        truncated = len(rows) > MAX_AGENT_EVALUATOR_IDENTITY_CANDIDATES
        latest: dict[str, AgentTurnJudgment] = {}
        for row in rows[:MAX_AGENT_EVALUATOR_IDENTITY_CANDIDATES]:
            judgment = trusted_turn_judgment(
                row["result_json"],
                tenant_id=tenant_id,
                run_id=row["run_id"],
                turn_id=row["turn_id"],
                evaluator_fingerprint=row["evaluator_fingerprint"],
                evidence_fingerprint=row["evidence_fingerprint"],
                status=row["status"],
            )
            if judgment is not None and judgment.evaluator_fingerprint not in latest:
                latest[judgment.evaluator_fingerprint] = judgment
        return AgentTurnEvaluatorIdentityPage(tuple(list(latest.values())[:limit]), truncated)

    def has_agent_run_source_kind(self, tenant_id: str, source_kind: str) -> bool:
        _validate_agent_bundle_query(tenant_id, 1)
        if not isinstance(source_kind, str) or not source_kind or len(source_kind) > 64:
            raise ValueError("invalid source kind")
        with self._lock:
            row = self._conn.execute(
                """SELECT 1 FROM agent_runs r JOIN import_sources s
                   ON s.tenant_id=r.tenant_id
                  AND s.source_session_id=r.source_session_id
                   WHERE r.tenant_id=? AND s.source_kind=? LIMIT 1""",
                (tenant_id, source_kind),
            ).fetchone()
        return row is not None

    def save_deterministic_analysis_run(self, run: DeterministicAnalysisRun) -> None:
        payload = analysis_run_to_json(run)
        with self._lock:
            by_id = self._conn.execute(
                "SELECT payload_json FROM deterministic_analysis_runs WHERE analysis_id=?",
                (run.analysis_id,),
            ).fetchone()
            if by_id is not None:
                if by_id["payload_json"] != payload:
                    raise ValueError("analysis identity has different content")
                return
            prior = self._conn.execute(
                """SELECT payload_json FROM deterministic_analysis_runs
                   WHERE tenant_id=? AND scope_key=? AND analyzer_version=?
                     AND input_fingerprint=? AND status=?""",
                (
                    run.tenant_id,
                    run.scope_key,
                    run.analyzer_version,
                    run.input_fingerprint,
                    run.status.value,
                ),
            ).fetchone()
            if prior is not None:
                previous = analysis_run_from_json(prior["payload_json"])
                if previous.result != run.result or previous.cutoff != run.cutoff:
                    raise ValueError("analysis input produced different content")
                return
            self._conn.execute(
                """INSERT INTO deterministic_analysis_runs (
                       analysis_id,tenant_id,scope_key,cutoff,completed_at,status,
                       analyzer_version,input_fingerprint,verified_revision,payload_json
                   ) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    run.analysis_id,
                    run.tenant_id,
                    run.scope_key,
                    _iso(run.cutoff),
                    _iso(run.completed_at),
                    run.status.value,
                    run.analyzer_version,
                    run.input_fingerprint,
                    run.verified_revision,
                    payload,
                ),
            )

    def get_evidence_revision(self, tenant_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT revision FROM evidence_revisions WHERE tenant_id=?", (tenant_id,)
            ).fetchone()
        return int(row["revision"]) if row is not None else 0

    def get_deterministic_analysis_run(self, analysis_id: str) -> DeterministicAnalysisRun | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json,verified_revision FROM deterministic_analysis_runs "
                "WHERE analysis_id=?", (analysis_id,),
            ).fetchone()
        return _analysis_row(row) if row is not None else None

    def verify_deterministic_analysis_run(
        self, analysis_id: str, *, revision: int | None,
    ) -> DeterministicAnalysisRun:
        if revision is not None and (type(revision) is not int or revision < 0):
            raise ValueError("invalid evidence revision")
        with self._lock:
            self._conn.execute(
                "UPDATE deterministic_analysis_runs SET verified_revision="
                "CASE WHEN ? IS NULL THEN verified_revision "
                "ELSE MAX(COALESCE(verified_revision, -1), ?) END WHERE analysis_id=?",
                (revision, revision, analysis_id),
            )
            row = self._conn.execute(
                "SELECT payload_json,verified_revision FROM deterministic_analysis_runs "
                "WHERE analysis_id=?", (analysis_id,),
            ).fetchone()
        if row is None:
            raise ValueError("analysis identity does not exist")
        return _analysis_row(row)

    def get_latest_deterministic_analysis_run(
        self,
        tenant_id: str,
        scope_key: str,
        *,
        analyzer_version: str | None = None,
    ) -> DeterministicAnalysisRun | None:
        with self._lock:
            pointer = self._conn.execute(
                """SELECT r.payload_json,r.verified_revision
                   FROM deterministic_analysis_current c
                   JOIN deterministic_analysis_runs r ON r.analysis_id=c.analysis_id
                   WHERE c.tenant_id=? AND c.scope_key=? AND c.analyzer_version=?""",
                (tenant_id, scope_key, analyzer_version),
            ).fetchone() if analyzer_version is not None else self._conn.execute(
                """SELECT r.payload_json,r.verified_revision
                   FROM deterministic_analysis_current c
                   JOIN deterministic_analysis_runs r ON r.analysis_id=c.analysis_id
                   WHERE c.tenant_id=? AND c.scope_key=?
                   ORDER BY r.completed_at DESC,r.analysis_id DESC LIMIT 1""",
                (tenant_id, scope_key),
            ).fetchone()
            if pointer is not None:
                return _analysis_row(pointer)
            if analyzer_version is None:
                row = self._conn.execute(
                    """SELECT payload_json,verified_revision FROM deterministic_analysis_runs
                       WHERE tenant_id=? AND scope_key=?
                       ORDER BY completed_at DESC,analysis_id DESC LIMIT 1""",
                    (tenant_id, scope_key),
                ).fetchone()
            else:
                row = self._conn.execute(
                    """SELECT payload_json,verified_revision FROM deterministic_analysis_runs
                       WHERE tenant_id=? AND scope_key=? AND analyzer_version=?
                       ORDER BY completed_at DESC,analysis_id DESC LIMIT 1""",
                    (tenant_id, scope_key, analyzer_version),
                ).fetchone()
        return _analysis_row(row) if row is not None else None

    def save_notification_delivery_attempt(
        self,
        attempt: NotificationDeliveryAttempt,
    ) -> None:
        payload = notification_attempt_to_json(attempt)
        with self._lock:
            existing = self._conn.execute(
                "SELECT payload_json FROM notification_delivery_attempts WHERE attempt_id=?",
                (attempt.attempt_id,),
            ).fetchone()
            if existing is not None:
                if existing["payload_json"] != payload:
                    raise ValueError("notification attempt identity has different content")
                return
            self._conn.execute(
                """INSERT INTO notification_delivery_attempts (
                       attempt_id,notification_id,tenant_id,destination_fingerprint,
                       attempted_at,outcome,payload_json
                   ) VALUES (?,?,?,?,?,?,?)""",
                (
                    attempt.attempt_id,
                    attempt.notification_id,
                    attempt.tenant_id,
                    attempt.destination_fingerprint,
                    _iso(attempt.attempted_at),
                    attempt.outcome.value,
                    payload,
                ),
            )

    def list_notification_delivery_attempts(
        self,
        notification_id: str,
        destination_fingerprint: str,
        *,
        limit: int = 100,
    ) -> list[NotificationDeliveryAttempt]:
        validate_delivery_query(notification_id, destination_fingerprint, limit)
        with self._lock:
            rows = self._conn.execute(
                """SELECT payload_json FROM notification_delivery_attempts
                   WHERE notification_id=? AND destination_fingerprint=?
                   ORDER BY attempted_at DESC, attempt_id DESC LIMIT ?""",
                (notification_id, destination_fingerprint, limit),
            ).fetchall()
        return [notification_attempt_from_json(row["payload_json"]) for row in rows]

    def notification_was_delivered(
        self,
        notification_id: str,
        destination_fingerprint: str,
    ) -> bool:
        validate_delivery_query(notification_id, destination_fingerprint, 1)
        with self._lock:
            row = self._conn.execute(
                """SELECT 1 FROM notification_delivery_attempts
                   WHERE notification_id=? AND destination_fingerprint=?
                     AND outcome=? LIMIT 1""",
                (notification_id, destination_fingerprint, DeliveryOutcome.DELIVERED.value),
            ).fetchone()
        return row is not None

    def list_notification_delivery_attempts_for_tenant(
        self,
        tenant_id: str,
        *,
        limit: int = 100,
    ) -> list[NotificationDeliveryAttempt]:
        _validate_agent_bundle_query(tenant_id, limit)
        with self._lock:
            rows = self._conn.execute(
                """SELECT payload_json FROM notification_delivery_attempts
                   WHERE tenant_id=? ORDER BY attempted_at DESC, attempt_id DESC LIMIT ?""",
                (tenant_id, limit),
            ).fetchall()
        return [notification_attempt_from_json(row["payload_json"]) for row in rows]

    @staticmethod
    def _delivery_queue_item(row: sqlite3.Row) -> DeliveryQueueItem:
        intent = intent_from_json(row["payload_json"])
        intent = replace(intent, destination_fingerprint=row["destination_fingerprint"])
        return DeliveryQueueItem(
            intent=intent,
            status=row["status"],
            attempt_count=row["attempt_count"],
            next_due_at=datetime.fromisoformat(row["next_due_at"]) if row["next_due_at"] else None,
            next_probe_at=datetime.fromisoformat(row["next_probe_at"]) if row["next_probe_at"] else None,
            last_error_code=row["last_error_code"],
            superseded_by_id=row["superseded_by_id"],
        )

    def _insert_delivery_intent(self, intent: NotificationIntent) -> None:
        payload = intent_to_json(intent)
        row = self._conn.execute(
            "SELECT payload_json FROM notification_delivery_queue WHERE intent_id=?",
            (intent.intent_id,),
        ).fetchone()
        if row is not None:
            prior = intent_from_json(row["payload_json"])
            if replace(
                intent, created_at=prior.created_at,
                destination_fingerprint=prior.destination_fingerprint,
            ) != prior:
                raise ValueError("notification intent identity has different content")
            return
        self._conn.execute(
            """INSERT INTO notification_delivery_queue (
                   intent_id,tenant_id,source_kind,source_id,created_at,status,
                   destination_fingerprint,next_due_at,next_probe_at,payload_json
               ) VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (
                intent.intent_id, intent.tenant_id, intent.source_kind, intent.source_id,
                _iso(intent.created_at),
                "pending" if intent.destination_fingerprint else "unbound",
                intent.destination_fingerprint,
                _iso(intent.created_at) if intent.destination_fingerprint else None,
                None if intent.destination_fingerprint else _iso(intent.created_at),
                payload,
            ),
        )

    def save_worker_analysis_run(
        self, run: DeterministicAnalysisRun, intents: list[NotificationIntent],
    ) -> None:
        if any(intent.tenant_id != run.tenant_id or intent.source_kind != "analysis"
               for intent in intents):
            raise ValueError("analysis intent source mismatch")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self.save_deterministic_analysis_run(run)
                for intent in intents:
                    self._insert_delivery_intent(intent)
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def verify_worker_analysis_run(
        self, analysis_id: str, *, revision: int | None,
        intents: list[NotificationIntent],
    ) -> DeterministicAnalysisRun:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                run = self.verify_deterministic_analysis_run(analysis_id, revision=revision)
                if any(intent.tenant_id != run.tenant_id or intent.source_kind != "analysis"
                       for intent in intents):
                    raise ValueError("analysis intent source mismatch")
                for intent in intents:
                    self._insert_delivery_intent(intent)
                self._conn.execute("COMMIT")
                return run
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def list_due_delivery_intents(
        self, tenant_id: str, *, now: datetime, limit: int = 100,
    ) -> list[DeliveryQueueItem]:
        _validate_agent_bundle_query(tenant_id, limit)
        with self._lock:
            rows = self._conn.execute(
                """SELECT * FROM notification_delivery_queue
                   WHERE tenant_id=? AND status IN ('pending','failed')
                     AND destination_fingerprint IS NOT NULL AND next_due_at<=?
                   ORDER BY next_due_at,intent_id LIMIT ?""",
                (tenant_id, _iso(now), limit),
            ).fetchall()
        return [self._delivery_queue_item(row) for row in rows]

    def list_unbound_delivery_intents(
        self, tenant_id: str, *, now: datetime, limit: int = 100,
    ) -> list[DeliveryQueueItem]:
        _validate_agent_bundle_query(tenant_id, limit)
        with self._lock:
            rows = self._conn.execute(
                """SELECT * FROM notification_delivery_queue
                   WHERE tenant_id=? AND status='unbound' AND next_probe_at<=?
                   ORDER BY next_probe_at,intent_id LIMIT ?""",
                (tenant_id, _iso(now), limit),
            ).fetchall()
        return [self._delivery_queue_item(row) for row in rows]

    def get_delivery_intent(self, tenant_id: str, intent_id: str) -> DeliveryQueueItem | None:
        _validate_agent_bundle_query(tenant_id, 1)
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM notification_delivery_queue WHERE tenant_id=? AND intent_id=?",
                (tenant_id, intent_id),
            ).fetchone()
        return self._delivery_queue_item(row) if row else None

    def list_delivery_intents_for_tenant(
        self, tenant_id: str, *, limit: int = 100,
        after: tuple[datetime, str] | None = None,
        actionable_only: bool = False,
    ) -> list[DeliveryQueueItem]:
        _validate_agent_bundle_query(tenant_id, limit)
        params: list[object] = [tenant_id, int(actionable_only)]
        cursor_clause = ""
        if after is not None:
            created_at, intent_id = validate_delivery_cursor(after)
            cursor_clause = "AND (created_at < ? OR (created_at = ? AND intent_id < ?))"
            stamp = created_at.isoformat()
            params.extend((stamp, stamp, intent_id))
        params.append(limit)
        with self._lock:
            rows = self._conn.execute(
                f"""SELECT * FROM notification_delivery_queue WHERE tenant_id=?
                     AND (?=0 OR status IN ('pending','unbound','failed','blocked','exhausted'))
                   {cursor_clause}
                   ORDER BY created_at DESC,intent_id DESC LIMIT ?""",
                params,
            ).fetchall()
        return [self._delivery_queue_item(row) for row in rows]

    def delivery_queue_counts(self, tenant_id: str) -> dict[str, int]:
        _validate_agent_bundle_query(tenant_id, 1)
        with self._lock:
            rows = self._conn.execute(
                """SELECT status,COUNT(*) AS total FROM notification_delivery_queue
                   WHERE tenant_id=? GROUP BY status""",
                (tenant_id,),
            ).fetchall()
        return {row["status"]: row["total"] for row in rows}

    def probe_delivery_intent(
        self, tenant_id: str, intent_id: str, *, now: datetime,
        fingerprint: str | None, next_probe_at: datetime | None,
    ) -> bool:
        if fingerprint is None and next_probe_at is None:
            raise ValueError("unbound intent requires a later probe")
        if fingerprint is not None:
            validate_delivery_query(intent_id, fingerprint, 1)
        with self._lock:
            changed = self._conn.execute(
                """UPDATE notification_delivery_queue SET
                   status=CASE WHEN ? IS NULL THEN 'unbound' ELSE 'pending' END,
                   destination_fingerprint=?,next_due_at=?,next_probe_at=?
                   WHERE tenant_id=? AND intent_id=? AND status='unbound'""",
                (fingerprint, fingerprint, _iso(now) if fingerprint else None,
                 _iso(next_probe_at) if next_probe_at else None, tenant_id, intent_id),
            ).rowcount
        return changed == 1

    def block_delivery_intent(self, tenant_id: str, intent_id: str) -> bool:
        with self._lock:
            changed = self._conn.execute(
                """UPDATE notification_delivery_queue SET status='blocked',
                   next_due_at=NULL,next_probe_at=NULL
                   WHERE tenant_id=? AND intent_id=?
                     AND status IN ('pending','failed','unbound')""",
                (tenant_id, intent_id),
            ).rowcount
        return changed == 1

    def mark_delivery_intent_previously_delivered(
        self, tenant_id: str, intent_id: str, *, expected_count: int,
    ) -> bool:
        """Close a queue row when a beta-era attempt already reached this endpoint."""
        with self._lock:
            changed = self._conn.execute(
                """UPDATE notification_delivery_queue SET status='delivered',next_due_at=NULL,
                   last_error_code=NULL WHERE tenant_id=? AND intent_id=?
                     AND status IN ('pending','failed') AND attempt_count=?
                     AND EXISTS (SELECT 1 FROM notification_delivery_attempts AS prior
                                 WHERE prior.tenant_id=notification_delivery_queue.tenant_id
                                   AND prior.notification_id=json_extract(
                                       notification_delivery_queue.payload_json,'$.notification_id')
                                   AND prior.destination_fingerprint=
                                       notification_delivery_queue.destination_fingerprint
                                   AND prior.outcome='delivered')""",
                (tenant_id, intent_id, expected_count),
            ).rowcount
        return changed == 1

    def finish_delivery_intent_attempt(
        self, tenant_id: str, intent_id: str, attempt: NotificationDeliveryAttempt,
        *, expected_count: int, next_due_at: datetime | None, max_attempts: int = 8,
    ) -> bool:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    """SELECT payload_json,destination_fingerprint,attempt_count,status
                       FROM notification_delivery_queue WHERE tenant_id=? AND intent_id=?""",
                    (tenant_id, intent_id),
                ).fetchone()
                if row is None or row["status"] not in {"pending", "failed"} \
                        or row["attempt_count"] != expected_count:
                    self._conn.execute("ROLLBACK")
                    return False
                intent = intent_from_json(row["payload_json"])
                if (attempt.tenant_id != tenant_id or attempt.notification_id != intent.notification_id
                        or attempt.destination_fingerprint != row["destination_fingerprint"]):
                    raise ValueError("delivery attempt does not match intent")
                self.save_notification_delivery_attempt(attempt)
                count = expected_count + 1
                status = (
                    "delivered" if attempt.outcome is DeliveryOutcome.DELIVERED else
                    "exhausted" if count >= max_attempts else "failed"
                )
                self._conn.execute(
                    """UPDATE notification_delivery_queue SET
                       status=?,attempt_count=?,next_due_at=?,last_error_code=?
                       WHERE tenant_id=? AND intent_id=?""",
                    (status, count, _iso(next_due_at) if status == "failed" and next_due_at else None,
                     attempt.error_code, tenant_id, intent_id),
                )
                self._conn.execute("COMMIT")
                return True
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def replay_delivery_intent(
        self, tenant_id: str, intent_id: str, *, now: datetime, expected_count: int,
    ) -> bool:
        with self._lock:
            changed = self._conn.execute(
                """UPDATE notification_delivery_queue SET status='failed',next_due_at=?
                   WHERE tenant_id=? AND intent_id=? AND status='exhausted'
                     AND attempt_count=?""",
                (_iso(now), tenant_id, intent_id, expected_count),
            ).rowcount
        return changed == 1

    def rebind_delivery_intent(
        self, tenant_id: str, old_intent_id: str, *,
        expected_status: str, expected_count: int,
        new_intent: NotificationIntent,
    ) -> bool:
        if new_intent.tenant_id != tenant_id or new_intent.rebind_from_id != old_intent_id:
            raise ValueError("rebind source mismatch")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                old = self._conn.execute(
                    """SELECT * FROM notification_delivery_queue
                       WHERE tenant_id=? AND intent_id=?""",
                    (tenant_id, old_intent_id),
                ).fetchone()
                if old is None or old["status"] != expected_status \
                        or old["attempt_count"] != expected_count \
                        or old["status"] not in {"pending", "failed", "blocked", "exhausted"}:
                    self._conn.execute("ROLLBACK")
                    return False
                prior = self._delivery_queue_item(old).intent
                if (new_intent.notification_id != prior.notification_id
                        or new_intent.source_kind != prior.source_kind
                        or new_intent.source_id != prior.source_id
                        or new_intent.notification != prior.notification
                        or (new_intent.alert_revision == prior.alert_revision
                            and new_intent.destination_fingerprint == prior.destination_fingerprint)):
                    raise ValueError("rebind must preserve the notification and change destination")
                alert = self._conn.execute(
                    """SELECT revision,state,payload_json FROM product_control_documents
                       WHERE tenant_id=? AND kind='alert' AND document_id='default'
                       ORDER BY revision DESC LIMIT 1""",
                    (tenant_id,),
                ).fetchone()
                if alert is None or alert["revision"] != new_intent.alert_revision \
                        or alert["state"] != "active":
                    self._conn.execute("ROLLBACK")
                    return False
                config = json.loads(alert["payload_json"])
                if config.get("destination") != new_intent.destination \
                        or (new_intent.destination == "webhook" and config.get(
                            "webhookUrlEnvVar") != new_intent.webhook_url_env_var) \
                        or config.get("drift" if prior.notification.get("kind") == "drift"
                                      else "findings") is not True:
                    self._conn.execute("ROLLBACK")
                    return False
                self._insert_delivery_intent(new_intent)
                self._conn.execute(
                    """UPDATE notification_delivery_queue SET status='superseded',
                       next_due_at=NULL,next_probe_at=NULL,superseded_by_id=?
                       WHERE tenant_id=? AND intent_id=?""",
                    (new_intent.intent_id, tenant_id, old_intent_id),
                )
                self._conn.execute("COMMIT")
                return True
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def save_monitor_policy(self, policy: MonitorPolicy) -> None:
        validate_monitor_analysis_unit(policy)
        payload = monitor_policy_to_json(policy)
        digest = hashlib.sha256(payload.encode()).hexdigest()
        now = _iso(datetime.now(timezone.utc))
        with self._lock:
            row = self._conn.execute(
                "SELECT content_hash FROM monitor_policies WHERE policy_id=?",
                (policy.policy_id,),
            ).fetchone()
            if row is not None and row["content_hash"] != digest:
                raise ValueError("monitor policy identity has a different definition")
            self._conn.execute(
                "INSERT OR IGNORE INTO monitor_policies "
                "(policy_id,scope_key,state,content_hash,payload_json,created_at,updated_at) "
                "VALUES (?,?, 'candidate',?,?,?,?)",
                (policy.policy_id, policy.scope_key, digest, payload, now, now),
            )

    def save_monitor_candidate(
        self,
        policy: MonitorPolicy,
        manifest: CohortManifest,
        comparison: MonitorComparison,
    ) -> None:
        monitor_snapshot_to_json(manifest, comparison)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self.save_monitor_policy(policy)
                self.save_monitor_snapshot(policy.policy_id, manifest, comparison)
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def get_monitor_policy(self, policy_id: str) -> tuple[MonitorPolicy, str] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json,state FROM monitor_policies WHERE policy_id=?",
                (policy_id,),
            ).fetchone()
        return (monitor_policy_from_json(row["payload_json"]), row["state"]) if row else None

    def get_active_monitor_policy(self, scope_key: str) -> MonitorPolicy | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM monitor_policies WHERE scope_key=? AND state='active'",
                (scope_key,),
            ).fetchone()
        return monitor_policy_from_json(row["payload_json"]) if row else None

    def get_latest_monitor_candidate(self, scope_key: str) -> MonitorPolicy | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT p.payload_json FROM monitor_policies p "
                "WHERE p.scope_key=? AND p.state='candidate' "
                "AND EXISTS (SELECT 1 FROM monitor_snapshots s "
                "WHERE s.policy_id=p.policy_id) "
                "ORDER BY p.created_at DESC, p.policy_id DESC LIMIT 1",
                (scope_key,),
            ).fetchone()
        return monitor_policy_from_json(row["payload_json"]) if row else None

    def activate_monitor_policy(
        self, scope_key: str, policy_id: str, *, expected_active_policy_id: str | None
    ) -> MonitorPolicy:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                current = self._conn.execute(
                    "SELECT policy_id FROM monitor_policies WHERE scope_key=? AND state='active'",
                    (scope_key,),
                ).fetchone()
                current_id = current["policy_id"] if current else None
                if current_id != expected_active_policy_id:
                    raise ValueError("active policy changed")
                target = self._conn.execute(
                    "SELECT payload_json FROM monitor_policies WHERE scope_key=? AND policy_id=?",
                    (scope_key, policy_id),
                ).fetchone()
                if target is None:
                    raise ValueError("unknown monitor policy")
                target_policy = monitor_policy_from_json(target["payload_json"])
                validate_monitor_analysis_unit(target_policy)
                self._conn.execute(
                    "UPDATE monitor_policies SET state='retired',updated_at=? "
                    "WHERE scope_key=? AND state IN ('active','candidate') "
                    "AND policy_id<>?",
                    (_iso(datetime.now(timezone.utc)), scope_key, policy_id),
                )
                self._conn.execute(
                    "UPDATE monitor_policies SET state='active',updated_at=? WHERE policy_id=?",
                    (_iso(datetime.now(timezone.utc)), policy_id),
                )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        return target_policy

    def save_monitor_snapshot(
        self, policy_id: str, manifest: CohortManifest, comparison: MonitorComparison
    ) -> None:
        payload = monitor_snapshot_to_json(manifest, comparison)
        if not 2 <= len(payload.encode("utf-8")) <= 4_194_304:
            raise ValueError("monitor snapshot exceeds the 4 MiB storage contract")
        digest = hashlib.sha256(payload.encode()).hexdigest()
        with self._lock:
            policy = self._conn.execute(
                "SELECT payload_json FROM monitor_policies WHERE policy_id=?",
                (policy_id,),
            ).fetchone()
            if policy is None:
                raise ValueError("unknown policy")
            stored_policy = monitor_policy_from_json(policy["payload_json"])
            validate_monitor_analysis_unit(stored_policy)
            if stored_policy.fingerprint != manifest.policy_fingerprint:
                raise ValueError("monitor snapshot does not match policy")
            existing = self._conn.execute(
                "SELECT content_hash FROM monitor_snapshots WHERE snapshot_id=?",
                (manifest.snapshot_id,),
            ).fetchone()
            if existing is not None and existing["content_hash"] != digest:
                raise ValueError("monitor snapshot identity has different content")
            try:
                self._conn.execute(
                    "INSERT INTO monitor_snapshots "
                    "(snapshot_id,policy_id,cutoff,content_hash,payload_json,created_at) "
                    "VALUES (?,?,?,?,?,?)",
                    (
                        manifest.snapshot_id,
                        policy_id,
                        _iso(manifest.cutoff),
                        digest,
                        payload,
                        _iso(datetime.now(timezone.utc)),
                    ),
                )
            except sqlite3.IntegrityError:
                raced = self._conn.execute(
                    "SELECT content_hash FROM monitor_snapshots WHERE snapshot_id=?",
                    (manifest.snapshot_id,),
                ).fetchone()
                if raced is None or raced["content_hash"] != digest:
                    raise

    def save_monitor_successor(
        self,
        policy_id: str,
        expected_snapshot_id: str,
        manifest: CohortManifest,
        comparison: MonitorComparison,
        *,
        expected_state: str,
    ) -> None:
        self._save_monitor_successor(
            policy_id, expected_snapshot_id, manifest, comparison,
            expected_state=expected_state, delivery_intent=None,
        )

    def save_worker_monitor_successor(
        self, policy_id: str, expected_snapshot_id: str,
        manifest: CohortManifest, comparison: MonitorComparison, *,
        expected_state: str, delivery_intent: NotificationIntent,
    ) -> None:
        self._save_monitor_successor(
            policy_id, expected_snapshot_id, manifest, comparison,
            expected_state=expected_state, delivery_intent=delivery_intent,
        )

    def _save_monitor_successor(
        self, policy_id: str, expected_snapshot_id: str,
        manifest: CohortManifest, comparison: MonitorComparison, *,
        expected_state: str, delivery_intent: NotificationIntent | None,
    ) -> None:
        if expected_state not in {"active", "candidate"}:
            raise ValueError("monitor expected state is invalid")
        monitor_snapshot_to_json(manifest, comparison)
        if delivery_intent is not None and (
            delivery_intent.source_kind != "monitor"
            or delivery_intent.source_id != manifest.snapshot_id
            or comparison.status.value not in {"alert", "reference_stale"}
            or delivery_intent.notification.get("status") != comparison.status.value
        ):
            raise ValueError("monitor intent source mismatch")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                policy = self._conn.execute(
                    "SELECT state FROM monitor_policies WHERE policy_id=?",
                    (policy_id,),
                ).fetchone()
                if policy is None or policy["state"] != expected_state:
                    raise MonitorStateConflict(f"monitor policy is not {expected_state}")
                head = self._conn.execute(
                    "SELECT snapshot_id FROM monitor_snapshots WHERE policy_id=? "
                    "ORDER BY rowid DESC LIMIT 1",
                    (policy_id,),
                ).fetchone()
                if head is None or head["snapshot_id"] != expected_snapshot_id:
                    raise MonitorStateConflict("monitor snapshot changed")
                self.save_monitor_snapshot(policy_id, manifest, comparison)
                if delivery_intent is not None:
                    self._insert_delivery_intent(delivery_intent)
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def attach_worker_monitor_intent(
        self, policy_id: str, manifest: CohortManifest,
        comparison: MonitorComparison, intent: NotificationIntent,
    ) -> None:
        if intent.source_kind != "monitor" or intent.source_id != manifest.snapshot_id \
                or intent.notification.get("status") != comparison.status.value:
            raise ValueError("monitor intent source mismatch")
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                policy = self._conn.execute(
                    "SELECT state,scope_key FROM monitor_policies WHERE policy_id=?",
                    (policy_id,),
                ).fetchone()
                head = self._conn.execute(
                    """SELECT snapshot_id,payload_json FROM monitor_snapshots
                       WHERE policy_id=? ORDER BY rowid DESC LIMIT 1""",
                    (policy_id,),
                ).fetchone()
                if policy is None or policy["state"] != "active" or head is None \
                        or head["snapshot_id"] != manifest.snapshot_id \
                        or monitor_snapshot_from_json(head["payload_json"]) != (manifest, comparison) \
                        or comparison.status.value not in {"alert", "reference_stale"}:
                    raise MonitorStateConflict("winning monitor alert changed")
                if policy["scope_key"] != f"{intent.tenant_id}:application:trace":
                    raise ValueError("monitor intent tenant mismatch")
                self._insert_delivery_intent(intent)
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def get_latest_monitor_snapshot(
        self, policy_id: str
    ) -> tuple[CohortManifest, MonitorComparison] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM monitor_snapshots WHERE policy_id=? "
                "ORDER BY rowid DESC LIMIT 1",
                (policy_id,),
            ).fetchone()
        return monitor_snapshot_from_json(row["payload_json"]) if row else None

    def get_initial_monitor_snapshot(
        self, policy_id: str
    ) -> tuple[CohortManifest, MonitorComparison] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM monitor_snapshots WHERE policy_id=? "
                "ORDER BY rowid ASC LIMIT 1",
                (policy_id,),
            ).fetchone()
        return monitor_snapshot_from_json(row["payload_json"]) if row else None

    def get_latest_monitor_alert(
        self, policy_id: str
    ) -> tuple[CohortManifest, MonitorComparison] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT payload_json FROM monitor_snapshots WHERE policy_id=? "
                'AND payload_json LIKE \'%"status":"alert"%\' '
                "ORDER BY rowid DESC LIMIT 1",
                (policy_id,),
            ).fetchone()
        return monitor_snapshot_from_json(row["payload_json"]) if row else None

    def get_trace(self, trace_id: str) -> Trace | None:
        with self._lock:
            cur = self._conn.execute("SELECT * FROM traces WHERE trace_id = ?", (trace_id,))
            row = cur.fetchone()
        return self._row_to_trace(row) if row else None

    def trace_exists(self, trace_id: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM traces WHERE trace_id = ? LIMIT 1", (trace_id,)
            ).fetchone()
        return row is not None

    def trace_owner(self, trace_id: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT tenant_id FROM traces WHERE trace_id = ?", (trace_id,)
            ).fetchone()
        return (row["tenant_id"] or "__verdict_local__") if row is not None else None

    def list_traces(
        self,
        *,
        tenant_id: str | None = None,
        cluster_id: str | None = None,
        limit: int = 100,
    ) -> list[Trace]:
        clauses = []
        params: list[object] = []
        if tenant_id is not None:
            clauses.append(_trace_tenant_clause(tenant_id))
            params.append(tenant_id)
        if cluster_id is not None:
            clauses.append("cluster_id = ?")
            params.append(cluster_id)
        where = "WHERE " + " AND ".join(clauses) if clauses else ""
        params.append(limit)
        with self._lock:
            cur = self._conn.execute(
                f"SELECT * FROM traces {where} ORDER BY started_at DESC LIMIT ?",
                params,
            )
            rows = cur.fetchall()
        return [self._row_to_trace(r) for r in rows]

    def delete_trace(self, trace_id: str) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute("DELETE FROM judgments WHERE trace_id = ?", (trace_id,))
                self._conn.execute(
                    "UPDATE agent_events SET trace_id = NULL WHERE trace_id = ?",
                    (trace_id,),
                )
                self._conn.execute("DELETE FROM traces WHERE trace_id = ?", (trace_id,))
                self._conn.execute(
                    """DELETE FROM spans
                       WHERE trace_id = ?
                         AND NOT EXISTS (
                           SELECT 1 FROM traces
                           WHERE traces.parent_span_id = spans.span_id
                         )""",
                    (trace_id,),
                )
                self._conn.execute(
                    """UPDATE spans SET trace_id = NULL
                       WHERE trace_id = ?
                         AND EXISTS (
                           SELECT 1 FROM traces
                           WHERE traces.parent_span_id = spans.span_id
                         )""",
                    (trace_id,),
                )
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def save_conversation(self, conversation: dict) -> None:
        from verdict.conversations import _json, validate_conversation

        value = validate_conversation(conversation)
        retention_at = value["event_at"] or datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    """INSERT INTO conversation_snapshots (tenant_id, conversation_id, retention_at, payload)
                       VALUES (?, ?, ?, ?)
                       ON CONFLICT (tenant_id, conversation_id) DO UPDATE SET
                         retention_at=MIN(conversation_snapshots.retention_at, excluded.retention_at),
                         payload=excluded.payload""",
                    (value["tenant_id"], value["id"], retention_at, _json(value)),
                )
                self._conn.execute(
                    """DELETE FROM conversation_assessments WHERE tenant_id=?
                       AND conversation_id=? AND revision<>?""",
                    (value["tenant_id"], value["id"], value["revision"]),
                )
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")

    def save_conversation_assessment(self, assessment: dict) -> bool:
        from verdict.conversation_assessments import should_store_assessment, validate_assessment
        from verdict.conversations import _json, validate_conversation_query

        if not isinstance(assessment, dict):
            raise ValueError("invalid conversation assessment")
        tenant_id, conversation_id = assessment.get("tenant_id"), assessment.get("conversation_id")
        validate_conversation_query(tenant_id, 1, conversation_id)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                current = self._conn.execute(
                    "SELECT payload FROM conversation_snapshots WHERE tenant_id=? AND conversation_id=?",
                    (tenant_id, conversation_id),
                ).fetchone()
                if current is None:
                    raise ValueError("conversation assessment revision unavailable")
                value = validate_assessment(assessment, json.loads(current["payload"]))
                target = -1 if value["target_position"] is None else value["target_position"]
                key = (tenant_id, conversation_id, value["evaluator_fingerprint"], target)
                previous = self._conn.execute(
                    """SELECT payload FROM conversation_assessments WHERE tenant_id=?
                       AND conversation_id=? AND evaluator_fingerprint=? AND target_position=?""",
                    key,
                ).fetchone()
                if not should_store_assessment(json.loads(previous["payload"]) if previous else None, value):
                    self._conn.execute("COMMIT")
                    return False
                self._conn.execute(
                    """INSERT INTO conversation_assessments
                       (tenant_id, conversation_id, evaluator_fingerprint, target_position, revision, payload)
                       VALUES (?, ?, ?, ?, ?, ?)
                       ON CONFLICT (tenant_id, conversation_id, evaluator_fingerprint, target_position)
                       DO UPDATE SET revision=excluded.revision, payload=excluded.payload""",
                    (*key, value["revision"], _json(value)),
                )
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")
                return True

    def list_conversation_assessments(
        self, tenant_id: str, conversation_id: str, evaluator_fingerprint: str, *, limit: int = 1_000
    ) -> list[dict]:
        from verdict.conversation_assessments import validate_assessment_query

        validate_assessment_query(tenant_id, conversation_id, evaluator_fingerprint, limit)
        with self._lock:
            rows = self._conn.execute(
                """SELECT payload FROM conversation_assessments WHERE tenant_id=?
                   AND conversation_id=? AND evaluator_fingerprint=?
                   ORDER BY target_position LIMIT ?""",
                (tenant_id, conversation_id, evaluator_fingerprint, limit),
            ).fetchall()
        return [json.loads(row["payload"]) for row in rows]

    def get_conversation(self, tenant_id: str, conversation_id: str) -> dict | None:
        from verdict.conversations import validate_conversation_query

        validate_conversation_query(tenant_id, 1, conversation_id)
        with self._lock:
            row = self._conn.execute(
                "SELECT payload, retention_at FROM conversation_snapshots WHERE tenant_id=? AND conversation_id=?",
                (tenant_id, conversation_id),
            ).fetchone()
        if row is None:
            return None
        value = json.loads(row["payload"])
        value["retention_at"] = row["retention_at"]
        return value

    def list_conversations(
        self, tenant_id: str, *, after: str | None = None, limit: int = 20
    ) -> tuple[list[dict], str | None]:
        from verdict.conversations import validate_conversation_query

        validate_conversation_query(tenant_id, limit, after)
        with self._lock:
            rows = self._conn.execute(
                """SELECT payload, retention_at FROM conversation_snapshots
                   WHERE tenant_id=? AND conversation_id>? ORDER BY conversation_id LIMIT ?""",
                (tenant_id, after or "", limit + 1),
            ).fetchall()
        page = []
        for row in rows[:limit]:
            value = json.loads(row["payload"])
            value["retention_at"] = row["retention_at"]
            page.append(value)
        return page, page[-1]["id"] if len(rows) > limit else None

    def load_conversation_comparison_rows(self, query: dict, *, limit: int) -> list[dict]:
        from verdict.conversation_monitoring import validate_storage_query

        value = validate_storage_query(query, limit)
        sql = """
            WITH reference AS (
                SELECT conversation_id,
                       json_extract(payload, '$.event_at') AS event_at,
                       json_extract(payload, '$.revision') AS revision,
                       json_extract(payload, '$.labels') AS labels,
                       json_extract(payload, '$.end_status') AS end_status,
                       json_array_length(payload, '$.input_issues') AS issue_count,
                       (SELECT MIN(CAST(message.key AS INTEGER))
                          FROM json_each(conversation_snapshots.payload, '$.messages') AS message
                         WHERE json_extract(message.value, '$.role')='user'
                           AND json_extract(message.value, '$.status')='completed') AS first_user,
                       (SELECT MAX(CAST(message.key AS INTEGER))
                          FROM json_each(conversation_snapshots.payload, '$.messages') AS message
                         WHERE json_extract(message.value, '$.role')='assistant'
                           AND json_extract(message.value, '$.status')='completed') AS last_assistant
                  FROM conversation_snapshots
                 WHERE tenant_id=? AND json_extract(payload, '$.event_at')>=?
                   AND json_extract(payload, '$.event_at')<?
                 ORDER BY json_extract(payload, '$.event_at'), conversation_id LIMIT ?
            ), current AS (
                SELECT conversation_id,
                       json_extract(payload, '$.event_at') AS event_at,
                       json_extract(payload, '$.revision') AS revision,
                       json_extract(payload, '$.labels') AS labels,
                       json_extract(payload, '$.end_status') AS end_status,
                       json_array_length(payload, '$.input_issues') AS issue_count,
                       (SELECT MIN(CAST(message.key AS INTEGER))
                          FROM json_each(conversation_snapshots.payload, '$.messages') AS message
                         WHERE json_extract(message.value, '$.role')='user'
                           AND json_extract(message.value, '$.status')='completed') AS first_user,
                       (SELECT MAX(CAST(message.key AS INTEGER))
                          FROM json_each(conversation_snapshots.payload, '$.messages') AS message
                         WHERE json_extract(message.value, '$.role')='assistant'
                           AND json_extract(message.value, '$.status')='completed') AS last_assistant
                  FROM conversation_snapshots
                 WHERE tenant_id=? AND json_extract(payload, '$.event_at')>=?
                   AND json_extract(payload, '$.event_at')<?
                 ORDER BY json_extract(payload, '$.event_at'), conversation_id LIMIT ?
            ), selected AS (
                SELECT * FROM reference UNION ALL SELECT * FROM current
            )
            SELECT selected.conversation_id AS id, selected.event_at, selected.revision,
                   selected.labels, selected.end_status, selected.issue_count,
                   selected.first_user, selected.last_assistant,
                   json_extract(grade.payload, '$.status') AS assessment_status,
                   json_extract(grade.payload, '$.rubric.target') AS rubric_target,
                   (SELECT json_extract(definition.value, '$.type')
                      FROM json_each(grade.payload, '$.rubric.dimensions') AS definition
                     WHERE json_extract(definition.value, '$.name')=? LIMIT 1)
                     AS dimension_type,
                   json_extract(grade.payload, ?) AS dimension_state
              FROM selected
              LEFT JOIN conversation_assessments AS grade
                ON grade.tenant_id=? AND grade.conversation_id=selected.conversation_id
               AND grade.evaluator_fingerprint=? AND grade.target_position=-1
               AND grade.revision=selected.revision
             ORDER BY selected.event_at, selected.conversation_id LIMIT ?
        """
        parameters = (
            value["tenant_id"], value["reference_start"], value["reference_end"], limit,
            value["tenant_id"], value["current_start"], value["current_end"], limit,
            value["dimension"], f'$.dimensions."{value["dimension"]}".state',
            value["tenant_id"], value["evaluator_fingerprint"], limit,
        )
        with self._lock:
            return [dict(row) for row in self._conn.execute(sql, parameters).fetchall()]

    def load_matched_conversation_rows(self, query: dict, *, limit: int) -> list[dict]:
        from verdict.matched_conversations import validate_storage_query

        value = validate_storage_query(query, limit)
        sql = """
            WITH selected AS (
                SELECT conversation_id,
                       json_extract(payload, '$.event_at') AS event_at,
                       json_extract(payload, '$.revision') AS revision,
                       json_extract(payload, '$.labels') AS labels,
                       json_extract(payload, '$.end_status') AS end_status,
                       json_array_length(payload, '$.input_issues') AS issue_count,
                       (SELECT MIN(CAST(message.key AS INTEGER))
                          FROM json_each(conversation_snapshots.payload, '$.messages') AS message
                         WHERE json_extract(message.value, '$.role')='user'
                           AND json_extract(message.value, '$.status')='completed') AS first_user,
                       (SELECT MAX(CAST(message.key AS INTEGER))
                          FROM json_each(conversation_snapshots.payload, '$.messages') AS message
                         WHERE json_extract(message.value, '$.role')='assistant'
                           AND json_extract(message.value, '$.status')='completed') AS last_assistant
                  FROM conversation_snapshots
                 WHERE tenant_id=? AND json_extract(payload, '$.event_at')>=?
                   AND json_extract(payload, '$.event_at')<?
                   AND json_extract(payload, ?) IN (?, ?)
                 ORDER BY json_extract(payload, '$.event_at'), conversation_id LIMIT ?
            )
            SELECT selected.conversation_id AS id, selected.event_at, selected.revision,
                   selected.labels, selected.end_status, selected.issue_count,
                   selected.first_user, selected.last_assistant,
                   json_extract(grade.payload, '$.status') AS assessment_status,
                   json_extract(grade.payload, '$.rubric.target') AS rubric_target,
                   (SELECT json_extract(definition.value, '$.type')
                      FROM json_each(grade.payload, '$.rubric.dimensions') AS definition
                     WHERE json_extract(definition.value, '$.name')=? LIMIT 1) AS dimension_type,
                   (SELECT json_extract(definition.value, '$.direction')
                      FROM json_each(grade.payload, '$.rubric.dimensions') AS definition
                     WHERE json_extract(definition.value, '$.name')=? LIMIT 1) AS dimension_direction,
                   (SELECT json_extract(definition.value, '$.min')
                      FROM json_each(grade.payload, '$.rubric.dimensions') AS definition
                     WHERE json_extract(definition.value, '$.name')=? LIMIT 1) AS dimension_min,
                   (SELECT json_type(definition.value, '$.min')
                      FROM json_each(grade.payload, '$.rubric.dimensions') AS definition
                     WHERE json_extract(definition.value, '$.name')=? LIMIT 1) AS dimension_min_type,
                   (SELECT json_extract(definition.value, '$.max')
                      FROM json_each(grade.payload, '$.rubric.dimensions') AS definition
                     WHERE json_extract(definition.value, '$.name')=? LIMIT 1) AS dimension_max,
                   (SELECT json_type(definition.value, '$.max')
                      FROM json_each(grade.payload, '$.rubric.dimensions') AS definition
                     WHERE json_extract(definition.value, '$.name')=? LIMIT 1) AS dimension_max_type,
                   json_extract(grade.payload, ?) AS dimension_state,
                   json_extract(grade.payload, ?) AS dimension_score,
                   json_type(grade.payload, ?) AS dimension_score_type
              FROM selected
              LEFT JOIN conversation_assessments AS grade
                ON grade.tenant_id=? AND grade.conversation_id=selected.conversation_id
               AND grade.evaluator_fingerprint=? AND grade.target_position=-1
               AND grade.revision=selected.revision
             ORDER BY selected.event_at, selected.conversation_id LIMIT ?
        """
        parameters = (
            value["tenant_id"], value["window_start"], value["window_end"],
            f'$.labels."{value["variant_key"]}"', value["left_variant"],
            value["right_variant"], limit,
            value["dimension"], value["dimension"], value["dimension"], value["dimension"],
            value["dimension"], value["dimension"],
            f'$.dimensions."{value["dimension"]}".state',
            f'$.dimensions."{value["dimension"]}".score',
            f'$.dimensions."{value["dimension"]}".score',
            value["tenant_id"], value["evaluator_fingerprint"], limit,
        )
        with self._lock:
            return [dict(row) for row in self._conn.execute(sql, parameters).fetchall()]

    def delete_conversation(self, tenant_id: str, conversation_id: str) -> None:
        from verdict.conversations import validate_conversation_query

        validate_conversation_query(tenant_id, 1, conversation_id)
        with self._lock:
            self._conn.execute(
                "DELETE FROM conversation_snapshots WHERE tenant_id=? AND conversation_id=?",
                (tenant_id, conversation_id),
            )

    def prune_before(self, cutoff_iso: str) -> int:
        from verdict.conversations import retention_cutoff

        conversation_cutoff = retention_cutoff(cutoff_iso)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "DELETE FROM conversation_snapshots WHERE retention_at < ?", (conversation_cutoff,)
                )
                cur = self._conn.execute(
                    "SELECT trace_id FROM traces WHERE started_at < ?",
                    (cutoff_iso,),
                )
                ids = [r["trace_id"] for r in cur.fetchall()]
                for tid in ids:
                    self._conn.execute("DELETE FROM judgments WHERE trace_id = ?", (tid,))
                    self._conn.execute(
                        "UPDATE agent_events SET trace_id = NULL WHERE trace_id = ?",
                        (tid,),
                    )
                self._conn.execute("DELETE FROM traces WHERE started_at < ?", (cutoff_iso,))
                for tid in ids:
                    self._conn.execute(
                        """DELETE FROM spans
                           WHERE trace_id = ?
                             AND NOT EXISTS (
                               SELECT 1 FROM traces
                               WHERE traces.parent_span_id = spans.span_id
                             )""",
                        (tid,),
                    )
                    self._conn.execute(
                        """UPDATE spans SET trace_id = NULL
                           WHERE trace_id = ?
                             AND EXISTS (
                               SELECT 1 FROM traces
                               WHERE traces.parent_span_id = spans.span_id
                             )""",
                        (tid,),
                    )
                self._conn.execute(
                    """DELETE FROM spans
                       WHERE started_at < ?
                         AND (
                           trace_id IS NULL
                           OR NOT EXISTS (
                             SELECT 1 FROM traces
                             WHERE traces.trace_id = spans.trace_id
                           )
                         )
                         AND NOT EXISTS (
                           SELECT 1 FROM traces
                           WHERE traces.parent_span_id = spans.span_id
                         )""",
                    (cutoff_iso,),
                )
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            else:
                self._conn.execute("COMMIT")
        return len(ids)

    # -- Judgments ---------------------------------------------------------

    def insert_judgment(self, judgment: Judgment) -> None:
        sanitize_judgment(judgment)
        dims_payload = [asdict(d) for d in judgment.dimensions]
        with self._lock:
            self._conn.execute(
                """INSERT OR REPLACE INTO judgments (
                    judgment_id, trace_id, rubric_name, rubric_version, created_at,
                    judge_models_json, dimensions_json, position_swap_consistent,
                    evaluator_provider, evaluator_config_json,
                    evaluator_fingerprint, expected_dimensions_json, status, error,
                    local_recent_evidence_fingerprint
                ) VALUES (
                    :judgment_id, :trace_id, :rubric_name, :rubric_version, :created_at,
                    :judge_models_json, :dimensions_json, :position_swap_consistent,
                    :evaluator_provider, :evaluator_config_json,
                    :evaluator_fingerprint, :expected_dimensions_json, :status, :error,
                    :evaluated_trace_fingerprint
                )""",
                {
                    "judgment_id": judgment.judgment_id,
                    "trace_id": judgment.trace_id,
                    "evaluated_trace_fingerprint": judgment.evaluated_trace_fingerprint,
                    "rubric_name": judgment.rubric_name,
                    "rubric_version": judgment.rubric_version,
                    "created_at": _iso(judgment.created_at),
                    "judge_models_json": json.dumps(judgment.judge_models),
                    "dimensions_json": json.dumps(dims_payload),
                    "position_swap_consistent": (
                        None
                        if judgment.position_swap_consistent is None
                        else int(judgment.position_swap_consistent)
                    ),
                    "evaluator_provider": judgment.evaluator_provider,
                    "evaluator_config_json": json.dumps(judgment.evaluator_config, sort_keys=True),
                    "evaluator_fingerprint": judgment.evaluator_fingerprint,
                    "expected_dimensions_json": json.dumps(judgment.expected_dimensions),
                    "status": judgment.status.value,
                    "error": judgment.error,
                },
            )

    def _row_to_judgment(self, row: sqlite3.Row) -> Judgment:
        dims_raw = json.loads(row["dimensions_json"]) if row["dimensions_json"] else []
        dims = [
            DimensionScore(
                name=d["name"],
                verdict=Verdict(d["verdict"]),
                reasoning=d.get("reasoning", ""),
                judge_model=d.get("judge_model", ""),
            )
            for d in dims_raw
        ]
        swap = row["position_swap_consistent"]
        return Judgment(
            judgment_id=row["judgment_id"],
            trace_id=row["trace_id"],
            rubric_name=row["rubric_name"] if row["rubric_name"] is not None else "default",
            rubric_version=row["rubric_version"] if row["rubric_version"] is not None else "1",
            created_at=_parse_iso(row["created_at"]) or datetime.now(timezone.utc),
            judge_models=json.loads(row["judge_models_json"]) if row["judge_models_json"] else [],
            dimensions=dims,
            evaluator_provider=row["evaluator_provider"] or "",
            evaluator_config=(
                json.loads(row["evaluator_config_json"]) if row["evaluator_config_json"] is not None else {}
            ),
            evaluator_fingerprint=row["evaluator_fingerprint"] or "",
            expected_dimensions=(
                json.loads(row["expected_dimensions_json"])
                if row["expected_dimensions_json"]
                else []
            ),
            status=JudgmentStatus(row["status"] or "completed"),
            error=row["error"],
            position_swap_consistent=None if swap is None else bool(swap),
            evaluated_trace_fingerprint=row["local_recent_evidence_fingerprint"],
        )

    def list_judgments_for_cluster(
        self,
        cluster_id: str,
        *,
        since_iso: str | None = None,
        limit: int = 1000,
    ) -> list[Judgment]:
        params: list[object] = [cluster_id]
        clause = ""
        if since_iso is not None:
            clause = " AND j.created_at >= ?"
            params.append(since_iso)
        params.append(limit)
        with self._lock:
            cur = self._conn.execute(
                f"""SELECT j.* FROM current_judgments j
                    JOIN traces t ON j.trace_id = t.trace_id
                    WHERE t.cluster_id = ?{clause}
                    ORDER BY j.created_at DESC LIMIT ?""",
                params,
            )
            rows = cur.fetchall()
        return [self._row_to_judgment(r) for r in rows]

    def list_judgments_for_trace(
        self,
        trace_id: str,
        *,
        limit: int = 100,
        include_stale: bool = False,
    ) -> list[Judgment]:
        if not isinstance(trace_id, str) or not trace_id or not 1 <= limit <= 10_000:
            raise ValueError("invalid trace judgment query")
        with self._lock:
            if include_stale:
                owner = self.trace_owner(trace_id)
                if owner is None:
                    return []
                rows = self._conn.execute(
                    "SELECT j.* FROM judgments j JOIN traces t ON t.trace_id=j.trace_id "
                    "WHERE j.trace_id=? AND j.local_recent_evidence_fingerprint LIKE ? "
                    "AND COALESCE(NULLIF(t.tenant_id,''),'__verdict_local__')=? "
                    "ORDER BY j.created_at DESC, j.judgment_id DESC LIMIT ?",
                    (trace_id, trace_evaluation_owner_prefix(owner) + "%", owner, limit),
                ).fetchall()
                return [self._row_to_judgment(row) for row in rows]
            rows = self._conn.execute(
                "SELECT * FROM current_judgments WHERE trace_id=? "
                "ORDER BY created_at DESC, judgment_id DESC LIMIT ?",
                (trace_id, limit),
            ).fetchall()
        return [self._row_to_judgment(row) for row in rows]

    def list_latest_judgments_for_evaluator(
        self,
        tenant_id: str,
        evaluator_fingerprint: str,
        *,
        limit: int = 100_000,
    ) -> list[Judgment]:
        _validate_evaluator_judgment_query(tenant_id, evaluator_fingerprint, limit)
        with self._lock:
            rows = self._conn.execute(
                f"""SELECT * FROM (
                       SELECT j.*, ROW_NUMBER() OVER (
                           PARTITION BY j.trace_id
                           ORDER BY CASE WHEN j.status='completed' THEN 1 ELSE 0 END DESC,
                             j.created_at DESC,j.judgment_id DESC
                       ) AS evaluator_rank
                       FROM current_judgments j JOIN traces t ON t.trace_id=j.trace_id
                       WHERE {_trace_tenant_clause(tenant_id, "t.tenant_id")}
                         AND j.evaluator_fingerprint=?
                   ) latest
                   WHERE evaluator_rank=1
                   ORDER BY created_at DESC,judgment_id DESC LIMIT ?""",  # nosec B608
                (tenant_id, evaluator_fingerprint, limit),
            ).fetchall()
        return [self._row_to_judgment(row) for row in rows]

    def has_completed_judgment(
        self,
        trace_id: str,
        evaluator_fingerprint: str,
    ) -> bool:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM current_judgments WHERE trace_id=? "
                "AND evaluator_fingerprint=? AND status=?",
                (trace_id, evaluator_fingerprint, JudgmentStatus.COMPLETED.value),
            )
            for row in rows:
                try:
                    self._row_to_judgment(row)
                except (ValueError, TypeError, KeyError):
                    continue
                return True
        return False

    # -- Evaluator health -------------------------------------------------

    def insert_evaluator_health(self, record: EvaluatorHealthRecord) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO evaluator_health (
                    health_id, evaluated_at, evaluator_fingerprint, tenant_id,
                    sentinel_set_name, sentinel_set_fingerprint,
                    correct_examples, total_examples, example_agreement,
                    example_confidence_low, example_confidence_high,
                    correct_labels, total_labels, label_agreement,
                    status, error_count, method_version
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (health_id) DO UPDATE SET
                    evaluated_at=excluded.evaluated_at,
                    evaluator_fingerprint=excluded.evaluator_fingerprint,
                    sentinel_set_name=excluded.sentinel_set_name,
                    sentinel_set_fingerprint=excluded.sentinel_set_fingerprint,
                    correct_examples=excluded.correct_examples,
                    total_examples=excluded.total_examples,
                    example_agreement=excluded.example_agreement,
                    example_confidence_low=excluded.example_confidence_low,
                    example_confidence_high=excluded.example_confidence_high,
                    correct_labels=excluded.correct_labels,
                    total_labels=excluded.total_labels,
                    label_agreement=excluded.label_agreement,
                    status=excluded.status,
                    error_count=excluded.error_count,
                    method_version=excluded.method_version
                WHERE evaluator_health.tenant_id IS excluded.tenant_id""",
                (
                    record.health_id,
                    _iso(record.evaluated_at),
                    record.evaluator_fingerprint,
                    record.tenant_id,
                    record.sentinel_set_name,
                    record.sentinel_set_fingerprint,
                    record.correct_examples,
                    record.total_examples,
                    record.example_agreement,
                    record.example_confidence_low,
                    record.example_confidence_high,
                    record.correct_labels,
                    record.total_labels,
                    record.label_agreement,
                    record.status.value,
                    record.error_count,
                    record.method_version,
                ),
            )

    def list_evaluator_health(
        self,
        *,
        evaluator_fingerprint: str | None = None,
        tenant_id: str | None = None,
        limit: int = 100,
    ) -> list[EvaluatorHealthRecord]:
        conditions: list[str] = []
        params: list[object] = []
        if evaluator_fingerprint is not None:
            conditions.append("evaluator_fingerprint = ?")
            params.append(evaluator_fingerprint)
        if tenant_id is not None:
            conditions.append("tenant_id = ?")
            params.append(tenant_id)
        where = "WHERE " + " AND ".join(conditions) if conditions else ""
        params.append(limit)
        with self._lock:
            # Conditions are fixed strings; filter values and limit are bound.
            sql = (
                f"SELECT * FROM evaluator_health {where} "  # nosec B608
                "ORDER BY evaluated_at DESC LIMIT ?"
            )
            rows = self._conn.execute(
                sql,
                params,
            ).fetchall()
        records = []
        for row in rows:
            method_version = row["method_version"] or "1"
            legacy = method_version == "1"
            row_keys = set(row.keys())
            records.append(
                EvaluatorHealthRecord(
                    health_id=row["health_id"],
                    evaluated_at=_parse_iso(row["evaluated_at"]) or datetime.now(timezone.utc),
                    evaluator_fingerprint=row["evaluator_fingerprint"],
                    sentinel_set_name=row["sentinel_set_name"] or "",
                    sentinel_set_fingerprint=row["sentinel_set_fingerprint"],
                    correct_examples=0 if legacy else row["correct_examples"],
                    total_examples=0 if legacy else row["total_examples"],
                    example_agreement=None if legacy else row["example_agreement"],
                    example_confidence_low=(None if legacy else row["example_confidence_low"]),
                    example_confidence_high=(None if legacy else row["example_confidence_high"]),
                    correct_labels=row["correct_labels"],
                    total_labels=row["total_labels"],
                    label_agreement=(
                        row["agreement"]
                        if legacy and "agreement" in row_keys
                        else row["label_agreement"]
                    ),
                    status=(
                        EvaluatorHealthStatus.INSUFFICIENT_DATA
                        if legacy
                        else EvaluatorHealthStatus(row["status"])
                    ),
                    error_count=row["error_count"],
                    method_version=method_version,
                    tenant_id=row["tenant_id"],
                )
            )
        return records

    # -- Drift signals -----------------------------------------------------

    @staticmethod
    def _drift_signal_params(signal: DriftSignal) -> dict[str, object]:
        return {
            "signal_id": signal.signal_id,
            "detected_at": _iso(signal.detected_at),
            "cluster_id": signal.cluster_id,
            "dimension": signal.dimension,
            "direction": signal.direction.value,
            "evaluator_fingerprint": signal.evaluator_fingerprint,
            "run_id": signal.run_id or None,
            "statistic_name": signal.statistic_name,
            "statistic_value": signal.statistic_value,
            "p_value": signal.p_value,
            "p_value_adjusted": signal.p_value_adjusted,
            "effect_size_cohens_d": signal.effect_size_cohens_d,
            "effect_size_cliffs_delta": signal.effect_size_cliffs_delta,
            "wasserstein_distance": signal.wasserstein_distance,
            "psi": signal.psi,
            "sample_size_current": signal.sample_size_current,
            "sample_size_baseline": signal.sample_size_baseline,
            "contributing_layers_json": json.dumps(signal.contributing_layers),
            "example_trace_ids_json": json.dumps(signal.example_trace_ids),
            "recommended_action": signal.recommended_action,
        }

    def _insert_drift_signal_locked(self, signal: DriftSignal) -> None:
        self._conn.execute(
            """INSERT OR REPLACE INTO drift_signals (
                signal_id, detected_at, cluster_id, dimension, direction,
                evaluator_fingerprint, run_id,
                statistic_name, statistic_value, p_value, p_value_adjusted,
                effect_size_cohens_d, effect_size_cliffs_delta,
                wasserstein_distance, psi,
                sample_size_current, sample_size_baseline,
                contributing_layers_json, example_trace_ids_json, recommended_action
            ) VALUES (
                :signal_id, :detected_at, :cluster_id, :dimension, :direction,
                :evaluator_fingerprint, :run_id,
                :statistic_name, :statistic_value, :p_value, :p_value_adjusted,
                :effect_size_cohens_d, :effect_size_cliffs_delta,
                :wasserstein_distance, :psi,
                :sample_size_current, :sample_size_baseline,
                :contributing_layers_json, :example_trace_ids_json, :recommended_action
            )""",
            self._drift_signal_params(signal),
        )

    def insert_drift_signal(self, signal: DriftSignal) -> None:
        with self._lock:
            self._insert_drift_signal_locked(signal)

    def replace_drift_run(
        self,
        run: DriftRun,
        signals: list[DriftSignal],
    ) -> None:
        _validate_drift_run_snapshot(run, signals)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self._conn.execute(
                    "SELECT evaluator_fingerprint FROM drift_runs WHERE run_id = ?",
                    (run.run_id,),
                ).fetchone()
                if existing and existing["evaluator_fingerprint"] != run.evaluator_fingerprint:
                    raise ValueError("run_id already belongs to another evaluator")
                for signal in signals:
                    owner = self._conn.execute(
                        "SELECT run_id FROM drift_signals WHERE signal_id = ?",
                        (signal.signal_id,),
                    ).fetchone()
                    if owner and owner["run_id"] and owner["run_id"] != run.run_id:
                        raise ValueError("signal_id already belongs to another drift run")
                self._conn.execute(
                    """INSERT INTO drift_runs (
                        run_id, analysis_time, completed_at,
                        evaluator_fingerprint, signal_count
                    ) VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(run_id) DO UPDATE SET
                        analysis_time = excluded.analysis_time,
                        completed_at = excluded.completed_at,
                        evaluator_fingerprint = excluded.evaluator_fingerprint,
                        signal_count = excluded.signal_count""",
                    (
                        run.run_id,
                        _iso(run.analysis_time),
                        _iso(run.completed_at),
                        run.evaluator_fingerprint,
                        run.signal_count,
                    ),
                )
                self._conn.execute("DELETE FROM drift_signals WHERE run_id = ?", (run.run_id,))
                for signal in signals:
                    self._insert_drift_signal_locked(signal)
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def get_latest_drift_run_snapshot(
        self,
        evaluator_fingerprint: str,
    ) -> tuple[DriftRun, list[DriftSignal]] | None:
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                row = self._conn.execute(
                    """SELECT * FROM drift_runs
                       WHERE evaluator_fingerprint = ?
                       ORDER BY analysis_time DESC, completed_at DESC, run_id DESC
                       LIMIT 1""",
                    (evaluator_fingerprint,),
                ).fetchone()
                if row is None:
                    self._conn.execute("COMMIT")
                    return None
                signal_rows = self._conn.execute(
                    "SELECT * FROM drift_signals WHERE run_id = ? ORDER BY signal_id",
                    (row["run_id"],),
                ).fetchall()
                run = DriftRun(
                    run_id=row["run_id"],
                    analysis_time=_parse_iso(row["analysis_time"]) or datetime.now(timezone.utc),
                    completed_at=_parse_iso(row["completed_at"]) or datetime.now(timezone.utc),
                    evaluator_fingerprint=row["evaluator_fingerprint"],
                    signal_count=row["signal_count"],
                )
                signals = [self._row_to_drift_signal(item) for item in signal_rows]
                if len(signals) != run.signal_count:
                    raise RuntimeError("stored drift run signal_count is inconsistent")
                self._conn.execute("COMMIT")
                return run, signals
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def delete_drift_signals_between(
        self,
        start: datetime,
        end: datetime,
        *,
        evaluator_fingerprint: str | None = None,
    ) -> None:
        with self._lock:
            match_sql = "detected_at >= ? AND detected_at < ?"
            params: tuple = (_iso(start), _iso(end))
            if evaluator_fingerprint is not None:
                match_sql += " AND evaluator_fingerprint = ?"
                params += (evaluator_fingerprint,)
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                run_ids = [
                    row["run_id"]
                    for row in self._conn.execute(
                        f"SELECT DISTINCT run_id FROM drift_signals "  # nosec B608
                        f"WHERE {match_sql} AND run_id IS NOT NULL "
                        "AND run_id <> ''",
                        params,
                    ).fetchall()
                ]
                for run_id in run_ids:
                    self._conn.execute("DELETE FROM drift_signals WHERE run_id = ?", (run_id,))
                    self._conn.execute("DELETE FROM drift_runs WHERE run_id = ?", (run_id,))
                self._conn.execute(
                    f"DELETE FROM drift_signals WHERE {match_sql} "  # nosec B608
                    "AND (run_id IS NULL OR run_id = '')",
                    params,
                )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def list_drift_signals(self, *, limit: int = 100) -> list[DriftSignal]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT * FROM drift_signals ORDER BY detected_at DESC LIMIT ?",
                (limit,),
            )
            rows = cur.fetchall()
        return [self._row_to_drift_signal(r) for r in rows]

    def _row_to_drift_signal(self, r: sqlite3.Row) -> DriftSignal:
        def _get(row, key, default=0.0):
            try:
                value = row[key]
                return value if value is not None else default
            except (IndexError, KeyError):
                return default

        return DriftSignal(
            signal_id=r["signal_id"],
            detected_at=_parse_iso(r["detected_at"]) or datetime.now(timezone.utc),
            cluster_id=r["cluster_id"] or "",
            dimension=r["dimension"] or "",
            direction=DriftDirection(r["direction"] or "change"),
            evaluator_fingerprint=_get(r, "evaluator_fingerprint", ""),
            run_id=_get(r, "run_id", ""),
            statistic_name=r["statistic_name"] or "",
            statistic_value=r["statistic_value"] or 0.0,
            p_value=r["p_value"] or 1.0,
            p_value_adjusted=r["p_value_adjusted"] or 1.0,
            effect_size_cohens_d=r["effect_size_cohens_d"] or 0.0,
            effect_size_cliffs_delta=_get(r, "effect_size_cliffs_delta", 0.0),
            wasserstein_distance=_get(r, "wasserstein_distance", 0.0),
            psi=_get(r, "psi", 0.0),
            sample_size_current=r["sample_size_current"] or 0,
            sample_size_baseline=r["sample_size_baseline"] or 0,
            contributing_layers=json.loads(r["contributing_layers_json"])
            if r["contributing_layers_json"]
            else [],
            example_trace_ids=json.loads(r["example_trace_ids_json"])
            if r["example_trace_ids_json"]
            else [],
            recommended_action=r["recommended_action"] or "",
        )

    # -- Spans -------------------------------------------------------------

    def insert_span(self, span: SpanRecord) -> None:
        sanitize_span(span)
        with self._lock:
            written = self._conn.execute(
                """INSERT INTO spans (
                    span_id, name, trace_id, tenant_id, parent_name, started_at,
                    ended_at, duration_ms, attributes_json, error
                ) VALUES (
                    :span_id, :name, :trace_id, :tenant_id, :parent_name, :started_at,
                    :ended_at, :duration_ms, :attributes_json, :error
                ) ON CONFLICT(span_id) DO UPDATE SET
                    name = excluded.name,
                    trace_id = excluded.trace_id,
                    tenant_id = excluded.tenant_id,
                    parent_name = excluded.parent_name,
                    started_at = excluded.started_at,
                    ended_at = excluded.ended_at,
                    duration_ms = excluded.duration_ms,
                    attributes_json = excluded.attributes_json,
                    error = excluded.error
                WHERE COALESCE(NULLIF(spans.tenant_id,''),'__verdict_local__') =
                      COALESCE(NULLIF(excluded.tenant_id,''),'__verdict_local__')""",
                {
                    "span_id": span.span_id,
                    "name": span.name,
                    "trace_id": span.trace_id,
                    "tenant_id": span.tenant_id,
                    "parent_name": span.parent_name,
                    "started_at": _iso(span.started_at),
                    "ended_at": _iso(span.ended_at),
                    "duration_ms": span.duration_ms,
                    "attributes_json": json.dumps(span.attributes),
                    "error": span.error,
                },
            )
            if written.rowcount != 1:
                raise ValueError("span identity belongs to another tenant")

    def _row_to_span(self, row: sqlite3.Row) -> SpanRecord:
        return SpanRecord(
            span_id=row["span_id"],
            name=row["name"] or "",
            trace_id=row["trace_id"],
            tenant_id=row["tenant_id"],
            parent_name=row["parent_name"],
            started_at=_parse_iso(row["started_at"]) or datetime.now(timezone.utc),
            ended_at=_parse_iso(row["ended_at"]),
            duration_ms=row["duration_ms"],
            attributes=json.loads(row["attributes_json"]) if row["attributes_json"] else {},
            error=row["error"],
        )

    def list_spans(self, *, trace_id: str | None = None, limit: int = 100,
                   tenant_id: str | None = None, span_id: str | None = None) -> list[SpanRecord]:
        clauses = []
        params: list[object] = []
        if trace_id is not None:
            clauses.append("trace_id = ?")
            params.append(trace_id)
        if tenant_id is not None:
            clauses.append("tenant_id = ?")
            params.append(tenant_id)
        if span_id is not None:
            clauses.append("span_id = ?")
            params.append(span_id)
        where = "WHERE " + " AND ".join(clauses) if clauses else ""
        params.append(limit)
        with self._lock:
            cur = self._conn.execute(
                f"SELECT * FROM spans {where} ORDER BY started_at DESC LIMIT ?",
                params,
            )
            rows = cur.fetchall()
        return [self._row_to_span(r) for r in rows]

    # -- Cluster registry --------------------------------------------------

    def save_cluster_registry(self, version: str, payload_json: str) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT OR REPLACE INTO cluster_registries (version, payload_json, updated_at)
                   VALUES (?, ?, ?)""",
                (version, payload_json, _iso(datetime.now(timezone.utc))),
            )

    def load_cluster_registry(self, version: str) -> str | None:
        with self._lock:
            cur = self._conn.execute(
                "SELECT payload_json FROM cluster_registries WHERE version = ?",
                (version,),
            )
            row = cur.fetchone()
        return row["payload_json"] if row else None

    # -- Versioned cluster registry ---------------------------------------

    @staticmethod
    def _row_to_cluster_version(row: sqlite3.Row) -> ClusterRegistryVersion:
        return ClusterRegistryVersion(
            tenant_id=row["tenant_id"],
            version_id=row["version_id"],
            parent_version_id=row["parent_version_id"],
            strategy=row["strategy"],
            cutoff=_parse_iso(row["cutoff"]) or datetime.now(timezone.utc),
            lookback_days=row["lookback_days"],
            fit_definition_json=row["fit_definition_json"],
            fit_definition_fingerprint=row["fit_definition_fingerprint"],
            preview_report_json=row["preview_report_json"],
            created_at=_parse_iso(row["created_at"]) or datetime.now(timezone.utc),
            created_by=row["created_by"],
        )

    @staticmethod
    def _row_to_registry_cluster(row: sqlite3.Row) -> ClusterRegistryCluster:
        return ClusterRegistryCluster(
            tenant_id=row["tenant_id"],
            version_id=row["version_id"],
            cluster_id=row["cluster_id"],
            kind=row["kind"],
            centroid=json.loads(row["centroid_json"]) if row["centroid_json"] else None,
            radius=row["radius"],
            member_count=row["member_count"],
            outlier_count=row["outlier_count"],
        )

    @staticmethod
    def _row_to_cluster_assignment(row: sqlite3.Row) -> TraceClusterAssignment:
        return TraceClusterAssignment(
            tenant_id=row["tenant_id"],
            version_id=row["version_id"],
            trace_id=row["trace_id"],
            origin=row["origin"],
            status=row["status"],
            cluster_id=row["cluster_id"],
            cluster_kind=row["cluster_kind"],
            reason=row["reason"],
            distance=row["distance"],
            assigned_at=_parse_iso(row["assigned_at"]) or datetime.now(timezone.utc),
        )

    @staticmethod
    def _row_to_cluster_identity(row: sqlite3.Row) -> ClusterIdentity:
        return ClusterIdentity(
            tenant_id=row["tenant_id"],
            cluster_id=row["cluster_id"],
            kind=row["kind"],
            lifecycle=row["lifecycle"],
            explicit_key=row["explicit_key"],
            display_name=row["display_name"],
            last_model_fingerprint=row["last_model_fingerprint"],
            last_centroid=(
                json.loads(row["last_centroid_json"]) if row["last_centroid_json"] else None
            ),
            last_version_id=row["last_version_id"],
            created_at=_parse_iso(row["created_at"]) or datetime.now(timezone.utc),
            created_by=row["created_by"],
            updated_at=_parse_iso(row["updated_at"]) or datetime.now(timezone.utc),
            updated_by=row["updated_by"],
        )

    @staticmethod
    def _row_to_cluster_event(row: sqlite3.Row) -> ClusterRegistryEvent:
        return ClusterRegistryEvent(
            tenant_id=row["tenant_id"],
            event_id=row["event_id"],
            action=row["action"],
            from_version_id=row["from_version_id"],
            to_version_id=row["to_version_id"],
            pointer_generation=row["pointer_generation"],
            created_at=_parse_iso(row["created_at"]) or datetime.now(timezone.utc),
            actor=row["actor"],
            details_json=row["details_json"],
        )

    def insert_cluster_preview(
        self,
        version: ClusterRegistryVersion,
        identities: list[ClusterIdentity],
        clusters: list[ClusterRegistryCluster],
        assignments: list[TraceClusterAssignment],
    ) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "INSERT OR IGNORE INTO active_cluster_registry "
                    "(tenant_id,version_id,generation) VALUES (?,NULL,0)",
                    (version.tenant_id,),
                )
                for identity in identities:
                    if (
                        identity.tenant_id != version.tenant_id
                        or identity.lifecycle != "provisional"
                    ):
                        raise ValueError("cluster preview tenant mismatch")
                    self._conn.execute(
                        """INSERT OR IGNORE INTO cluster_identities (
                            tenant_id,cluster_id,kind,lifecycle,explicit_key,display_name,
                            last_model_fingerprint,last_centroid_json,last_version_id,
                            created_at,created_by,updated_at,updated_by
                        ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            identity.tenant_id,
                            identity.cluster_id,
                            identity.kind,
                            identity.lifecycle,
                            identity.explicit_key,
                            identity.display_name,
                            identity.last_model_fingerprint,
                            json.dumps(identity.last_centroid) if identity.last_centroid else None,
                            identity.last_version_id,
                            _iso(identity.created_at),
                            identity.created_by,
                            _iso(identity.updated_at),
                            identity.updated_by,
                        ),
                    )
                    row = self._conn.execute(
                        "SELECT kind,explicit_key FROM cluster_identities "
                        "WHERE tenant_id=? AND cluster_id=?",
                        (identity.tenant_id, identity.cluster_id),
                    ).fetchone()
                    if row is None or (row["kind"], row["explicit_key"]) != (
                        identity.kind,
                        identity.explicit_key,
                    ):
                        raise ValueError("cluster identity conflict")
                self._conn.execute(
                    """INSERT INTO cluster_registry_versions (
                        tenant_id,version_id,parent_version_id,strategy,cutoff,
                        lookback_days,fit_definition_json,fit_definition_fingerprint,
                        preview_report_json,created_at,created_by
                    ) VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                    (
                        version.tenant_id,
                        version.version_id,
                        version.parent_version_id,
                        version.strategy,
                        _iso(version.cutoff),
                        version.lookback_days,
                        version.fit_definition_json,
                        version.fit_definition_fingerprint,
                        version.preview_report_json,
                        _iso(version.created_at),
                        version.created_by,
                    ),
                )
                for cluster in clusters:
                    if (
                        cluster.tenant_id != version.tenant_id
                        or cluster.version_id != version.version_id
                    ):
                        raise ValueError("cluster preview version mismatch")
                    self._conn.execute(
                        """INSERT INTO cluster_registry_clusters (
                            tenant_id,version_id,cluster_id,kind,centroid_json,radius,
                            member_count,outlier_count
                        ) VALUES (?,?,?,?,?,?,?,?)""",
                        (
                            cluster.tenant_id,
                            cluster.version_id,
                            cluster.cluster_id,
                            cluster.kind,
                            json.dumps(cluster.centroid) if cluster.centroid is not None else None,
                            cluster.radius,
                            cluster.member_count,
                            cluster.outlier_count,
                        ),
                    )
                self._insert_cluster_assignments_locked(
                    version.tenant_id,
                    assignments,
                    expected_version_id=version.version_id,
                )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def get_cluster_registry_version(
        self,
        authorized_tenant: str,
        version_id: str,
    ) -> ClusterRegistryVersion | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM cluster_registry_versions WHERE tenant_id=? AND version_id=?",
                (authorized_tenant, version_id),
            ).fetchone()
        return self._row_to_cluster_version(row) if row else None

    def list_cluster_registry_clusters(
        self,
        authorized_tenant: str,
        version_id: str,
    ) -> list[ClusterRegistryCluster]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM cluster_registry_clusters WHERE tenant_id=? AND version_id=? "
                "ORDER BY cluster_id",
                (authorized_tenant, version_id),
            ).fetchall()
        return [self._row_to_registry_cluster(row) for row in rows]

    def _insert_cluster_assignments_locked(
        self,
        authorized_tenant: str,
        assignments: list[TraceClusterAssignment],
        *,
        expected_version_id: str | None = None,
    ) -> None:
        for assignment in assignments:
            if assignment.tenant_id != authorized_tenant or (
                expected_version_id is not None and assignment.version_id != expected_version_id
            ):
                raise ValueError("cluster assignment tenant mismatch")
            stale_local = self._conn.execute(
                "SELECT 1 FROM traces t JOIN local_recent_trace_evidence r "
                "ON r.trace_id=t.trace_id WHERE t.tenant_id=? AND t.trace_id=? "
                "AND t.prompt_redacted IS NULL LIMIT 1",
                (authorized_tenant, assignment.trace_id),
            ).fetchone()
            if stale_local is not None:
                raise ValueError("local_source_registry_conflict")
            self._conn.execute(
                """INSERT OR IGNORE INTO trace_cluster_assignments (
                    tenant_id,version_id,trace_id,origin,status,cluster_id,
                    cluster_kind,reason,distance,assigned_at
                ) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                (
                    assignment.tenant_id,
                    assignment.version_id,
                    assignment.trace_id,
                    assignment.origin,
                    assignment.status,
                    assignment.cluster_id,
                    assignment.cluster_kind,
                    assignment.reason,
                    assignment.distance,
                    _iso(assignment.assigned_at),
                ),
            )
            row = self._conn.execute(
                "SELECT * FROM trace_cluster_assignments "
                "WHERE tenant_id=? AND version_id=? AND trace_id=?",
                (assignment.tenant_id, assignment.version_id, assignment.trace_id),
            ).fetchone()
            if row is None or self._row_to_cluster_assignment(row) != assignment:
                raise ValueError("immutable assignment conflict")

    def insert_trace_cluster_assignments(
        self,
        authorized_tenant: str,
        assignments: list[TraceClusterAssignment],
    ) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._insert_cluster_assignments_locked(authorized_tenant, assignments)
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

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
        sql = (
            "SELECT * FROM trace_cluster_assignments WHERE tenant_id=? AND version_id=? "
            "ORDER BY trace_id"
        )
        params: tuple[object, ...] = (authorized_tenant, version_id)
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params += (limit, offset)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_cluster_assignment(row) for row in rows]

    def list_judgments_for_registry_cluster(
        self,
        authorized_tenant: str,
        version_id: str,
        cluster_id: str,
        *,
        limit: int = 1_000,
    ) -> list[Judgment]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT j.* FROM current_judgments j JOIN trace_cluster_assignments a
                  ON a.trace_id=j.trace_id WHERE a.tenant_id=? AND a.version_id=?
                  AND a.status='assigned' AND a.cluster_id=?
                  ORDER BY j.created_at DESC LIMIT ?""",
                (authorized_tenant, version_id, cluster_id, limit),
            ).fetchall()
        return [self._row_to_judgment(row) for row in rows]

    def insert_cluster_registry_event(self, event: ClusterRegistryEvent) -> None:
        with self._lock:
            self._conn.execute(
                """INSERT INTO cluster_registry_events (
                    tenant_id,event_id,action,from_version_id,to_version_id,
                    pointer_generation,created_at,actor,details_json
                ) VALUES (?,?,?,?,?,?,?,?,?)""",
                (
                    event.tenant_id,
                    event.event_id,
                    event.action,
                    event.from_version_id,
                    event.to_version_id,
                    event.pointer_generation,
                    _iso(event.created_at),
                    event.actor,
                    event.details_json,
                ),
            )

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
        params: list[object] = [authorized_tenant]
        where = "tenant_id=?"
        if version_id is not None:
            where += " AND (from_version_id=? OR to_version_id=?)"
            params.extend([version_id, version_id])
        with self._lock:
            sql = (
                f"SELECT * FROM cluster_registry_events WHERE {where} "  # nosec B608
                "ORDER BY created_at,event_id"
            )
            if limit is not None:
                sql += " LIMIT ? OFFSET ?"
                params.extend([limit, offset])
            rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_cluster_event(row) for row in rows]

    def get_active_cluster_registry(
        self,
        authorized_tenant: str,
    ) -> ActiveClusterRegistry:
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO active_cluster_registry "
                "(tenant_id,version_id,generation) VALUES (?,NULL,0)",
                (authorized_tenant,),
            )
            row = self._conn.execute(
                "SELECT * FROM active_cluster_registry WHERE tenant_id=?",
                (authorized_tenant,),
            ).fetchone()
        return ActiveClusterRegistry(
            row["tenant_id"],
            row["version_id"],
            row["generation"],
            _parse_iso(row["activated_at"]),
            row["activated_by"],
        )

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
        now = datetime.now(timezone.utc)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "INSERT OR IGNORE INTO active_cluster_registry "
                    "(tenant_id,version_id,generation) VALUES (?,NULL,0)",
                    (authorized_tenant,),
                )
                pointer = self._conn.execute(
                    "SELECT * FROM active_cluster_registry WHERE tenant_id=?",
                    (authorized_tenant,),
                ).fetchone()
                if pointer["generation"] != expected_generation:
                    raise ValueError("cluster registry generation conflict")
                version = self._conn.execute(
                    "SELECT * FROM cluster_registry_versions WHERE tenant_id=? AND version_id=?",
                    (authorized_tenant, version_id),
                ).fetchone()
                if version is None:
                    raise ValueError("unknown cluster registry version")
                if action == "activated" and version["parent_version_id"] != pointer["version_id"]:
                    raise ValueError("cluster registry parent conflict")
                validation = self._conn.execute(
                    """SELECT action FROM cluster_registry_events
                       WHERE tenant_id=? AND to_version_id=?
                         AND action IN ('validated','validation_failed')
                       ORDER BY created_at DESC,event_id DESC LIMIT 1""",
                    (authorized_tenant, version_id),
                ).fetchone()
                if validation is None or validation["action"] != "validated":
                    raise ValueError("cluster registry version is not validated")
                config = json.loads(version["fit_definition_json"]).get("config", {})
                candidate_ids = [
                    row[0]
                    for row in self._conn.execute(
                        "SELECT trace_id FROM trace_cluster_assignments "
                        "WHERE tenant_id=? AND version_id=? AND origin='fit'",
                        (authorized_tenant, version_id),
                    ).fetchall()
                ]
                if (
                    len(candidate_ids) > config.get("max_fit_candidates", 50_000)
                    or cluster_candidate_digest(candidate_ids) != expected_candidate_digest
                ):
                    raise ValueError("cluster registry coverage changed")
                identity_counts = dict(
                    self._conn.execute(
                        """SELECT kind,COUNT(*) FROM cluster_identities i
                       WHERE tenant_id=? AND (lifecycle='active' OR EXISTS (
                         SELECT 1 FROM cluster_registry_clusters c
                         WHERE c.tenant_id=i.tenant_id AND c.cluster_id=i.cluster_id
                           AND c.version_id=?)) GROUP BY kind""",
                        (authorized_tenant, version_id),
                    ).fetchall()
                )
                if identity_counts.get("explicit", 0) > config.get(
                    "max_explicit_identities_per_tenant", 10_000
                ) or identity_counts.get("semantic", 0) > config.get(
                    "max_semantic_identities_per_tenant", 5_000
                ):
                    raise ValueError("identity_limit")
                generation = expected_generation + 1
                event = ClusterRegistryEvent(
                    tenant_id=authorized_tenant,
                    action=action,
                    from_version_id=pointer["version_id"],
                    to_version_id=version_id,
                    pointer_generation=generation,
                    created_at=now,
                    actor=actor,
                )
                self._conn.execute(
                    """INSERT INTO cluster_registry_events (
                        tenant_id,event_id,action,from_version_id,to_version_id,
                        pointer_generation,created_at,actor,details_json
                    ) VALUES (?,?,?,?,?,?,?,?,?)""",
                    (
                        event.tenant_id,
                        event.event_id,
                        event.action,
                        event.from_version_id,
                        event.to_version_id,
                        event.pointer_generation,
                        _iso(event.created_at),
                        event.actor,
                        event.details_json,
                    ),
                )
                self._conn.execute(
                    """UPDATE active_cluster_registry SET version_id=?,generation=?,
                       activated_at=?,activated_by=? WHERE tenant_id=?""",
                    (version_id, generation, _iso(now), actor, authorized_tenant),
                )
                clusters = self._conn.execute(
                    "SELECT cluster_id,kind,centroid_json FROM cluster_registry_clusters "
                    "WHERE tenant_id=? AND version_id=?",
                    (authorized_tenant, version_id),
                ).fetchall()
                for cluster in clusters:
                    self._conn.execute(
                        """UPDATE cluster_identities SET lifecycle='active',
                           last_model_fingerprint=?,last_centroid_json=?,last_version_id=?,
                           updated_at=?,updated_by=?
                           WHERE tenant_id=? AND cluster_id=? AND kind=?""",
                        (
                            json.loads(version["fit_definition_json"]).get("model_fingerprint")
                            or None,
                            cluster["centroid_json"],
                            version_id,
                            _iso(now),
                            actor,
                            authorized_tenant,
                            cluster["cluster_id"],
                            cluster["kind"],
                        ),
                    )
                valid = self._conn.execute(
                    """SELECT COUNT(*) FROM cluster_registry_clusters c
                       JOIN cluster_identities i ON i.tenant_id=c.tenant_id
                        AND i.cluster_id=c.cluster_id AND i.kind=c.kind
                       WHERE c.tenant_id=? AND c.version_id=? AND i.lifecycle='active'
                        AND i.last_version_id=?
                        AND i.last_model_fingerprint IS ?
                        AND i.last_centroid_json IS c.centroid_json""",
                    (
                        authorized_tenant,
                        version_id,
                        version_id,
                        json.loads(version["fit_definition_json"]).get("model_fingerprint") or None,
                    ),
                ).fetchone()[0]
                if valid != len(clusters):
                    raise ValueError("cluster activation identity invariant failed")
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        return ActiveClusterRegistry(authorized_tenant, version_id, generation, now, actor)

    def rename_cluster_identity(
        self, authorized_tenant: str, cluster_id: str, display_name: str, *, actor: str
    ) -> None:
        event = ClusterRegistryEvent(
            authorized_tenant,
            action="renamed",
            actor=actor,
            details_json=json.dumps({"cluster_id": cluster_id}, sort_keys=True),
        )
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "INSERT INTO cluster_registry_events VALUES (?,?,?,?,?,?,?,?,?)",
                    (
                        event.tenant_id,
                        event.event_id,
                        event.action,
                        None,
                        None,
                        None,
                        _iso(event.created_at),
                        event.actor,
                        event.details_json,
                    ),
                )
                cursor = self._conn.execute(
                    "UPDATE cluster_identities SET display_name=?,updated_at=?,updated_by=? "
                    "WHERE tenant_id=? AND cluster_id=?",
                    (display_name, _iso(event.created_at), actor, authorized_tenant, cluster_id),
                )
                if cursor.rowcount != 1:
                    raise ValueError("unknown cluster identity")
                row = self._conn.execute(
                    "SELECT display_name FROM cluster_identities WHERE tenant_id=? AND cluster_id=?",
                    (authorized_tenant, cluster_id),
                ).fetchone()
                if row[0] != display_name:
                    raise ValueError("cluster rename invariant failed")
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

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
        params: list[object] = [authorized_tenant]
        where = "tenant_id=?"
        if cluster_ids is not None:
            if not cluster_ids:
                return []
            where += f" AND cluster_id IN ({','.join('?' for _ in cluster_ids)})"
            params.extend(cluster_ids)
        sql = f"SELECT * FROM cluster_identities WHERE {where} ORDER BY cluster_id"  # nosec B608
        if limit is not None:
            sql += " LIMIT ? OFFSET ?"
            params.extend([limit, offset])
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_cluster_identity(row) for row in rows]

    _WORKLOAD_VALUE_SQL = """CASE WHEN json_valid(tags_json)
        AND json_type(tags_json,'$."verdict.workload"')='text'
        AND length(CAST(json_extract(tags_json,'$."verdict.workload"') AS BLOB))
            BETWEEN 1 AND 64
        THEN json_extract(tags_json,'$."verdict.workload"') END"""

    @staticmethod
    def _sqlite_json_type(value: str | None) -> str:
        return {
            None: "missing",
            "text": "string",
            "integer": "number",
            "real": "number",
            "true": "boolean",
            "false": "boolean",
        }.get(value, value if value in {"null", "array", "object"} else "object")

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
        type_sql = lambda path: (  # noqa: E731 - fixed SQL projection helper
            f"CASE WHEN json_valid(tags_json) THEN json_type(tags_json,'$.\"{path}\"') "
            "ELSE 'object' END"
        )
        length_sql = lambda path: (  # noqa: E731 - fixed SQL projection helper
            f"CASE WHEN json_valid(tags_json) AND json_type(tags_json,'$.\"{path}\"')="
            f"'text' THEN length(CAST(json_extract(tags_json,'$.\"{path}\"') AS BLOB)) END"
        )
        value_sql = lambda path: (  # noqa: E731 - fixed SQL projection helper
            f"CASE WHEN json_valid(tags_json) AND json_type(tags_json,'$.\"{path}\"')="
            f"'text' AND {length_sql(path)} BETWEEN 1 AND 64 THEN "
            f"json_extract(tags_json,'$.\"{path}\"') END"
        )
        tenant_clause = _trace_tenant_clause(authorized_tenant)
        where = f"""{tenant_clause} AND ended_at IS NOT NULL
            AND analysis_started_at_state='valid'
            AND analysis_started_at_us>=? AND analysis_started_at_us<?"""
        params: list[object] = [authorized_tenant, start_us, cutoff_us]
        if missing_version_id is not None:
            where += """ AND NOT EXISTS (
              SELECT 1 FROM trace_cluster_assignments a
              WHERE a.tenant_id=? AND a.version_id=? AND a.trace_id=traces.trace_id)"""
            params.extend([authorized_tenant, missing_version_id])
        if target_workload is not None:
            where += f" AND ({self._WORKLOAD_VALUE_SQL})=?"
            params.append(target_workload)
        else:
            where += f" AND COALESCE(({self._WORKLOAD_VALUE_SQL}),'') NOT IN (?,?)"
            params.extend(["judge", "paired_replay"])
        params.append(limit)
        sql = f"""SELECT length(CAST(trace_id AS BLOB)),
          CASE WHEN length(CAST(trace_id AS BLOB))<=256 THEN trace_id END,
          tenant_id,analysis_started_at_us,
          {type_sql("verdict.workload")},{length_sql("verdict.workload")},
          {value_sql("verdict.workload")},
          {type_sql("verdict.intent_key")},{length_sql("verdict.intent_key")},
          {value_sql("verdict.intent_key")},
          analysis_raw_messages_state,analysis_raw_messages_utf8_bytes
          FROM traces WHERE {where}
          ORDER BY analysis_started_at_us,trace_id LIMIT ?"""  # nosec B608
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [
            ClusterTraceCandidate(
                row[0],
                row[1],
                authorized_tenant,
                row[3],
                self._sqlite_json_type(row[4]),
                row[5],
                row[6],
                self._sqlite_json_type(row[7]),
                row[8],
                row[9],
                row[10],
                row[11],
            )
            for row in rows
        ]

    def cluster_trace_time_bounds(
        self,
        authorized_tenant: str,
        *,
        target_workload: str | None,
    ) -> tuple[int, int | None, int | None]:
        tenant_clause = _trace_tenant_clause(authorized_tenant)
        where = f"{tenant_clause} AND ended_at IS NOT NULL AND analysis_started_at_state='valid'"
        params: list[object] = [authorized_tenant]
        if target_workload is None:
            where += f" AND COALESCE(({self._WORKLOAD_VALUE_SQL}),'') NOT IN (?,?)"
            params.extend(["judge", "paired_replay"])
        else:
            where += f" AND ({self._WORKLOAD_VALUE_SQL})=?"
            params.append(target_workload)
        with self._lock:
            row = self._conn.execute(
                f"SELECT COUNT(*),MIN(analysis_started_at_us),MAX(analysis_started_at_us) "
                f"FROM traces WHERE {where}",  # nosec B608
                params,
            ).fetchone()
        return int(row[0]), row[1], row[2]

    def get_cluster_trace_messages(
        self,
        authorized_tenant: str,
        trace_ids: list[str],
    ) -> dict[str, list[dict] | None]:
        if not trace_ids:
            return {}
        placeholders = ",".join("?" for _ in trace_ids)
        tenant_clause = _trace_tenant_clause(authorized_tenant)
        params: list[object] = [authorized_tenant]
        with self._lock:
            rows = self._conn.execute(
                f"""SELECT trace_id,CASE WHEN analysis_raw_messages_state='valid'
                    AND analysis_raw_messages_utf8_bytes<=67108864
                    THEN raw_messages_json END FROM traces
                    WHERE {tenant_clause} AND trace_id IN ({placeholders})""",  # nosec B608
                [*params, *trace_ids],
            ).fetchall()
        return {row[0]: json.loads(row[1]) if row[1] else None for row in rows}

    def count_pending_analysis_rows(self, authorized_tenant: str) -> int:
        tenant_clause = _trace_tenant_clause(authorized_tenant)
        params = (authorized_tenant,)
        with self._lock:
            return self._conn.execute(
                f"""SELECT COUNT(*) FROM traces WHERE {tenant_clause} AND
                  (analysis_started_at_state='pending' OR
                   analysis_raw_messages_state='pending')""",  # nosec B608
                params,
            ).fetchone()[0]

    @contextmanager
    def cluster_analysis_snapshot(self):
        with self._lock:
            self._conn.execute("BEGIN")
            try:
                yield self
            finally:
                self._conn.execute("ROLLBACK")

    def normalize_cluster_trace_analysis(
        self, authorized_tenant: str, *, limit: int = 10_000
    ) -> int:
        if not 1 <= limit <= 10_000:
            raise ValueError("normalization limit must be in [1,10000]")
        tenant_clause = _trace_tenant_clause(authorized_tenant)
        params: list[object] = [authorized_tenant]
        params.append(limit)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                rows = self._conn.execute(
                    f"""SELECT trace_id,started_at,
                      length(CAST(raw_messages_json AS BLOB)),
                      CASE WHEN length(CAST(raw_messages_json AS BLOB))<=67108864
                           THEN raw_messages_json END
                      FROM traces WHERE {tenant_clause} AND
                       (analysis_started_at_state='pending' OR
                        analysis_raw_messages_state='pending')
                      ORDER BY trace_id LIMIT ?""",  # nosec B608
                    params,
                ).fetchall()
                for row in rows:
                    try:
                        started: object = _parse_iso(row[1])
                    except (TypeError, ValueError):
                        started = row[1]
                    trace = Trace(trace_id=row[0], started_at=started, raw_messages=None)
                    populate_trace_analysis_fields(trace)
                    if row[2] is not None and row[2] > 67_108_864:
                        trace.analysis_raw_messages_utf8_bytes = row[2]
                        trace.analysis_raw_messages_state = "oversize"
                    elif row[3] is not None:
                        try:
                            trace.raw_messages = json.loads(row[3])
                            populate_trace_analysis_fields(trace)
                        except (TypeError, ValueError, UnicodeError):
                            trace.analysis_raw_messages_utf8_bytes = None
                            trace.analysis_raw_messages_state = "malformed"
                    self._conn.execute(
                        """UPDATE traces SET analysis_started_at_us=?,
                           analysis_started_at_state=?,analysis_raw_messages_utf8_bytes=?,
                           analysis_raw_messages_state=? WHERE trace_id=?""",
                        (
                            trace.analysis_started_at_us,
                            trace.analysis_started_at_state,
                            trace.analysis_raw_messages_utf8_bytes,
                            trace.analysis_raw_messages_state,
                            trace.trace_id,
                        ),
                    )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        return len(rows)

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass
