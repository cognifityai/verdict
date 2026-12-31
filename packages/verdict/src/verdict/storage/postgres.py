"""Postgres storage adapter.

Proves the Storage Protocol scales beyond SQLite. Multi-process safe (real
DB locks, not in-process locks). For v0 this is opt-in — you have to install
`psycopg[binary,pool]` and pass a PostgreSQL URL or valid libpq keyword
connection string to `verdict.init()`.

URL form (any libpq-compatible URL works):
    postgres://user:pass@host:5432/dbname
    postgresql://user:pass@host:5432/dbname

Keyword form:
    host=localhost port=5432 dbname=verdict user=verdict

The schema mirrors SQLiteStorage so migrations are linear: the same logical
data lives in both adapters; only the SQL dialect differs.
"""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Callable
from contextlib import contextmanager
from contextvars import ContextVar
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
        f"({column} IS NULL OR {column}='' OR {column}=%s)"
        if requested == "__verdict_local__" else f"{column}=%s"
    )


_EVALUABLE_LOCAL_TURN = (
    "(s.source_kind NOT IN ('codex','claude-code') OR "
    "(s.local_full_bytes IS NOT NULL AND "
    "(s.local_partial_line=FALSE OR EXISTS ("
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

# Bump this marker whenever _SCHEMA or the startup migrations below change.
# It is committed with those changes so an already-current process restart
# does not take DDL locks against active evidence writers.
_SCHEMA_REVISION = "schema_trace_response_and_input_peak_v1"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS conversation_snapshots (
    tenant_id TEXT NOT NULL, conversation_id TEXT NOT NULL,
    retention_at TIMESTAMPTZ NOT NULL, payload TEXT NOT NULL,
    PRIMARY KEY (tenant_id, conversation_id)
);
CREATE INDEX IF NOT EXISTS conversation_retention ON conversation_snapshots(retention_at);
CREATE INDEX IF NOT EXISTS conversation_event_window ON conversation_snapshots
    (tenant_id, (((payload::jsonb)->>'event_at') COLLATE "C"), conversation_id);
CREATE TABLE IF NOT EXISTS conversation_assessments (
    tenant_id TEXT NOT NULL, conversation_id TEXT NOT NULL,
    evaluator_fingerprint TEXT NOT NULL, target_position INTEGER NOT NULL,
    revision TEXT NOT NULL, payload TEXT NOT NULL,
    PRIMARY KEY (tenant_id, conversation_id, evaluator_fingerprint, target_position),
    FOREIGN KEY (tenant_id, conversation_id)
      REFERENCES conversation_snapshots(tenant_id, conversation_id) ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS traces (
    trace_id          TEXT PRIMARY KEY,
    parent_span_id    TEXT,
    started_at        TIMESTAMPTZ NOT NULL,
    ended_at          TIMESTAMPTZ,
    provider          TEXT,
    operation         TEXT,
    request_model     TEXT,
    response_model    TEXT,
    input_tokens      INTEGER,
    output_tokens     INTEGER,
    temperature       DOUBLE PRECISION,
    max_tokens        INTEGER,
    finish_reason     TEXT,
    error             TEXT,
    latency_ms        DOUBLE PRECISION,
    prompt_redacted   TEXT,
    response_redacted TEXT,
    raw_messages      JSONB,
    tenant_id         TEXT,
    session_id        TEXT,
    user_id_hash      TEXT,
    cluster_id        TEXT,
    tags              JSONB DEFAULT '{}'::jsonb,
    cost_usd          DOUBLE PRECISION,
    analysis_started_at_us BIGINT,
    analysis_started_at_state TEXT NOT NULL DEFAULT 'pending',
    analysis_raw_messages_utf8_bytes BIGINT,
    analysis_raw_messages_state TEXT NOT NULL DEFAULT 'pending',
    service_name TEXT NOT NULL DEFAULT '',
    environment TEXT NOT NULL DEFAULT ''
);
ALTER TABLE traces ADD COLUMN IF NOT EXISTS cluster_id TEXT;
ALTER TABLE traces ADD COLUMN IF NOT EXISTS parent_span_id TEXT;
CREATE INDEX IF NOT EXISTS idx_traces_cluster  ON traces(cluster_id);
CREATE INDEX IF NOT EXISTS idx_traces_tenant   ON traces(tenant_id);
CREATE INDEX IF NOT EXISTS idx_traces_started  ON traces(started_at);

CREATE TABLE IF NOT EXISTS agent_run_bundles (
    tenant_id TEXT NOT NULL CHECK(octet_length(tenant_id) BETWEEN 1 AND 256),
    run_id TEXT NOT NULL CHECK(octet_length(run_id) BETWEEN 1 AND 256),
    source_session_id TEXT NOT NULL
        CHECK(octet_length(source_session_id) BETWEEN 1 AND 256),
    source_kind TEXT NOT NULL CHECK(octet_length(source_kind) BETWEEN 1 AND 256),
    started_at TIMESTAMPTZ NOT NULL,
    ended_at TIMESTAMPTZ,
    status TEXT NOT NULL CHECK(status IN (
        'completed','failed','timed_out','cancelled','unknown')),
    content_hash TEXT NOT NULL CHECK(length(content_hash)=64),
    payload_json TEXT NOT NULL CHECK(octet_length(payload_json)<=4194304),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (tenant_id, run_id)
);
CREATE INDEX IF NOT EXISTS idx_agent_run_bundles_tenant_started
    ON agent_run_bundles(tenant_id, started_at DESC, run_id DESC);

CREATE TABLE IF NOT EXISTS import_sources (
    tenant_id TEXT NOT NULL CHECK(octet_length(tenant_id) BETWEEN 1 AND 256),
    source_session_id TEXT NOT NULL
        CHECK(octet_length(source_session_id) BETWEEN 1 AND 256),
    source_kind TEXT NOT NULL CHECK(octet_length(source_kind) BETWEEN 1 AND 256),
    source_locator_hash TEXT NOT NULL CHECK(length(source_locator_hash)=64),
    started_at TIMESTAMPTZ NOT NULL,
    observed_at TIMESTAMPTZ NOT NULL,
    ended_at TIMESTAMPTZ,
    local_full_bytes BIGINT,
    local_full_sha256 TEXT,
    local_prefix_bytes BIGINT,
    local_prefix_sha256 TEXT,
    local_partial_line BOOLEAN,
    local_source_turn_count BIGINT,
    local_source_event_count BIGINT,
    local_v1_turn_count BIGINT,
    local_v1_event_count BIGINT,
    local_projection_complete BOOLEAN,
    local_min_turn_at TIMESTAMPTZ,
    local_max_turn_at TIMESTAMPTZ,
    PRIMARY KEY (tenant_id, source_session_id),
    UNIQUE (tenant_id, source_kind, source_locator_hash)
);

CREATE TABLE IF NOT EXISTS agent_runs (
    tenant_id TEXT NOT NULL CHECK(octet_length(tenant_id) BETWEEN 1 AND 256),
    run_id TEXT NOT NULL CHECK(octet_length(run_id) BETWEEN 1 AND 256),
    source_session_id TEXT NOT NULL
        CHECK(octet_length(source_session_id) BETWEEN 1 AND 256),
    started_at TIMESTAMPTZ NOT NULL,
    ended_at TIMESTAMPTZ,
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
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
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
    turn_id TEXT NOT NULL CHECK(octet_length(turn_id) BETWEEN 1 AND 256),
    run_id TEXT NOT NULL CHECK(octet_length(run_id) BETWEEN 1 AND 256),
    sequence INTEGER NOT NULL CHECK(sequence >= 0),
    started_at TIMESTAMPTZ NOT NULL,
    ended_at TIMESTAMPTZ,
    status TEXT NOT NULL CHECK(status IN (
        'completed','failed','timed_out','cancelled','unknown')),
    user_request_redacted TEXT,
    final_response_redacted TEXT,
    request_state TEXT NOT NULL CHECK(request_state IN (
        'present','missing','not_captured','not_applicable')),
    response_state TEXT NOT NULL CHECK(response_state IN (
        'present','missing','not_captured','not_applicable')),
    input_tokens BIGINT CHECK(input_tokens IS NULL OR input_tokens >= 0),
    cached_input_tokens BIGINT CHECK(cached_input_tokens IS NULL OR cached_input_tokens >= 0),
    cache_write_input_tokens BIGINT
        CHECK(cache_write_input_tokens IS NULL OR cache_write_input_tokens >= 0),
    output_tokens BIGINT CHECK(output_tokens IS NULL OR output_tokens >= 0),
    reasoning_output_tokens BIGINT
        CHECK(reasoning_output_tokens IS NULL OR reasoning_output_tokens >= 0),
    total_tokens BIGINT CHECK(total_tokens IS NULL OR total_tokens >= 0),
    token_usage_basis TEXT CHECK(token_usage_basis IS NULL OR token_usage_basis IN (
        'codex_turn_delta','claude_provider_response_sum')),
    request_truncated BOOLEAN NOT NULL DEFAULT FALSE,
    response_truncated BOOLEAN NOT NULL DEFAULT FALSE,
    progress_redacted TEXT,
    local_peak_input_tokens BIGINT CHECK(local_peak_input_tokens BETWEEN 0 AND 9007199254740991),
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
    evaluator_fingerprint TEXT NOT NULL CHECK(octet_length(evaluator_fingerprint)=64),
    evidence_fingerprint TEXT NOT NULL CHECK(octet_length(evidence_fingerprint)=64),
    status TEXT NOT NULL CHECK(status IN ('completed','error')),
    evaluated_at TIMESTAMPTZ NOT NULL,
    result_json TEXT NOT NULL CHECK(octet_length(result_json) <= 65536),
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
    event_id TEXT NOT NULL CHECK(octet_length(event_id) BETWEEN 1 AND 256),
    run_id TEXT NOT NULL CHECK(octet_length(run_id) BETWEEN 1 AND 256),
    turn_id TEXT NOT NULL CHECK(octet_length(turn_id) BETWEEN 1 AND 256),
    sequence INTEGER NOT NULL CHECK(sequence >= 0),
    occurred_at TIMESTAMPTZ NOT NULL,
    event_type TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN (
        'completed','failed','timed_out','cancelled','unknown')),
    provenance TEXT NOT NULL,
    attributes_json JSONB NOT NULL,
    privacy_classification TEXT NOT NULL CHECK(privacy_classification IN (
        'metadata','redacted','omitted')),
    omission_reason TEXT,
    trace_id TEXT,
    producer_id TEXT NOT NULL DEFAULT '',
    producer_sequence BIGINT,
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
    source_prefix_bytes BIGINT NOT NULL CHECK(source_prefix_bytes >= 0),
    source_prefix_sha256 TEXT NOT NULL CHECK(octet_length(source_prefix_sha256) = 64),
    captured_at TIMESTAMPTZ NOT NULL,
    sample_json TEXT NOT NULL CHECK(octet_length(sample_json) <= 1048576),
    PRIMARY KEY (tenant_id, run_id),
    FOREIGN KEY (tenant_id, run_id) REFERENCES agent_runs(tenant_id, run_id)
        ON DELETE CASCADE
);
CREATE TABLE IF NOT EXISTS local_recent_event_facts (
    tenant_id TEXT NOT NULL,
    run_id TEXT NOT NULL,
    event_id TEXT NOT NULL,
    turn_id TEXT NOT NULL,
    source_ordinal BIGINT NOT NULL CHECK(source_ordinal >= 0),
    turn_sequence BIGINT NOT NULL CHECK(turn_sequence >= 0),
    sequence BIGINT NOT NULL CHECK(sequence >= 0),
    occurred_at TIMESTAMPTZ NOT NULL,
    event_type TEXT NOT NULL,
    status TEXT NOT NULL,
    provenance TEXT NOT NULL,
    attributes_json JSONB NOT NULL,
    privacy_classification TEXT NOT NULL,
    omission_reason TEXT,
    trace_id TEXT,
    first_seen_revision TEXT NOT NULL CHECK(octet_length(first_seen_revision) = 64),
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
    sequence BIGINT NOT NULL CHECK(sequence >= 0),
    started_at TIMESTAMPTZ NOT NULL,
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
    generation BIGINT NOT NULL CHECK(generation >= 1),
    started_at TIMESTAMPTZ NOT NULL,
    finished_at TIMESTAMPTZ,
    outcome_code TEXT,
    observed_size BIGINT CHECK(observed_size IS NULL OR observed_size >= 0),
    observed_mtime_ns BIGINT,
    accepted_revision TEXT,
    projection_complete BOOLEAN,
    source_line_complete BOOLEAN,
    PRIMARY KEY (tenant_id,source_kind,source_scope,source_locator_hash)
);
CREATE INDEX IF NOT EXISTS idx_local_recent_facts_tenant_time
    ON local_recent_event_facts(tenant_id,occurred_at,run_id,event_id);
CREATE TABLE IF NOT EXISTS local_recent_trace_evidence (
    trace_id TEXT PRIMARY KEY REFERENCES traces(trace_id) ON DELETE CASCADE,
    tenant_id TEXT NOT NULL,
    evidence_fingerprint TEXT NOT NULL CHECK(octet_length(evidence_fingerprint)=64)
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_agent_events_trace
    ON agent_events(tenant_id, trace_id) WHERE trace_id IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS idx_agent_events_producer_sequence
    ON agent_events(tenant_id, run_id, producer_id, producer_sequence)
    WHERE producer_id<>'' AND producer_sequence IS NOT NULL;

CREATE TABLE IF NOT EXISTS verdict_schema_migrations (
    name TEXT PRIMARY KEY,
    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS evidence_revisions (
    tenant_id TEXT PRIMARY KEY,
    revision BIGINT NOT NULL CHECK(revision >= 0)
);

CREATE OR REPLACE FUNCTION verdict_advance_evidence_revision() RETURNS trigger
LANGUAGE plpgsql AS $verdict_revision$
DECLARE revision_tenant TEXT;
BEGIN
    IF TG_OP = 'DELETE' THEN
        revision_tenant := OLD.tenant_id;
    ELSE
        revision_tenant := NEW.tenant_id;
    END IF;
    IF TG_TABLE_NAME = 'traces' THEN
        revision_tenant := COALESCE(NULLIF(revision_tenant,''),'__verdict_local__');
    END IF;
    INSERT INTO evidence_revisions(tenant_id,revision) VALUES(revision_tenant,1)
    ON CONFLICT(tenant_id) DO UPDATE
        SET revision=evidence_revisions.revision+1;
    IF TG_OP = 'DELETE' THEN RETURN OLD; END IF;
    RETURN NEW;
END
$verdict_revision$;

CREATE OR REPLACE FUNCTION verdict_guard_evidence_tenant() RETURNS trigger
LANGUAGE plpgsql AS $verdict_tenant$
BEGIN
    IF OLD.tenant_id IS DISTINCT FROM NEW.tenant_id THEN
        RAISE EXCEPTION 'evidence tenant identity is immutable' USING ERRCODE = '23514';
    END IF;
    RETURN NEW;
END
$verdict_tenant$;

DO $verdict_revision$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM pg_trigger
                   WHERE tgname='verdict_traces_revision' AND tgrelid='traces'::regclass) THEN
        CREATE TRIGGER verdict_traces_revision AFTER INSERT OR UPDATE OR DELETE ON traces
        FOR EACH ROW EXECUTE FUNCTION verdict_advance_evidence_revision();
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_trigger
                   WHERE tgname='verdict_agent_runs_revision' AND tgrelid='agent_runs'::regclass) THEN
        CREATE TRIGGER verdict_agent_runs_revision AFTER INSERT OR UPDATE OR DELETE ON agent_runs
        FOR EACH ROW EXECUTE FUNCTION verdict_advance_evidence_revision();
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_trigger
                   WHERE tgname='verdict_traces_tenant_immutable' AND tgrelid='traces'::regclass) THEN
        CREATE TRIGGER verdict_traces_tenant_immutable BEFORE UPDATE OF tenant_id ON traces
        FOR EACH ROW EXECUTE FUNCTION verdict_guard_evidence_tenant();
    END IF;
    IF NOT EXISTS (SELECT 1 FROM pg_trigger
                   WHERE tgname='verdict_agent_runs_tenant_immutable' AND tgrelid='agent_runs'::regclass) THEN
        CREATE TRIGGER verdict_agent_runs_tenant_immutable BEFORE UPDATE OF tenant_id ON agent_runs
        FOR EACH ROW EXECUTE FUNCTION verdict_guard_evidence_tenant();
    END IF;
END
$verdict_revision$;

CREATE TABLE IF NOT EXISTS deterministic_analysis_runs (
    analysis_id TEXT PRIMARY KEY CHECK(length(analysis_id)=64),
    tenant_id TEXT NOT NULL CHECK(octet_length(tenant_id) BETWEEN 1 AND 256),
    scope_key TEXT NOT NULL CHECK(octet_length(scope_key) BETWEEN 1 AND 512),
    cutoff TIMESTAMPTZ NOT NULL,
    completed_at TIMESTAMPTZ NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('completed','error')),
    analyzer_version TEXT NOT NULL CHECK(octet_length(analyzer_version) BETWEEN 1 AND 128),
    input_fingerprint TEXT NOT NULL CHECK(length(input_fingerprint)=64),
    verified_revision BIGINT,
    payload_json TEXT NOT NULL CHECK(octet_length(payload_json)<=4194304),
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

CREATE OR REPLACE FUNCTION verdict_set_current_analysis() RETURNS trigger
LANGUAGE plpgsql AS $verdict_current$
BEGIN
    INSERT INTO deterministic_analysis_current
        (tenant_id,scope_key,analyzer_version,analysis_id)
    VALUES (NEW.tenant_id,NEW.scope_key,NEW.analyzer_version,NEW.analysis_id)
    ON CONFLICT(tenant_id,scope_key,analyzer_version) DO UPDATE
        SET analysis_id=EXCLUDED.analysis_id;
    RETURN NEW;
END
$verdict_current$;

CREATE TABLE IF NOT EXISTS notification_delivery_attempts (
    attempt_id TEXT PRIMARY KEY CHECK(length(attempt_id)=64),
    notification_id TEXT NOT NULL CHECK(length(notification_id)=64),
    tenant_id TEXT NOT NULL CHECK(octet_length(tenant_id) BETWEEN 1 AND 256),
    destination_fingerprint TEXT NOT NULL CHECK(length(destination_fingerprint)=64),
    attempted_at TIMESTAMPTZ NOT NULL,
    outcome TEXT NOT NULL CHECK(outcome IN ('delivered','failed')),
    payload_json TEXT NOT NULL CHECK(octet_length(payload_json)<=4194304)
);
CREATE INDEX IF NOT EXISTS idx_notification_attempts_lookup
    ON notification_delivery_attempts(
        notification_id, destination_fingerprint, attempted_at DESC, attempt_id DESC
    );

CREATE TABLE IF NOT EXISTS notification_delivery_queue (
    intent_id TEXT PRIMARY KEY CHECK(length(intent_id)=64),
    tenant_id TEXT NOT NULL CHECK(octet_length(tenant_id) BETWEEN 1 AND 256),
    source_kind TEXT NOT NULL CHECK(source_kind IN ('analysis','monitor')),
    source_id TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL,
    status TEXT NOT NULL CHECK(status IN
        ('pending','unbound','failed','delivered','blocked','exhausted','superseded')),
    destination_fingerprint TEXT,
    attempt_count INTEGER NOT NULL DEFAULT 0 CHECK(attempt_count>=0),
    next_due_at TIMESTAMPTZ,
    next_probe_at TIMESTAMPTZ,
    last_error_code TEXT,
    superseded_by_id TEXT,
    payload_json JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_notification_queue_due
    ON notification_delivery_queue(tenant_id,status,next_due_at,intent_id);
CREATE INDEX IF NOT EXISTS idx_notification_queue_probe
    ON notification_delivery_queue(tenant_id,status,next_probe_at,intent_id);

CREATE TABLE IF NOT EXISTS monitor_policies (
    policy_id TEXT PRIMARY KEY CHECK(octet_length(policy_id) BETWEEN 1 AND 256),
    scope_key TEXT NOT NULL CHECK(octet_length(scope_key) BETWEEN 1 AND 512),
    state TEXT NOT NULL CHECK(state IN ('candidate','active','retired')),
    content_hash TEXT NOT NULL CHECK(length(content_hash)=64),
    payload_json TEXT NOT NULL CHECK(octet_length(payload_json)<=262144),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX IF NOT EXISTS idx_monitor_policies_one_active
    ON monitor_policies(scope_key) WHERE state='active';

CREATE TABLE IF NOT EXISTS monitor_snapshots (
    snapshot_id TEXT PRIMARY KEY CHECK(length(snapshot_id)=64),
    policy_id TEXT NOT NULL REFERENCES monitor_policies(policy_id),
    cutoff TIMESTAMPTZ NOT NULL,
    content_hash TEXT NOT NULL CHECK(length(content_hash)=64),
    payload_json TEXT NOT NULL CHECK(octet_length(payload_json)<=4194304),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
ALTER TABLE monitor_snapshots ADD COLUMN IF NOT EXISTS write_sequence
    BIGINT GENERATED ALWAYS AS IDENTITY;
DROP INDEX IF EXISTS idx_monitor_snapshots_latest;
CREATE INDEX IF NOT EXISTS idx_monitor_snapshots_write_order
    ON monitor_snapshots(policy_id, created_at DESC, write_sequence DESC);

CREATE TABLE IF NOT EXISTS judgments (
    judgment_id              TEXT PRIMARY KEY,
    trace_id                 TEXT NOT NULL REFERENCES traces(trace_id) ON DELETE CASCADE,
    rubric_name              TEXT,
    rubric_version           TEXT,
    created_at               TIMESTAMPTZ NOT NULL,
    judge_models             JSONB,
    dimensions               JSONB,
    position_swap_consistent BOOLEAN,
    evaluator_provider       TEXT,
    evaluator_config         JSONB,
    evaluator_fingerprint    TEXT,
    expected_dimensions      JSONB,
    status                   TEXT DEFAULT 'completed',
    error                    TEXT,
    local_recent_evidence_fingerprint TEXT
);
CREATE INDEX IF NOT EXISTS idx_judgments_trace   ON judgments(trace_id);
CREATE INDEX IF NOT EXISTS idx_judgments_created ON judgments(created_at);

CREATE TABLE IF NOT EXISTS evaluator_health (
    health_id                TEXT PRIMARY KEY,
    evaluated_at             TIMESTAMPTZ NOT NULL,
    evaluator_fingerprint    TEXT NOT NULL,
    tenant_id                TEXT,
    sentinel_set_name        TEXT,
    sentinel_set_fingerprint TEXT NOT NULL,
    correct_examples         INTEGER NOT NULL,
    total_examples           INTEGER NOT NULL,
    example_agreement        DOUBLE PRECISION,
    example_confidence_low   DOUBLE PRECISION,
    example_confidence_high  DOUBLE PRECISION,
    correct_labels           INTEGER NOT NULL,
    total_labels             INTEGER NOT NULL,
    label_agreement          DOUBLE PRECISION,
    status                   TEXT NOT NULL,
    error_count              INTEGER NOT NULL DEFAULT 0,
    method_version           TEXT NOT NULL DEFAULT '2'
);
CREATE INDEX IF NOT EXISTS idx_evaluator_health_identity
    ON evaluator_health(evaluator_fingerprint, evaluated_at DESC);

CREATE TABLE IF NOT EXISTS drift_runs (
    run_id                TEXT PRIMARY KEY,
    analysis_time         TIMESTAMPTZ NOT NULL,
    completed_at          TIMESTAMPTZ NOT NULL,
    evaluator_fingerprint TEXT NOT NULL,
    signal_count          INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_drift_runs_latest
    ON drift_runs(evaluator_fingerprint, analysis_time DESC, completed_at DESC, run_id DESC);

CREATE TABLE IF NOT EXISTS drift_signals (
    signal_id              TEXT PRIMARY KEY,
    detected_at            TIMESTAMPTZ NOT NULL,
    cluster_id             TEXT,
    dimension              TEXT,
    direction              TEXT,
    evaluator_fingerprint  TEXT,
    run_id                 TEXT,
    statistic_name         TEXT,
    statistic_value        DOUBLE PRECISION,
    p_value                DOUBLE PRECISION,
    p_value_adjusted       DOUBLE PRECISION,
    effect_size_cohens_d   DOUBLE PRECISION,
    effect_size_cliffs_delta DOUBLE PRECISION DEFAULT 0.0,
    wasserstein_distance   DOUBLE PRECISION DEFAULT 0.0,
    psi                    DOUBLE PRECISION DEFAULT 0.0,
    sample_size_current    INTEGER,
    sample_size_baseline   INTEGER,
    contributing_layers    JSONB,
    example_trace_ids      JSONB,
    recommended_action     TEXT
);
ALTER TABLE drift_signals ADD COLUMN IF NOT EXISTS run_id TEXT;
CREATE INDEX IF NOT EXISTS idx_signals_detected     ON drift_signals(detected_at DESC);
CREATE INDEX IF NOT EXISTS idx_signals_cluster_dim  ON drift_signals(cluster_id, dimension);
CREATE INDEX IF NOT EXISTS idx_signals_run          ON drift_signals(run_id);

CREATE TABLE IF NOT EXISTS cluster_registries (
    version      TEXT PRIMARY KEY,
    payload_json TEXT NOT NULL,
    updated_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS cluster_identities (
    tenant_id TEXT NOT NULL CHECK(octet_length(tenant_id) BETWEEN 1 AND 128),
    cluster_id TEXT NOT NULL CHECK(octet_length(cluster_id) BETWEEN 1 AND 64),
    kind TEXT NOT NULL CHECK(kind IN ('explicit','semantic')),
    lifecycle TEXT NOT NULL CHECK(lifecycle IN ('provisional','active')),
    explicit_key TEXT CHECK(explicit_key IS NULL OR octet_length(explicit_key) BETWEEN 1 AND 64),
    display_name TEXT NOT NULL CHECK(octet_length(display_name) BETWEEN 1 AND 256),
    last_model_fingerprint TEXT,
    last_centroid JSONB CHECK(last_centroid IS NULL OR octet_length(last_centroid::text)<=65536),
    last_version_id TEXT,
    created_at TIMESTAMPTZ NOT NULL, created_by TEXT NOT NULL
        CHECK(octet_length(created_by)<=256),
    updated_at TIMESTAMPTZ NOT NULL, updated_by TEXT NOT NULL
        CHECK(octet_length(updated_by)<=256),
    PRIMARY KEY (tenant_id,cluster_id), UNIQUE (tenant_id,cluster_id,kind),
    UNIQUE (tenant_id,explicit_key),
    CHECK ((kind='explicit') = (explicit_key IS NOT NULL))
);
CREATE TABLE IF NOT EXISTS cluster_registry_versions (
    tenant_id TEXT NOT NULL CHECK(octet_length(tenant_id) BETWEEN 1 AND 128),
    version_id TEXT NOT NULL CHECK(octet_length(version_id) BETWEEN 1 AND 64),
    parent_version_id TEXT, strategy TEXT NOT NULL
        CHECK(strategy IN ('explicit','semantic','hybrid')),
    cutoff TIMESTAMPTZ NOT NULL, lookback_days INTEGER NOT NULL CHECK(lookback_days>0),
    fit_definition_json JSONB NOT NULL
        CHECK(octet_length(fit_definition_json::text)<=65536),
    fit_definition_fingerprint TEXT NOT NULL,
    preview_report_json JSONB NOT NULL
        CHECK(octet_length(preview_report_json::text)<=1048576),
    created_at TIMESTAMPTZ NOT NULL, created_by TEXT NOT NULL
        CHECK(octet_length(created_by)<=256),
    PRIMARY KEY (tenant_id,version_id),
    FOREIGN KEY (tenant_id,parent_version_id)
        REFERENCES cluster_registry_versions(tenant_id,version_id)
);
CREATE TABLE IF NOT EXISTS cluster_registry_clusters (
    tenant_id TEXT NOT NULL, version_id TEXT NOT NULL, cluster_id TEXT NOT NULL,
    kind TEXT NOT NULL CHECK(kind IN ('explicit','semantic')),
    centroid JSONB CHECK(centroid IS NULL OR octet_length(centroid::text)<=65536),
    radius DOUBLE PRECISION,
    member_count INTEGER NOT NULL CHECK(member_count>=0),
    outlier_count INTEGER NOT NULL CHECK(outlier_count>=0),
    PRIMARY KEY (tenant_id,version_id,cluster_id),
    UNIQUE (tenant_id,version_id,cluster_id,kind),
    FOREIGN KEY (tenant_id,version_id)
        REFERENCES cluster_registry_versions(tenant_id,version_id),
    FOREIGN KEY (tenant_id,cluster_id,kind)
        REFERENCES cluster_identities(tenant_id,cluster_id,kind),
    CHECK ((kind='explicit' AND centroid IS NULL AND radius IS NULL) OR
           (kind='semantic' AND centroid IS NOT NULL AND radius BETWEEN 0 AND 2))
);
CREATE TABLE IF NOT EXISTS trace_cluster_assignments (
    tenant_id TEXT NOT NULL, version_id TEXT NOT NULL,
    trace_id TEXT NOT NULL CHECK(octet_length(trace_id) BETWEEN 1 AND 256),
    origin TEXT NOT NULL CHECK(origin IN ('fit','incremental')),
    status TEXT NOT NULL CHECK(status IN ('assigned','outlier','ineligible')),
    cluster_id TEXT, cluster_kind TEXT, reason TEXT,
    distance DOUBLE PRECISION, assigned_at TIMESTAMPTZ NOT NULL,
    PRIMARY KEY (tenant_id,version_id,trace_id),
    UNIQUE (tenant_id,version_id,trace_id,cluster_id),
    FOREIGN KEY (tenant_id,version_id)
        REFERENCES cluster_registry_versions(tenant_id,version_id),
    FOREIGN KEY (tenant_id,version_id,cluster_id,cluster_kind)
        REFERENCES cluster_registry_clusters(tenant_id,version_id,cluster_id,kind),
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
        'invalid_workload','unsafe_workload','missing_intent_key','invalid_intent_key',
        'unsafe_intent_key','content_not_captured','raw_messages_oversize',
        'malformed_messages','no_supported_user_text','text_too_short',
        'text_too_long','redaction_error')))
);
CREATE TABLE IF NOT EXISTS active_cluster_registry (
    tenant_id TEXT PRIMARY KEY CHECK(octet_length(tenant_id) BETWEEN 1 AND 128),
    version_id TEXT, generation INTEGER NOT NULL DEFAULT 0 CHECK(generation>=0),
    activated_at TIMESTAMPTZ, activated_by TEXT,
    FOREIGN KEY (tenant_id,version_id)
        REFERENCES cluster_registry_versions(tenant_id,version_id)
);
CREATE TABLE IF NOT EXISTS cluster_registry_events (
    tenant_id TEXT NOT NULL CHECK(octet_length(tenant_id) BETWEEN 1 AND 128),
    event_id TEXT NOT NULL CHECK(octet_length(event_id) BETWEEN 1 AND 64),
    action TEXT NOT NULL CHECK(action IN (
      'validated','validation_failed','activated','rolled_back','renamed')),
    from_version_id TEXT, to_version_id TEXT,
    pointer_generation INTEGER CHECK(pointer_generation IS NULL OR pointer_generation>=0),
    created_at TIMESTAMPTZ NOT NULL, actor TEXT NOT NULL CHECK(octet_length(actor)<=256),
    details_json JSONB NOT NULL CHECK(octet_length(details_json::text)<=1048576),
    PRIMARY KEY (tenant_id,event_id),
    FOREIGN KEY (tenant_id,from_version_id)
        REFERENCES cluster_registry_versions(tenant_id,version_id),
    FOREIGN KEY (tenant_id,to_version_id)
        REFERENCES cluster_registry_versions(tenant_id,version_id)
);
CREATE INDEX IF NOT EXISTS idx_cluster_events_version
    ON cluster_registry_events(tenant_id,to_version_id,created_at,event_id);

CREATE OR REPLACE FUNCTION reject_cluster_registry_mutation() RETURNS trigger AS $$
BEGIN RAISE EXCEPTION '% is immutable', TG_TABLE_NAME; END;
$$ LANGUAGE plpgsql;
DROP TRIGGER IF EXISTS immutable_cluster_versions ON cluster_registry_versions;
CREATE TRIGGER immutable_cluster_versions BEFORE UPDATE OR DELETE
    ON cluster_registry_versions FOR EACH ROW EXECUTE FUNCTION reject_cluster_registry_mutation();
DROP TRIGGER IF EXISTS immutable_registry_clusters ON cluster_registry_clusters;
CREATE TRIGGER immutable_registry_clusters BEFORE UPDATE OR DELETE
    ON cluster_registry_clusters FOR EACH ROW EXECUTE FUNCTION reject_cluster_registry_mutation();
DROP TRIGGER IF EXISTS immutable_cluster_assignments ON trace_cluster_assignments;
CREATE TRIGGER immutable_cluster_assignments BEFORE UPDATE OR DELETE
    ON trace_cluster_assignments FOR EACH ROW EXECUTE FUNCTION reject_cluster_registry_mutation();
DROP TRIGGER IF EXISTS immutable_cluster_events ON cluster_registry_events;
CREATE TRIGGER immutable_cluster_events BEFORE UPDATE OR DELETE
    ON cluster_registry_events FOR EACH ROW EXECUTE FUNCTION reject_cluster_registry_mutation();
CREATE OR REPLACE FUNCTION guard_cluster_identity_update() RETURNS trigger AS $$
BEGIN
  IF NEW.tenant_id<>OLD.tenant_id OR NEW.cluster_id<>OLD.cluster_id OR
     NEW.kind<>OLD.kind OR NEW.explicit_key IS DISTINCT FROM OLD.explicit_key OR
     NEW.created_at<>OLD.created_at OR NEW.created_by<>OLD.created_by OR
     (OLD.lifecycle='active' AND NEW.lifecycle<>'active') THEN
    RAISE EXCEPTION 'cluster identity immutable field changed';
  END IF;
  RETURN NEW;
END;
$$ LANGUAGE plpgsql;
DROP TRIGGER IF EXISTS guarded_cluster_identity_update ON cluster_identities;
CREATE TRIGGER guarded_cluster_identity_update BEFORE UPDATE ON cluster_identities
    FOR EACH ROW EXECUTE FUNCTION guard_cluster_identity_update();

CREATE TABLE IF NOT EXISTS spans (
    span_id      TEXT PRIMARY KEY,
    name         TEXT,
    trace_id     TEXT,
    tenant_id    TEXT,
    parent_name  TEXT,
    started_at   TIMESTAMPTZ NOT NULL,
    ended_at     TIMESTAMPTZ,
    duration_ms  DOUBLE PRECISION,
    attributes   JSONB DEFAULT '{}'::jsonb,
    error        TEXT
);
ALTER TABLE spans ADD COLUMN IF NOT EXISTS parent_name TEXT;
ALTER TABLE spans ADD COLUMN IF NOT EXISTS tenant_id TEXT;
CREATE INDEX IF NOT EXISTS idx_spans_trace   ON spans(trace_id);
CREATE INDEX IF NOT EXISTS idx_spans_started ON spans(started_at DESC);

"""


class PostgresStorage:
    """Postgres-backed durable storage.

    Single connection pool per instance. Thread-safe.

    Install: `pip install "psycopg[binary,pool]"`.
    """

    def __init__(self, dsn: str, *, min_pool: int = 1, max_pool: int = 8,
                 _read_only: bool = False) -> None:
        try:
            from psycopg_pool import ConnectionPool
        except ImportError as e:
            raise ImportError(
                'PostgresStorage requires `pip install "psycopg[binary,pool]"`'
            ) from e
        def read_only(conn):
            conn.execute("SET default_transaction_read_only = on")

        self._dsn = dsn
        self._pool = ConnectionPool(
            conninfo=dsn,
            min_size=min_pool,
            max_size=max_pool,
            kwargs={"autocommit": True},
            configure=read_only if _read_only else None,
            open=True,
        )
        self._lock = threading.Lock()
        self._cluster_snapshot_connection: ContextVar[object | None] = ContextVar(
            "verdict_cluster_snapshot_connection", default=None
        )
        if _read_only:
            return
        orphaned_legacy_write = False
        # Initialize schema
        with self._pool.connection() as conn:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "SELECT pg_advisory_xact_lock("
                    "hashtextextended(current_database() || ':verdict-schema', 0))"
                )
                cur.execute(
                    "SELECT 1 FROM pg_class c JOIN pg_namespace n "
                    "ON n.oid=c.relnamespace "
                    "WHERE n.nspname=current_schema() "
                    "AND c.relname='verdict_schema_migrations' "
                    "AND c.relkind IN ('r','p')"
                )
                if cur.fetchone() is not None:
                    cur.execute(
                        "SELECT 1 FROM verdict_schema_migrations WHERE name=%s",
                        (_SCHEMA_REVISION,),
                    )
                    if cur.fetchone() is not None:
                        self._backfill_trace_evaluation(cur)
                        return
                cur.execute(_SCHEMA)
                cur.execute(
                    "ALTER TABLE deterministic_analysis_runs "
                    "ADD COLUMN IF NOT EXISTS verified_revision BIGINT"
                )
                cur.execute(
                    """DO $verdict_current$
                    BEGIN
                      IF NOT EXISTS (SELECT 1 FROM pg_trigger
                        WHERE tgname='verdict_analysis_current'
                          AND tgrelid='deterministic_analysis_runs'::regclass) THEN
                        CREATE TRIGGER verdict_analysis_current
                        AFTER INSERT OR UPDATE OF verified_revision
                        ON deterministic_analysis_runs
                        FOR EACH ROW EXECUTE FUNCTION verdict_set_current_analysis();
                      END IF;
                    END
                    $verdict_current$"""
                )
                # Idempotent migration for databases created before the May-2026
                # effect-size refresh. Postgres supports ADD COLUMN IF NOT EXISTS,
                # so this is safe to run on every startup.
                for col, ddl in [
                    ("effect_size_cliffs_delta", "DOUBLE PRECISION DEFAULT 0.0"),
                    ("wasserstein_distance", "DOUBLE PRECISION DEFAULT 0.0"),
                    ("psi", "DOUBLE PRECISION DEFAULT 0.0"),
                    ("evaluator_fingerprint", "TEXT"),
                    ("run_id", "TEXT"),
                ]:
                    cur.execute(f"ALTER TABLE drift_signals ADD COLUMN IF NOT EXISTS {col} {ddl}")
                for col, ddl in [
                    ("evaluator_provider", "TEXT"),
                    ("evaluator_config", "JSONB"),
                    ("evaluator_fingerprint", "TEXT"),
                    ("expected_dimensions", "JSONB"),
                    ("status", "TEXT DEFAULT 'completed'"),
                    ("error", "TEXT"),
                    ("local_recent_evidence_fingerprint", "TEXT"),
                ]:
                    cur.execute(f"ALTER TABLE judgments ADD COLUMN IF NOT EXISTS {col} {ddl}")
                cur.execute("ALTER TABLE traces ADD COLUMN IF NOT EXISTS evaluation_fingerprint TEXT")
                self._backfill_trace_evaluation(cur)
                cur.execute(
                    f"""CREATE OR REPLACE VIEW current_judgments AS
                    SELECT j.*, 1 AS response_checked_v3 FROM judgments j
                    JOIN traces t ON t.trace_id=j.trace_id
                    WHERE j.local_recent_evidence_fingerprint=t.evaluation_fingerprint
                    AND (t.tags IS NULL OR jsonb_typeof(t.tags)='object')
                    AND ((t.finish_reason IS NULL AND NOT COALESCE(
                            t.tags ?| ARRAY['verdict.stream_completion','verdict.response_tool_calls'], false))
                         OR (lower(trim(t.finish_reason)) IN ({TERMINAL_REASON_SQL})
                             AND (NOT COALESCE(t.tags ? 'verdict.stream_completion', false)
                                  OR t.tags->>'verdict.stream_completion'='complete')))"""
                )
                for col, ddl in [
                    ("tenant_id", "TEXT"),
                    ("correct_examples", "INTEGER NOT NULL DEFAULT 0"),
                    ("total_examples", "INTEGER NOT NULL DEFAULT 0"),
                    ("example_agreement", "DOUBLE PRECISION"),
                    ("example_confidence_low", "DOUBLE PRECISION"),
                    ("example_confidence_high", "DOUBLE PRECISION"),
                    ("label_agreement", "DOUBLE PRECISION"),
                    ("method_version", "TEXT NOT NULL DEFAULT '1'"),
                ]:
                    cur.execute(
                        f"ALTER TABLE evaluator_health ADD COLUMN IF NOT EXISTS {col} {ddl}"
                    )
                cur.execute("""CREATE OR REPLACE FUNCTION invalidate_trace_evaluation()
                    RETURNS trigger LANGUAGE plpgsql AS $$ BEGIN
                    IF NEW.evaluation_fingerprint IS NOT DISTINCT FROM OLD.evaluation_fingerprint
                        AND ROW(NEW.prompt_redacted,NEW.response_redacted,NEW.error,
                            NEW.ended_at IS NULL,COALESCE(NULLIF(NEW.tenant_id,''),'__verdict_local__'))
                        IS DISTINCT FROM ROW(OLD.prompt_redacted,OLD.response_redacted,OLD.error,
                            OLD.ended_at IS NULL,COALESCE(NULLIF(OLD.tenant_id,''),'__verdict_local__'))
                    THEN NEW.evaluation_fingerprint := NULL; END IF; RETURN NEW; END $$""")
                cur.execute("DROP TRIGGER IF EXISTS invalidate_trace_evaluation ON traces")
                cur.execute("""CREATE TRIGGER invalidate_trace_evaluation BEFORE UPDATE ON traces
                    FOR EACH ROW EXECUTE FUNCTION invalidate_trace_evaluation()""")
                cur.execute("INSERT INTO verdict_schema_migrations(name) VALUES (%s) ON CONFLICT DO NOTHING",
                            ("schema_2026_11_02_turn_progress",))
                cur.execute("ALTER TABLE traces ADD COLUMN IF NOT EXISTS parent_span_id TEXT")
                for col, ddl in [
                    ("analysis_started_at_us", "BIGINT"),
                    ("analysis_started_at_state", "TEXT NOT NULL DEFAULT 'pending'"),
                    ("analysis_raw_messages_utf8_bytes", "BIGINT"),
                    ("analysis_raw_messages_state", "TEXT NOT NULL DEFAULT 'pending'"),
                    ("service_name", "TEXT NOT NULL DEFAULT ''"),
                    ("environment", "TEXT NOT NULL DEFAULT ''"),
                ]:
                    cur.execute(f"ALTER TABLE traces ADD COLUMN IF NOT EXISTS {col} {ddl}")
                for col, ddl in (
                    ("local_full_bytes", "BIGINT"),
                    ("local_full_sha256", "TEXT"),
                    ("local_prefix_bytes", "BIGINT"),
                    ("local_prefix_sha256", "TEXT"),
                    ("local_partial_line", "BOOLEAN"),
                    ("local_source_turn_count", "BIGINT"),
                    ("local_source_event_count", "BIGINT"),
                    ("local_v1_turn_count", "BIGINT"),
                    ("local_v1_event_count", "BIGINT"),
                    ("local_projection_complete", "BOOLEAN"),
                    ("local_min_turn_at", "TIMESTAMPTZ"),
                    ("local_max_turn_at", "TIMESTAMPTZ"),
                ):
                    cur.execute(
                        f"ALTER TABLE import_sources ADD COLUMN IF NOT EXISTS {col} {ddl}"
                    )
                for col, ddl in [
                    ("input_tokens", "BIGINT CHECK(input_tokens IS NULL OR input_tokens >= 0)"),
                    (
                        "cached_input_tokens",
                        "BIGINT CHECK(cached_input_tokens IS NULL OR cached_input_tokens >= 0)",
                    ),
                    (
                        "cache_write_input_tokens",
                        "BIGINT CHECK(cache_write_input_tokens IS NULL OR "
                        "cache_write_input_tokens >= 0)",
                    ),
                    ("output_tokens", "BIGINT CHECK(output_tokens IS NULL OR output_tokens >= 0)"),
                    (
                        "reasoning_output_tokens",
                        "BIGINT CHECK(reasoning_output_tokens IS NULL OR "
                        "reasoning_output_tokens >= 0)",
                    ),
                    ("total_tokens", "BIGINT CHECK(total_tokens IS NULL OR total_tokens >= 0)"),
                    (
                        "token_usage_basis",
                        "TEXT CHECK(token_usage_basis IS NULL OR token_usage_basis IN "
                        "('codex_turn_delta','claude_provider_response_sum'))",
                    ),
                    ("request_truncated", "BOOLEAN NOT NULL DEFAULT FALSE"),
                    ("response_truncated", "BOOLEAN NOT NULL DEFAULT FALSE"),
                    ("progress_redacted", "TEXT"),
                    ("local_peak_input_tokens", "BIGINT CHECK(local_peak_input_tokens BETWEEN 0 AND 9007199254740991)"),
                ]:
                    cur.execute(
                        f"ALTER TABLE agent_turns ADD COLUMN IF NOT EXISTS {col} {ddl}"
                    )
                cur.execute("""CREATE INDEX IF NOT EXISTS idx_traces_tenant_started_completed_v2
                    ON traces(tenant_id,analysis_started_at_us,trace_id)
                    WHERE ended_at IS NOT NULL AND analysis_started_at_state='valid'""")
                cur.execute("""CREATE INDEX IF NOT EXISTS
                    idx_traces_tenant_workload_started_completed_v2 ON traces(
                    tenant_id,(CASE WHEN jsonb_typeof(tags->'verdict.workload')='string'
                    AND octet_length(tags->>'verdict.workload') BETWEEN 1 AND 64
                    THEN tags->>'verdict.workload' END),analysis_started_at_us,trace_id)
                    WHERE ended_at IS NOT NULL AND analysis_started_at_state='valid'""")
                cur.execute("""CREATE INDEX IF NOT EXISTS idx_traces_tenant_analysis_pending_v2
                    ON traces(tenant_id,trace_id) WHERE analysis_started_at_state='pending'
                    OR analysis_raw_messages_state='pending'""")
                cur.execute(
                    "CREATE INDEX IF NOT EXISTS idx_traces_parent_span ON traces(parent_span_id)"
                )
                orphaned_legacy_write = self._migrate_agent_run_bundles_cursor(cur)
                if not orphaned_legacy_write:
                    cur.execute(
                        "INSERT INTO verdict_schema_migrations(name) VALUES (%s)",
                        (_SCHEMA_REVISION,),
                    )
        if orphaned_legacy_write:
            self._pool.close()
            raise RuntimeError(LEGACY_AGENT_WRITER_ERROR)

    @staticmethod
    def _backfill_trace_evaluation(cur) -> None:
        last_trace_id = None
        while True:
            after = "" if last_trace_id is None else "AND trace_id>%s "
            cur.execute(
                "SELECT trace_id,tenant_id,prompt_redacted,response_redacted,error,ended_at "
                "FROM traces WHERE evaluation_fingerprint IS NULL " +
                after + "ORDER BY trace_id LIMIT 256 FOR UPDATE",
                () if last_trace_id is None else (last_trace_id,),
            )
            rows = cur.fetchall()
            if not rows:
                return
            cur.executemany(
                "UPDATE traces SET evaluation_fingerprint=%s WHERE trace_id=%s",
                [(trace_evaluation_fingerprint(Trace(
                    trace_id=row[0], tenant_id=row[1], prompt_redacted=row[2],
                    response_redacted=row[3], error=row[4], ended_at=row[5],
                )), row[0]) for row in rows],
            )
            last_trace_id = rows[-1][0]

    # -- helpers ----------------------------------------------------------

    @staticmethod
    def _iso(dt: datetime | None) -> datetime | None:
        return dt  # psycopg handles datetime natively

    def _exec(self, sql: str, params: tuple) -> int:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                return cur.rowcount

    def _fetchone(self, sql: str, params: tuple):
        if (conn := self._cluster_snapshot_connection.get()) is not None:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                return cur.fetchone()
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                return cur.fetchone()

    def _fetchall(self, sql: str, params: tuple):
        if (conn := self._cluster_snapshot_connection.get()) is not None:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                return cur.fetchall()
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
                return cur.fetchall()

    # -- Traces -----------------------------------------------------------

    _TRACE_READ_COLUMNS = """trace_id, parent_span_id, started_at, ended_at,
        provider, operation, request_model, response_model, input_tokens,
        output_tokens, temperature, max_tokens, finish_reason, error,
        latency_ms, prompt_redacted, response_redacted, raw_messages,
        tenant_id, session_id, user_id_hash, cluster_id, tags, cost_usd,
        analysis_started_at_us, analysis_started_at_state,
        analysis_raw_messages_utf8_bytes, analysis_raw_messages_state,
        service_name, environment"""
    # Older readers need only Trace fields. The derived binding belongs to writes.
    _TRACE_COLUMNS = _TRACE_READ_COLUMNS + ", evaluation_fingerprint"

    def _insert_trace_cursor(self, cur, trace: Trace) -> None:
        # Only the fixed, class-owned column list is interpolated; every trace
        # value remains a driver-bound parameter.
        sql = (
            f"INSERT INTO traces ({self._TRACE_COLUMNS}) VALUES ("  # nosec B608
            "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,"
            "%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s,%s,%s,%s,%s) "
            "ON CONFLICT (trace_id) DO UPDATE SET "
            "ended_at = EXCLUDED.ended_at, "
            "response_model = EXCLUDED.response_model, "
            "input_tokens = EXCLUDED.input_tokens, "
            "output_tokens = EXCLUDED.output_tokens, "
            "finish_reason = EXCLUDED.finish_reason, "
            "tags = CASE WHEN traces.tags IS NULL OR jsonb_typeof(traces.tags)='object' "
            "THEN COALESCE(traces.tags,'{}'::jsonb) || %s::jsonb ELSE traces.tags END, "
            "error = EXCLUDED.error, "
            "latency_ms = EXCLUDED.latency_ms, "
            "prompt_redacted = EXCLUDED.prompt_redacted, "
            "response_redacted = EXCLUDED.response_redacted, "
            "parent_span_id = COALESCE(EXCLUDED.parent_span_id, traces.parent_span_id), "
            "cluster_id = COALESCE(EXCLUDED.cluster_id, traces.cluster_id), "
            "cost_usd = EXCLUDED.cost_usd, "
            "evaluation_fingerprint = EXCLUDED.evaluation_fingerprint "
            "WHERE COALESCE(NULLIF(traces.tenant_id,''),'__verdict_local__') = "
            "COALESCE(NULLIF(EXCLUDED.tenant_id,''),'__verdict_local__')"
        )
        cur.execute(
            sql,
            (
                trace.trace_id,
                trace.parent_span_id,
                trace.started_at,
                trace.ended_at,
                trace.provider,
                trace.operation.value,
                trace.request_model,
                trace.response_model,
                trace.input_tokens,
                trace.output_tokens,
                trace.temperature,
                trace.max_tokens,
                trace.finish_reason,
                trace.error,
                trace.latency_ms,
                trace.prompt_redacted,
                trace.response_redacted,
                json.dumps(trace.raw_messages) if trace.raw_messages else None,
                trace.tenant_id,
                trace.session_id,
                trace.user_id_hash,
                trace.cluster_id,
                json.dumps(trace.tags),
                trace.cost_usd,
                trace.analysis_started_at_us,
                trace.analysis_started_at_state,
                trace.analysis_raw_messages_utf8_bytes,
                trace.analysis_raw_messages_state,
                trace.service_name,
                trace.environment,
                trace_evaluation_fingerprint(trace),
                json.dumps(response_marker_updates(trace.tags)),
            ),
        )
        if cur.rowcount != 1:
            raise ValueError("trace identity belongs to another tenant")

    def insert_trace(self, trace: Trace) -> None:
        sanitize_trace(trace)
        populate_trace_analysis_fields(trace)
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            self._insert_trace_cursor(cur, trace)

    def _row_to_trace(self, row) -> Trace:
        return Trace(
            trace_id=row[0],
            parent_span_id=row[1],
            started_at=row[2],
            ended_at=row[3],
            provider=row[4] or "",
            operation=Operation(row[5] or "chat"),
            request_model=row[6] or "",
            response_model=row[7] or "",
            input_tokens=row[8],
            output_tokens=row[9],
            temperature=row[10],
            max_tokens=row[11],
            finish_reason=row[12],
            error=row[13],
            latency_ms=row[14],
            prompt_redacted=row[15],
            response_redacted=row[16],
            raw_messages=(
                row[17] if isinstance(row[17], list) else json.loads(row[17]) if row[17] else None
            ),
            tenant_id=row[18],
            session_id=row[19],
            user_id_hash=row[20],
            cluster_id=row[21],
            tags=(row[22] if isinstance(row[22], dict) else json.loads(row[22]) if row[22] else {}),
            cost_usd=row[23],
            analysis_started_at_us=row[24],
            analysis_started_at_state=row[25],
            analysis_raw_messages_utf8_bytes=row[26],
            analysis_raw_messages_state=row[27],
            service_name=row[28],
            environment=row[29],
        )

    @staticmethod
    def _read_normalized_bundles_connection(
        conn,
        tenant_id: str,
        run_ids: tuple[str, ...],
    ) -> list[AgentRunBundle]:
        if not run_ids:
            return []
        from psycopg.rows import dict_row

        placeholders = ",".join("%s" for _ in run_ids)
        params = (tenant_id, *run_ids)
        with conn.cursor(row_factory=dict_row) as cur:
            cur.execute(
                """SELECT r.*,
                          s.source_kind,
                          s.source_locator_hash,
                          s.started_at AS source_started_at,
                          s.observed_at AS source_observed_at,
                          s.ended_at AS source_ended_at
                   FROM agent_runs r JOIN import_sources s
                     ON s.tenant_id=r.tenant_id
                    AND s.source_session_id=r.source_session_id
                   WHERE r.tenant_id=%s AND r.run_id IN ("""
                + placeholders
                + ")",  # nosec B608 -- placeholders are generated, never user text
                params,
            )
            run_rows = cur.fetchall()
            cur.execute(
                "SELECT * FROM agent_turns WHERE tenant_id=%s AND run_id IN ("
                + placeholders
                + ") ORDER BY run_id,sequence,turn_id",  # nosec B608
                params,
            )
            turn_rows = cur.fetchall()
            cur.execute(
                "SELECT * FROM agent_events WHERE tenant_id=%s AND run_id IN ("
                + placeholders
                + ") ORDER BY run_id,turn_id,sequence,event_id",  # nosec B608
                params,
            )
            event_rows = cur.fetchall()
        turns_by_run: dict[str, list[dict[str, object]]] = {}
        for row in turn_rows:
            turns_by_run.setdefault(row["run_id"], []).append(row)
        events_by_run: dict[str, list[dict[str, object]]] = {}
        for row in event_rows:
            events_by_run.setdefault(row["run_id"], []).append(row)
        by_id: dict[str, AgentRunBundle] = {}
        for row in run_rows:
            run_id = row["run_id"]
            source = {
                "tenant_id": row["tenant_id"],
                "source_session_id": row["source_session_id"],
                "source_kind": row["source_kind"],
                "source_locator_hash": row["source_locator_hash"],
                "started_at": row["source_started_at"],
                "observed_at": row["source_observed_at"],
                "ended_at": row["source_ended_at"],
            }
            by_id[run_id] = bundle_from_normalized_rows(
                source,
                row,
                turns_by_run.get(run_id, ()),
                events_by_run.get(run_id, ()),
            )
        return [by_id[run_id] for run_id in run_ids if run_id in by_id]

    def _write_normalized_bundle_cursor(
        self,
        cur,
        bundle: AgentRunBundle | AgentCaptureBatch,
        text_compatibility: _LegacyLocalTextUpgrade | None = None,
        *,
        local_source: str | None = None,
        input_peaks: dict[str, int] | None = None,
        automatic_turn_ids: frozenset[str] = frozenset(),
    ) -> None:
        bundle = normalize_bundle_timestamps(bundle)
        tenant_id = bundle.run.tenant_id
        from psycopg.rows import dict_row

        with cur.connection.cursor(row_factory=dict_row) as read_cur:
            read_cur.execute(
                "SELECT * FROM import_sources WHERE tenant_id=%s AND source_session_id=%s",
                (tenant_id, bundle.session.source_session_id),
            )
            row = read_cur.fetchone()
            source = merge_source_session(
                source_session_from_row(row) if row is not None else None,
                bundle.session,
            )
            read_cur.execute(
                "SELECT * FROM agent_runs WHERE tenant_id=%s AND run_id=%s",
                (tenant_id, bundle.run.run_id),
            )
            row = read_cur.fetchone()
            run = merge_agent_run(
                agent_run_from_row(row) if row is not None else None,
                bundle.run,
            )
            turns = list(bundle.turns)
            if turns:
                read_cur.execute(
                    "SELECT * FROM agent_turns WHERE tenant_id=%s AND run_id=%s "
                    "AND turn_id=ANY(%s)",
                    (tenant_id, bundle.run.run_id, [turn.turn_id for turn in turns]),
                )
                current_turns = {
                    row["turn_id"]: agent_turn_from_row(row) for row in read_cur.fetchall()
                }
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
                read_cur.execute(
                    "SELECT * FROM agent_events WHERE tenant_id=%s AND run_id=%s "
                    "AND event_id=ANY(%s)",
                    (tenant_id, bundle.run.run_id, [event.event_id for event in events]),
                )
                current_events = {
                    row["event_id"]: agent_event_from_row(row) for row in read_cur.fetchall()
                }
                events = [
                    merge_agent_event(current_events.get(event.event_id), event, local_source=local_source)
                    for event in events
                ]
        cur.execute(
            """INSERT INTO import_sources (
                   tenant_id,source_session_id,source_kind,source_locator_hash,
                   started_at,observed_at,ended_at
               ) VALUES (%s,%s,%s,%s,%s,%s,%s)
               ON CONFLICT (tenant_id,source_session_id) DO UPDATE SET
                   source_kind=EXCLUDED.source_kind,
                   source_locator_hash=EXCLUDED.source_locator_hash,
                   started_at=EXCLUDED.started_at,
                   observed_at=EXCLUDED.observed_at,
                   ended_at=EXCLUDED.ended_at""",
            (
                source.tenant_id,
                source.source_session_id,
                source.source_kind,
                source.source_locator_hash,
                source.started_at,
                source.observed_at,
                source.ended_at,
            ),
        )
        cur.execute(
            """INSERT INTO agent_runs (
                   tenant_id,run_id,source_session_id,started_at,ended_at,status,
                   agent_name,agent_version,configuration_fingerprint,
                   session_id,parent_run_id,service_name,environment,instance_id,
                   updated_at
               ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,now())
               ON CONFLICT (tenant_id,run_id) DO UPDATE SET
                   source_session_id=EXCLUDED.source_session_id,
                   started_at=EXCLUDED.started_at,
                   ended_at=EXCLUDED.ended_at,
                   status=EXCLUDED.status,
                   agent_name=EXCLUDED.agent_name,
                   agent_version=EXCLUDED.agent_version,
                   configuration_fingerprint=EXCLUDED.configuration_fingerprint,
                   session_id=EXCLUDED.session_id,
                   parent_run_id=EXCLUDED.parent_run_id,
                   service_name=EXCLUDED.service_name,
                   environment=EXCLUDED.environment,
                   instance_id=EXCLUDED.instance_id,
                   updated_at=now()""",
            (
                run.tenant_id,
                run.run_id,
                run.source_session_id,
                run.started_at,
                run.ended_at,
                run.status.value,
                run.agent_name,
                run.agent_version,
                run.configuration_fingerprint,
                run.session_id,
                run.parent_run_id,
                run.service_name,
                run.environment,
                run.instance_id,
            ),
        )
        cur.executemany(
            """INSERT INTO agent_turns (
                   tenant_id,turn_id,run_id,sequence,started_at,ended_at,status,
                   user_request_redacted,final_response_redacted,
                   request_state,response_state,input_tokens,cached_input_tokens,
                   cache_write_input_tokens,output_tokens,reasoning_output_tokens,
                   total_tokens,token_usage_basis,request_truncated,response_truncated,
                   progress_redacted,local_peak_input_tokens
               ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
               ON CONFLICT (tenant_id,run_id,turn_id) DO UPDATE SET
                   ended_at=EXCLUDED.ended_at,
                   status=EXCLUDED.status,
                   user_request_redacted=EXCLUDED.user_request_redacted,
                   final_response_redacted=EXCLUDED.final_response_redacted,
                   request_state=EXCLUDED.request_state,
                   response_state=EXCLUDED.response_state,
                   input_tokens=EXCLUDED.input_tokens,
                   cached_input_tokens=EXCLUDED.cached_input_tokens,
                   cache_write_input_tokens=EXCLUDED.cache_write_input_tokens,
                   output_tokens=EXCLUDED.output_tokens,
                   reasoning_output_tokens=EXCLUDED.reasoning_output_tokens,
                   total_tokens=EXCLUDED.total_tokens,
                   token_usage_basis=EXCLUDED.token_usage_basis,
                   request_truncated=EXCLUDED.request_truncated,
                   response_truncated=EXCLUDED.response_truncated,
                   progress_redacted=EXCLUDED.progress_redacted,
                   local_peak_input_tokens=CASE WHEN %s THEN EXCLUDED.local_peak_input_tokens
                       ELSE agent_turns.local_peak_input_tokens END""",
            [
                (
                    run.tenant_id,
                    turn.turn_id,
                    turn.run_id,
                    turn.sequence,
                    turn.started_at,
                    turn.ended_at,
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
                    turn.request_truncated,
                    turn.response_truncated,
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
        cur.executemany(
            """INSERT INTO agent_events (
                   tenant_id,event_id,run_id,turn_id,sequence,occurred_at,
                   event_type,status,provenance,attributes_json,
                   privacy_classification,omission_reason,trace_id,
                   producer_id,producer_sequence,parent_event_id
               ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s,%s,%s)
               ON CONFLICT (tenant_id,run_id,event_id) DO UPDATE SET
                   status=EXCLUDED.status,
                   attributes_json=EXCLUDED.attributes_json,
                   privacy_classification=EXCLUDED.privacy_classification,
                   omission_reason=EXCLUDED.omission_reason,
                   trace_id=EXCLUDED.trace_id,
                   producer_id=EXCLUDED.producer_id,
                   producer_sequence=EXCLUDED.producer_sequence,
                   parent_event_id=EXCLUDED.parent_event_id""",
            [
                (
                    run.tenant_id,
                    event.event_id,
                    turn_run_ids[event.turn_id],
                    event.turn_id,
                    event.sequence,
                    event.occurred_at,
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

    def _migrate_agent_run_bundles_cursor(self, cur) -> bool:
        migration_name = "normalize_agent_evidence_v1"
        cur.execute(
            "SELECT name FROM verdict_schema_migrations WHERE name=ANY(%s)",
            ([migration_name, LEGACY_AGENT_WRITER_MIGRATION],),
        )
        applied = {row[0] for row in cur.fetchall()}
        if applied == {migration_name, LEGACY_AGENT_WRITER_MIGRATION}:
            return False
        cur.execute("LOCK TABLE agent_run_bundles IN SHARE ROW EXCLUSIVE MODE")
        cur.execute(
            "SELECT name FROM verdict_schema_migrations WHERE name=ANY(%s)",
            ([migration_name, LEGACY_AGENT_WRITER_MIGRATION],),
        )
        applied = {row[0] for row in cur.fetchall()}
        if migration_name not in applied:
            cur.execute(
                "SELECT payload_json,content_hash FROM agent_run_bundles ORDER BY tenant_id,run_id"
            )
            for payload, content_hash in cur.fetchall():
                bundle = agent_run_bundle_from_json(payload)
                if bundle.content_hash != content_hash:
                    raise RuntimeError("stored agent run bundle content hash is inconsistent")
                linked_ids = tuple(
                    event.trace_id for event in bundle.events if event.trace_id is not None
                )
                available_ids: set[str] = set()
                if linked_ids:
                    cur.execute(
                        "SELECT trace_id FROM traces WHERE trace_id=ANY(%s)",
                        (list(linked_ids),),
                    )
                    available_ids = {row[0] for row in cur.fetchall()}
                bundle = detach_missing_trace_links(bundle, available_ids)
                self._write_normalized_bundle_cursor(cur, bundle)
            cur.execute(
                "INSERT INTO verdict_schema_migrations(name) VALUES (%s)",
                (migration_name,),
            )
        orphaned_legacy_write = False
        if LEGACY_AGENT_WRITER_MIGRATION not in applied:
            cur.execute(
                f"""CREATE OR REPLACE FUNCTION reject_legacy_agent_run_bundle_write()
                RETURNS trigger LANGUAGE plpgsql AS $$
                BEGIN
                    RAISE EXCEPTION '{LEGACY_AGENT_WRITER_ERROR}';
                END
                $$"""  # nosec B608 -- compile-time message
            )
            cur.execute(
                "DROP TRIGGER IF EXISTS reject_legacy_agent_run_bundle_write ON agent_run_bundles"
            )
            cur.execute(
                """CREATE TRIGGER reject_legacy_agent_run_bundle_write
                BEFORE INSERT OR UPDATE ON agent_run_bundles
                FOR EACH ROW EXECUTE FUNCTION reject_legacy_agent_run_bundle_write()"""
            )
            cur.execute(
                """SELECT 1 FROM agent_run_bundles b
                   LEFT JOIN agent_runs r
                     ON r.tenant_id=b.tenant_id AND r.run_id=b.run_id
                   WHERE r.run_id IS NULL LIMIT 1"""
            )
            orphaned_legacy_write = cur.fetchone() is not None
        if not orphaned_legacy_write:
            cur.execute(
                "INSERT INTO verdict_schema_migrations(name) VALUES (%s) "
                "ON CONFLICT(name) DO NOTHING",
                (LEGACY_AGENT_WRITER_MIGRATION,),
            )
        return orphaned_legacy_write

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
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT source_locator_hash,started_at FROM local_source_scan_attempts "
                    "WHERE tenant_id=%s AND source_kind=%s AND source_scope=%s",
                    (tenant_id, source_kind, source_scope),
                )
                rows = cur.fetchall()
        return {locator: started.isoformat() for locator, started in rows}

    def local_scan_attempt_summary(self, tenant_id: str) -> list[tuple[str | None, int, str]]:
        """Return grouped latest per-file outcomes without paths or locator hashes."""
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT outcome_code,COUNT(*),MAX(started_at) "
                    "FROM local_source_scan_attempts WHERE tenant_id=%s GROUP BY outcome_code",
                    (tenant_id,),
                )
                rows = cur.fetchall()
        return [(code, int(count), started.isoformat()) for code, count, started in rows]

    def claim_local_scan_attempt(
        self, tenant_id: str, source_kind: str, source_scope: str,
        locator_hash: str, started_at: str, observed_size: int,
        observed_mtime_ns: int,
    ) -> int:
        with self._pool.connection() as conn:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "INSERT INTO local_source_scan_attempts "
                    "(tenant_id,source_kind,source_scope,source_locator_hash,generation,"
                    "started_at,observed_size,observed_mtime_ns) "
                    "VALUES (%s,%s,%s,%s,1,%s,%s,%s) ON CONFLICT "
                    "(tenant_id,source_kind,source_scope,source_locator_hash) "
                    "DO UPDATE SET generation=local_source_scan_attempts.generation+1,"
                    "started_at=excluded.started_at,finished_at=NULL,outcome_code=NULL,"
                    "observed_size=excluded.observed_size,"
                    "observed_mtime_ns=excluded.observed_mtime_ns,"
                    "accepted_revision=NULL,projection_complete=NULL,source_line_complete=NULL "
                    "RETURNING generation",
                    (tenant_id, source_kind, source_scope, locator_hash, started_at,
                     observed_size, observed_mtime_ns),
                )
                return int(cur.fetchone()[0])

    def finish_local_scan_attempt(
        self, tenant_id: str, source_kind: str, source_scope: str,
        locator_hash: str, generation: int, finished_at: str,
        outcome_code: str, accepted_revision: str | None,
        projection_complete: bool, source_line_complete: bool,
    ) -> bool:
        with self._pool.connection() as conn:
            with conn.transaction(), conn.cursor() as cur:
                cur.execute(
                    "UPDATE local_source_scan_attempts SET finished_at=%s,outcome_code=%s,"
                    "accepted_revision=%s,projection_complete=%s,source_line_complete=%s "
                    "WHERE tenant_id=%s AND source_kind=%s AND source_scope=%s "
                    "AND source_locator_hash=%s AND generation=%s",
                    (finished_at, outcome_code, accepted_revision,
                     projection_complete, source_line_complete, tenant_id,
                     source_kind, source_scope, locator_hash, generation),
                )
                return cur.rowcount == 1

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
        from psycopg import IntegrityError

        try:
            with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
                if automatic_ids:
                    cur.execute(
                        "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                        (f"cluster-registry:{capture.run.tenant_id}",),
                    )
                for lock_key in (
                    f"agent-source-id:{capture.run.tenant_id}:{capture.session.source_session_id}",
                    "agent-source-locator:"
                    f"{capture.run.tenant_id}:{capture.session.source_kind}:"
                    f"{capture.session.source_locator_hash}",
                ):
                    cur.execute(
                        "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                        (lock_key,),
                    )
                cur.execute(
                    "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                    (f"agent-run:{capture.run.tenant_id}:{capture.run.run_id}",),
                )
                local_source = None
                if local_revision is not None:
                    if local_path is None or not isinstance(capture, AgentRunBundle):
                        raise ValueError("local source path is required")
                    cur.execute(
                        "SELECT * FROM import_sources WHERE tenant_id=%s "
                        "AND source_session_id=%s FOR UPDATE",
                        (capture.run.tenant_id, capture.session.source_session_id),
                    )
                    source_row = cur.fetchone()
                    prior = revision_from_row(
                        dict(zip([column.name for column in cur.description], source_row,
                                 strict=True)) if source_row is not None else None
                    )
                    rewritten, verified_prefix = verify_source_revision(
                        local_path, local_revision, prior,
                    )
                    cur.execute(
                        "SELECT event_id FROM local_recent_event_facts "
                        "WHERE tenant_id=%s AND run_id=%s",
                        (capture.run.tenant_id, capture.run.run_id),
                    )
                    require_all_retained_facts(
                        {row[0] for row in cur.fetchall()},
                        recent_facts, historical_facts,
                    )
                    local_source = verified_merge_source(
                        capture.session.source_kind, local_revision, prior,
                        rewritten=rewritten, existing=source_row is not None,
                    )
                    if source_row is not None and (
                        prior is None or rewritten or capture.session.source_kind == "claude-code"
                    ):
                        previous = self._read_normalized_bundles_connection(
                            conn, capture.run.tenant_id, (capture.run.run_id,),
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
                    cur.execute(
                        "DELETE FROM agent_events WHERE tenant_id=%s AND run_id=%s "
                        "AND provenance='verdict:partial_source_line'",
                        (capture.run.tenant_id, capture.run.run_id),
                    )
                    current_limits = {
                        event.event_id for event in capture.events
                        if event.provenance == "verdict:capture_limit"
                    }
                    cur.execute(
                        "SELECT event_id FROM agent_events WHERE tenant_id=%s AND run_id=%s "
                        "AND provenance='verdict:capture_limit'",
                        (capture.run.tenant_id, capture.run.run_id),
                    )
                    for (prior_limit,) in cur.fetchall():
                        if prior_limit not in current_limits:
                            cur.execute(
                                "DELETE FROM agent_events WHERE tenant_id=%s AND run_id=%s "
                                "AND event_id=%s",
                                (capture.run.tenant_id, capture.run.run_id, prior_limit),
                            )
                if automatic_ids:
                    cur.execute(
                        "SELECT turn_id,trace_id FROM agent_events "
                        "WHERE tenant_id=%s AND run_id=%s AND trace_id IS NOT NULL "
                        "UNION ALL SELECT turn_id,trace_id FROM local_recent_event_facts "
                        "WHERE tenant_id=%s AND run_id=%s AND trace_id IS NOT NULL",
                        (capture.run.tenant_id, capture.run.run_id,
                         capture.run.tenant_id, capture.run.run_id),
                    )
                    projected_trace_ids = {trace.trace_id for trace in capture_traces}
                    if any(
                        turn_id in automatic_ids and trace_id not in projected_trace_ids
                        for turn_id, trace_id in cur.fetchall()
                    ):
                        raise ValueError("local_source_reprojection_required")
                prepared_traces = []
                message_updates: set[str] = set()
                for trace in capture_traces:
                    cur.execute(
                        f"SELECT {self._TRACE_READ_COLUMNS} FROM traces "  # nosec B608
                        "WHERE trace_id=%s FOR UPDATE",
                        (trace.trace_id,),
                    )
                    row = cur.fetchone()
                    current = self._row_to_trace(row) if row else None
                    if (current is not None and current.prompt_redacted is not None
                            and trace.trace_id in automatic_trace_ids):
                        cur.execute(
                            "SELECT 1 FROM trace_cluster_assignments "
                            "WHERE tenant_id=%s AND trace_id=%s LIMIT 1",
                            (capture.run.tenant_id, trace.trace_id),
                        )
                        if current.cluster_id is not None or cur.fetchone() is not None:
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
                    self._insert_trace_cursor(cur, trace)
                    if trace.trace_id in message_updates:
                        cur.execute(
                            """UPDATE traces SET
                               raw_messages=%s::jsonb,
                               analysis_raw_messages_utf8_bytes=%s,
                               analysis_raw_messages_state=%s
                               WHERE trace_id=%s""",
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
                        cur.execute(
                            "INSERT INTO local_recent_trace_evidence "
                            "(trace_id,tenant_id,evidence_fingerprint) VALUES (%s,%s,%s) "
                            "ON CONFLICT(trace_id) DO UPDATE SET "
                            "evidence_fingerprint=EXCLUDED.evidence_fingerprint",
                            (trace.trace_id, capture.run.tenant_id,
                             trace_evidence_fingerprint(trace)),
                        )
                linked_ids = tuple(sorted(linked_trace_ids))
                if linked_ids:
                    placeholders = ",".join("%s" for _ in linked_ids)
                    cur.execute(
                        "SELECT trace_id,tenant_id FROM traces WHERE trace_id IN ("
                        + placeholders
                        + ")",  # nosec B608
                        linked_ids,
                    )
                    tenants = {trace_id: tenant_id for trace_id, tenant_id in cur.fetchall()}
                    require_same_tenant_linked_traces(capture.run.tenant_id, linked_ids, tenants)
                self._write_normalized_bundle_cursor(
                    cur, capture, text_compatibility,
                    input_peaks=input_peaks if local_revision is not None else None,
                    local_source=local_source,
                    automatic_turn_ids=frozenset(automatic_turn_ids),
                )
                if local_revision is not None:
                    cur.execute(
                        "DELETE FROM local_tail_turn_facts WHERE tenant_id=%s AND run_id=%s",
                        (capture.run.tenant_id, capture.run.run_id),
                    )
                    if full_projection is not None:
                        cur.executemany(
                            "INSERT INTO local_tail_turn_facts "
                            "(tenant_id,run_id,turn_id,sequence,started_at,payload_json) "
                            "VALUES (%s,%s,%s,%s,%s,%s)",
                            [(capture.run.tenant_id, capture.run.run_id, turn.turn_id,
                              turn.sequence, turn.started_at, tail_turn_json(turn))
                             for turn in full_projection.tail_turns],
                        )
                    for fact in all_recent_facts:
                        cur.execute(
                            "SELECT * FROM local_recent_event_facts WHERE tenant_id=%s "
                            "AND run_id=%s AND event_id=%s FOR UPDATE",
                            (capture.run.tenant_id, capture.run.run_id, fact.event.event_id),
                        )
                        record = cur.fetchone()
                        prior_fact = (
                            dict(zip((column.name for column in cur.description), record,
                                     strict=True)) if record is not None else None
                        )
                        if prior_fact is not None and (
                            prior_fact["source_ordinal"] != fact.source_ordinal
                            or prior_fact["turn_sequence"] != fact.turn_sequence
                        ):
                            raise ValueError("local recent fact source identity changed")
                        old_event = (
                            agent_event_from_row(prior_fact) if prior_fact is not None
                            else None
                        )
                        event = merge_agent_event(old_event, fact.event, local_source=local_source)
                        first_seen = (
                            prior_fact["first_seen_revision"] if prior_fact is not None
                            else local_revision.full_sha256
                        )
                        cur.execute(
                            "INSERT INTO local_recent_event_facts "
                            "(tenant_id,run_id,event_id,turn_id,source_ordinal,turn_sequence,"
                            "sequence,occurred_at,event_type,status,provenance,attributes_json,"
                            "privacy_classification,omission_reason,trace_id,first_seen_revision) "
                            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s) "
                            "ON CONFLICT(tenant_id,run_id,event_id) DO UPDATE SET "
                            "status=EXCLUDED.status,attributes_json=EXCLUDED.attributes_json,"
                            "privacy_classification=EXCLUDED.privacy_classification,"
                            "omission_reason=EXCLUDED.omission_reason,trace_id=EXCLUDED.trace_id",
                            (capture.run.tenant_id, capture.run.run_id, event.event_id,
                             event.turn_id, fact.source_ordinal, fact.turn_sequence,
                             event.sequence, event.occurred_at, event.event_type.value,
                             event.status.value, event.provenance,
                             json.dumps(event.attributes, ensure_ascii=False),
                             event.privacy_classification.value, event.omission_reason,
                             event.trace_id, first_seen),
                        )
                    cur.execute(
                        "UPDATE import_sources SET local_full_bytes=%s,local_full_sha256=%s,"
                        "local_prefix_bytes=%s,local_prefix_sha256=%s,local_partial_line=%s,"
                        "local_source_turn_count=%s,local_source_event_count=%s,"
                        "local_v1_turn_count=%s,local_v1_event_count=%s,"
                        "local_projection_complete=%s,"
                        "local_min_turn_at=%s,local_max_turn_at=%s "
                        "WHERE tenant_id=%s AND source_session_id=%s",
                        (local_revision.full_bytes, local_revision.full_sha256,
                         local_revision.complete_prefix_bytes,
                         local_revision.complete_prefix_sha256,
                         local_revision.partial_final_line,
                         local_revision.source_turn_count, local_revision.source_event_count,
                         local_revision.v1_turn_count, local_revision.v1_event_count,
                         full_projection is not None,
                         local_revision.min_turn_at, local_revision.max_turn_at,
                         capture.run.tenant_id,
                         capture.session.source_session_id),
                    )
                    if window is not None:
                        cur.execute(
                            "SELECT sample_json FROM local_recent_events "
                            "WHERE tenant_id=%s AND run_id=%s FOR UPDATE",
                            (capture.run.tenant_id, capture.run.run_id),
                        )
                        old_window = cur.fetchone()
                        if not (old_window is not None and same_recent_window(
                            json.loads(old_window[0]), window,
                        )):
                            cur.execute(
                            "INSERT INTO local_recent_events "
                            "(tenant_id,run_id,source_prefix_bytes,source_prefix_sha256,"
                            "captured_at,sample_json) VALUES (%s,%s,%s,%s,%s,%s) "
                            "ON CONFLICT(tenant_id,run_id) DO UPDATE SET "
                            "source_prefix_bytes=excluded.source_prefix_bytes,"
                            "source_prefix_sha256=excluded.source_prefix_sha256,"
                            "captured_at=excluded.captured_at,sample_json=excluded.sample_json",
                            (capture.run.tenant_id, capture.run.run_id,
                             local_revision.full_bytes, local_revision.full_sha256,
                             window["capturedAt"], recent_window_json),
                            )
                    else:
                        cur.execute(
                            "SELECT sample_json FROM local_recent_events "
                            "WHERE tenant_id=%s AND run_id=%s FOR UPDATE",
                            (capture.run.tenant_id, capture.run.run_id),
                        )
                        old_window = cur.fetchone()
                        if (old_window is not None and
                                json.loads(old_window[0]).get("schema")
                                == "local-recent-window-v2"):
                            cur.execute(
                                "DELETE FROM local_recent_events WHERE tenant_id=%s AND run_id=%s",
                                (capture.run.tenant_id, capture.run.run_id),
                            )
        except IntegrityError as exc:
            raise ValueError("agent capture conflicts with existing evidence") from exc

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
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s,0))",
                        (f"verdict-local-recent:{tenant_id}:{run_id}",))
            if prefix_digest(source_prefix_bytes) != source_prefix_sha256:
                raise ValueError("recent_sample_source_changed")
            cur.execute(
                "SELECT source_prefix_bytes,source_prefix_sha256,sample_json FROM local_recent_events "
                "WHERE tenant_id=%s AND run_id=%s FOR UPDATE", (tenant_id, run_id),
            )
            prior = cur.fetchone()
            if prior is not None:
                old_bytes, old_hash, old_sample_json = prior
                if json.loads(old_sample_json).get("schema") == "local-recent-window-v2":
                    raise ValueError("recent_sample_superseded")
                if (source_prefix_bytes < old_bytes
                        or prefix_digest(old_bytes) != old_hash
                        or (source_prefix_bytes == old_bytes
                            and source_prefix_sha256 != old_hash)):
                    raise ValueError("recent_sample_source_conflict")
                if source_prefix_bytes == old_bytes:
                    return False
            cur.execute(
                "INSERT INTO local_recent_events "
                "(tenant_id,run_id,source_prefix_bytes,source_prefix_sha256,captured_at,sample_json) "
                "VALUES (%s,%s,%s,%s,%s,%s) ON CONFLICT(tenant_id,run_id) DO UPDATE SET "
                "source_prefix_bytes=excluded.source_prefix_bytes,"
                "source_prefix_sha256=excluded.source_prefix_sha256,"
                "captured_at=excluded.captured_at,sample_json=excluded.sample_json",
                (tenant_id, run_id, source_prefix_bytes, source_prefix_sha256,
                 json.loads(sample_json)["capturedAt"], sample_json),
            )
            return True

    def get_recent_local_events(self, tenant_id: str, run_id: str) -> dict | None:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT sample_json FROM local_recent_events WHERE tenant_id=%s AND run_id=%s",
                (tenant_id, run_id),
            )
            row = cur.fetchone()
        return json.loads(row[0]) if row is not None else None

    def list_local_recent_fact_positions(
        self, tenant_id: str, run_id: str,
    ) -> tuple[tuple[int, int, int, str], ...]:
        with self._pool.connection() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT source_ordinal,turn_sequence,sequence,event_id "
                "FROM local_recent_event_facts WHERE tenant_id=%s AND run_id=%s "
                "ORDER BY source_ordinal", (tenant_id, run_id),
            )
            return tuple(cur.fetchall())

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
        cursor_clause = "AND (t.started_at,t.run_id,t.turn_id) < (%s,%s,%s)" if before else ""
        params = [evaluator_fingerprint, tenant_id]
        if before:
            params.extend(before)
        params.append(limit + 1)
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            if mode:
                cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            cur.execute(
                "SELECT t.*, j.evidence_fingerprint AS judgment_evidence,"
                "j.status AS judgment_status,j.result_json AS judgment_json FROM agent_turns t "
                "JOIN agent_runs r ON r.tenant_id=t.tenant_id AND r.run_id=t.run_id "
                "JOIN import_sources s ON s.tenant_id=r.tenant_id "
                "AND s.source_session_id=r.source_session_id "
                "LEFT JOIN agent_turn_judgments j ON j.tenant_id=t.tenant_id "
                "AND j.run_id=t.run_id AND j.turn_id=t.turn_id "
                "AND j.evaluator_fingerprint=%s WHERE t.tenant_id=%s "
                "AND (" + _EVALUABLE_LOCAL_TURN + ") "
                + cursor_clause + " ORDER BY t.started_at DESC,t.run_id DESC,t.turn_id DESC LIMIT %s",
                params,
            )
            columns = [column.name for column in cur.description]
            rows = [dict(zip(columns, row, strict=True)) for row in cur.fetchall()]
            counts_by_turn = read_turn_evidence_batch(
                cur, mode, postgres=True, tenant_id=tenant_id,
                turn_keys=[(row["run_id"], row["turn_id"]) for row in rows[:limit]],
            )
            items = []
            for row in rows[:limit]:
                turn = agent_turn_from_row(row)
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
        return items, len(rows) > limit

    def save_agent_turn_judgment_if_current(self, judgment: AgentTurnJudgment) -> str:
        judgment, payload = sanitized_turn_judgment(judgment)
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            # Capture locks the source before updating turns. Read that revision
            # under a conflicting lock before checking the turn and writing a
            # judgment, so a partial append cannot race this commit.
            cur.execute(
                "SELECT s.source_session_id FROM import_sources s JOIN agent_runs r "
                "ON r.tenant_id=s.tenant_id AND r.source_session_id=s.source_session_id "
                "WHERE r.tenant_id=%s AND r.run_id=%s FOR SHARE OF s",
                (judgment.tenant_id, judgment.run_id),
            )
            cur.execute(
                "SELECT t.* FROM agent_turns t "
                "JOIN agent_runs r ON r.tenant_id=t.tenant_id AND r.run_id=t.run_id "
                "JOIN import_sources s ON s.tenant_id=r.tenant_id "
                "AND s.source_session_id=r.source_session_id "
                "WHERE t.tenant_id=%s AND t.run_id=%s AND t.turn_id=%s "
                "AND (" + _EVALUABLE_LOCAL_TURN + ") FOR UPDATE OF t",
                (judgment.tenant_id, judgment.run_id, judgment.turn_id),
            )
            row = cur.fetchone()
            turn = dict(zip([column.name for column in cur.description], row, strict=True)) if row else None
            cur.execute(
                "SELECT result_json,evidence_fingerprint,status FROM agent_turn_judgments WHERE tenant_id=%s "
                "AND run_id=%s AND turn_id=%s AND evaluator_fingerprint=%s",
                (judgment.tenant_id, judgment.run_id, judgment.turn_id, judgment.evaluator_fingerprint),
            )
            previous = cur.fetchone()
            tool_counts = read_turn_evidence(
                cur, turn_evidence_mode(judgment.evaluator_config),
                postgres=True, tenant_id=judgment.tenant_id,
                run_id=judgment.run_id, turn_id=judgment.turn_id,
            )
            decision = turn_judgment_write_decision(
                agent_turn_from_row(turn) if turn else None, judgment,
                trusted_turn_judgment(
                    previous[0] if previous else None,
                    tenant_id=judgment.tenant_id, run_id=judgment.run_id,
                    turn_id=judgment.turn_id,
                    evaluator_fingerprint=judgment.evaluator_fingerprint,
                    evidence_fingerprint=previous[1] if previous else None,
                    status=previous[2] if previous else None,
                ),
                tool_counts,
            )
            if decision == "saved":
                cur.execute(
                    "INSERT INTO agent_turn_judgments (tenant_id,run_id,turn_id,evaluator_fingerprint,"
                    "evidence_fingerprint,status,evaluated_at,result_json) VALUES (%s,%s,%s,%s,%s,%s,%s,%s) "
                    "ON CONFLICT (tenant_id,run_id,turn_id,evaluator_fingerprint) DO UPDATE SET "
                    "evidence_fingerprint=excluded.evidence_fingerprint,status=excluded.status,"
                    "evaluated_at=excluded.evaluated_at,result_json=excluded.result_json",
                    (judgment.tenant_id, judgment.run_id, judgment.turn_id,
                     judgment.evaluator_fingerprint, judgment.evidence_fingerprint,
                     judgment.status.value, judgment.evaluated_at, payload),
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
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            if mode:
                cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            cur.execute(
                "SELECT t.*,j.evidence_fingerprint AS judgment_evidence,"
                "j.status AS judgment_status,j.result_json AS judgment_json FROM agent_turns t "
                "JOIN agent_runs r ON r.tenant_id=t.tenant_id AND r.run_id=t.run_id "
                "JOIN import_sources s ON s.tenant_id=r.tenant_id "
                "AND s.source_session_id=r.source_session_id "
                "LEFT JOIN agent_turn_judgments j ON j.tenant_id=t.tenant_id "
                "AND j.run_id=t.run_id AND j.turn_id=t.turn_id "
                "AND j.evaluator_fingerprint=%s WHERE t.tenant_id=%s AND t.run_id=%s AND t.turn_id=%s "
                "AND (" + _EVALUABLE_LOCAL_TURN + ")",
                (evaluator_fingerprint, tenant_id, run_id, turn_id),
            )
            raw = cur.fetchone()
            if raw is None:
                return None
            row = dict(zip([column.name for column in cur.description], raw, strict=True))
            turn = agent_turn_from_row(row)
            counts = read_turn_evidence(
                cur, mode, postgres=True, tenant_id=tenant_id, run_id=run_id, turn_id=turn_id,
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

    @contextmanager
    def agent_turn_judge_guard(self, tenant_id, run_id, turn_id, evaluator_fingerprint):
        import psycopg

        key = int.from_bytes(hashlib.sha256(json.dumps(
            ["verdict-turn-judge", tenant_id, run_id, turn_id, evaluator_fingerprint],
            separators=(",", ":"), ensure_ascii=False,
        ).encode("utf-8")).digest()[:8], "big", signed=True)
        # A dedicated session keeps a max_pool=1 storage usable while the
        # provider call runs. Closing it always releases the advisory lock.
        with psycopg.connect(self._dsn, autocommit=True) as conn:
            acquired = bool(conn.execute("SELECT pg_try_advisory_lock(%s)", (key,)).fetchone()[0])
            try:
                yield acquired
            finally:
                if acquired:
                    conn.execute("SELECT pg_advisory_unlock(%s)", (key,))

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
        """Read local coverage and normalized evidence in one MVCC snapshot."""
        _validate_agent_bundle_query(tenant_id, 1)
        _validate_agent_bundle_run_id(run_id)
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            bundles = self._read_normalized_bundles_connection(conn, tenant_id, (run_id,))
            cur.execute(
                "SELECT s.* FROM import_sources s JOIN agent_runs r "
                "ON r.tenant_id=s.tenant_id AND r.source_session_id=s.source_session_id "
                "WHERE r.tenant_id=%s AND r.run_id=%s",
                (tenant_id, run_id),
            )
            row = cur.fetchone()
            revision = revision_from_row(
                dict(zip([column.name for column in cur.description], row, strict=True))
                if row is not None else None
            )
        return (bundles[0] if bundles else None), revision

    def list_agent_run_bundles(
        self,
        tenant_id: str,
        *,
        limit: int = 100,
    ) -> list[AgentRunBundle]:
        _validate_agent_bundle_query(tenant_id, limit)
        rows = self._fetchall(
            """SELECT run_id FROM agent_runs
               WHERE tenant_id=%s ORDER BY started_at DESC,run_id DESC LIMIT %s""",
            (tenant_id, limit),
        )
        run_ids = tuple(row[0] for row in rows)
        with self._pool.connection() as conn:
            return self._read_normalized_bundles_connection(conn, tenant_id, run_ids)

    def load_run_monitor_facts(self, tenant_id: str) -> list[RunMonitorFacts]:
        _validate_agent_bundle_query(tenant_id, 1)
        with self._pool.connection() as conn, conn.transaction():
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            return read_run_monitor_facts(conn, postgres=True, tenant_id=tenant_id)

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
        with self._pool.connection() as conn, conn.transaction():
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
            run_rows = conn.execute(
                "SELECT run_id,tenant_id,session_id,parent_run_id,started_at,status "
                "FROM agent_runs WHERE tenant_id=%s "
                "ORDER BY started_at,run_id LIMIT %s",
                (tenant_id, MAX_LOGICAL_SESSION_MONITOR_RUNS + 1),
            ).fetchall()
            if len(run_rows) > MAX_LOGICAL_SESSION_MONITOR_RUNS:
                raise ValueError("logical-session preview exceeds bounded run limit")
            turn_bound_fields = (
                "COUNT(*),COALESCE(SUM("
                "octet_length(COALESCE(t.user_request_redacted,''))+"
                "octet_length(COALESCE(t.final_response_redacted,''))),0)"
                if evaluator_fingerprint is not None else "COUNT(*),0"
            )
            turn_bounds = conn.execute(
                "WITH selected AS (SELECT run_id FROM agent_runs WHERE tenant_id=%s "
                "ORDER BY started_at,run_id LIMIT %s) SELECT " + turn_bound_fields +
                " FROM agent_turns t JOIN selected s ON s.run_id=t.run_id "
                "WHERE t.tenant_id=%s",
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
                event_total = conn.execute(
                    "WITH selected AS (SELECT run_id FROM agent_runs WHERE tenant_id=%s "
                    "ORDER BY started_at,run_id LIMIT %s) "
                    "SELECT COUNT(*) FROM agent_events e JOIN selected s "
                    "ON s.run_id=e.run_id WHERE e.tenant_id=%s",
                    (tenant_id, MAX_LOGICAL_SESSION_MONITOR_RUNS, tenant_id),
                ).fetchone()[0]
                if event_total > MAX_LOGICAL_SESSION_MONITOR_EVENTS:
                    raise ValueError("logical-session preview exceeds bounded event limit")
                origin_aggregates = tool_origin_aggregate_sql(
                    postgres=True, prefix="e."
                )
                rows = conn.execute(
                    "WITH selected AS (SELECT run_id FROM agent_runs WHERE tenant_id=%s "
                    "ORDER BY started_at,run_id LIMIT %s) "
                    "SELECT e.run_id,e.turn_id,COUNT(*) AS event_count,"
                    "SUM(CASE WHEN e.event_type='tool_call' THEN 1 ELSE 0 END) AS calls,"
                    "SUM(CASE WHEN e.event_type='tool_result' THEN 1 ELSE 0 END) AS results,"
                    "SUM(CASE WHEN e.event_type='tool_result' AND ("
                    "COALESCE(e.attributes_json->'is_error'='true'::jsonb,FALSE) OR "
                    "e.status IN ('failed','timed_out','cancelled')) THEN 1 ELSE 0 END) "
                    "AS error_results,"
                    "SUM(CASE WHEN e.event_type='tool_result' AND NOT ("
                    "COALESCE(e.attributes_json->'is_error'='true'::jsonb,FALSE) OR "
                    "e.status IN ('failed','timed_out','cancelled')) AND ("
                    "e.attributes_json->'is_error' IS DISTINCT FROM 'false'::jsonb OR "
                    "e.status<>'completed') THEN 1 ELSE 0 END) AS unknown_results,"
                    f"{origin_aggregates} "
                    "FROM agent_events e JOIN selected s ON s.run_id=e.run_id "
                    "WHERE e.tenant_id=%s GROUP BY e.run_id,e.turn_id",
                    (tenant_id, MAX_LOGICAL_SESSION_MONITOR_RUNS, tenant_id),
                ).fetchall()
                turn_evidence = {
                    (row[0], row[1]): TurnToolCounts(
                        event_count=row[2], calls=row[3], results=row[4],
                        error_results=row[5], unknown_results=row[6],
                        mcp_calls=row[7], application_calls=row[8],
                        provider_hosted_calls=row[9],
                        origin_not_captured_calls=row[10],
                        origin_unusable_calls=row[11],
                    )
                    for row in rows
                }
            if evaluator_fingerprint is None:
                turn_rows = conn.execute(
                    "WITH selected AS (SELECT run_id FROM agent_runs WHERE tenant_id=%s "
                    "ORDER BY started_at,run_id LIMIT %s) "
                    "SELECT t.run_id,t.turn_id,t.status,"
                    "CASE WHEN t.response_state='present' AND "
                    "length(btrim(COALESCE(t.final_response_redacted,''),%s))>0 "
                    "THEN TRUE ELSE FALSE END AS final_output_present "
                    "FROM agent_turns t JOIN selected s ON s.run_id=t.run_id "
                    "WHERE t.tenant_id=%s ORDER BY t.run_id,t.sequence,t.turn_id",
                    (
                        tenant_id,
                        MAX_LOGICAL_SESSION_MONITOR_RUNS,
                        TEXT_STRIP_CHARACTERS,
                        tenant_id,
                    ),
                ).fetchall()
            else:
                turn_rows = conn.execute(
                    "WITH selected AS (SELECT run_id FROM agent_runs WHERE tenant_id=%s "
                    "ORDER BY started_at,run_id LIMIT %s) "
                    "SELECT t.run_id,t.turn_id,t.sequence,t.started_at,t.ended_at,t.status,"
                    "t.user_request_redacted,t.final_response_redacted,t.request_state,"
                    "t.response_state,t.request_truncated,t.response_truncated "
                    "FROM agent_turns t JOIN selected s ON s.run_id=t.run_id "
                    "WHERE t.tenant_id=%s ORDER BY t.run_id,t.sequence,t.turn_id",
                    (tenant_id, MAX_LOGICAL_SESSION_MONITOR_RUNS, tenant_id),
                ).fetchall()
            def full_turn(row) -> AgentTurn:
                return agent_turn_from_row(dict(zip(
                    (
                        "run_id", "turn_id", "sequence", "started_at", "ended_at",
                        "status", "user_request_redacted", "final_response_redacted",
                        "request_state", "response_state", "request_truncated",
                        "response_truncated",
                    ),
                    row,
                    strict=True,
                )))

            if tool_evidence_mode == NEXT_MESSAGE_MODE:
                turn_evidence = next_user_messages(
                    (full_turn(row) for row in turn_rows),
                    {
                        row[0]: RunPlacement(row[2], row[3], row[4])
                        for row in run_rows
                    },
                )
            turns_by_run: dict[str, list[LogicalSessionTurnEvidence]] = {}
            for row in turn_rows:
                if evaluator_fingerprint is None:
                    projected = LogicalSessionTurnEvidence(
                        run_id=row[0], turn_id=row[1],
                        status=ExecutionStatus(row[2]), final_output_present=row[3],
                    )
                else:
                    turn = full_turn(row)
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
                    run_id=row[0], tenant_id=row[1], session_id=row[2],
                    started_at=row[4], status=ExecutionStatus(row[5]),
                    turns=tuple(turns_by_run.get(row[0], ())),
                )
                for row in run_rows
            ]
            judgments = []
            if evaluator_fingerprint is not None:
                judgment_bounds = conn.execute(
                    "WITH selected AS (SELECT run_id FROM agent_runs WHERE tenant_id=%s "
                    "ORDER BY started_at,run_id LIMIT %s) "
                    "SELECT COUNT(*),COALESCE(SUM(octet_length(j.result_json)),0) "
                    "FROM agent_turn_judgments j JOIN selected s ON s.run_id=j.run_id "
                    "WHERE j.tenant_id=%s AND j.evaluator_fingerprint=%s",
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
                rows = conn.execute(
                    "WITH selected AS (SELECT run_id FROM agent_runs WHERE tenant_id=%s "
                    "ORDER BY started_at,run_id LIMIT %s) "
                    "SELECT j.run_id,j.turn_id,j.evidence_fingerprint,j.status,j.result_json "
                    "FROM agent_turn_judgments j JOIN selected s ON s.run_id=j.run_id "
                    "WHERE j.tenant_id=%s AND j.evaluator_fingerprint=%s "
                    "ORDER BY j.evaluated_at,j.run_id,j.turn_id",
                    (
                        tenant_id,
                        MAX_LOGICAL_SESSION_MONITOR_RUNS,
                        tenant_id,
                        evaluator_fingerprint,
                    ),
                ).fetchall()
                for run_id, turn_id, evidence_fingerprint, status, result_json in rows:
                    judgment = trusted_turn_judgment(
                        result_json,
                        tenant_id=tenant_id,
                        run_id=run_id,
                        turn_id=turn_id,
                        evaluator_fingerprint=evaluator_fingerprint,
                        evidence_fingerprint=evidence_fingerprint,
                        status=status,
                    )
                    if judgment is not None:
                        judgments.append(judgment)
        return LogicalSessionEvidence(tuple(runs), tuple(judgments))

    def list_agent_turn_judgments(
        self, tenant_id: str, evaluator_fingerprint: str, *, limit: int = 500,
        after: tuple[str, str] | None = None,
    ) -> tuple[list[AgentTurnJudgment], tuple[str, str] | None]:
        _validate_turn_judgment_page(tenant_id, evaluator_fingerprint, limit, after)
        rows = self._fetchall(
            "SELECT run_id,turn_id,evidence_fingerprint,status,result_json "
            "FROM agent_turn_judgments WHERE tenant_id=%s AND evaluator_fingerprint=%s "
            "AND (run_id>%s OR (run_id=%s AND turn_id>%s)) "
            "ORDER BY run_id,turn_id LIMIT %s",
            (tenant_id, evaluator_fingerprint, *_judgment_page_after(after), limit),
        )
        return [
            judgment for run_id, turn_id, evidence_fingerprint, status, result_json in rows
            if (judgment := trusted_turn_judgment(
                result_json, tenant_id=tenant_id, run_id=run_id, turn_id=turn_id,
                evaluator_fingerprint=evaluator_fingerprint,
                evidence_fingerprint=evidence_fingerprint, status=status,
            )) is not None
        ], (tuple(rows[-1][:2]) if len(rows) == limit else None)

    def list_agent_turn_evaluator_identities(
        self,
        tenant_id: str,
        *,
        limit: int = 100,
    ) -> AgentTurnEvaluatorIdentityPage:
        _validate_agent_bundle_query(tenant_id, limit)
        rows = self._fetchall(
            "SELECT run_id,turn_id,evaluator_fingerprint,evidence_fingerprint,"
            "status,result_json FROM agent_turn_judgments WHERE tenant_id=%s "
            "ORDER BY evaluated_at DESC,evaluator_fingerprint,run_id,turn_id LIMIT %s",
            (tenant_id, MAX_AGENT_EVALUATOR_IDENTITY_CANDIDATES + 1),
        )
        truncated = len(rows) > MAX_AGENT_EVALUATOR_IDENTITY_CANDIDATES
        latest: dict[str, AgentTurnJudgment] = {}
        for run_id, turn_id, fingerprint, evidence_fingerprint, status, result_json in (
            rows[:MAX_AGENT_EVALUATOR_IDENTITY_CANDIDATES]
        ):
            judgment = trusted_turn_judgment(
                result_json,
                tenant_id=tenant_id,
                run_id=run_id,
                turn_id=turn_id,
                evaluator_fingerprint=fingerprint,
                evidence_fingerprint=evidence_fingerprint,
                status=status,
            )
            if judgment is not None and judgment.evaluator_fingerprint not in latest:
                latest[judgment.evaluator_fingerprint] = judgment
        return AgentTurnEvaluatorIdentityPage(tuple(list(latest.values())[:limit]), truncated)

    def has_agent_run_source_kind(self, tenant_id: str, source_kind: str) -> bool:
        _validate_agent_bundle_query(tenant_id, 1)
        if not isinstance(source_kind, str) or not source_kind or len(source_kind) > 64:
            raise ValueError("invalid source kind")
        return (
            self._fetchone(
                """SELECT 1 FROM agent_runs r JOIN import_sources s
                 ON s.tenant_id=r.tenant_id
                AND s.source_session_id=r.source_session_id
               WHERE r.tenant_id=%s AND s.source_kind=%s LIMIT 1""",
                (tenant_id, source_kind),
            )
            is not None
        )

    def save_deterministic_analysis_run(self, run: DeterministicAnalysisRun) -> None:
        payload = analysis_run_to_json(run)
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """INSERT INTO deterministic_analysis_runs (
                       analysis_id,tenant_id,scope_key,cutoff,completed_at,status,
                       analyzer_version,input_fingerprint,verified_revision,payload_json
                   ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                   ON CONFLICT DO NOTHING""",
                (
                    run.analysis_id,
                    run.tenant_id,
                    run.scope_key,
                    run.cutoff,
                    run.completed_at,
                    run.status.value,
                    run.analyzer_version,
                    run.input_fingerprint,
                    run.verified_revision,
                    payload,
                ),
            )
            cur.execute(
                "SELECT payload_json FROM deterministic_analysis_runs WHERE analysis_id=%s",
                (run.analysis_id,),
            )
            by_id = cur.fetchone()
            if by_id is not None:
                if by_id[0] != payload:
                    raise ValueError("analysis identity has different content")
                return
            cur.execute(
                """SELECT payload_json FROM deterministic_analysis_runs
                   WHERE tenant_id=%s AND scope_key=%s AND analyzer_version=%s
                     AND input_fingerprint=%s AND status=%s""",
                (
                    run.tenant_id,
                    run.scope_key,
                    run.analyzer_version,
                    run.input_fingerprint,
                    run.status.value,
                ),
            )
            prior = cur.fetchone()
            if prior is None:
                raise RuntimeError("analysis insert conflict could not be resolved")
            previous = analysis_run_from_json(prior[0])
            if previous.result != run.result or previous.cutoff != run.cutoff:
                raise ValueError("analysis input produced different content")

    def get_evidence_revision(self, tenant_id: str) -> int:
        row = self._fetchone(
            "SELECT revision FROM evidence_revisions WHERE tenant_id=%s", (tenant_id,)
        )
        return int(row[0]) if row is not None else 0

    def get_deterministic_analysis_run(self, analysis_id: str) -> DeterministicAnalysisRun | None:
        row = self._fetchone(
            "SELECT payload_json,verified_revision FROM deterministic_analysis_runs "
            "WHERE analysis_id=%s", (analysis_id,),
        )
        return replace(analysis_run_from_json(row[0]), verified_revision=row[1]) if row else None

    def verify_deterministic_analysis_run(
        self, analysis_id: str, *, revision: int | None,
    ) -> DeterministicAnalysisRun:
        if revision is not None and (type(revision) is not int or revision < 0):
            raise ValueError("invalid evidence revision")
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(
                "UPDATE deterministic_analysis_runs SET verified_revision="
                "CASE WHEN %s::bigint IS NULL THEN verified_revision "
                "ELSE GREATEST(COALESCE(verified_revision, -1), %s) END "
                "WHERE analysis_id=%s "
                "RETURNING payload_json,verified_revision",
                (revision, revision, analysis_id),
            )
            row = cur.fetchone()
        if row is None:
            raise ValueError("analysis identity does not exist")
        return replace(analysis_run_from_json(row[0]), verified_revision=row[1])

    def get_latest_deterministic_analysis_run(
        self,
        tenant_id: str,
        scope_key: str,
        *,
        analyzer_version: str | None = None,
    ) -> DeterministicAnalysisRun | None:
        if analyzer_version is None:
            pointer = self._fetchone(
                """SELECT r.payload_json,r.verified_revision
                   FROM deterministic_analysis_current c
                   JOIN deterministic_analysis_runs r ON r.analysis_id=c.analysis_id
                   WHERE c.tenant_id=%s AND c.scope_key=%s
                   ORDER BY r.completed_at DESC,r.analysis_id DESC LIMIT 1""",
                (tenant_id, scope_key),
            )
        else:
            pointer = self._fetchone(
                """SELECT r.payload_json,r.verified_revision
                   FROM deterministic_analysis_current c
                   JOIN deterministic_analysis_runs r ON r.analysis_id=c.analysis_id
                   WHERE c.tenant_id=%s AND c.scope_key=%s AND c.analyzer_version=%s""",
                (tenant_id, scope_key, analyzer_version),
            )
        if pointer is not None:
            return replace(analysis_run_from_json(pointer[0]), verified_revision=pointer[1])
        if analyzer_version is None:
            row = self._fetchone(
                """SELECT payload_json,verified_revision FROM deterministic_analysis_runs
                   WHERE tenant_id=%s AND scope_key=%s
                   ORDER BY completed_at DESC,analysis_id DESC LIMIT 1""",
                (tenant_id, scope_key),
            )
        else:
            row = self._fetchone(
                """SELECT payload_json,verified_revision FROM deterministic_analysis_runs
                   WHERE tenant_id=%s AND scope_key=%s AND analyzer_version=%s
                   ORDER BY completed_at DESC,analysis_id DESC LIMIT 1""",
                (tenant_id, scope_key, analyzer_version),
            )
        return replace(analysis_run_from_json(row[0]), verified_revision=row[1]) if row else None

    def save_notification_delivery_attempt(
        self,
        attempt: NotificationDeliveryAttempt,
    ) -> None:
        payload = notification_attempt_to_json(attempt)
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """INSERT INTO notification_delivery_attempts (
                       attempt_id,notification_id,tenant_id,destination_fingerprint,
                       attempted_at,outcome,payload_json
                   ) VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING""",
                (
                    attempt.attempt_id,
                    attempt.notification_id,
                    attempt.tenant_id,
                    attempt.destination_fingerprint,
                    attempt.attempted_at,
                    attempt.outcome.value,
                    payload,
                ),
            )
            cur.execute(
                "SELECT payload_json FROM notification_delivery_attempts WHERE attempt_id=%s",
                (attempt.attempt_id,),
            )
            stored = cur.fetchone()
            if stored is None:
                raise RuntimeError("notification attempt insert could not be resolved")
            if stored[0] != payload:
                raise ValueError("notification attempt identity has different content")

    def list_notification_delivery_attempts(
        self,
        notification_id: str,
        destination_fingerprint: str,
        *,
        limit: int = 100,
    ) -> list[NotificationDeliveryAttempt]:
        validate_delivery_query(notification_id, destination_fingerprint, limit)
        rows = self._fetchall(
            """SELECT payload_json FROM notification_delivery_attempts
               WHERE notification_id=%s AND destination_fingerprint=%s
               ORDER BY attempted_at DESC, attempt_id DESC LIMIT %s""",
            (notification_id, destination_fingerprint, limit),
        )
        return [notification_attempt_from_json(row[0]) for row in rows]

    def notification_was_delivered(
        self,
        notification_id: str,
        destination_fingerprint: str,
    ) -> bool:
        validate_delivery_query(notification_id, destination_fingerprint, 1)
        row = self._fetchone(
            """SELECT 1 FROM notification_delivery_attempts
               WHERE notification_id=%s AND destination_fingerprint=%s
                 AND outcome=%s LIMIT 1""",
            (notification_id, destination_fingerprint, DeliveryOutcome.DELIVERED.value),
        )
        return row is not None

    def list_notification_delivery_attempts_for_tenant(
        self,
        tenant_id: str,
        *,
        limit: int = 100,
    ) -> list[NotificationDeliveryAttempt]:
        _validate_agent_bundle_query(tenant_id, limit)
        rows = self._fetchall(
            """SELECT payload_json FROM notification_delivery_attempts
               WHERE tenant_id=%s ORDER BY attempted_at DESC, attempt_id DESC LIMIT %s""",
            (tenant_id, limit),
        )
        return [notification_attempt_from_json(row[0]) for row in rows]

    @staticmethod
    def _delivery_queue_item(row) -> DeliveryQueueItem:
        payload = row[12]
        intent = intent_from_json(json.dumps(payload) if isinstance(payload, dict) else payload)
        return DeliveryQueueItem(
            intent=replace(intent, destination_fingerprint=row[6]),
            status=row[5],
            attempt_count=row[7],
            next_due_at=row[8],
            next_probe_at=row[9],
            last_error_code=row[10],
            superseded_by_id=row[11],
        )

    @staticmethod
    def _insert_delivery_intent(cur, intent: NotificationIntent) -> None:
        payload = intent_to_json(intent)
        cur.execute(
            """INSERT INTO notification_delivery_queue (
                   intent_id,tenant_id,source_kind,source_id,created_at,status,
                   destination_fingerprint,next_due_at,next_probe_at,payload_json
               ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
               ON CONFLICT DO NOTHING""",
            (
                intent.intent_id, intent.tenant_id, intent.source_kind, intent.source_id,
                intent.created_at,
                "pending" if intent.destination_fingerprint else "unbound",
                intent.destination_fingerprint,
                intent.created_at if intent.destination_fingerprint else None,
                None if intent.destination_fingerprint else intent.created_at,
                payload,
            ),
        )
        cur.execute(
            "SELECT payload_json FROM notification_delivery_queue WHERE intent_id=%s",
            (intent.intent_id,),
        )
        row = cur.fetchone()
        if row is None:
            raise RuntimeError("notification intent insert could not be resolved")
        prior = intent_from_json(json.dumps(row[0]) if isinstance(row[0], dict) else row[0])
        if replace(
            intent, created_at=prior.created_at,
            destination_fingerprint=prior.destination_fingerprint,
        ) != prior:
            raise ValueError("notification intent identity has different content")

    def save_worker_analysis_run(
        self, run: DeterministicAnalysisRun, intents: list[NotificationIntent],
    ) -> None:
        if any(intent.tenant_id != run.tenant_id or intent.source_kind != "analysis"
               for intent in intents):
            raise ValueError("analysis intent source mismatch")
        payload = analysis_run_to_json(run)
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """INSERT INTO deterministic_analysis_runs (
                       analysis_id,tenant_id,scope_key,cutoff,completed_at,status,
                       analyzer_version,input_fingerprint,verified_revision,payload_json
                   ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                   ON CONFLICT DO NOTHING""",
                (run.analysis_id, run.tenant_id, run.scope_key, run.cutoff, run.completed_at,
                 run.status.value, run.analyzer_version, run.input_fingerprint,
                 run.verified_revision, payload),
            )
            cur.execute(
                "SELECT payload_json FROM deterministic_analysis_runs WHERE analysis_id=%s",
                (run.analysis_id,),
            )
            row = cur.fetchone()
            if row is None or row[0] != payload:
                raise ValueError("analysis identity has different content")
            for intent in intents:
                self._insert_delivery_intent(cur, intent)

    def verify_worker_analysis_run(
        self, analysis_id: str, *, revision: int | None,
        intents: list[NotificationIntent],
    ) -> DeterministicAnalysisRun:
        if revision is not None and (type(revision) is not int or revision < 0):
            raise ValueError("invalid evidence revision")
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """UPDATE deterministic_analysis_runs SET verified_revision=
                   CASE WHEN %s::bigint IS NULL THEN verified_revision
                   ELSE GREATEST(COALESCE(verified_revision,-1),%s) END
                   WHERE analysis_id=%s RETURNING payload_json,verified_revision""",
                (revision, revision, analysis_id),
            )
            row = cur.fetchone()
            if row is None:
                raise ValueError("analysis identity does not exist")
            run = replace(analysis_run_from_json(row[0]), verified_revision=row[1])
            if any(intent.tenant_id != run.tenant_id or intent.source_kind != "analysis"
                   for intent in intents):
                raise ValueError("analysis intent source mismatch")
            for intent in intents:
                self._insert_delivery_intent(cur, intent)
            return run

    def list_due_delivery_intents(
        self, tenant_id: str, *, now: datetime, limit: int = 100,
    ) -> list[DeliveryQueueItem]:
        _validate_agent_bundle_query(tenant_id, limit)
        rows = self._fetchall(
            """SELECT * FROM notification_delivery_queue
               WHERE tenant_id=%s AND status IN ('pending','failed')
                 AND destination_fingerprint IS NOT NULL AND next_due_at<=%s
               ORDER BY next_due_at,intent_id LIMIT %s""",
            (tenant_id, now, limit),
        )
        return [self._delivery_queue_item(row) for row in rows]

    def list_unbound_delivery_intents(
        self, tenant_id: str, *, now: datetime, limit: int = 100,
    ) -> list[DeliveryQueueItem]:
        _validate_agent_bundle_query(tenant_id, limit)
        rows = self._fetchall(
            """SELECT * FROM notification_delivery_queue
               WHERE tenant_id=%s AND status='unbound' AND next_probe_at<=%s
               ORDER BY next_probe_at,intent_id LIMIT %s""",
            (tenant_id, now, limit),
        )
        return [self._delivery_queue_item(row) for row in rows]

    def get_delivery_intent(self, tenant_id: str, intent_id: str) -> DeliveryQueueItem | None:
        _validate_agent_bundle_query(tenant_id, 1)
        row = self._fetchone(
            "SELECT * FROM notification_delivery_queue WHERE tenant_id=%s AND intent_id=%s",
            (tenant_id, intent_id),
        )
        return self._delivery_queue_item(row) if row else None

    def list_delivery_intents_for_tenant(
        self, tenant_id: str, *, limit: int = 100,
        after: tuple[datetime, str] | None = None,
        actionable_only: bool = False,
    ) -> list[DeliveryQueueItem]:
        _validate_agent_bundle_query(tenant_id, limit)
        params: list[object] = [tenant_id, actionable_only]
        cursor_clause = ""
        if after is not None:
            created_at, intent_id = validate_delivery_cursor(after)
            cursor_clause = "AND (created_at < %s OR (created_at = %s AND intent_id < %s))"
            params.extend((created_at, created_at, intent_id))
        params.append(limit)
        rows = self._fetchall(
            f"""SELECT * FROM notification_delivery_queue WHERE tenant_id=%s
                 AND (%s=FALSE OR status IN ('pending','unbound','failed','blocked','exhausted'))
               {cursor_clause}
               ORDER BY created_at DESC,intent_id DESC LIMIT %s""",
            tuple(params),
        )
        return [self._delivery_queue_item(row) for row in rows]

    def delivery_queue_counts(self, tenant_id: str) -> dict[str, int]:
        _validate_agent_bundle_query(tenant_id, 1)
        rows = self._fetchall(
            """SELECT status,COUNT(*) FROM notification_delivery_queue
               WHERE tenant_id=%s GROUP BY status""",
            (tenant_id,),
        )
        return {row[0]: row[1] for row in rows}

    def probe_delivery_intent(
        self, tenant_id: str, intent_id: str, *, now: datetime,
        fingerprint: str | None, next_probe_at: datetime | None,
    ) -> bool:
        if fingerprint is None and next_probe_at is None:
            raise ValueError("unbound intent requires a later probe")
        if fingerprint is not None:
            validate_delivery_query(intent_id, fingerprint, 1)
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """UPDATE notification_delivery_queue SET
                   status=CASE WHEN %s::text IS NULL THEN 'unbound' ELSE 'pending' END,
                   destination_fingerprint=%s,next_due_at=%s,next_probe_at=%s
                   WHERE tenant_id=%s AND intent_id=%s AND status='unbound'""",
                (fingerprint, fingerprint, now if fingerprint else None,
                 next_probe_at, tenant_id, intent_id),
            )
            return cur.rowcount == 1

    def block_delivery_intent(self, tenant_id: str, intent_id: str) -> bool:
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """UPDATE notification_delivery_queue SET status='blocked',
                   next_due_at=NULL,next_probe_at=NULL
                   WHERE tenant_id=%s AND intent_id=%s
                     AND status IN ('pending','failed','unbound')""",
                (tenant_id, intent_id),
            )
            return cur.rowcount == 1

    def mark_delivery_intent_previously_delivered(
        self, tenant_id: str, intent_id: str, *, expected_count: int,
    ) -> bool:
        """Close a queue row when a beta-era attempt already reached this endpoint."""
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """UPDATE notification_delivery_queue AS queue
                   SET status='delivered',next_due_at=NULL,last_error_code=NULL
                   WHERE queue.tenant_id=%s AND queue.intent_id=%s
                     AND queue.status IN ('pending','failed') AND queue.attempt_count=%s
                     AND EXISTS (SELECT 1 FROM notification_delivery_attempts AS prior
                                 WHERE prior.tenant_id=queue.tenant_id
                                   AND prior.notification_id=queue.payload_json->>'notification_id'
                                   AND prior.destination_fingerprint=queue.destination_fingerprint
                                   AND prior.outcome='delivered')""",
                (tenant_id, intent_id, expected_count),
            )
            return cur.rowcount == 1

    def finish_delivery_intent_attempt(
        self, tenant_id: str, intent_id: str, attempt: NotificationDeliveryAttempt,
        *, expected_count: int, next_due_at: datetime | None, max_attempts: int = 8,
    ) -> bool:
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """SELECT payload_json,destination_fingerprint,attempt_count,status
                   FROM notification_delivery_queue WHERE tenant_id=%s AND intent_id=%s
                   FOR UPDATE""",
                (tenant_id, intent_id),
            )
            row = cur.fetchone()
            if row is None or row[3] not in {"pending", "failed"} or row[2] != expected_count:
                return False
            intent = intent_from_json(json.dumps(row[0]) if isinstance(row[0], dict) else row[0])
            if (attempt.tenant_id != tenant_id or attempt.notification_id != intent.notification_id
                    or attempt.destination_fingerprint != row[1]):
                raise ValueError("delivery attempt does not match intent")
            cur.execute(
                """INSERT INTO notification_delivery_attempts (
                       attempt_id,notification_id,tenant_id,destination_fingerprint,
                       attempted_at,outcome,payload_json
                   ) VALUES (%s,%s,%s,%s,%s,%s,%s)""",
                (attempt.attempt_id, attempt.notification_id, attempt.tenant_id,
                 attempt.destination_fingerprint, attempt.attempted_at, attempt.outcome.value,
                 notification_attempt_to_json(attempt)),
            )
            count = expected_count + 1
            status = (
                "delivered" if attempt.outcome is DeliveryOutcome.DELIVERED else
                "exhausted" if count >= max_attempts else "failed"
            )
            cur.execute(
                """UPDATE notification_delivery_queue SET
                   status=%s,attempt_count=%s,next_due_at=%s,last_error_code=%s
                   WHERE tenant_id=%s AND intent_id=%s""",
                (status, count, next_due_at if status == "failed" else None,
                 attempt.error_code, tenant_id, intent_id),
            )
            return True

    def replay_delivery_intent(
        self, tenant_id: str, intent_id: str, *, now: datetime, expected_count: int,
    ) -> bool:
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(
                """UPDATE notification_delivery_queue SET status='failed',next_due_at=%s
                   WHERE tenant_id=%s AND intent_id=%s AND status='exhausted'
                     AND attempt_count=%s""",
                (now, tenant_id, intent_id, expected_count),
            )
            return cur.rowcount == 1

    def rebind_delivery_intent(
        self, tenant_id: str, old_intent_id: str, *,
        expected_status: str, expected_count: int,
        new_intent: NotificationIntent,
    ) -> bool:
        if new_intent.tenant_id != tenant_id or new_intent.rebind_from_id != old_intent_id:
            raise ValueError("rebind source mismatch")
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute("LOCK TABLE product_control_documents IN SHARE ROW EXCLUSIVE MODE")
            cur.execute(
                """SELECT * FROM notification_delivery_queue
                   WHERE tenant_id=%s AND intent_id=%s FOR UPDATE""",
                (tenant_id, old_intent_id),
            )
            old = cur.fetchone()
            if old is None or old[5] != expected_status or old[7] != expected_count \
                    or old[5] not in {"pending", "failed", "blocked", "exhausted"}:
                return False
            prior = self._delivery_queue_item(old).intent
            if (new_intent.notification_id != prior.notification_id
                    or new_intent.source_kind != prior.source_kind
                    or new_intent.source_id != prior.source_id
                    or new_intent.notification != prior.notification
                    or (new_intent.alert_revision == prior.alert_revision
                        and new_intent.destination_fingerprint == prior.destination_fingerprint)):
                raise ValueError("rebind must preserve the notification and change destination")
            cur.execute(
                """SELECT revision,state,payload_json FROM product_control_documents
                   WHERE tenant_id=%s AND kind='alert' AND document_id='default'
                   ORDER BY revision DESC LIMIT 1""",
                (tenant_id,),
            )
            alert = cur.fetchone()
            if alert is None or alert[0] != new_intent.alert_revision or alert[1] != "active":
                return False
            config = alert[2] if isinstance(alert[2], dict) else json.loads(alert[2])
            if config.get("destination") != new_intent.destination \
                    or (new_intent.destination == "webhook" and config.get(
                        "webhookUrlEnvVar") != new_intent.webhook_url_env_var) \
                    or config.get("drift" if prior.notification.get("kind") == "drift"
                                  else "findings") is not True:
                return False
            self._insert_delivery_intent(cur, new_intent)
            cur.execute(
                """UPDATE notification_delivery_queue SET status='superseded',
                   next_due_at=NULL,next_probe_at=NULL,superseded_by_id=%s
                   WHERE tenant_id=%s AND intent_id=%s""",
                (new_intent.intent_id, tenant_id, old_intent_id),
            )
            return True

    def _save_monitor_policy(self, cur, policy: MonitorPolicy) -> None:
        validate_monitor_analysis_unit(policy)
        payload = monitor_policy_to_json(policy)
        digest = hashlib.sha256(payload.encode()).hexdigest()
        cur.execute(
            "INSERT INTO monitor_policies "
            "(policy_id,scope_key,state,content_hash,payload_json) "
            "VALUES (%s,%s,'candidate',%s,%s) ON CONFLICT DO NOTHING",
            (policy.policy_id, policy.scope_key, digest, payload),
        )
        cur.execute(
            "SELECT content_hash FROM monitor_policies WHERE policy_id=%s",
            (policy.policy_id,),
        )
        if cur.fetchone()[0] != digest:
            raise ValueError("monitor policy identity has a different definition")

    def save_monitor_policy(self, policy: MonitorPolicy) -> None:
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            self._save_monitor_policy(cur, policy)

    def save_monitor_candidate(
        self,
        policy: MonitorPolicy,
        manifest: CohortManifest,
        comparison: MonitorComparison,
    ) -> None:
        monitor_snapshot_to_json(manifest, comparison)
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            self._save_monitor_policy(cur, policy)
            self._save_monitor_snapshot(cur, policy.policy_id, manifest, comparison)

    @staticmethod
    def _monitor_policy_payload(value) -> str:
        return (
            json.dumps(value, sort_keys=True, separators=(",", ":"))
            if isinstance(value, dict)
            else value
        )

    def get_monitor_policy(self, policy_id: str) -> tuple[MonitorPolicy, str] | None:
        row = self._fetchone(
            "SELECT payload_json,state FROM monitor_policies WHERE policy_id=%s",
            (policy_id,),
        )
        return (
            (monitor_policy_from_json(self._monitor_policy_payload(row[0])), row[1])
            if row
            else None
        )

    def get_active_monitor_policy(self, scope_key: str) -> MonitorPolicy | None:
        row = self._fetchone(
            "SELECT payload_json FROM monitor_policies WHERE scope_key=%s AND state='active'",
            (scope_key,),
        )
        return monitor_policy_from_json(self._monitor_policy_payload(row[0])) if row else None

    def get_latest_monitor_candidate(self, scope_key: str) -> MonitorPolicy | None:
        row = self._fetchone(
            "SELECT p.payload_json FROM monitor_policies p "
            "WHERE p.scope_key=%s AND p.state='candidate' "
            "AND EXISTS (SELECT 1 FROM monitor_snapshots s "
            "WHERE s.policy_id=p.policy_id) "
            "ORDER BY p.created_at DESC, p.policy_id DESC LIMIT 1",
            (scope_key,),
        )
        return monitor_policy_from_json(self._monitor_policy_payload(row[0])) if row else None

    def activate_monitor_policy(
        self, scope_key: str, policy_id: str, *, expected_active_policy_id: str | None
    ) -> MonitorPolicy:
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute("LOCK TABLE monitor_policies IN SHARE ROW EXCLUSIVE MODE")
            cur.execute(
                "SELECT policy_id FROM monitor_policies WHERE scope_key=%s AND state='active'",
                (scope_key,),
            )
            row = cur.fetchone()
            current_id = row[0] if row else None
            if current_id != expected_active_policy_id:
                raise ValueError("active policy changed")
            cur.execute(
                "SELECT payload_json FROM monitor_policies WHERE scope_key=%s AND policy_id=%s",
                (scope_key, policy_id),
            )
            target = cur.fetchone()
            if target is None:
                raise ValueError("unknown monitor policy")
            target_policy = monitor_policy_from_json(
                self._monitor_policy_payload(target[0])
            )
            validate_monitor_analysis_unit(target_policy)
            cur.execute(
                "UPDATE monitor_policies SET state='retired',updated_at=now() "
                "WHERE scope_key=%s AND state IN ('active','candidate') "
                "AND policy_id<>%s",
                (scope_key, policy_id),
            )
            cur.execute(
                "UPDATE monitor_policies SET state='active',updated_at=now() WHERE policy_id=%s",
                (policy_id,),
            )
        return target_policy

    def _save_monitor_snapshot(
        self,
        cur,
        policy_id: str,
        manifest: CohortManifest,
        comparison: MonitorComparison,
    ) -> None:
        payload = monitor_snapshot_to_json(manifest, comparison)
        if not 2 <= len(payload.encode("utf-8")) <= 4_194_304:
            raise ValueError("monitor snapshot exceeds the 4 MiB storage contract")
        digest = hashlib.sha256(payload.encode()).hexdigest()
        cur.execute(
            "SELECT payload_json FROM monitor_policies WHERE policy_id=%s",
            (policy_id,),
        )
        policy_row = cur.fetchone()
        if policy_row is None:
            raise ValueError("unknown policy")
        stored_policy = monitor_policy_from_json(self._monitor_policy_payload(policy_row[0]))
        validate_monitor_analysis_unit(stored_policy)
        if stored_policy.fingerprint != manifest.policy_fingerprint:
            raise ValueError("monitor snapshot does not match policy")
        cur.execute(
            "INSERT INTO monitor_snapshots "
            "(snapshot_id,policy_id,cutoff,content_hash,payload_json) "
            "VALUES (%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING",
            (manifest.snapshot_id, policy_id, manifest.cutoff, digest, payload),
        )
        cur.execute(
            "SELECT content_hash FROM monitor_snapshots WHERE snapshot_id=%s",
            (manifest.snapshot_id,),
        )
        if cur.fetchone()[0] != digest:
            raise ValueError("monitor snapshot identity has different content")

    def save_monitor_snapshot(
        self, policy_id: str, manifest: CohortManifest, comparison: MonitorComparison
    ) -> None:
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            self._save_monitor_snapshot(cur, policy_id, manifest, comparison)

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
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute("LOCK TABLE monitor_policies IN SHARE ROW EXCLUSIVE MODE")
            cur.execute(
                "SELECT state FROM monitor_policies WHERE policy_id=%s",
                (policy_id,),
            )
            policy = cur.fetchone()
            if policy is None or policy[0] != expected_state:
                raise MonitorStateConflict(f"monitor policy is not {expected_state}")
            cur.execute(
                "SELECT snapshot_id FROM monitor_snapshots WHERE policy_id=%s "
                "ORDER BY created_at DESC,write_sequence DESC LIMIT 1",
                (policy_id,),
            )
            head = cur.fetchone()
            if head is None or head[0] != expected_snapshot_id:
                raise MonitorStateConflict("monitor snapshot changed")
            self._save_monitor_snapshot(cur, policy_id, manifest, comparison)
            if delivery_intent is not None:
                self._insert_delivery_intent(cur, delivery_intent)

    def attach_worker_monitor_intent(
        self, policy_id: str, manifest: CohortManifest,
        comparison: MonitorComparison, intent: NotificationIntent,
    ) -> None:
        if intent.source_kind != "monitor" or intent.source_id != manifest.snapshot_id \
                or intent.notification.get("status") != comparison.status.value:
            raise ValueError("monitor intent source mismatch")
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute("LOCK TABLE monitor_policies IN SHARE ROW EXCLUSIVE MODE")
            cur.execute(
                "SELECT state,scope_key FROM monitor_policies WHERE policy_id=%s",
                (policy_id,),
            )
            policy = cur.fetchone()
            cur.execute(
                """SELECT snapshot_id,payload_json FROM monitor_snapshots
                   WHERE policy_id=%s ORDER BY created_at DESC,write_sequence DESC LIMIT 1""",
                (policy_id,),
            )
            head = cur.fetchone()
            payload = self._monitor_policy_payload(head[1]) if head else None
            if (policy is None or policy[0] != "active"
                    or policy[1] != f"{intent.tenant_id}:application:trace"
                    or head is None or head[0] != manifest.snapshot_id
                    or monitor_snapshot_from_json(payload) != (manifest, comparison)
                    or comparison.status.value not in {"alert", "reference_stale"}):
                raise MonitorStateConflict("winning monitor alert changed")
            self._insert_delivery_intent(cur, intent)

    def get_latest_monitor_snapshot(
        self, policy_id: str
    ) -> tuple[CohortManifest, MonitorComparison] | None:
        row = self._fetchone(
            "SELECT payload_json FROM monitor_snapshots WHERE policy_id=%s "
            "ORDER BY created_at DESC,write_sequence DESC LIMIT 1",
            (policy_id,),
        )
        return monitor_snapshot_from_json(self._monitor_policy_payload(row[0])) if row else None

    def get_initial_monitor_snapshot(
        self, policy_id: str
    ) -> tuple[CohortManifest, MonitorComparison] | None:
        row = self._fetchone(
            "SELECT payload_json FROM monitor_snapshots WHERE policy_id=%s "
            "ORDER BY created_at ASC,write_sequence ASC LIMIT 1",
            (policy_id,),
        )
        return monitor_snapshot_from_json(self._monitor_policy_payload(row[0])) if row else None

    def get_latest_monitor_alert(
        self, policy_id: str
    ) -> tuple[CohortManifest, MonitorComparison] | None:
        row = self._fetchone(
            "SELECT payload_json FROM monitor_snapshots WHERE policy_id=%s "
            'AND payload_json LIKE \'%%"status":"alert"%%\' '
            "ORDER BY created_at DESC,write_sequence DESC LIMIT 1",
            (policy_id,),
        )
        return monitor_snapshot_from_json(self._monitor_policy_payload(row[0])) if row else None

    def get_trace(self, trace_id: str) -> Trace | None:
        row = self._fetchone(
            # Fixed column list; trace_id remains parameterized.
            f"SELECT {self._TRACE_READ_COLUMNS} FROM traces WHERE trace_id = %s",  # nosec B608
            (trace_id,),
        )
        return self._row_to_trace(row) if row else None

    def trace_exists(self, trace_id: str) -> bool:
        return (
            self._fetchone(
                "SELECT 1 FROM traces WHERE trace_id = %s LIMIT 1",
                (trace_id,),
            )
            is not None
        )

    def trace_owner(self, trace_id: str) -> str | None:
        row = self._fetchone(
            "SELECT tenant_id FROM traces WHERE trace_id = %s",
            (trace_id,),
        )
        return (row[0] or "__verdict_local__") if row is not None else None

    def list_traces(
        self,
        *,
        tenant_id: str | None = None,
        cluster_id: str | None = None,
        limit: int = 100,
    ) -> list[Trace]:
        clauses, params = [], []
        if tenant_id is not None:
            clauses.append(_trace_tenant_clause(tenant_id))
            params.append(tenant_id)
        if cluster_id is not None:
            clauses.append("cluster_id = %s")
            params.append(cluster_id)
        where = "WHERE " + " AND ".join(clauses) if clauses else ""
        params.append(limit)
        rows = self._fetchall(
            f"SELECT {self._TRACE_READ_COLUMNS} FROM traces {where} ORDER BY started_at DESC LIMIT %s",
            tuple(params),
        )
        return [self._row_to_trace(r) for r in rows]

    def delete_trace(self, trace_id: str) -> None:
        # Judgments cascade via ON DELETE CASCADE. Spans do not declare an FK,
        # so remove or detach them explicitly for parity.
        with self._lock, self._pool.connection() as conn, conn.transaction():
            with conn.cursor() as cur:
                # Cleanup decides whether spans are still referenced by retained
                # traces. Serialize trace writers until that decision and all
                # related deletes commit so a concurrent insert cannot interleave.
                cur.execute("LOCK TABLE traces IN SHARE ROW EXCLUSIVE MODE")
                cur.execute("DELETE FROM judgments WHERE trace_id = %s", (trace_id,))
                cur.execute(
                    "UPDATE agent_events SET trace_id = NULL WHERE trace_id = %s",
                    (trace_id,),
                )
                cur.execute("DELETE FROM traces WHERE trace_id = %s", (trace_id,))
                cur.execute(
                    """DELETE FROM spans AS candidate
                       WHERE candidate.trace_id = %s
                         AND NOT EXISTS (
                           SELECT 1 FROM traces
                           WHERE traces.parent_span_id = candidate.span_id
                         )""",
                    (trace_id,),
                )
                cur.execute(
                    """UPDATE spans AS candidate SET trace_id = NULL
                       WHERE candidate.trace_id = %s
                         AND EXISTS (
                           SELECT 1 FROM traces
                           WHERE traces.parent_span_id = candidate.span_id
                         )""",
                    (trace_id,),
                )

    def save_conversation(self, conversation: dict) -> None:
        from verdict.conversations import _json, validate_conversation

        value = validate_conversation(conversation)
        retention_at = value["event_at"] or datetime.now(timezone.utc).isoformat()
        with self._lock, self._pool.connection() as conn, conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """INSERT INTO conversation_snapshots (tenant_id, conversation_id, retention_at, payload)
                       VALUES (%s, %s, %s::timestamptz, %s)
                       ON CONFLICT (tenant_id, conversation_id) DO UPDATE SET
                         retention_at=LEAST(conversation_snapshots.retention_at, EXCLUDED.retention_at),
                         payload=EXCLUDED.payload""",
                    (value["tenant_id"], value["id"], retention_at, _json(value)),
                )
                cur.execute(
                    """DELETE FROM conversation_assessments WHERE tenant_id=%s
                       AND conversation_id=%s AND revision<>%s""",
                    (value["tenant_id"], value["id"], value["revision"]),
                )

    def save_conversation_assessment(self, assessment: dict) -> bool:
        from verdict.conversation_assessments import should_store_assessment, validate_assessment
        from verdict.conversations import _json, validate_conversation_query

        if not isinstance(assessment, dict):
            raise ValueError("invalid conversation assessment")
        tenant_id, conversation_id = assessment.get("tenant_id"), assessment.get("conversation_id")
        validate_conversation_query(tenant_id, 1, conversation_id)
        with self._lock, self._pool.connection() as conn, conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    """SELECT payload FROM conversation_snapshots
                       WHERE tenant_id=%s AND conversation_id=%s FOR UPDATE""",
                    (tenant_id, conversation_id),
                )
                current = cur.fetchone()
                if current is None:
                    raise ValueError("conversation assessment revision unavailable")
                value = validate_assessment(assessment, json.loads(current[0]))
                target = -1 if value["target_position"] is None else value["target_position"]
                key = (tenant_id, conversation_id, value["evaluator_fingerprint"], target)
                cur.execute(
                    """SELECT payload FROM conversation_assessments WHERE tenant_id=%s
                       AND conversation_id=%s AND evaluator_fingerprint=%s AND target_position=%s""",
                    key,
                )
                previous = cur.fetchone()
                if not should_store_assessment(json.loads(previous[0]) if previous else None, value):
                    return False
                cur.execute(
                    """INSERT INTO conversation_assessments
                       (tenant_id, conversation_id, evaluator_fingerprint, target_position, revision, payload)
                       VALUES (%s, %s, %s, %s, %s, %s)
                       ON CONFLICT (tenant_id, conversation_id, evaluator_fingerprint, target_position)
                       DO UPDATE SET revision=EXCLUDED.revision, payload=EXCLUDED.payload""",
                    (*key, value["revision"], _json(value)),
                )
                return True

    def list_conversation_assessments(
        self, tenant_id: str, conversation_id: str, evaluator_fingerprint: str, *, limit: int = 1_000
    ) -> list[dict]:
        from verdict.conversation_assessments import validate_assessment_query

        validate_assessment_query(tenant_id, conversation_id, evaluator_fingerprint, limit)
        rows = self._fetchall(
            """SELECT payload FROM conversation_assessments WHERE tenant_id=%s
               AND conversation_id=%s AND evaluator_fingerprint=%s
               ORDER BY target_position LIMIT %s""",
            (tenant_id, conversation_id, evaluator_fingerprint, limit),
        )
        return [json.loads(row[0]) for row in rows]

    def get_conversation(self, tenant_id: str, conversation_id: str) -> dict | None:
        from verdict.conversations import validate_conversation_query

        validate_conversation_query(tenant_id, 1, conversation_id)
        row = self._fetchone(
            "SELECT payload, retention_at FROM conversation_snapshots WHERE tenant_id=%s AND conversation_id=%s",
            (tenant_id, conversation_id),
        )
        if row is None:
            return None
        value = json.loads(row[0])
        value["retention_at"] = row[1].astimezone(timezone.utc).isoformat()
        return value

    def list_conversations(
        self, tenant_id: str, *, after: str | None = None, limit: int = 20
    ) -> tuple[list[dict], str | None]:
        from verdict.conversations import validate_conversation_query

        validate_conversation_query(tenant_id, limit, after)
        rows = self._fetchall(
            """SELECT payload, retention_at FROM conversation_snapshots
               WHERE tenant_id=%s AND conversation_id>%s ORDER BY conversation_id LIMIT %s""",
            (tenant_id, after or "", limit + 1),
        )
        page = []
        for payload, retention_at in rows[:limit]:
            value = json.loads(payload)
            value["retention_at"] = retention_at.astimezone(timezone.utc).isoformat()
            page.append(value)
        return page, page[-1]["id"] if len(rows) > limit else None

    def load_conversation_comparison_rows(self, query: dict, *, limit: int) -> list[dict]:
        from verdict.conversation_monitoring import validate_storage_query

        value = validate_storage_query(query, limit)
        rows = self._fetchall(
            """WITH reference AS (
                   SELECT conversation_id,
                          (payload::jsonb)->>'event_at' AS event_at,
                          (payload::jsonb)->>'revision' AS revision,
                          ((payload::jsonb)->'labels')::text AS labels,
                          (payload::jsonb)->>'end_status' AS end_status,
                          jsonb_array_length((payload::jsonb)->'input_issues') AS issue_count,
                          (SELECT MIN(message.position)
                             FROM jsonb_array_elements((conversation_snapshots.payload::jsonb)->'messages')
                               WITH ORDINALITY AS message(value, position)
                            WHERE message.value->>'role'='user'
                              AND message.value->>'status'='completed') AS first_user,
                          (SELECT MAX(message.position)
                             FROM jsonb_array_elements((conversation_snapshots.payload::jsonb)->'messages')
                               WITH ORDINALITY AS message(value, position)
                            WHERE message.value->>'role'='assistant'
                              AND message.value->>'status'='completed') AS last_assistant
                     FROM conversation_snapshots
                    WHERE tenant_id=%s AND ((payload::jsonb)->>'event_at') COLLATE "C">=%s
                      AND ((payload::jsonb)->>'event_at') COLLATE "C"<%s
                    ORDER BY ((payload::jsonb)->>'event_at') COLLATE "C", conversation_id LIMIT %s
               ), current AS (
                   SELECT conversation_id,
                          (payload::jsonb)->>'event_at' AS event_at,
                          (payload::jsonb)->>'revision' AS revision,
                          ((payload::jsonb)->'labels')::text AS labels,
                          (payload::jsonb)->>'end_status' AS end_status,
                          jsonb_array_length((payload::jsonb)->'input_issues') AS issue_count,
                          (SELECT MIN(message.position)
                             FROM jsonb_array_elements((conversation_snapshots.payload::jsonb)->'messages')
                               WITH ORDINALITY AS message(value, position)
                            WHERE message.value->>'role'='user'
                              AND message.value->>'status'='completed') AS first_user,
                          (SELECT MAX(message.position)
                             FROM jsonb_array_elements((conversation_snapshots.payload::jsonb)->'messages')
                               WITH ORDINALITY AS message(value, position)
                            WHERE message.value->>'role'='assistant'
                              AND message.value->>'status'='completed') AS last_assistant
                     FROM conversation_snapshots
                    WHERE tenant_id=%s AND ((payload::jsonb)->>'event_at') COLLATE "C">=%s
                      AND ((payload::jsonb)->>'event_at') COLLATE "C"<%s
                    ORDER BY ((payload::jsonb)->>'event_at') COLLATE "C", conversation_id LIMIT %s
               ), selected AS (
                   SELECT * FROM reference UNION ALL SELECT * FROM current
               )
               SELECT selected.conversation_id, selected.event_at, selected.revision, selected.labels,
                      selected.end_status, selected.issue_count,
                      selected.first_user, selected.last_assistant,
                      (grade.payload::jsonb)->>'status' AS assessment_status,
                      (grade.payload::jsonb)->'rubric'->>'target' AS rubric_target,
                      (SELECT definition.value->>'type'
                         FROM jsonb_array_elements(
                           (grade.payload::jsonb)->'rubric'->'dimensions'
                         ) AS definition(value)
                        WHERE definition.value->>'name'=%s LIMIT 1) AS dimension_type,
                      (grade.payload::jsonb)->'dimensions'->%s->>'state' AS dimension_state
                 FROM selected LEFT JOIN conversation_assessments AS grade
                   ON grade.tenant_id=%s AND grade.conversation_id=selected.conversation_id
                  AND grade.evaluator_fingerprint=%s AND grade.target_position=-1
                  AND grade.revision=selected.revision
                ORDER BY selected.event_at COLLATE "C", selected.conversation_id LIMIT %s""",
            (
                value["tenant_id"], value["reference_start"], value["reference_end"], limit,
                value["tenant_id"], value["current_start"], value["current_end"], limit,
                value["dimension"], value["dimension"],
                value["tenant_id"], value["evaluator_fingerprint"], limit,
            ),
        )
        fields = ("id", "event_at", "revision", "labels", "end_status", "issue_count",
                  "first_user", "last_assistant", "assessment_status", "rubric_target",
                  "dimension_type", "dimension_state")
        return [dict(zip(fields, row, strict=True)) for row in rows]

    def load_matched_conversation_rows(self, query: dict, *, limit: int) -> list[dict]:
        from verdict.matched_conversations import validate_storage_query

        value = validate_storage_query(query, limit)
        rows = self._fetchall(
            """WITH selected AS (
                   SELECT conversation_id,
                          (payload::jsonb)->>'event_at' AS event_at,
                          (payload::jsonb)->>'revision' AS revision,
                          ((payload::jsonb)->'labels')::text AS labels,
                          (payload::jsonb)->>'end_status' AS end_status,
                          jsonb_array_length((payload::jsonb)->'input_issues') AS issue_count,
                          (SELECT MIN(message.position)
                             FROM jsonb_array_elements((conversation_snapshots.payload::jsonb)->'messages')
                               WITH ORDINALITY AS message(value, position)
                            WHERE message.value->>'role'='user'
                              AND message.value->>'status'='completed') AS first_user,
                          (SELECT MAX(message.position)
                             FROM jsonb_array_elements((conversation_snapshots.payload::jsonb)->'messages')
                               WITH ORDINALITY AS message(value, position)
                            WHERE message.value->>'role'='assistant'
                              AND message.value->>'status'='completed') AS last_assistant
                     FROM conversation_snapshots
                    WHERE tenant_id=%s AND ((payload::jsonb)->>'event_at') COLLATE "C">=%s
                      AND ((payload::jsonb)->>'event_at') COLLATE "C"<%s
                      AND (payload::jsonb)->'labels'->>%s IN (%s, %s)
                    ORDER BY ((payload::jsonb)->>'event_at') COLLATE "C", conversation_id LIMIT %s
               )
               SELECT selected.conversation_id, selected.event_at, selected.revision,
                      selected.labels, selected.end_status, selected.issue_count,
                      selected.first_user, selected.last_assistant,
                      (grade.payload::jsonb)->>'status' AS assessment_status,
                      (grade.payload::jsonb)->'rubric'->>'target' AS rubric_target,
                      (SELECT definition.value->>'type'
                         FROM jsonb_array_elements((grade.payload::jsonb)->'rubric'->'dimensions')
                           AS definition(value)
                        WHERE definition.value->>'name'=%s LIMIT 1) AS dimension_type,
                      (SELECT definition.value->>'direction'
                         FROM jsonb_array_elements((grade.payload::jsonb)->'rubric'->'dimensions')
                           AS definition(value)
                        WHERE definition.value->>'name'=%s LIMIT 1) AS dimension_direction,
                      (SELECT definition.value->>'min'
                         FROM jsonb_array_elements((grade.payload::jsonb)->'rubric'->'dimensions')
                           AS definition(value)
                        WHERE definition.value->>'name'=%s LIMIT 1) AS dimension_min,
                      (SELECT jsonb_typeof(definition.value->'min')
                         FROM jsonb_array_elements((grade.payload::jsonb)->'rubric'->'dimensions')
                           AS definition(value)
                        WHERE definition.value->>'name'=%s LIMIT 1) AS dimension_min_type,
                      (SELECT definition.value->>'max'
                         FROM jsonb_array_elements((grade.payload::jsonb)->'rubric'->'dimensions')
                           AS definition(value)
                        WHERE definition.value->>'name'=%s LIMIT 1) AS dimension_max,
                      (SELECT jsonb_typeof(definition.value->'max')
                         FROM jsonb_array_elements((grade.payload::jsonb)->'rubric'->'dimensions')
                           AS definition(value)
                        WHERE definition.value->>'name'=%s LIMIT 1) AS dimension_max_type,
                      (grade.payload::jsonb)->'dimensions'->%s->>'state' AS dimension_state,
                      (grade.payload::jsonb)->'dimensions'->%s->>'score' AS dimension_score,
                      jsonb_typeof((grade.payload::jsonb)->'dimensions'->%s->'score') AS dimension_score_type
                 FROM selected LEFT JOIN conversation_assessments AS grade
                   ON grade.tenant_id=%s AND grade.conversation_id=selected.conversation_id
                  AND grade.evaluator_fingerprint=%s AND grade.target_position=-1
                  AND grade.revision=selected.revision
                ORDER BY selected.event_at COLLATE "C", selected.conversation_id LIMIT %s""",
            (value["tenant_id"], value["window_start"], value["window_end"],
             value["variant_key"], value["left_variant"], value["right_variant"], limit,
             value["dimension"], value["dimension"], value["dimension"], value["dimension"],
             value["dimension"], value["dimension"],
             value["dimension"], value["dimension"], value["dimension"],
             value["tenant_id"], value["evaluator_fingerprint"], limit),
        )
        fields = ("id", "event_at", "revision", "labels", "end_status", "issue_count",
                  "first_user", "last_assistant", "assessment_status", "rubric_target",
                  "dimension_type", "dimension_direction", "dimension_min", "dimension_min_type",
                  "dimension_max", "dimension_max_type",
                  "dimension_state", "dimension_score", "dimension_score_type")
        return [dict(zip(fields, row, strict=True)) for row in rows]

    def delete_conversation(self, tenant_id: str, conversation_id: str) -> None:
        from verdict.conversations import validate_conversation_query

        validate_conversation_query(tenant_id, 1, conversation_id)
        self._exec(
            "DELETE FROM conversation_snapshots WHERE tenant_id=%s AND conversation_id=%s",
            (tenant_id, conversation_id),
        )

    def prune_before(self, cutoff_iso: str) -> int:
        from verdict.conversations import retention_cutoff

        conversation_cutoff = retention_cutoff(cutoff_iso)
        with self._lock, self._pool.connection() as conn, conn.transaction():
            with conn.cursor() as cur:
                cur.execute(
                    "DELETE FROM conversation_snapshots WHERE retention_at < %s::timestamptz",
                    (conversation_cutoff,),
                )
                # See delete_trace(): this makes the multi-table cleanup one
                # linearizable maintenance operation across storage instances.
                cur.execute("LOCK TABLE traces IN SHARE ROW EXCLUSIVE MODE")
                cur.execute(
                    "SELECT trace_id FROM traces WHERE started_at < %s",
                    (cutoff_iso,),
                )
                ids = [row[0] for row in cur.fetchall()]
                if ids:
                    cur.execute("DELETE FROM judgments WHERE trace_id = ANY(%s)", (ids,))
                    cur.execute(
                        "UPDATE agent_events SET trace_id = NULL WHERE trace_id = ANY(%s)",
                        (ids,),
                    )
                    cur.execute("DELETE FROM traces WHERE trace_id = ANY(%s)", (ids,))
                    cur.execute(
                        """DELETE FROM spans AS candidate
                           WHERE candidate.trace_id = ANY(%s)
                             AND NOT EXISTS (
                               SELECT 1 FROM traces
                               WHERE traces.parent_span_id = candidate.span_id
                             )""",
                        (ids,),
                    )
                    cur.execute(
                        """UPDATE spans AS candidate SET trace_id = NULL
                           WHERE candidate.trace_id = ANY(%s)
                             AND EXISTS (
                               SELECT 1 FROM traces
                               WHERE traces.parent_span_id = candidate.span_id
                             )""",
                        (ids,),
                    )
                cur.execute(
                    """DELETE FROM spans AS candidate
                       WHERE candidate.started_at < %s
                         AND (
                           candidate.trace_id IS NULL
                           OR NOT EXISTS (
                             SELECT 1 FROM traces
                             WHERE traces.trace_id = candidate.trace_id
                           )
                         )
                         AND NOT EXISTS (
                           SELECT 1 FROM traces
                           WHERE traces.parent_span_id = candidate.span_id
                         )""",
                    (cutoff_iso,),
                )
        return len(ids)

    # -- Judgments --------------------------------------------------------

    _JUDGMENT_COLUMNS = (
        "j.judgment_id, j.trace_id, j.rubric_name, j.rubric_version, "
        "j.created_at, CAST(j.judge_models AS TEXT), CAST(j.dimensions AS TEXT), "
        "j.position_swap_consistent, j.evaluator_provider, "
        "CAST(j.evaluator_config AS TEXT), j.evaluator_fingerprint, "
        "CAST(j.expected_dimensions AS TEXT), j.status, j.error, j.local_recent_evidence_fingerprint"
    )

    def insert_judgment(self, judgment: Judgment) -> None:
        sanitize_judgment(judgment)
        self._exec(
            """INSERT INTO judgments (
                judgment_id, trace_id, rubric_name, rubric_version, created_at,
                judge_models, dimensions, position_swap_consistent,
                evaluator_provider, evaluator_config, evaluator_fingerprint,
                expected_dimensions, status, error,
                local_recent_evidence_fingerprint
            ) VALUES (
                %s,%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s,%s,%s::jsonb,%s,%s::jsonb,%s,%s,
                %s
            ) ON CONFLICT (judgment_id) DO UPDATE SET
                trace_id = EXCLUDED.trace_id,
                rubric_name = EXCLUDED.rubric_name,
                rubric_version = EXCLUDED.rubric_version,
                created_at = EXCLUDED.created_at,
                judge_models = EXCLUDED.judge_models,
                dimensions = EXCLUDED.dimensions,
                position_swap_consistent = EXCLUDED.position_swap_consistent,
                evaluator_provider = EXCLUDED.evaluator_provider,
                evaluator_config = EXCLUDED.evaluator_config,
                evaluator_fingerprint = EXCLUDED.evaluator_fingerprint,
                expected_dimensions = EXCLUDED.expected_dimensions,
                status = EXCLUDED.status,
                error = EXCLUDED.error,
                local_recent_evidence_fingerprint = EXCLUDED.local_recent_evidence_fingerprint""",
            (
                judgment.judgment_id,
                judgment.trace_id,
                judgment.rubric_name,
                judgment.rubric_version,
                judgment.created_at,
                json.dumps(judgment.judge_models),
                json.dumps([asdict(d) for d in judgment.dimensions]),
                judgment.position_swap_consistent,
                judgment.evaluator_provider,
                json.dumps(judgment.evaluator_config, sort_keys=True),
                judgment.evaluator_fingerprint,
                json.dumps(judgment.expected_dimensions),
                judgment.status.value,
                judgment.error,
                judgment.evaluated_trace_fingerprint,
            ),
        )

    def _row_to_judgment(self, row) -> Judgment:
        dims_raw = json.loads(row[6]) if row[6] is not None else []
        dims = [
            DimensionScore(
                name=d["name"],
                verdict=Verdict(d["verdict"]),
                reasoning=d.get("reasoning", ""),
                judge_model=d.get("judge_model", ""),
            )
            for d in dims_raw
        ]
        return Judgment(
            judgment_id=row[0],
            trace_id=row[1],
            rubric_name=row[2] if row[2] is not None else "default",
            rubric_version=row[3] if row[3] is not None else "1",
            created_at=row[4],
            judge_models=json.loads(row[5]) if row[5] is not None else [],
            dimensions=dims,
            evaluator_provider=row[8] or "",
            evaluator_config=json.loads(row[9]) if row[9] is not None else {},
            evaluator_fingerprint=row[10] or "",
            expected_dimensions=json.loads(row[11]) if row[11] is not None else [],
            status=JudgmentStatus(row[12] or "completed"),
            error=row[13],
            position_swap_consistent=row[7],
            evaluated_trace_fingerprint=row[14],
        )

    def list_judgments_for_cluster(
        self,
        cluster_id: str,
        *,
        since_iso: str | None = None,
        limit: int = 1000,
    ) -> list[Judgment]:
        params: list = [cluster_id]
        clause = ""
        if since_iso is not None:
            clause = " AND j.created_at >= %s"
            params.append(since_iso)
        params.append(limit)
        rows = self._fetchall(
            f"""SELECT {self._JUDGMENT_COLUMNS} FROM current_judgments j
                JOIN traces t ON j.trace_id = t.trace_id
                WHERE t.cluster_id = %s{clause}
                ORDER BY j.created_at DESC LIMIT %s""",
            tuple(params),
        )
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
        if include_stale:
            owner = self.trace_owner(trace_id)
            if owner is None:
                return []
            rows = self._fetchall(
                f"SELECT {self._JUDGMENT_COLUMNS} FROM judgments j "  # nosec B608
                "JOIN traces t ON t.trace_id=j.trace_id "
                "WHERE j.trace_id=%s AND j.local_recent_evidence_fingerprint LIKE %s "
                "AND COALESCE(NULLIF(t.tenant_id,''),'__verdict_local__')=%s "
                "ORDER BY j.created_at DESC, j.judgment_id DESC LIMIT %s",
                (trace_id, trace_evaluation_owner_prefix(owner) + "%", owner, limit),
            )
            return [self._row_to_judgment(row) for row in rows]
        rows = self._fetchall(
            f"SELECT {self._JUDGMENT_COLUMNS} FROM current_judgments j "  # nosec B608
            "WHERE j.trace_id=%s ORDER BY j.created_at DESC, j.judgment_id DESC LIMIT %s",
            (trace_id, limit),
        )
        return [self._row_to_judgment(row) for row in rows]

    def list_latest_judgments_for_evaluator(
        self,
        tenant_id: str,
        evaluator_fingerprint: str,
        *,
        limit: int = 100_000,
    ) -> list[Judgment]:
        _validate_evaluator_judgment_query(tenant_id, evaluator_fingerprint, limit)
        rows = self._fetchall(
            f"""SELECT * FROM (
                    SELECT DISTINCT ON (j.trace_id) {self._JUDGMENT_COLUMNS}
                    FROM current_judgments j JOIN traces t ON t.trace_id=j.trace_id
                    WHERE {_trace_tenant_clause(tenant_id, "t.tenant_id")}
                      AND j.evaluator_fingerprint=%s
                    ORDER BY j.trace_id,
                      CASE WHEN j.status='completed' THEN 1 ELSE 0 END DESC,
                      j.created_at DESC,j.judgment_id DESC
                ) latest
                ORDER BY created_at DESC,judgment_id DESC LIMIT %s""",  # nosec B608
            (tenant_id, evaluator_fingerprint, limit),
        )
        return [self._row_to_judgment(row) for row in rows]

    def has_completed_judgment(
        self,
        trace_id: str,
        evaluator_fingerprint: str,
    ) -> bool:
        rows = self._fetchall(
            f"SELECT {self._JUDGMENT_COLUMNS} FROM current_judgments j WHERE j.trace_id=%s "
            "AND j.evaluator_fingerprint=%s AND j.status=%s",
            (trace_id, evaluator_fingerprint, JudgmentStatus.COMPLETED.value),
        )
        for row in rows:
            try:
                self._row_to_judgment(row)
            except (ValueError, TypeError, KeyError):
                continue
            return True
        return False

    # -- Evaluator health ------------------------------------------------

    def insert_evaluator_health(self, record: EvaluatorHealthRecord) -> None:
        self._exec(
            """INSERT INTO evaluator_health (
                health_id, evaluated_at, evaluator_fingerprint, tenant_id,
                sentinel_set_name, sentinel_set_fingerprint,
                correct_examples, total_examples, example_agreement,
                example_confidence_low, example_confidence_high,
                correct_labels, total_labels, label_agreement,
                status, error_count, method_version
            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
            ON CONFLICT (health_id) DO UPDATE SET
                evaluated_at = EXCLUDED.evaluated_at,
                evaluator_fingerprint = EXCLUDED.evaluator_fingerprint,
                sentinel_set_name = EXCLUDED.sentinel_set_name,
                sentinel_set_fingerprint = EXCLUDED.sentinel_set_fingerprint,
                correct_examples = EXCLUDED.correct_examples,
                total_examples = EXCLUDED.total_examples,
                example_agreement = EXCLUDED.example_agreement,
                example_confidence_low = EXCLUDED.example_confidence_low,
                example_confidence_high = EXCLUDED.example_confidence_high,
                correct_labels = EXCLUDED.correct_labels,
                total_labels = EXCLUDED.total_labels,
                label_agreement = EXCLUDED.label_agreement,
                status = EXCLUDED.status,
                error_count = EXCLUDED.error_count,
                method_version = EXCLUDED.method_version
            WHERE evaluator_health.tenant_id IS NOT DISTINCT FROM EXCLUDED.tenant_id""",
            (
                record.health_id,
                record.evaluated_at,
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
            conditions.append("evaluator_fingerprint = %s")
            params.append(evaluator_fingerprint)
        if tenant_id is not None:
            conditions.append("tenant_id = %s")
            params.append(tenant_id)
        where = "WHERE " + " AND ".join(conditions) if conditions else ""
        params.append(limit)
        # Conditions are fixed strings; filter values and limit are bound.
        sql = (
            "SELECT health_id, evaluated_at, evaluator_fingerprint, tenant_id, "
            "sentinel_set_name, sentinel_set_fingerprint, correct_examples, "
            "total_examples, example_agreement, example_confidence_low, "
            "example_confidence_high, correct_labels, total_labels, "
            "label_agreement, status, error_count, method_version "
            f"FROM evaluator_health {where} "  # nosec B608
            "ORDER BY evaluated_at DESC LIMIT %s"
        )
        rows = self._fetchall(
            sql,
            tuple(params),
        )
        records = []
        for row in rows:
            legacy = (row[16] or "1") == "1"
            records.append(
                EvaluatorHealthRecord(
                    health_id=row[0],
                    evaluated_at=row[1],
                    evaluator_fingerprint=row[2],
                    tenant_id=row[3],
                    sentinel_set_name=row[4] or "",
                    sentinel_set_fingerprint=row[5],
                    correct_examples=0 if legacy else row[6],
                    total_examples=0 if legacy else row[7],
                    example_agreement=None if legacy else row[8],
                    example_confidence_low=None if legacy else row[9],
                    example_confidence_high=None if legacy else row[10],
                    correct_labels=row[11],
                    total_labels=row[12],
                    label_agreement=None if legacy else row[13],
                    status=(
                        EvaluatorHealthStatus.INSUFFICIENT_DATA
                        if legacy
                        else EvaluatorHealthStatus(row[14])
                    ),
                    error_count=row[15],
                    method_version=row[16] or "1",
                )
            )
        return records

    # -- Drift signals ----------------------------------------------------

    # Explicit column list keeps the INSERT and SELECT in lockstep so a future
    # schema change can't silently drop a field (the bug that lost Cliff's δ,
    # Wasserstein, and PSI on Postgres before the May-2026 fix).
    _SIGNAL_COLUMNS = (
        "signal_id, detected_at, cluster_id, dimension, direction, "
        "evaluator_fingerprint, run_id, "
        "statistic_name, statistic_value, p_value, p_value_adjusted, "
        "effect_size_cohens_d, effect_size_cliffs_delta, wasserstein_distance, psi, "
        "sample_size_current, sample_size_baseline, "
        "contributing_layers, example_trace_ids, recommended_action"
    )

    @staticmethod
    def _signal_params(signal: DriftSignal) -> tuple:
        return (
            signal.signal_id,
            signal.detected_at,
            signal.cluster_id,
            signal.dimension,
            signal.direction.value,
            signal.evaluator_fingerprint,
            signal.run_id or None,
            signal.statistic_name,
            signal.statistic_value,
            signal.p_value,
            signal.p_value_adjusted,
            signal.effect_size_cohens_d,
            signal.effect_size_cliffs_delta,
            signal.wasserstein_distance,
            signal.psi,
            signal.sample_size_current,
            signal.sample_size_baseline,
            json.dumps(signal.contributing_layers),
            json.dumps(signal.example_trace_ids),
            signal.recommended_action,
        )

    def _insert_drift_signal_cursor(self, cur, signal: DriftSignal) -> None:
        cur.execute(
            f"""INSERT INTO drift_signals ({self._SIGNAL_COLUMNS}) VALUES (
                %s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s::jsonb,%s
            ) ON CONFLICT (signal_id) DO UPDATE SET
                detected_at = EXCLUDED.detected_at,
                cluster_id = EXCLUDED.cluster_id,
                dimension = EXCLUDED.dimension,
                direction = EXCLUDED.direction,
                evaluator_fingerprint = EXCLUDED.evaluator_fingerprint,
                run_id = EXCLUDED.run_id,
                statistic_name = EXCLUDED.statistic_name,
                statistic_value = EXCLUDED.statistic_value,
                p_value = EXCLUDED.p_value,
                p_value_adjusted = EXCLUDED.p_value_adjusted,
                effect_size_cohens_d = EXCLUDED.effect_size_cohens_d,
                effect_size_cliffs_delta = EXCLUDED.effect_size_cliffs_delta,
                wasserstein_distance = EXCLUDED.wasserstein_distance,
                psi = EXCLUDED.psi,
                sample_size_current = EXCLUDED.sample_size_current,
                sample_size_baseline = EXCLUDED.sample_size_baseline,
                contributing_layers = EXCLUDED.contributing_layers,
                example_trace_ids = EXCLUDED.example_trace_ids,
                recommended_action = EXCLUDED.recommended_action""",
            self._signal_params(signal),
        )

    def insert_drift_signal(self, signal: DriftSignal) -> None:
        with self._pool.connection() as conn:
            with conn.cursor() as cur:
                self._insert_drift_signal_cursor(cur, signal)

    def replace_drift_run(
        self,
        run: DriftRun,
        signals: list[DriftSignal],
    ) -> None:
        _validate_drift_run_snapshot(run, signals)
        with self._pool.connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    # Advisory locks close the absent-row race: two transactions
                    # must not both claim the same signal_id for different runs.
                    lock_names = {
                        f"verdict:drift-run:{run.run_id}",
                        *(f"verdict:drift-signal:{signal.signal_id}" for signal in signals),
                    }
                    for lock_name in sorted(lock_names):
                        cur.execute(
                            "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                            (lock_name,),
                        )
                    cur.execute(
                        "SELECT evaluator_fingerprint FROM drift_runs WHERE run_id = %s",
                        (run.run_id,),
                    )
                    existing = cur.fetchone()
                    if existing and existing[0] != run.evaluator_fingerprint:
                        raise ValueError("run_id already belongs to another evaluator")
                    for signal in signals:
                        cur.execute(
                            "SELECT run_id FROM drift_signals WHERE signal_id = %s",
                            (signal.signal_id,),
                        )
                        owner = cur.fetchone()
                        if owner and owner[0] and owner[0] != run.run_id:
                            raise ValueError("signal_id already belongs to another drift run")
                    cur.execute(
                        """INSERT INTO drift_runs (
                            run_id, analysis_time, completed_at,
                            evaluator_fingerprint, signal_count
                        ) VALUES (%s,%s,%s,%s,%s)
                        ON CONFLICT (run_id) DO UPDATE SET
                            analysis_time = EXCLUDED.analysis_time,
                            completed_at = EXCLUDED.completed_at,
                            evaluator_fingerprint = EXCLUDED.evaluator_fingerprint,
                            signal_count = EXCLUDED.signal_count""",
                        (
                            run.run_id,
                            run.analysis_time,
                            run.completed_at,
                            run.evaluator_fingerprint,
                            run.signal_count,
                        ),
                    )
                    cur.execute(
                        "DELETE FROM drift_signals WHERE run_id = %s",
                        (run.run_id,),
                    )
                    for signal in signals:
                        self._insert_drift_signal_cursor(cur, signal)

    def get_latest_drift_run_snapshot(
        self,
        evaluator_fingerprint: str,
    ) -> tuple[DriftRun, list[DriftSignal]] | None:
        with self._pool.connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        """SELECT run_id, analysis_time, completed_at,
                                  evaluator_fingerprint, signal_count
                             FROM drift_runs
                            WHERE evaluator_fingerprint = %s
                            ORDER BY analysis_time DESC, completed_at DESC,
                                     run_id DESC
                            LIMIT 1""",
                        (evaluator_fingerprint,),
                    )
                    row = cur.fetchone()
                    if row is None:
                        return None
                    cur.execute(
                        f"SELECT {self._SIGNAL_COLUMNS} FROM drift_signals "
                        "WHERE run_id = %s ORDER BY signal_id",  # nosec B608
                        (row[0],),
                    )
                    signal_rows = cur.fetchall()
        run = DriftRun(
            run_id=row[0],
            analysis_time=row[1],
            completed_at=row[2],
            evaluator_fingerprint=row[3],
            signal_count=row[4],
        )
        signals = [self._row_to_drift_signal(item) for item in signal_rows]
        if len(signals) != run.signal_count:
            raise RuntimeError("stored drift run signal_count is inconsistent")
        return run, signals

    def delete_drift_signals_between(
        self,
        start: datetime,
        end: datetime,
        *,
        evaluator_fingerprint: str | None = None,
    ) -> None:
        match_sql = "detected_at >= %s AND detected_at < %s"
        params: tuple = (start, end)
        if evaluator_fingerprint is not None:
            match_sql += " AND evaluator_fingerprint = %s"
            params += (evaluator_fingerprint,)
        with self._pool.connection() as conn:
            with conn.transaction():
                with conn.cursor() as cur:
                    cur.execute(
                        f"SELECT DISTINCT run_id FROM drift_signals "  # nosec B608
                        f"WHERE {match_sql} AND run_id IS NOT NULL "
                        "AND run_id <> ''",
                        params,
                    )
                    run_ids = sorted(row[0] for row in cur.fetchall())
                    for run_id in run_ids:
                        cur.execute(
                            "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                            (f"verdict:drift-run:{run_id}",),
                        )
                    if run_ids:
                        cur.execute(
                            "DELETE FROM drift_signals WHERE run_id = ANY(%s)",
                            (run_ids,),
                        )
                        cur.execute(
                            "DELETE FROM drift_runs WHERE run_id = ANY(%s)",
                            (run_ids,),
                        )
                    cur.execute(
                        f"DELETE FROM drift_signals WHERE {match_sql} "  # nosec B608
                        "AND (run_id IS NULL OR run_id = '')",
                        params,
                    )

    def list_drift_signals(self, *, limit: int = 100) -> list[DriftSignal]:
        rows = self._fetchall(
            f"SELECT {self._SIGNAL_COLUMNS} FROM drift_signals ORDER BY detected_at DESC LIMIT %s",
            (limit,),
        )
        return [self._row_to_drift_signal(r) for r in rows]

    @staticmethod
    def _row_to_drift_signal(r) -> DriftSignal:
        return DriftSignal(
            signal_id=r[0],
            detected_at=r[1],
            cluster_id=r[2] or "",
            dimension=r[3] or "",
            direction=DriftDirection(r[4] or "change"),
            evaluator_fingerprint=r[5] or "",
            run_id=r[6] or "",
            statistic_name=r[7] or "",
            statistic_value=r[8] or 0.0,
            p_value=r[9] or 1.0,
            p_value_adjusted=r[10] or 1.0,
            effect_size_cohens_d=r[11] or 0.0,
            effect_size_cliffs_delta=r[12] or 0.0,
            wasserstein_distance=r[13] or 0.0,
            psi=r[14] or 0.0,
            sample_size_current=r[15] or 0,
            sample_size_baseline=r[16] or 0,
            contributing_layers=(
                r[17] if isinstance(r[17], list) else (json.loads(r[17]) if r[17] else [])
            ),
            example_trace_ids=(
                r[18] if isinstance(r[18], list) else (json.loads(r[18]) if r[18] else [])
            ),
            recommended_action=r[19] or "",
        )

    # -- Spans ------------------------------------------------------------

    def insert_span(self, span: SpanRecord) -> None:
        sanitize_span(span)
        written = self._exec(
            """INSERT INTO spans (
                span_id, name, trace_id, tenant_id, parent_name, started_at,
                ended_at, duration_ms, attributes, error
            ) VALUES (
                %s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s
            ) ON CONFLICT (span_id) DO UPDATE SET
                -- Assign, not COALESCE: a link retraction rewrites trace_id to
                -- NULL, and COALESCE would silently keep the stale link, making
                -- the retraction guarantee backend-dependent.
                trace_id    = EXCLUDED.trace_id,
                tenant_id   = EXCLUDED.tenant_id,
                ended_at    = EXCLUDED.ended_at,
                duration_ms = EXCLUDED.duration_ms,
                attributes  = EXCLUDED.attributes,
                error       = EXCLUDED.error
            WHERE COALESCE(NULLIF(spans.tenant_id,''),'__verdict_local__') =
                  COALESCE(NULLIF(EXCLUDED.tenant_id,''),'__verdict_local__')""",
            (
                span.span_id,
                span.name,
                span.trace_id,
                span.tenant_id,
                span.parent_name,
                span.started_at,
                span.ended_at,
                span.duration_ms,
                json.dumps(span.attributes),
                span.error,
            ),
        )
        if written != 1:
            raise ValueError("span identity belongs to another tenant")

    def _row_to_span(self, row) -> SpanRecord:
        return SpanRecord(
            span_id=row[0],
            name=row[1] or "",
            trace_id=row[2],
            tenant_id=row[3],
            parent_name=row[4],
            started_at=row[5],
            ended_at=row[6],
            duration_ms=row[7],
            attributes=row[8]
            if isinstance(row[8], dict)
            else (json.loads(row[8]) if row[8] else {}),
            error=row[9],
        )

    def list_spans(self, *, trace_id: str | None = None, limit: int = 100,
                   tenant_id: str | None = None, span_id: str | None = None) -> list[SpanRecord]:
        clauses, params = [], []
        if trace_id is not None:
            clauses.append("trace_id = %s")
            params.append(trace_id)
        if tenant_id is not None:
            clauses.append("tenant_id = %s")
            params.append(tenant_id)
        if span_id is not None:
            clauses.append("span_id = %s")
            params.append(span_id)
        where = "WHERE " + " AND ".join(clauses) if clauses else ""
        params.append(limit)
        rows = self._fetchall(
            f"""SELECT span_id, name, trace_id, tenant_id, parent_name, started_at,
                       ended_at, duration_ms, attributes, error
                FROM spans {where} ORDER BY started_at DESC LIMIT %s""",
            tuple(params),
        )
        return [self._row_to_span(r) for r in rows]

    # -- Cluster registry --------------------------------------------------

    def save_cluster_registry(self, version: str, payload_json: str) -> None:
        self._exec(
            """INSERT INTO cluster_registries (version, payload_json, updated_at)
               VALUES (%s, %s, now())
               ON CONFLICT (version) DO UPDATE
                   SET payload_json = EXCLUDED.payload_json, updated_at = now()""",
            (version, payload_json),
        )

    def load_cluster_registry(self, version: str) -> str | None:
        row = self._fetchone(
            "SELECT payload_json FROM cluster_registries WHERE version = %s",
            (version,),
        )
        return row[0] if row else None

    # -- Versioned cluster registry --------------------------------------

    @staticmethod
    def _json_text(value) -> str:
        if isinstance(value, str):
            value = json.loads(value)
        return json.dumps(
            value,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )

    @classmethod
    def _cluster_version_from_row(cls, row) -> ClusterRegistryVersion:
        return ClusterRegistryVersion(
            tenant_id=row[0],
            version_id=row[1],
            parent_version_id=row[2],
            strategy=row[3],
            cutoff=row[4],
            lookback_days=row[5],
            fit_definition_json=cls._json_text(row[6]),
            fit_definition_fingerprint=row[7],
            preview_report_json=cls._json_text(row[8]),
            created_at=row[9],
            created_by=row[10],
        )

    @staticmethod
    def _registry_cluster_from_row(row) -> ClusterRegistryCluster:
        return ClusterRegistryCluster(
            row[0], row[1], row[2], row[3], row[4], row[5], row[6], row[7]
        )

    @staticmethod
    def _cluster_assignment_from_row(row) -> TraceClusterAssignment:
        return TraceClusterAssignment(
            tenant_id=row[0],
            version_id=row[1],
            trace_id=row[2],
            origin=row[3],
            status=row[4],
            cluster_id=row[5],
            cluster_kind=row[6],
            reason=row[7],
            distance=row[8],
            assigned_at=row[9],
        )

    @classmethod
    def _cluster_event_from_row(cls, row) -> ClusterRegistryEvent:
        return ClusterRegistryEvent(
            tenant_id=row[0],
            event_id=row[1],
            action=row[2],
            from_version_id=row[3],
            to_version_id=row[4],
            pointer_generation=row[5],
            created_at=row[6],
            actor=row[7],
            details_json=cls._json_text(row[8]),
        )

    def insert_cluster_preview(
        self,
        version: ClusterRegistryVersion,
        identities: list[ClusterIdentity],
        clusters: list[ClusterRegistryCluster],
        assignments: list[TraceClusterAssignment],
    ) -> None:
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (f"cluster-registry:{version.tenant_id}",),
            )
            cur.execute(
                "INSERT INTO active_cluster_registry (tenant_id,version_id,generation) "
                "VALUES (%s,NULL,0) ON CONFLICT (tenant_id) DO NOTHING",
                (version.tenant_id,),
            )
            for identity in identities:
                if identity.tenant_id != version.tenant_id or identity.lifecycle != "provisional":
                    raise ValueError("cluster preview tenant mismatch")
                cur.execute(
                    """INSERT INTO cluster_identities (
                      tenant_id,cluster_id,kind,lifecycle,explicit_key,display_name,
                      last_model_fingerprint,last_centroid,last_version_id,
                      created_at,created_by,updated_at,updated_by
                    ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s,%s,%s,%s)
                    ON CONFLICT (tenant_id,cluster_id) DO NOTHING""",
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
                        identity.created_at,
                        identity.created_by,
                        identity.updated_at,
                        identity.updated_by,
                    ),
                )
                cur.execute(
                    "SELECT kind,explicit_key FROM cluster_identities "
                    "WHERE tenant_id=%s AND cluster_id=%s",
                    (identity.tenant_id, identity.cluster_id),
                )
                if cur.fetchone() != (identity.kind, identity.explicit_key):
                    raise ValueError("cluster identity conflict")
            cur.execute(
                """INSERT INTO cluster_registry_versions (
                  tenant_id,version_id,parent_version_id,strategy,cutoff,lookback_days,
                  fit_definition_json,fit_definition_fingerprint,preview_report_json,
                  created_at,created_by
                ) VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb,%s,%s::jsonb,%s,%s)""",
                (
                    version.tenant_id,
                    version.version_id,
                    version.parent_version_id,
                    version.strategy,
                    version.cutoff,
                    version.lookback_days,
                    version.fit_definition_json,
                    version.fit_definition_fingerprint,
                    version.preview_report_json,
                    version.created_at,
                    version.created_by,
                ),
            )
            for cluster in clusters:
                if (
                    cluster.tenant_id != version.tenant_id
                    or cluster.version_id != version.version_id
                ):
                    raise ValueError("cluster preview version mismatch")
                cur.execute(
                    """INSERT INTO cluster_registry_clusters (
                      tenant_id,version_id,cluster_id,kind,centroid,radius,
                      member_count,outlier_count
                    ) VALUES (%s,%s,%s,%s,%s::jsonb,%s,%s,%s)""",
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
            self._insert_cluster_assignments_cursor(
                cur,
                version.tenant_id,
                assignments,
                expected_version_id=version.version_id,
            )

    def get_cluster_registry_version(
        self,
        authorized_tenant: str,
        version_id: str,
    ) -> ClusterRegistryVersion | None:
        row = self._fetchone(
            "SELECT tenant_id,version_id,parent_version_id,strategy,cutoff,lookback_days,"
            "fit_definition_json,fit_definition_fingerprint,preview_report_json,"
            "created_at,created_by FROM cluster_registry_versions "
            "WHERE tenant_id=%s AND version_id=%s",
            (authorized_tenant, version_id),
        )
        return self._cluster_version_from_row(row) if row else None

    def list_cluster_registry_clusters(
        self,
        authorized_tenant: str,
        version_id: str,
    ) -> list[ClusterRegistryCluster]:
        rows = self._fetchall(
            "SELECT tenant_id,version_id,cluster_id,kind,centroid,radius,"
            "member_count,outlier_count FROM cluster_registry_clusters "
            "WHERE tenant_id=%s AND version_id=%s ORDER BY cluster_id",
            (authorized_tenant, version_id),
        )
        return [self._registry_cluster_from_row(row) for row in rows]

    def _insert_cluster_assignments_cursor(
        self,
        cur,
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
            cur.execute(
                "SELECT 1 FROM traces t JOIN local_recent_trace_evidence r "
                "ON r.trace_id=t.trace_id WHERE t.tenant_id=%s AND t.trace_id=%s "
                "AND t.prompt_redacted IS NULL LIMIT 1",
                (authorized_tenant, assignment.trace_id),
            )
            if cur.fetchone() is not None:
                raise ValueError("local_source_registry_conflict")
            cur.execute(
                """INSERT INTO trace_cluster_assignments (
                  tenant_id,version_id,trace_id,origin,status,cluster_id,cluster_kind,
                  reason,distance,assigned_at
                ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (tenant_id,version_id,trace_id) DO NOTHING""",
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
                    assignment.assigned_at,
                ),
            )
            cur.execute(
                "SELECT tenant_id,version_id,trace_id,origin,status,cluster_id,"
                "cluster_kind,reason,distance,assigned_at FROM trace_cluster_assignments "
                "WHERE tenant_id=%s AND version_id=%s AND trace_id=%s",
                (assignment.tenant_id, assignment.version_id, assignment.trace_id),
            )
            if self._cluster_assignment_from_row(cur.fetchone()) != assignment:
                raise ValueError("immutable assignment conflict")

    def insert_trace_cluster_assignments(
        self,
        authorized_tenant: str,
        assignments: list[TraceClusterAssignment],
    ) -> None:
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (f"cluster-registry:{authorized_tenant}",),
            )
            self._insert_cluster_assignments_cursor(cur, authorized_tenant, assignments)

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
            "SELECT tenant_id,version_id,trace_id,origin,status,cluster_id,cluster_kind,"
            "reason,distance,assigned_at FROM trace_cluster_assignments "
            "WHERE tenant_id=%s AND version_id=%s ORDER BY trace_id"
        )
        params: tuple = (authorized_tenant, version_id)
        if limit is not None:
            sql += " LIMIT %s OFFSET %s"
            params += (limit, offset)
        rows = self._fetchall(
            sql,
            params,
        )
        return [self._cluster_assignment_from_row(row) for row in rows]

    def list_judgments_for_registry_cluster(
        self,
        authorized_tenant: str,
        version_id: str,
        cluster_id: str,
        *,
        limit: int = 1_000,
    ) -> list[Judgment]:
        rows = self._fetchall(
            f"""SELECT {self._JUDGMENT_COLUMNS} FROM current_judgments j
              JOIN trace_cluster_assignments a ON a.trace_id=j.trace_id
              WHERE a.tenant_id=%s AND a.version_id=%s AND a.status='assigned'
                AND a.cluster_id=%s ORDER BY j.created_at DESC LIMIT %s""",  # nosec B608
            (authorized_tenant, version_id, cluster_id, limit),
        )
        return [self._row_to_judgment(row) for row in rows]

    def insert_cluster_registry_event(self, event: ClusterRegistryEvent) -> None:
        self._exec(
            """INSERT INTO cluster_registry_events (
              tenant_id,event_id,action,from_version_id,to_version_id,
              pointer_generation,created_at,actor,details_json
            ) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb)""",
            (
                event.tenant_id,
                event.event_id,
                event.action,
                event.from_version_id,
                event.to_version_id,
                event.pointer_generation,
                event.created_at,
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
        sql = (
            "SELECT tenant_id,event_id,action,from_version_id,to_version_id,"
            "pointer_generation,created_at,actor,details_json "
            "FROM cluster_registry_events WHERE tenant_id=%s"
        )
        params: tuple = (authorized_tenant,)
        if version_id is not None:
            sql += " AND (from_version_id=%s OR to_version_id=%s)"
            params += (version_id, version_id)
        sql += " ORDER BY created_at,event_id"
        if limit is not None:
            sql += " LIMIT %s OFFSET %s"
            params += (limit, offset)
        rows = self._fetchall(sql, params)
        return [self._cluster_event_from_row(row) for row in rows]

    def get_active_cluster_registry(
        self,
        authorized_tenant: str,
    ) -> ActiveClusterRegistry:
        self._exec(
            "INSERT INTO active_cluster_registry (tenant_id,version_id,generation) "
            "VALUES (%s,NULL,0) ON CONFLICT (tenant_id) DO NOTHING",
            (authorized_tenant,),
        )
        row = self._fetchone(
            "SELECT tenant_id,version_id,generation,activated_at,activated_by "
            "FROM active_cluster_registry WHERE tenant_id=%s",
            (authorized_tenant,),
        )
        return ActiveClusterRegistry(*row)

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
        now = datetime.now().astimezone()
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(
                "SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))",
                (f"cluster-registry:{authorized_tenant}",),
            )
            cur.execute(
                "INSERT INTO active_cluster_registry (tenant_id,version_id,generation) "
                "VALUES (%s,NULL,0) ON CONFLICT (tenant_id) DO NOTHING",
                (authorized_tenant,),
            )
            cur.execute(
                "SELECT version_id,generation FROM active_cluster_registry "
                "WHERE tenant_id=%s FOR UPDATE",
                (authorized_tenant,),
            )
            previous, generation = cur.fetchone()
            if generation != expected_generation:
                raise ValueError("cluster registry generation conflict")
            cur.execute(
                "SELECT fit_definition_json->>'model_fingerprint',parent_version_id,"
                "fit_definition_json->'config',cutoff,lookback_days "
                "FROM cluster_registry_versions "
                "WHERE tenant_id=%s AND version_id=%s",
                (authorized_tenant, version_id),
            )
            version = cur.fetchone()
            if version is None:
                raise ValueError("unknown cluster registry version")
            if action == "activated" and version[1] != previous:
                raise ValueError("cluster registry parent conflict")
            cur.execute(
                "SELECT action FROM cluster_registry_events WHERE tenant_id=%s "
                "AND to_version_id=%s AND action IN ('validated','validation_failed') "
                "ORDER BY created_at DESC,event_id DESC LIMIT 1",
                (authorized_tenant, version_id),
            )
            validation = cur.fetchone()
            if validation is None or validation[0] != "validated":
                raise ValueError("cluster registry version is not validated")
            config = version[2] or {}
            cur.execute(
                "SELECT trace_id FROM trace_cluster_assignments "
                "WHERE tenant_id=%s AND version_id=%s AND origin='fit'",
                (authorized_tenant, version_id),
            )
            candidate_ids = [row[0] for row in cur.fetchall()]
            if (
                len(candidate_ids) > config.get("max_fit_candidates", 50_000)
                or cluster_candidate_digest(candidate_ids) != expected_candidate_digest
            ):
                raise ValueError("cluster registry coverage changed")
            cur.execute(
                """SELECT kind,COUNT(*) FROM cluster_identities i
                  WHERE tenant_id=%s AND (lifecycle='active' OR EXISTS (
                    SELECT 1 FROM cluster_registry_clusters c
                    WHERE c.tenant_id=i.tenant_id AND c.cluster_id=i.cluster_id
                      AND c.version_id=%s)) GROUP BY kind""",
                (authorized_tenant, version_id),
            )
            identity_counts = dict(cur.fetchall())
            if identity_counts.get("explicit", 0) > config.get(
                "max_explicit_identities_per_tenant", 10_000
            ) or identity_counts.get("semantic", 0) > config.get(
                "max_semantic_identities_per_tenant", 5_000
            ):
                raise ValueError("identity_limit")
            next_generation = generation + 1
            event = ClusterRegistryEvent(
                authorized_tenant,
                action=action,
                from_version_id=previous,
                to_version_id=version_id,
                pointer_generation=next_generation,
                created_at=now,
                actor=actor,
            )
            cur.execute(
                "INSERT INTO cluster_registry_events VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb)",
                (
                    event.tenant_id,
                    event.event_id,
                    event.action,
                    event.from_version_id,
                    event.to_version_id,
                    event.pointer_generation,
                    event.created_at,
                    event.actor,
                    event.details_json,
                ),
            )
            cur.execute(
                "UPDATE active_cluster_registry SET version_id=%s,generation=%s,"
                "activated_at=%s,activated_by=%s WHERE tenant_id=%s",
                (version_id, next_generation, now, actor, authorized_tenant),
            )
            cur.execute(
                """UPDATE cluster_identities i SET lifecycle='active',
                  last_model_fingerprint=%s,last_centroid=c.centroid,
                  last_version_id=%s,updated_at=%s,updated_by=%s
                  FROM cluster_registry_clusters c
                  WHERE c.tenant_id=%s AND c.version_id=%s
                    AND i.tenant_id=c.tenant_id AND i.cluster_id=c.cluster_id
                    AND i.kind=c.kind""",
                (version[0], version_id, now, actor, authorized_tenant, version_id),
            )
            cur.execute(
                """SELECT COUNT(*) FROM cluster_registry_clusters c
                  JOIN cluster_identities i USING (tenant_id,cluster_id,kind)
                  WHERE c.tenant_id=%s AND c.version_id=%s
                    AND i.lifecycle='active' AND i.last_version_id=%s
                    AND i.last_model_fingerprint IS NOT DISTINCT FROM %s
                    AND i.last_centroid IS NOT DISTINCT FROM c.centroid""",
                (authorized_tenant, version_id, version_id, version[0]),
            )
            valid = cur.fetchone()[0]
            cur.execute(
                "SELECT COUNT(*) FROM cluster_registry_clusters "
                "WHERE tenant_id=%s AND version_id=%s",
                (authorized_tenant, version_id),
            )
            if valid != cur.fetchone()[0]:
                raise ValueError("cluster activation identity invariant failed")
        return ActiveClusterRegistry(authorized_tenant, version_id, next_generation, now, actor)

    def rename_cluster_identity(
        self, authorized_tenant: str, cluster_id: str, display_name: str, *, actor: str
    ) -> None:
        event = ClusterRegistryEvent(
            authorized_tenant,
            action="renamed",
            actor=actor,
            details_json=json.dumps({"cluster_id": cluster_id}, sort_keys=True),
        )
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(
                "INSERT INTO cluster_registry_events VALUES (%s,%s,%s,NULL,NULL,NULL,%s,%s,%s::jsonb)",
                (
                    event.tenant_id,
                    event.event_id,
                    event.action,
                    event.created_at,
                    event.actor,
                    event.details_json,
                ),
            )
            cur.execute(
                "UPDATE cluster_identities SET display_name=%s,updated_at=%s,updated_by=%s "
                "WHERE tenant_id=%s AND cluster_id=%s RETURNING display_name",
                (display_name, event.created_at, actor, authorized_tenant, cluster_id),
            )
            row = cur.fetchone()
            if row is None:
                raise ValueError("unknown cluster identity")
            if row[0] != display_name:
                raise ValueError("cluster rename invariant failed")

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
        if cluster_ids == []:
            return []
        sql = (
            "SELECT tenant_id,cluster_id,kind,lifecycle,explicit_key,display_name,"
            "last_model_fingerprint,last_centroid,last_version_id,created_at,created_by,"
            "updated_at,updated_by FROM cluster_identities WHERE tenant_id=%s "
        )
        params: tuple = (authorized_tenant,)
        if cluster_ids is not None:
            sql += "AND cluster_id=ANY(%s) "
            params += (cluster_ids,)
        sql += "ORDER BY cluster_id"
        if limit is not None:
            sql += " LIMIT %s OFFSET %s"
            params += (limit, offset)
        rows = self._fetchall(sql, params)
        return [ClusterIdentity(*row) for row in rows]

    _WORKLOAD_VALUE_SQL = """CASE
      WHEN jsonb_typeof(tags->'verdict.workload')='string'
       AND octet_length(tags->>'verdict.workload') BETWEEN 1 AND 64
      THEN tags->>'verdict.workload' END"""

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
        where = f"""{_trace_tenant_clause(authorized_tenant)} AND ended_at IS NOT NULL
          AND analysis_started_at_state='valid'
          AND analysis_started_at_us>=%s AND analysis_started_at_us<%s"""
        params: tuple = (authorized_tenant, start_us, cutoff_us)
        if missing_version_id is not None:
            where += """ AND NOT EXISTS (
              SELECT 1 FROM trace_cluster_assignments a
              WHERE a.tenant_id=%s AND a.version_id=%s AND a.trace_id=traces.trace_id)"""
            params += (authorized_tenant, missing_version_id)
        if target_workload is None:
            where += f" AND COALESCE(({self._WORKLOAD_VALUE_SQL}),'') NOT IN (%s,%s)"
            params += ("judge", "paired_replay")
        else:
            where += f" AND ({self._WORKLOAD_VALUE_SQL})=%s"
            params += (target_workload,)
        rows = self._fetchall(
            f"""SELECT octet_length(trace_id),
              CASE WHEN octet_length(trace_id)<=256 THEN trace_id END,
              tenant_id,analysis_started_at_us,
              COALESCE(jsonb_typeof(tags->'verdict.workload'),'missing'),
              CASE WHEN jsonb_typeof(tags->'verdict.workload')='string'
                THEN octet_length(tags->>'verdict.workload') END,
              {self._WORKLOAD_VALUE_SQL},
              COALESCE(jsonb_typeof(tags->'verdict.intent_key'),'missing'),
              CASE WHEN jsonb_typeof(tags->'verdict.intent_key')='string'
                THEN octet_length(tags->>'verdict.intent_key') END,
              CASE WHEN jsonb_typeof(tags->'verdict.intent_key')='string'
                AND octet_length(tags->>'verdict.intent_key') BETWEEN 1 AND 64
                THEN tags->>'verdict.intent_key' END,
              analysis_raw_messages_state,analysis_raw_messages_utf8_bytes
              FROM traces WHERE {where}
              ORDER BY analysis_started_at_us,trace_id LIMIT %s""",  # nosec B608
            (*params, limit),
        )
        return [ClusterTraceCandidate(*row) for row in rows]

    def cluster_trace_time_bounds(
        self,
        authorized_tenant: str,
        *,
        target_workload: str | None,
    ) -> tuple[int, int | None, int | None]:
        where = f"""{_trace_tenant_clause(authorized_tenant)} AND ended_at IS NOT NULL
          AND analysis_started_at_state='valid'"""
        params: tuple[object, ...] = (authorized_tenant,)
        if target_workload is None:
            where += f" AND COALESCE(({self._WORKLOAD_VALUE_SQL}),'') NOT IN (%s,%s)"
            params += ("judge", "paired_replay")
        else:
            where += f" AND ({self._WORKLOAD_VALUE_SQL})=%s"
            params += (target_workload,)
        row = self._fetchone(
            f"SELECT COUNT(*),MIN(analysis_started_at_us),MAX(analysis_started_at_us) "
            f"FROM traces WHERE {where}",  # nosec B608
            params,
        )
        return int(row[0]), row[1], row[2]

    def get_cluster_trace_messages(
        self,
        authorized_tenant: str,
        trace_ids: list[str],
    ) -> dict[str, list[dict] | None]:
        if not trace_ids:
            return {}
        rows = self._fetchall(
            f"""SELECT trace_id,CASE WHEN analysis_raw_messages_state='valid'
              AND analysis_raw_messages_utf8_bytes<=67108864 THEN raw_messages END
              FROM traces WHERE {_trace_tenant_clause(authorized_tenant)}
              AND trace_id=ANY(%s)""",  # nosec B608
            (authorized_tenant, trace_ids),
        )
        return {row[0]: row[1] for row in rows}

    def count_pending_analysis_rows(self, authorized_tenant: str) -> int:
        return self._fetchone(
            f"""SELECT COUNT(*) FROM traces WHERE {_trace_tenant_clause(authorized_tenant)} AND
              (analysis_started_at_state='pending' OR
               analysis_raw_messages_state='pending')""",  # nosec B608
            (authorized_tenant,),
        )[0]

    @contextmanager
    def cluster_analysis_snapshot(self):
        with self._pool.connection() as conn, conn.transaction():
            conn.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            token = self._cluster_snapshot_connection.set(conn)
            try:
                yield self
            finally:
                self._cluster_snapshot_connection.reset(token)

    def normalize_cluster_trace_analysis(
        self, authorized_tenant: str, *, limit: int = 10_000
    ) -> int:
        if not 1 <= limit <= 10_000:
            raise ValueError("normalization limit must be in [1,10000]")
        with self._pool.connection() as conn, conn.transaction(), conn.cursor() as cur:
            cur.execute(
                f"""SELECT trace_id,started_at,octet_length(raw_messages::text),
                  CASE WHEN octet_length(raw_messages::text)<=67108864
                       THEN raw_messages END
                  FROM traces WHERE {_trace_tenant_clause(authorized_tenant)} AND
                   (analysis_started_at_state='pending' OR
                    analysis_raw_messages_state='pending')
                  ORDER BY trace_id LIMIT %s FOR UPDATE""",  # nosec B608
                (authorized_tenant, limit),
            )
            rows = cur.fetchall()
            for trace_id, started_at, stored_bytes, raw_messages in rows:
                trace = Trace(trace_id=trace_id, started_at=started_at, raw_messages=None)
                populate_trace_analysis_fields(trace)
                if stored_bytes is not None and stored_bytes > 67_108_864:
                    trace.analysis_raw_messages_utf8_bytes = stored_bytes
                    trace.analysis_raw_messages_state = "oversize"
                elif raw_messages is not None:
                    trace.raw_messages = raw_messages
                    populate_trace_analysis_fields(trace)
                cur.execute(
                    """UPDATE traces SET analysis_started_at_us=%s,
                       analysis_started_at_state=%s,analysis_raw_messages_utf8_bytes=%s,
                       analysis_raw_messages_state=%s WHERE trace_id=%s""",
                    (
                        trace.analysis_started_at_us,
                        trace.analysis_started_at_state,
                        trace.analysis_raw_messages_utf8_bytes,
                        trace.analysis_raw_messages_state,
                        trace.trace_id,
                    ),
                )
        return len(rows)

    def close(self) -> None:
        try:
            self._pool.close()
        except Exception:
            pass
