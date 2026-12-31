"""Bounded adapters for local Claude Code and Codex history files.

The source session is an ``AgentRun``. User interactions are ``AgentTurn``
records and observable source facts are typed events. Claude assistant messages
with an explicit provider response boundary are also projected into genuine
LLM ``Trace`` records. Codex response-completion diagnostics are projected as
metadata-only traces. An agent turn or session is never promoted into a trace.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
from collections import Counter, deque
from collections.abc import Callable
from contextlib import ExitStack
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from enum import Enum
from functools import partial
from pathlib import Path
from typing import Any

import zstandard

from verdict.capture import AgentCaptureService
from verdict.evidence import (
    AGENT_RUN_READ_MAX_TURNS,
    AgentEvent,
    AgentEventType,
    AgentRun,
    AgentRunBundle,
    AgentTurn,
    EvidenceState,
    ExecutionStatus,
    PrivacyClassification,
    SourceSession,
    stable_evidence_id,
)
from verdict.local_recent_facts import LocalFullProjection, LocalRecentFact, tail_turn_json
from verdict.local_source_revision import (
    _MAX_ZSTD_WINDOW_BYTES,
    LocalSourceRevision,
    _ReplayRevision,
    _revision_fields,
)
from verdict.normalized_evidence import CLAUDE_TERMINAL_STOPS, _LegacyLocalTextUpgrade
from verdict.redaction import _safe_unicode, redact_structure
from verdict.schema import Operation, Trace
from verdict.storage.base import Storage
from verdict.telemetry.codex_tools import (
    Completion,
    bounded_exit_code,
    completion,
    server_from_namespace,
    terminal_header,
)
from verdict.telemetry.model import ImportContext, ImportSummary, MappingResult
from verdict.telemetry.runner import ImportRunError, import_into_storage
from verdict.telemetry.sources.codex import (
    codex_diagnostic_path,
    iter_codex_diagnostic_calls,
)

_AMBIENT_BLOCK = re.compile(
    r"\A\s*<(environment_context|in-app-browser-context)\b[^>]*>.*?</\1>\s*",
    flags=re.DOTALL,
)
_REQUEST_HEADING = re.compile(r"\A\s*##\s+My request:\s*", flags=re.IGNORECASE)
_COMMAND_TOOLS = frozenset({"bash", "shell", "exec_command", "run_command"})
_MAX_CONTENT_CHARS = 1_000
_MAX_TURN_CONTENT_BYTES = 65_536
_MAX_FILES = 100_000
_MAX_EVENTS = 250_000
_MAX_PARSED_EVENTS = 100_000
_MAX_STORED_EVENTS = 1_500
_MAX_RECENT_EVENTS = 50
_MAX_LINE_BYTES = 16 * 1024 * 1024
_MAX_LOCAL_FILE_BYTES = 2 * 1024**3
_MAX_LOCAL_VERIFY_BYTES = 2 * 1024**3
_MAX_CODEX_RECORDS = 500_000
_MAX_CODEX_PAYLOAD_BYTES = 128 * 1024**2
_MAX_CLAUDE_FILE_BYTES = 128 * 1024**2
_MAX_CLAUDE_VERIFY_BYTES = 1024**3
_LATEST_SOURCE_BYTES = 64 * 1024
_LATEST_DECODED_BYTES = 512 * 1024 * 1024
_MAX_FULL_RAW_BYTES = 32 * 1024 * 1024
_MAX_FULL_RECORDS = 5_000
_MAX_FULL_PROJECTED_ROWS = 5_000
_MAX_FULL_SANITIZED_BYTES = 64 * 1024 * 1024
_LOCAL_FAILURE_REASONS = frozenset({
    "history_line_too_large", "history_event_limit", "malformed_jsonl",
    "history_file_too_large", "invalid_compressed_history",
    "malformed_record", "history_file_limit", "missing_session_id",
    "invalid_logical_session_id", "invalid_parent_session_id",
    "unsupported_history", "missing_child_agent_id", "recent_sample_limit",
    "local_source_conflict", "local_source_changed", "no_root_turns",
    "local_turn_limit", "local_source_revision_unavailable",
    "invalid_claude_turn_identity",
    "local_source_registry_conflict",
    "local_source_reprojection_required",
})


def _physical_limit(claude: bool) -> int:
    return min(_MAX_CLAUDE_VERIFY_BYTES, _MAX_LOCAL_VERIFY_BYTES) if claude else _MAX_LOCAL_VERIFY_BYTES


def _decoded_limit(claude: bool) -> int:
    return min(_MAX_CLAUDE_FILE_BYTES, _MAX_LOCAL_FILE_BYTES) if claude else _MAX_LOCAL_FILE_BYTES


def _local_failure_reason(exc: OSError | ValueError) -> str:
    """Persist only a known category, never captured source or exception text."""
    if isinstance(exc, OSError):
        return "source_io_error"
    reason = str(exc)
    return reason if reason in _LOCAL_FAILURE_REASONS else "invalid_local_source"


@dataclass
class LocalCaptureSummary:
    files: int = 0
    stored: int = 0
    skipped: int = 0
    deferred: int = 0
    scan_incomplete: bool = False
    event_limited_runs: int = 0
    recent_sample_errors: int = 0
    recent_sample_error_reasons: dict[str, int] = field(default_factory=dict)
    skip_reasons: dict[str, int] = field(default_factory=dict)
    codex_model_calls: ImportSummary | None = None
    codex_model_call_error: str | None = None
    source_partial_files: int = 0
    partial_reasons: dict[str, int] = field(default_factory=dict)

    def add_skip(self, reason: str) -> None:
        self.skipped += 1
        self.skip_reasons[reason] = self.skip_reasons.get(reason, 0) + 1


    def as_dict(self) -> dict[str, object]:
        result: dict[str, object] = {
            "files": self.files,
            "stored": self.stored,
            "skipped": self.skipped,
            "skip_reasons": dict(sorted(self.skip_reasons.items())),
        }
        if self.source_partial_files:
            result["source_complete_files"] = self.stored - self.source_partial_files
            result["source_partial_files"] = self.source_partial_files
            result["partial_reasons"] = dict(sorted(self.partial_reasons.items()))
        if self.scan_incomplete:
            result["deferred"] = self.deferred
            result["scan_incomplete"] = True
        if self.event_limited_runs:
            result["event_limited_runs"] = self.event_limited_runs
        if self.recent_sample_errors:
            result["recent_sample_errors"] = self.recent_sample_errors
            result["recent_sample_error_reasons"] = dict(sorted(self.recent_sample_error_reasons.items()))
        if self.codex_model_calls is not None:
            calls = self.codex_model_calls
            result["codex_model_calls"] = {
                "status": (
                    "complete"
                    if self.codex_model_call_error is None and not calls.skipped
                    else "partial"
                    if calls.stored or calls.skip_reasons.get("prior_usage_retained")
                    else "unavailable"
                ),
                "seen": calls.seen,
                "stored": calls.stored,
                "skipped": calls.skipped,
                "skip_reasons": dict(sorted(calls.skip_reasons.items())),
                "error": self.codex_model_call_error,
            }
        return result


class CaptureCancelled(Exception):
    """A requested stop, carrying progress committed before the stop."""

    def __init__(self, summary: LocalCaptureSummary) -> None:
        super().__init__("capture_cancelled")
        self.summary = summary


@dataclass
class _RawEvent:
    occurred_at: datetime
    event_type: AgentEventType
    status: ExecutionStatus
    provenance: str
    attributes: dict[str, Any]
    has_content: bool = False
    provider_response_id: str = ""
    response_text: str = ""
    legacy_response_text: str = ""


@dataclass
class _EventBudget:
    count: int = 0


@dataclass
class _RawTurn:
    source_id: str
    started_at: datetime
    ended_at: datetime | None = None
    status: ExecutionStatus = ExecutionStatus.UNKNOWN
    request: str = ""
    automatic: bool = False
    response: str = ""
    legacy_request: str = ""
    legacy_response: str = ""
    request_truncated: bool = False
    response_truncated: bool = False
    progress: deque[str] = field(default_factory=lambda: deque(maxlen=12))
    progress_count: int = 0
    token_usage: dict[str, int] = field(default_factory=dict)
    token_usage_basis: str = ""
    usage_invalid: bool = False
    codex_usage_snapshots: list[
        tuple[datetime | None, dict[str, int], dict[str, int]]
    ] = field(default_factory=list)
    codex_latest_boundary: dict[str, int] | None = None
    claude_usage_by_response_id: dict[str, dict[str, int]] = field(default_factory=dict)
    events: list[_RawEvent] = field(default_factory=list)
    event_budget: _EventBudget = field(default_factory=_EventBudget)


@dataclass(frozen=True)
class _ParsedHistory:
    session_id: str
    version: str
    turns: list[_RawTurn]
    parent_session_id: str | None = None
    logical_session_id: str | None = None
    source_prefix_bytes: int = 0
    source_prefix_sha256: str = ""
    source_record_count: int = 0
    source_revision: LocalSourceRevision | None = None
    input_peaks: dict[int, int] = field(default_factory=dict)


@dataclass(frozen=True)
class _BoundedText:
    value: str
    truncated: bool = False
    legacy_value: str = ""


def _mapping(value: object) -> dict[str, object] | None:
    if not isinstance(value, dict):
        return None
    return {key: item for key, item in value.items() if isinstance(key, str)}


def _time(value: object) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed.astimezone(timezone.utc) if parsed.tzinfo is not None else None


def _bounded_utf8(value: str, maximum_bytes: int) -> str:
    encoded = _safe_unicode(value).encode("utf-8")[:maximum_bytes]
    return encoded.decode("utf-8", errors="ignore")


def _clean_text(value: object, *, home: Path | None) -> str:
    if not isinstance(value, str):
        return ""
    cleaned = value
    while match := _AMBIENT_BLOCK.match(cleaned):
        cleaned = cleaned[match.end() :]
    cleaned = _REQUEST_HEADING.sub("", cleaned)
    home_text = str(home or Path.home())
    if home_text and home_text != "/":
        cleaned = cleaned.replace(home_text, "~")
    return _safe_unicode(cleaned.strip())


def _legacy_bounded_text(value: str) -> str:
    """Reproduce the a17 local-history text cutoff for upgrade validation."""
    return _bounded_utf8(value[:_MAX_CONTENT_CHARS], 4_000)


def _bounded_turn_text(value: str, *, source_truncated: bool = False) -> _BoundedText:
    redacted = redact_structure(value) or ""
    encoded = redacted.encode("utf-8")
    return _BoundedText(
        _bounded_utf8(redacted, _MAX_TURN_CONTENT_BYTES),
        source_truncated or len(encoded) > _MAX_TURN_CONTENT_BYTES,
        _legacy_bounded_text(value),
    )


def _safe_text(value: object, *, home: Path | None) -> _BoundedText:
    cleaned = _clean_text(value, home=home)
    return _bounded_turn_text(
        cleaned,
        source_truncated=len(cleaned.encode("utf-8")) > _MAX_TURN_CONTENT_BYTES,
    )


def _message_text(message: dict[str, object], *, home: Path | None) -> _BoundedText:
    content = message.get("content")
    if isinstance(content, str):
        return _safe_text(content, home=home)
    if not isinstance(content, list):
        return _BoundedText("")
    texts = [
        text
        for item in content
        if (block := _mapping(item)) is not None
        and block.get("type") == "text"
        and (text := _clean_text(block.get("text"), home=home))
    ]
    joined = "\n".join(texts)
    bounded = _bounded_turn_text(
        joined,
        source_truncated=len(joined.encode("utf-8")) > _MAX_TURN_CONTENT_BYTES,
    )
    legacy = "\n".join(_legacy_bounded_text(text) for text in texts)[:_MAX_CONTENT_CHARS]
    return _BoundedText(bounded.value, bounded.truncated, legacy)


def _append_turn_text(
    current: str,
    current_legacy: str,
    incoming: _BoundedText,
) -> _BoundedText:
    joined = "\n\n".join(filter(None, (current, incoming.value)))
    encoded = joined.encode("utf-8")
    legacy = "\n\n".join(
        filter(None, (current_legacy, incoming.legacy_value))
    )[:_MAX_CONTENT_CHARS]
    return _BoundedText(
        _bounded_utf8(joined, _MAX_TURN_CONTENT_BYTES),
        incoming.truncated or len(encoded) > _MAX_TURN_CONTENT_BYTES,
        legacy,
    )


_TOKEN_FIELDS = (
    "input_tokens",
    "cached_input_tokens",
    "cache_write_input_tokens",
    "output_tokens",
    "reasoning_output_tokens",
    "total_tokens",
)


def _token_usage(
    value: object,
    *,
    aliases: dict[str, str] | None = None,
) -> tuple[dict[str, int], bool]:
    mapped = _mapping(value)
    if mapped is None:
        return {}, value is not None
    canonical: dict[str, int] = {}
    source_names = aliases or {name: name for name in _TOKEN_FIELDS}
    for source_name, target_name in source_names.items():
        if source_name not in mapped:
            continue
        count = mapped[source_name]
        if (
            isinstance(count, bool)
            or not isinstance(count, int)
            or not 0 <= count <= 2**63 - 1
        ):
            return {}, True
        canonical[target_name] = count
    return canonical, False


def _provider_response_id(value: object) -> str | None:
    if not isinstance(value, str) or not value or "\x00" in value:
        return None
    try:
        return value if len(value.encode("utf-8")) <= 256 else None
    except UnicodeError:
        return None


def _claude_api_error(row: dict[str, object]) -> str | None:
    """Return the provider error for a Claude Code API-error row, if any.

    Claude Code records a failed provider request as an assistant row with
    ``isApiErrorMessage: true``. Its text is a client notice, not model output,
    so classification reads only the structured code and HTTP status.
    """
    if row.get("isApiErrorMessage") is not True:
        return None
    code = row.get("error")
    code = (
        _bounded_utf8(code, 128)
        if isinstance(code, str) and code and "\x00" not in code
        else "api_error"
    )
    status = row.get("apiErrorStatus")
    if isinstance(status, bool) or not isinstance(status, int) or not 100 <= status <= 599:
        return code
    return f"{code} (HTTP {status})"


def _record_codex_usage(
    turn: _RawTurn,
    info: object,
    occurred_at: datetime | None,
) -> None:
    mapped = _mapping(info)
    if mapped is None:
        turn.codex_latest_boundary = None
        if info is not None:
            turn.usage_invalid = True
        return
    last, invalid_last = _token_usage(mapped.get("last_token_usage"))
    total, invalid_total = _token_usage(mapped.get("total_token_usage"))
    boundary_invalid = bool(
        total
        and not invalid_total
        and (
            any(
                name in turn.codex_latest_boundary
                and total[name] < turn.codex_latest_boundary[name]
                for name in total
            )
            if turn.codex_latest_boundary is not None
            else False
        )
    )
    if last and total and not invalid_last and not invalid_total:
        boundary_invalid = boundary_invalid or any(
            name in total and total[name] < count for name, count in last.items()
        )
    if boundary_invalid:
        turn.usage_invalid = True
        turn.codex_latest_boundary = None
    else:
        if total and not invalid_total:
            boundary = dict(turn.codex_latest_boundary or {})
            boundary.update(total)
            turn.codex_latest_boundary = boundary
        else:
            turn.codex_latest_boundary = None
    if invalid_last or invalid_total:
        turn.usage_invalid = True
        return
    if last and total and not boundary_invalid:
        turn.codex_usage_snapshots.append((occurred_at, last, total))


def _finalize_codex_usage(
    turn: _RawTurn,
    *,
    previous_turn_total: dict[str, int] | None,
    has_previous_turn: bool,
) -> dict[str, int] | None:
    safe_boundary = (
        dict(turn.codex_latest_boundary)
        if turn.codex_latest_boundary is not None
        else None
    )
    if turn.usage_invalid or not turn.codex_usage_snapshots:
        return safe_boundary
    if (
        has_previous_turn
        and previous_turn_total is None
        and len(turn.codex_usage_snapshots) < 2
    ):
        return safe_boundary
    _, first_last, first_total = turn.codex_usage_snapshots[0]
    final_total = turn.codex_usage_snapshots[-1][2]
    if any(
        name in first_last
        and name in first_total
        and first_total[name] < first_last[name]
        for name in _TOKEN_FIELDS
    ):
        turn.usage_invalid = True
        return safe_boundary
    previous_total = first_total
    for _, _, total in turn.codex_usage_snapshots[1:]:
        if any(
            name in previous_total and name in total and total[name] < previous_total[name]
            for name in _TOKEN_FIELDS
        ):
            turn.usage_invalid = True
            return safe_boundary
        previous_total = total
    usage: dict[str, int] = {}
    for name in _TOKEN_FIELDS:
        if name not in first_last or name not in first_total or name not in final_total:
            continue
        if has_previous_turn and previous_turn_total is None:
            # The first valid cumulative observation re-establishes a boundary;
            # only subsequent growth can safely be assigned to this turn.
            delta = final_total[name] - first_total[name]
        elif has_previous_turn and name not in (previous_turn_total or {}):
            continue
        elif previous_turn_total is not None and previous_turn_total.get(name) == first_total[name]:
            # Codex can begin a turn by repeating the preceding turn's final
            # cumulative snapshot and ``last_token_usage``. In that shape the
            # last usage belongs to the preceding turn and must not be counted
            # again. When the cumulative value advanced or reset between turns,
            # retain the source-local first-snapshot calculation instead.
            delta = final_total[name] - first_total[name]
        else:
            delta = first_last[name] + final_total[name] - first_total[name]
        if delta < 0 or delta > 2**63 - 1:
            turn.usage_invalid = True
            return safe_boundary
        usage[name] = delta
    if usage:
        turn.token_usage = usage
        turn.token_usage_basis = "codex_turn_delta"
    return safe_boundary


def _codex_model_usage(
    parsed: _ParsedHistory,
) -> list[tuple[float, int, int, int | None]]:
    """Return timestamped per-response usage, excluding repeated snapshots."""
    usage: list[tuple[float, int, int, int | None]] = []
    previous_total: dict[str, int] | None = None
    for turn in parsed.turns:
        for occurred_at, last, total in turn.codex_usage_snapshots:
            if total == previous_total:
                continue
            previous_total = total
            input_tokens = last.get("input_tokens")
            output_tokens = last.get("output_tokens")
            total_tokens = last.get("total_tokens")
            if occurred_at is None or input_tokens is None or output_tokens is None:
                continue
            if total_tokens is not None and total_tokens != input_tokens + output_tokens:
                continue
            cached_input_tokens = last.get("cached_input_tokens")
            if cached_input_tokens is not None and cached_input_tokens > input_tokens:
                cached_input_tokens = None
            usage.append(
                (occurred_at.timestamp(), input_tokens, output_tokens, cached_input_tokens)
            )
    return usage


_CLAUDE_USAGE_FIELDS = {
    "input_tokens": "input_tokens",
    "cache_read_input_tokens": "cached_input_tokens",
    "cache_creation_input_tokens": "cache_write_input_tokens",
    "output_tokens": "output_tokens",
}


_ClaudeFragment = tuple[dict[str, object], dict[str, object]]


def _claude_response_usage(
    turn: _RawTurn, rows: list[_ClaudeFragment], *, trusted_owner: bool,
) -> dict[str, int] | None:
    """Merge complementary fields, or prove ordered output growth to a terminal snapshot."""
    result: dict[str, int] = {}
    snapshots = []
    for _, message in rows:
        usage, invalid = _token_usage(message.get("usage"), aliases=_CLAUDE_USAGE_FIELDS)
        if invalid or any(k != "output_tokens" and k in result and result[k] != v
                          for k, v in usage.items()):
            return None
        snapshots.append(usage)
        result.update(usage)
    if len({u["output_tokens"] for u in snapshots if "output_tokens" in u}) <= 1:
        return result

    request = rows[0][0].get("requestId")
    if not trusted_owner or not isinstance(request, str) or not request.strip():
        return None
    previous_at = turn.started_at
    previous_count = 0
    terminal = None
    for (row, message), usage in zip(rows, snapshots, strict=True):
        at = _time(row.get("timestamp"))
        count = usage.get("output_tokens")
        stop = message.get("stop_reason")
        if (not _usable_claude_fragment(row, message, turn)
                or _repeated(message, "stop_reason")
                or row.get("requestId") != request
                or at is None or at < previous_at
                or usage.keys() != result.keys() or "input_tokens" not in usage
                or count is None or count < previous_count
                or (terminal is not None and (count != previous_count or stop != terminal))):
            return None
        previous_at, previous_count, terminal = at, count, stop
    return result if terminal in CLAUDE_TERMINAL_STOPS else None


def _claude_request_boundary(row: dict[str, object], message: dict[str, object]) -> bool:
    content = message.get("content")
    return (
        row.get("type") == "user"
        and row.get("sourceToolAssistantUUID") is None
        and row.get("toolUseResult") is None
        and not (isinstance(content, list) and any(
            isinstance(item, dict) and item.get("type") == "tool_result" for item in content
        ))
    )


def _replay_identity(row: dict[str, object]) -> bytes | None:
    """Compare typed, unredacted message facts, ignoring mutable display and parent metadata."""
    fields = ("type", "timestamp", "sessionId", "agentId", "isSidechain", "requestId",
              "isMeta", "isApiErrorMessage", "error", "apiErrorStatus", "sourceToolAssistantUUID",
              "origin", "turnOrigin", "promptSource", "message")
    evidence = {key: row[key] for key in fields if key in row}
    pending: list[object] = [evidence]
    while pending:
        item = pending.pop()
        if isinstance(item, _RepeatedKeys):
            return None
        if isinstance(item, dict):
            pending.extend(item.values())
        elif isinstance(item, list):
            pending.extend(item)
    if _repeated(row, "uuid", "toolUseResult", *fields):
        return None
    message = row.get("message")
    if not isinstance(message, dict):
        return None
    evidence["requestBoundary"] = _claude_request_boundary(row, message)
    return hashlib.sha256(json.dumps(evidence, sort_keys=True).encode()).digest()


def _claude_records_once(records: _HistoryRows):
    """Compaction can reparent an old message without creating a new observation."""
    seen = set()
    for row in records:
        uuid = _provider_response_id(row.get("uuid"))
        if (uuid and uuid.strip() and row.get("type") in ("user", "assistant")
                and _time(row.get("timestamp")) is not None
                and isinstance(row.get("sessionId"), str) and row["sessionId"]):
            identity = _replay_identity(row)
            if identity is not None:
                if (uuid, identity) in seen:
                    continue
                seen.add((uuid, identity))
        yield row


def _finalize_claude_usage(turn: _RawTurn) -> None:
    if turn.usage_invalid or not turn.claude_usage_by_response_id:
        return
    usage = {
        name: sum(item[name] for item in turn.claude_usage_by_response_id.values() if name in item)
        for name in _TOKEN_FIELDS
        if name != "total_tokens"
        and any(name in item for item in turn.claude_usage_by_response_id.values())
    }
    if not usage:
        return
    complete_responses = all(
        "input_tokens" in item and "output_tokens" in item
        for item in turn.claude_usage_by_response_id.values()
    )
    if complete_responses and turn.status is not ExecutionStatus.UNKNOWN:
        usage["total_tokens"] = sum(usage.values())
    if any(value > 2**63 - 1 for value in usage.values()):
        turn.usage_invalid = True
        return
    turn.token_usage = usage
    turn.token_usage_basis = "claude_provider_response_sum"


class _RepeatedKeys(dict[str, object]):
    """Keep normal JSON decoding while recording ambiguous member names."""

    def __init__(self, pairs: list[tuple[str, object]]) -> None:
        super().__init__(pairs)
        counts = Counter(name for name, _ in pairs)
        self.repeated = {name for name, count in counts.items() if count > 1}


def _history_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value = dict(pairs)
    return value if len(value) == len(pairs) else _RepeatedKeys(pairs)


def _repeated(value: object, *keys: str) -> bool:
    return isinstance(value, _RepeatedKeys) and not value.repeated.isdisjoint(keys)


class _HistoryRows:
    """Stream complete JSONL records while hashing the physical revision."""

    def __init__(self, path: Path, *, claude: bool = False,
                 check_cancelled: Callable[[], None] | None = None) -> None:
        self.check_cancelled = check_cancelled
        self.path = path
        self.claude = claude
        self.count = 0
        self.row_bytes = 0
        self.row_start = 0
        self.revision: LocalSourceRevision

    def __iter__(self):
        initial = self.path.stat()
        if initial.st_size > _physical_limit(self.claude):
            raise ValueError("history_file_too_large")
        compressed = self.path.name.endswith(".jsonl.zst")
        decoded = 0
        next_check = 0
        prefix = hashlib.sha256()
        partial = False
        with self.path.open("rb") as handle, ExitStack() as stack:
            source = _HashedSource(handle, _physical_limit(self.claude))
            try:
                lines = source
                if compressed:
                    decoder = zstandard.ZstdDecompressor(
                        max_window_size=_MAX_ZSTD_WINDOW_BYTES,
                    ).stream_reader(source, read_across_frames=True, closefd=False)
                    lines = stack.enter_context(io.BufferedReader(decoder))
                while raw := lines.readline(_MAX_LINE_BYTES + 1):
                    if self.check_cancelled is not None and decoded >= next_check:
                        self.check_cancelled()
                        next_check = decoded + 1024 * 1024
                    if len(raw) > _MAX_LINE_BYTES:
                        raise ValueError("history_line_too_large")
                    if decoded + len(raw) > _decoded_limit(self.claude):
                        partial = True
                        break
                    if raw.strip():
                        if self.count >= (_MAX_EVENTS if self.claude else _MAX_CODEX_RECORDS):
                            raise ValueError("history_event_limit")
                        try:
                            row = json.loads(raw, object_pairs_hook=_history_object)
                        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
                            if not compressed and not raw.endswith((b"\n", b"\r")) and not source.read(1):
                                partial = True
                                break
                            raise ValueError("malformed_jsonl") from exc
                        if not isinstance(row, dict):
                            raise ValueError("malformed_record")
                        self.count += 1
                        self.row_start = decoded
                        self.row_bytes = len(raw)
                        yield row
                    decoded += len(raw)
                    if not compressed:
                        prefix.update(raw)
                while source.read(1024 * 1024):
                    pass
                if compressed and not partial:
                    _validate_zstd_frames(handle, initial.st_size)
            except zstandard.ZstdError as exc:
                raise ValueError("invalid_compressed_history") from exc
            if compressed and (source.size != initial.st_size
                               or self.path.stat().st_mtime_ns != initial.st_mtime_ns):
                raise ValueError("local_source_changed")
        if compressed:
            # A decoded boundary is not a seekable physical archive offset.
            decoded = 0 if partial else source.size
            if not partial:
                prefix = source.digest
        self.revision = LocalSourceRevision(
            source.size, source.digest.hexdigest(), decoded, prefix.hexdigest(), partial,
        )


def _records(path: Path, *, claude: bool = False) -> tuple[list[dict[str, object]], LocalSourceRevision]:
    rows = _HistoryRows(path, claude=claude)
    return list(rows), rows.revision


class _HashedSource:
    """Hash and bound physical bytes, including unread tails and frame headers."""

    def __init__(self, handle, limit: int) -> None:
        self.limit = limit
        self.handle = handle
        self.digest = hashlib.sha256()
        self.size = 0

    def read(self, size: int = -1) -> bytes:
        return self._account(self.handle.read(size))

    def readline(self, size: int) -> bytes:
        return self._account(self.handle.readline(size))

    def _account(self, block: bytes) -> bytes:
        if self.size + len(block) > self.limit:
            raise ValueError("history_file_too_large")
        self.digest.update(block)
        self.size += len(block)
        return block


def _validate_zstd_frames(handle, physical_limit: int) -> None:
    """Reject truncated or trailing invalid frames, including after a parsed prefix."""
    handle.seek(0)
    decompressor = zstandard.ZstdDecompressor(max_window_size=_MAX_ZSTD_WINDOW_BYTES)
    decoder = decompressor.decompressobj()
    saw_frame = False
    physical_bytes = 0
    while chunk := handle.read(512):
        physical_bytes += len(chunk)
        if physical_bytes > physical_limit:
            raise ValueError("local_source_changed")
        pending = chunk
        while pending:
            if decoder.eof:
                decoder = decompressor.decompressobj()
            decoder.decompress(pending)
            pending = decoder.unused_data if decoder.eof else b""
            saw_frame |= decoder.eof
    if not saw_frame or not decoder.eof:
        raise ValueError("invalid_compressed_history")


def _latest_source_sample(
    path: Path, revision: LocalSourceRevision, *, home: Path | None,
    capture_content: bool,
) -> dict[str, object]:
    """Inspect a bounded physical suffix without promoting it to recorded evidence."""
    initial = path.stat()
    if initial.st_size != revision.full_bytes:
        raise ValueError("local_source_changed")
    digest = hashlib.sha256()
    tail = b""
    decoded_size = 0
    if path.name.endswith(".jsonl.zst"):
        with path.open("rb") as handle:
            source = _HashedSource(handle, _MAX_LOCAL_VERIFY_BYTES)
            try:
                with zstandard.ZstdDecompressor(
                    max_window_size=_MAX_ZSTD_WINDOW_BYTES,
                ).stream_reader(source, read_across_frames=True, closefd=False) as decoded:
                    while block := decoded.read(1024 * 1024):
                        decoded_size += len(block)
                        if decoded_size > _LATEST_DECODED_BYTES:
                            return {"status": "unavailable_decoded_limit", "records": []}
                        tail = (tail + block)[-_LATEST_SOURCE_BYTES:]
            except zstandard.ZstdError as exc:
                raise ValueError("invalid_compressed_history") from exc
            while source.read(1024 * 1024):
                pass
            digest = source.digest
    else:
        with path.open("rb") as handle:
            while block := handle.read(min(
                1024 * 1024, _MAX_LOCAL_VERIFY_BYTES - decoded_size + 1,
            )):
                if decoded_size + len(block) > _MAX_LOCAL_VERIFY_BYTES:
                    raise ValueError("history_file_too_large")
                digest.update(block)
                decoded_size += len(block)
                tail = (tail + block)[-_LATEST_SOURCE_BYTES:]
    current = path.stat()
    if (current.st_size != initial.st_size or current.st_mtime_ns != initial.st_mtime_ns
            or digest.hexdigest() != revision.full_sha256):
        raise ValueError("local_source_changed")
    if decoded_size > len(tail):
        tail = tail.partition(b"\n")[2]
    rows = []
    lines = tail.splitlines()[-50:]
    for index, raw in enumerate(lines):
        if not raw.strip():
            continue
        try:
            row = _mapping(json.loads(raw))
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
            if index == len(lines) - 1 and not tail.endswith((b"\n", b"\r")):
                break
            return {"status": "unavailable_malformed_record", "records": []}
        if row is None:
            if index == len(lines) - 1 and not tail.endswith((b"\n", b"\r")):
                break
            return {"status": "unavailable_malformed_record", "records": []}
        payload = _mapping(row.get("payload")) or {}
        message = _mapping(row.get("message")) or {}
        item = _mapping(payload.get("item")) or {}
        preview = ""
        if capture_content:
            candidates = (
                payload.get("message"), payload.get("output"), payload.get("arguments"),
                item.get("output"), item.get("arguments"), message.get("content"),
            )
            preview = next((text.value for value in candidates
                            if (text := _safe_text(value, home=home)).value), "")
            if not preview and message:
                preview = _message_text(message, home=home).value
            if not preview and item:
                preview = _message_text(item, home=home).value
        outer = row.get("type")
        kind = str(payload.get("type") or outer or "unknown") if capture_content else (
            outer if isinstance(outer, str) and outer in {
                "event_msg", "response_item", "turn_context", "session_meta",
                "user", "assistant",
            } else "unknown"
        )
        occurred_at = _time(row.get("timestamp"))
        rows.append({
            "at": occurred_at.isoformat() if occurred_at is not None else "",
            "kind": _bounded_utf8(redact_structure(kind) or "unknown", 80),
            "preview": _bounded_utf8(preview, 512),
        })
    return {"status": "sampled" if rows else "unavailable_no_records", "records": rows}


def iter_local_history_paths(root: Path, source_kind: str):
    if not root.is_dir() or root.is_symlink():
        return
    count = 0
    patterns = ("*.jsonl", "*.jsonl.zst") if source_kind == "codex" else ("*.jsonl",)
    for pattern in patterns:
        for path in root.rglob(pattern):
            if path.is_symlink() or not path.is_file():
                continue
            if pattern.endswith(".zst"):
                plain = path.with_suffix("")
                if plain.is_file() and not plain.is_symlink():
                    continue
            count += 1
            if count > _MAX_FILES:
                raise ValueError("history_file_limit")
            yield path


def _source_locator_hash(path: Path) -> str:
    """The active JSONL and its later archive identify one source session."""
    resolved = path.resolve()
    identity = resolved.with_suffix("") if path.name.endswith(".jsonl.zst") else resolved
    return hashlib.sha256(str(identity).encode()).hexdigest()


def _content_attributes(
    metadata: dict[str, Any],
    content: dict[str, Any],
    *,
    capture_content: bool,
    home: Path | None,
    omission_reason: str = "content_capture_disabled",
) -> tuple[dict[str, Any], PrivacyClassification, str | None]:
    if not content:
        return metadata, PrivacyClassification.METADATA, None
    if capture_content:
        return (
            metadata | {key: _safe_content(value, home=home) for key, value in content.items()},
            PrivacyClassification.REDACTED,
            None,
        )
    return metadata, PrivacyClassification.OMITTED, omission_reason


def _safe_content(value: object, *, home: Path | None) -> object:
    """Normalize local paths in every nested captured-content string."""
    if isinstance(value, str):
        home_text = str(home or Path.home())
        return value.replace(home_text, "~") if home_text and home_text != "/" else value
    if isinstance(value, list):
        return [_safe_content(item, home=home) for item in value]
    if isinstance(value, dict):
        return {
            key: _safe_content(item, home=home)
            for key, item in value.items()
            if isinstance(key, str)
        }
    return value


def _tool_name(payload: dict[str, object]) -> str:
    value = payload.get("name") or payload.get("tool_name")
    return _bounded_utf8(value, 256) if isinstance(value, str) and value else "unknown"


def _bounded_redacted_content(value: object) -> str:
    try:
        sanitized = redact_structure(value)
        text = (
            sanitized
            if isinstance(sanitized, str)
            else json.dumps(sanitized, ensure_ascii=False, separators=(",", ":"))
        )
        return text[:_MAX_CONTENT_CHARS]
    except Exception:
        return "<REDACTED>"


def _command_from_arguments(value: object) -> str:
    if isinstance(value, dict):
        command = value.get("cmd") or value.get("command")
        return _bounded_redacted_content(command) if isinstance(command, str) else ""
    if not isinstance(value, str):
        return ""
    try:
        decoded = json.loads(value)
    except (json.JSONDecodeError, RecursionError):
        return _bounded_redacted_content(value)
    return _command_from_arguments(decoded)


def _result_details(value: object, *, capture_content: bool) -> tuple[int | None, bool | None, str]:
    decoded = value
    if isinstance(value, str):
        try:
            decoded = json.loads(value)
        except (json.JSONDecodeError, RecursionError):
            return None, None, _bounded_redacted_content(value) if capture_content else ""
    if not isinstance(decoded, dict):
        return None, None, _bounded_redacted_content(decoded) if capture_content else ""
    exit_code = bounded_exit_code(decoded.get("exit_code"))
    is_error = decoded.get("is_error")
    if not isinstance(is_error, bool):
        is_error = exit_code != 0 if exit_code is not None else None
    output = decoded.get("output") or decoded.get("result") or decoded.get("stdout") or ""
    return exit_code, is_error, _bounded_redacted_content(output) if capture_content else ""


def _event(
    turn: _RawTurn,
    occurred_at: datetime | None,
    event_type: AgentEventType,
    provenance: str,
    attributes: dict[str, Any],
    *,
    status: ExecutionStatus = ExecutionStatus.UNKNOWN,
    has_content: bool = False,
    provider_response_id: str = "",
    response_text: str = "",
    legacy_response_text: str = "",
) -> None:
    if turn.event_budget.count >= _MAX_PARSED_EVENTS:
        raise ValueError("history_event_limit")
    turn.event_budget.count += 1
    if occurred_at is None:
        turn.events.append(
            _RawEvent(
                turn.started_at,
                AgentEventType.CONTEXT,
                ExecutionStatus.UNKNOWN,
                "verdict:missing_event_timestamp",
                {
                    "name": "source_event_omitted",
                    "source": event_type.value,
                    "available": False,
                },
            )
        )
        return
    turn.events.append(
        _RawEvent(
            occurred_at, event_type, status, provenance, attributes, has_content,
            provider_response_id, response_text, legacy_response_text,
        )
    )


def _codex_call_id(payload: dict[str, object]) -> str:
    key = payload.get("call_id")
    if key is None and payload.get("type") in ("function_call", "custom_tool_call"):
        key = payload.get("id")
    if (not isinstance(key, str) or _bounded_utf8(key, 256) != key
            or _repeated(payload, "call_id", "id", "name", "namespace")):
        return ""
    return key


def _codex_completion(
    payload: dict[str, object], at: datetime | None,
) -> tuple[str, Completion] | None:
    item = payload.get("item")
    if not isinstance(item, dict) or at is None:
        return None
    key = item.get("id")
    if (not isinstance(key, str) or not key or _bounded_utf8(key, 256) != key
            or _repeated(payload, "turn_id", "item", "type")
            or _repeated(item, "id", "type", "status", "result", "server", "tool", "exit_code")
            or _repeated(item.get("result"), "isError")):
        return None
    value = completion(item, at)
    return (key, value) if value else None


def _finish_codex_tools(
    turn: _RawTurn, completions: dict[str, Completion | None], *, closed: bool,
) -> None:
    """Join only unique IDs within this turn. A wrapper never inherits a child outcome."""
    calls: dict[str, _RawEvent] = {}
    results: dict[str, _RawEvent] = {}
    ambiguous = set()
    for event in turn.events:
        if event.event_type not in (AgentEventType.TOOL_CALL, AgentEventType.TOOL_RESULT):
            continue
        key = event.attributes["call_id"]
        index = calls if event.event_type is AgentEventType.TOOL_CALL else results
        if not key or key in index:
            ambiguous.add(key)
        index[key] = event

    for key in (calls.keys() & results.keys()) - ambiguous:
        server = calls[key].attributes.get("mcp_server")
        if server:
            results[key].attributes["mcp_server"] = server

    # A completion can arrive before or after the response, even after the
    # turn ends. Append independent operations only once its positions are fixed.
    for key, item in completions.items():
        if key in ambiguous or not item:
            continue
        call = calls.get(key)
        result = results.get(key)
        if item.server:
            identity = {"tool_name": item.tool, "mcp_server": item.server, "call_id": key}
            if call:
                if (call.attributes["tool_name"] != item.tool
                        or call.attributes.get("mcp_server", item.server) != item.server):
                    continue
                call.attributes.update(tool_origin="mcp", mcp_server=item.server)
            elif closed:
                _event(turn, item.at, AgentEventType.TOOL_CALL, "codex:item_completed",
                       {**identity, "tool_origin": "mcp"})
        elif call:
            name = call.attributes["tool_name"]
            if "mcp_server" in call.attributes or name not in _COMMAND_TOOLS | {"write_stdin"}:
                continue
            identity = {"tool_name": name, "call_id": key, "exit_code": item.code}
        else:
            if closed and not result and item.status is ExecutionStatus.FAILED:
                _event(turn, item.at, AgentEventType.COMMAND, "codex:item_completed",
                       {"exit_code": item.code}, status=item.status)
            continue

        if result:
            result.attributes.update(identity, is_error=item.error)
            result.status = item.status
        elif closed:
            _event(turn, item.at, AgentEventType.TOOL_RESULT, "codex:item_completed",
                   {**identity, "is_error": item.error}, status=item.status)


def _parse_codex(
    path: Path, *, home: Path | None, capture_content: bool = True,
    check_cancelled: Callable[[], None] | None = None,
) -> _ParsedHistory:
    records = _HistoryRows(path, check_cancelled=check_cancelled)
    payload_bytes = 0

    def account(size: int) -> None:
        nonlocal payload_bytes
        payload_bytes += size
        if payload_bytes > _MAX_CODEX_PAYLOAD_BYTES:
            raise ValueError("history_event_limit")

    session_id = ""
    parent_session_id: str | None = None
    logical_session_id: str | None = None
    version = ""
    active: _RawTurn | None = None
    turns: list[_RawTurn] = []
    event_budget = _EventBudget()
    calls: dict[str, tuple[str, str | None]] = {}
    outcomes: dict[str, dict[str, Completion | None]] = {}
    for row in records:
        payload = row.get("payload")
        if not isinstance(payload, dict):
            continue
        outer = row.get("type")
        occurred_at = _time(row.get("timestamp"))
        # Charge source rows for unbounded identifiers, model and arguments.
        # For clipped text and results charge only the extracted bytes.
        if (
            outer in ("session_meta", "turn_context")
            or payload.get("type") in ("task_started", "function_call", "custom_tool_call")
        ):
            account(records.row_bytes)
        if outer == "session_meta" and not session_id:
            # Current Codex histories use ``id`` for the physical run and may
            # reuse ``session_id`` across its root and child histories.
            raw_id = payload.get("id") or payload.get("session_id")
            if not isinstance(raw_id, str) or not raw_id:
                raise ValueError("missing_session_id")
            session_id = raw_id
            raw_logical_id = payload.get("session_id")
            if raw_logical_id is not None:
                if not isinstance(raw_logical_id, str) or not raw_logical_id:
                    raise ValueError("invalid_logical_session_id")
                logical_session_id = raw_logical_id
            parent_id = payload.get("parent_thread_id") or payload.get("forked_from_id")
            if parent_id is not None:
                if not isinstance(parent_id, str) or not parent_id:
                    raise ValueError("invalid_parent_session_id")
                if parent_id == session_id:
                    raise ValueError("run cannot be its own parent")
                parent_session_id = parent_id
            version = _bounded_utf8(str(payload.get("cli_version") or ""), 256)
            continue
        if not session_id:
            continue
        inner = payload.get("type")
        if inner is not None and not isinstance(inner, str):
            raise ValueError("malformed_record")
        if outer == "event_msg" and inner == "task_started":
            if active is not None:
                turns.append(active)
            turn_id = payload.get("turn_id")
            if not isinstance(turn_id, str) or not turn_id or occurred_at is None:
                active = None
                continue
            active = _RawTurn(turn_id, occurred_at, event_budget=event_budget)
            calls = {}
            outcomes[turn_id] = {}
        elif (outer == "event_msg" and inner == "item_completed"
              and (fact := _codex_completion(payload, occurred_at)) is not None):
            owner = payload.get("turn_id", active.source_id if active else None)
            if not isinstance(owner, str) or owner not in outcomes:
                continue
            key, value = fact
            completions = outcomes[owner]
            if key not in completions:
                account(len(key.encode()) + len(value.server or "") + len(value.tool or ""))
                completions[key] = value
            elif completions[key] != value:
                completions[key] = None
        elif active is None:
            continue
        elif outer == "turn_context" and isinstance(payload.get("model"), str):
            _event(
                active,
                occurred_at,
                AgentEventType.CONTEXT,
                "codex:turn_context",
                {"name": "model_configuration", "source": payload["model"], "available": True},
            )
            _event(
                active,
                occurred_at,
                AgentEventType.CONTEXT,
                "codex:model_call_boundary",
                {
                    "name": "model_call_boundaries",
                    "source": "not_exposed_by_codex_history",
                    "available": False,
                },
            )
        elif outer == "response_item" and inner in {"custom_tool_call", "function_call"}:
            name = _tool_name(payload)
            call_id = _codex_call_id(payload)
            arguments = (payload.get("arguments") or payload.get("input")) if capture_content else None
            command = _command_from_arguments(arguments) if capture_content else ""
            account(len(command.encode()))
            server = server_from_namespace(payload.get("namespace"))
            if _repeated(payload, "namespace"):
                server = None
            if call_id:
                # Repeated calls can agree on the tool kind even when they
                # cannot be paired with a unique completion.
                if calls.setdefault(call_id, (name, server)) != (name, server):
                    calls[call_id] = ("unknown", None)
            attrs = {"tool_name": name, "call_id": call_id, "arguments": arguments}
            if server:
                attrs.update(tool_origin="mcp", mcp_server=server)
            _event(
                active,
                occurred_at,
                AgentEventType.TOOL_CALL,
                "codex:response_item",
                attrs,
                has_content=True,
            )
            if not server and name.lower() in _COMMAND_TOOLS:
                _event(
                    active,
                    occurred_at,
                    AgentEventType.COMMAND,
                    "codex:response_item",
                    {"command": command},
                    has_content=True,
                )
        elif outer == "response_item" and inner in {
            "custom_tool_call_output",
            "function_call_output",
        }:
            call_id = _codex_call_id(payload)
            name, server = calls.get(call_id, ("unknown", None))
            raw_output = payload.get("output")
            exit_code, is_error, output = _result_details(raw_output, capture_content=capture_content)
            account(len(output.encode()))
            # The existing command echo carries only its legacy JSON facts.
            # Report a newly decoded terminal outcome on the tool result once.
            command_code = exit_code
            command_error = is_error
            if is_error is None and not server and not _repeated(payload, "output"):
                exit_code, is_error = terminal_header(name, raw_output)
            status = (
                ExecutionStatus.FAILED
                if is_error is True
                else ExecutionStatus.COMPLETED
                if is_error is False
                else ExecutionStatus.UNKNOWN
            )
            _event(
                active,
                occurred_at,
                AgentEventType.TOOL_RESULT,
                "codex:response_item",
                {"tool_name": name, "call_id": call_id, "is_error": is_error, "result": output,
                 **({"exit_code": exit_code} if exit_code is not None else {})},
                status=status,
                has_content=True,
            )
            if not server and name.lower() in _COMMAND_TOOLS:
                _event(
                    active,
                    occurred_at,
                    AgentEventType.COMMAND,
                    "codex:response_item_output",
                    {"exit_code": command_code, "stdout": output},
                    status=status if command_error is not None else ExecutionStatus.UNKNOWN,
                    has_content=True,
                )
        elif (capture_content and outer == "response_item" and inner == "message"
              and payload.get("role") == "assistant"
              and payload.get("phase") == "commentary"
              and occurred_at is not None):
            content = payload.get("content")
            if isinstance(content, list):
                parts = [part for item in content
                         if (block := _mapping(item)) is not None
                         and block.get("type") == "output_text"
                         and isinstance(part := block.get("text"), str)]
                if parts:
                    safe = _safe_text("\n".join(parts[:8]), home=home).value
                    note = _bounded_utf8(" ".join(safe.split()), 256)
                    if note:
                        line = f"{occurred_at.isoformat()} · {note}"
                        account(len(line.encode()))
                        active.progress.append(line)
                        active.progress_count += 1
        elif capture_content and outer == "event_msg" and inner in {"user_message", "item_completed"}:
            if inner == "user_message":
                text = _safe_text(payload.get("message"), home=home)
            else:
                item = _mapping(payload.get("item"))
                if (item is None or item.get("type") != "UserMessage"
                        or not isinstance(item.get("content"), list)):
                    continue
                text = _message_text(item, home=home)
            if text.value:
                account(len(text.value.encode()) + len(text.legacy_value.encode()))
                appended = _append_turn_text(
                    active.request, active.legacy_request, text
                )
                active.request = appended.value
                active.legacy_request = appended.legacy_value
                active.request_truncated = active.request_truncated or appended.truncated
        elif (
            capture_content and outer == "event_msg"
            and inner == "agent_message"
            and payload.get("phase") == "final_answer"
        ):
            response = _safe_text(payload.get("message"), home=home)
            account(len(response.value.encode()) + len(response.legacy_value.encode()))
            active.response = response.value
            active.legacy_response = response.legacy_value
            active.response_truncated = response.truncated
        elif outer == "event_msg" and inner == "token_count":
            _record_codex_usage(active, payload.get("info"), occurred_at)
        elif outer == "event_msg" and inner == "turn_aborted":
            active.status = ExecutionStatus.CANCELLED
            active.ended_at = occurred_at
            turns.append(active)
            active = None
        elif outer == "event_msg" and inner == "task_complete":
            if payload.get("turn_id") != active.source_id:
                continue
            if capture_content:
                response = _safe_text(payload.get("last_agent_message"), home=home)
                if response.value:
                    account(len(response.value.encode()) + len(response.legacy_value.encode()))
                    active.response = response.value
                    active.legacy_response = response.legacy_value
                    active.response_truncated = response.truncated
            active.status = ExecutionStatus.COMPLETED
            active.ended_at = _time(payload.get("completed_at")) or occurred_at
            turns.append(active)
            active = None
    if active is not None:
        turns.append(active)
    if not session_id:
        raise ValueError("unsupported_history")
    revision = records.revision
    previous_turn_total: dict[str, int] | None = None
    for turn_index, turn in enumerate(turns):
        _finish_codex_tools(turn, outcomes.pop(turn.source_id, {}), closed=turn is not active)
        previous_turn_total = _finalize_codex_usage(
            turn,
            previous_turn_total=previous_turn_total,
            has_previous_turn=turn_index > 0,
        )
    return _ParsedHistory(
        session_id, version, turns, parent_session_id, logical_session_id,
        revision.complete_prefix_bytes, revision.complete_prefix_sha256,
        records.count, revision,
    )


def _ambiguous_claude_request(row: dict[str, object], message: dict[str, object]) -> bool:
    content = message.get("content")
    return (
        _repeated(row, "sourceToolAssistantUUID", "toolUseResult", "origin", "turnOrigin",
                  "promptSource", "timestamp", "parentUuid")
        or _repeated(message, "content", "role")
        or _repeated(row.get("origin"), "kind")
        or _repeated(row.get("turnOrigin"), "kind")
        or (isinstance(content, list) and any(_repeated(b, "type") for b in content))
        or message.get("role", "user") != "user"
    )


def _usable_claude_fragment(
    row: dict[str, object], message: dict[str, object], turn: _RawTurn,
) -> bool:
    at = _time(row.get("timestamp"))
    model = message.get("model")
    return (
        at is not None and at >= turn.started_at
        and isinstance(message.get("content"), list)
        and message.get("role", "assistant") == "assistant"
        and isinstance(model, str) and bool(model.strip()) and not model.lstrip().startswith("<")
        and row.get("isApiErrorMessage", False) is False
        and not _repeated(row, "requestId", "timestamp", "isApiErrorMessage")
        and not _repeated(message, "usage", "model", "role", "content")
        and not _repeated(message.get("usage"), "input_tokens", "cache_read_input_tokens",
                          "cache_creation_input_tokens", "output_tokens")
    )


def _claude_session_matches(
    row: dict[str, object], session_id: str, parent_session_id: str | None,
) -> bool:
    """Intermediate rows can omit identity but cannot contradict their linked session."""
    session = parent_session_id or session_id
    agent = session_id if parent_session_id else None
    return (
        not _repeated(row, "sessionId", "agentId", "isSidechain")
        and row.get("sessionId", session) == session
        and row.get("agentId", agent) == agent
        and row.get("isSidechain", bool(parent_session_id)) is bool(parent_session_id)
    )


def _claude_row_owner(
    row: dict[str, object], owners: dict[str, int | None], current: int,
) -> int | None:
    """Follow explicit references through progress and tool rows in file order."""
    links = ("parentUuid", "sourceToolAssistantUUID")
    if _repeated(row, *links):
        return None
    parents = {
        owners.get(value) if isinstance(value, str) else None
        for key in links if (value := row.get(key)) is not None
    }
    return next(iter(parents), current) if len(parents) <= 1 else None


def _claude_exclusions(
    records: list[dict[str, object]], turns: list[_RawTurn], starts: dict[int, int],
    *, session_id: str, parent_session_id: str | None,
) -> tuple[set[int], set[tuple[int, str | None]]]:
    """Check attribution even for rows that produce no events."""
    excluded: set[int] = set()
    incomplete: set[tuple[int, str | None]] = set()
    owners: dict[str, int | None] = {}
    responses: dict[str, tuple[int, str]] = {}
    requests: dict[str, str] = {}
    index = -1
    for position, row in enumerate(records):
        index = starts.get(position, index)
        kind = row.get("type")
        if _repeated(row, "type", "isMeta", "uuid"):
            return set(range(len(turns))), set()
        # A new request is a root even when its parent is the previous answer.
        owner = index if position in starts else _claude_row_owner(row, owners, index)
        if not _claude_session_matches(row, session_id, parent_session_id):
            owner = None
        uuid = row.get("uuid")
        if isinstance(uuid, str) and uuid and owners.setdefault(uuid, owner) != owner:
            return set(range(len(turns))), set()
        if kind in ("user", "assistant") and row.get("isMeta") is not True:
            if owner is None:
                return set(range(len(turns))), set()
            if owner != index:
                excluded.update((owner, index))
            message = row.get("message")
            if (not isinstance(message, dict)
                    or _repeated(row, "message") or _repeated(message, "id")
                    or (parent_session_id is not None and "agentId" not in row)
                    or row.get("isMeta", False) is not False):
                return set(range(len(turns))), set()
            if kind == "user" and _ambiguous_claude_request(row, message):
                return set(range(len(turns))), set()
            if kind == "assistant":
                response = _provider_response_id(message.get("id"))
                model = message.get("model")
                if index < 0 or not _usable_claude_fragment(row, message, turns[index]):
                    incomplete.add((index, response))
                if response is None or not response.strip():
                    excluded.add(index)
                else:
                    response_owner, original_model = responses.setdefault(
                        response, (index, model if isinstance(model, str) else ""),
                    )
                    if response_owner != index or original_model != model:
                        excluded.update((response_owner, index))
                    request = row.get("requestId")
                    if request is not None and (
                        not isinstance(request, str) or not request.strip()
                        or requests.setdefault(response, request) != request
                    ):
                        excluded.add(index)

    return excluded, incomplete


def _claude_input_peaks(turns: list[_RawTurn], excluded: set[int]) -> dict[int, int]:
    fields = {"input_tokens", "cached_input_tokens", "cache_write_input_tokens"}
    peaks = {}
    for sequence, turn in enumerate(turns[:AGENT_RUN_READ_MAX_TURNS]):
        calls = turn.claude_usage_by_response_id
        if sequence in excluded or turn.usage_invalid or not calls:
            continue
        if all(usage.keys() >= fields for usage in calls.values()):
            peaks[sequence] = max(sum(usage[field] for field in fields) for usage in calls.values())
    return peaks


def _parse_claude(path: Path, *, home: Path | None) -> _ParsedHistory:
    reader = _HistoryRows(path, claude=True)
    records = []
    offsets = []
    for record in _claude_records_once(reader):
        offsets.append(reader.row_start)
        records.append(record)
    revision = reader.revision
    source_count = reader.count
    if len(records) != source_count:
        revision = _ReplayRevision(**_revision_fields(revision), boundaries=[])
    fragments: dict[tuple[int, str], list[_ClaudeFragment]] = {}
    session_id = ""
    parent_session_id: str | None = None
    version = ""
    active: _RawTurn | None = None
    turns: list[_RawTurn] = []
    event_budget = _EventBudget()
    model_events: dict[str, _RawEvent] = {}
    tool_names: dict[str, str] = {}
    seen_tool_calls: set[str] = set()
    starts: dict[int, int] = {}
    for position, row in enumerate(records):
        if isinstance(revision, _ReplayRevision):
            revision.boundaries.append((
                offsets[position], len(turns) + int(active is not None), event_budget.count,
            ))
        if row.get("isMeta") is True or row.get("type") not in ("user", "assistant"):
            continue
        message = row.get("message")
        occurred_at = _time(row.get("timestamp"))
        if not isinstance(message, dict):
            continue
        if not session_id and isinstance(row.get("sessionId"), str):
            root_session_id = str(row["sessionId"])
            if row.get("isSidechain") is True:
                agent_id = row.get("agentId")
                if not isinstance(agent_id, str) or not agent_id:
                    raise ValueError("missing_child_agent_id")
                session_id = agent_id
                parent_session_id = root_session_id
            else:
                session_id = root_session_id
            version = _bounded_utf8(str(row.get("version") or ""), 256)
        origin = _mapping(row.get("origin"))
        origin_kind = origin.get("kind") if origin is not None else None
        turn_origin = row.get("turnOrigin")
        turn_origin_kind = (_mapping(turn_origin) or {}).get("kind")
        if _claude_request_boundary(row, message):
            if active is not None:
                turns.append(active)
            source_id = row.get("uuid")
            if not isinstance(source_id, str) or occurred_at is None:
                raise ValueError("invalid_claude_turn_identity")
            is_human = (
                (not isinstance(origin_kind, str) or origin_kind == "human")
                and row.get("promptSource") != "system"
                and turn_origin not in ("task_notification", "task-notification")
                and (not isinstance(turn_origin_kind, str)
                     or turn_origin_kind == "human")
            )
            prompt = _message_text(message, home=home) if is_human else None
            starts[position] = len(turns)
            active = _RawTurn(
                source_id,
                occurred_at,
                request=prompt.value if prompt else None,
                automatic=not is_human,
                legacy_request=prompt.legacy_value if prompt else None,
                request_truncated=prompt.truncated if prompt else False,
                event_budget=event_budget,
            )
            model_events = {}
            tool_names = {}
            seen_tool_calls = set()
            continue
        if active is None:
            continue
        content = message.get("content")
        if row.get("type") == "user" and isinstance(content, list):
            for item in content:
                block = _mapping(item)
                if block is None or block.get("type") != "tool_result":
                    continue
                call_id = _bounded_utf8(str(block.get("tool_use_id") or ""), 256)
                name = tool_names.get(call_id, "unknown")
                is_error = (
                    block.get("is_error") if isinstance(block.get("is_error"), bool) else None
                )
                status = (
                    ExecutionStatus.FAILED
                    if is_error is True
                    else ExecutionStatus.COMPLETED
                    if is_error is False
                    else ExecutionStatus.UNKNOWN
                )
                result = block.get("content")
                _event(
                    active,
                    occurred_at,
                    AgentEventType.TOOL_RESULT,
                    "claude:tool_result",
                    {"tool_name": name, "call_id": call_id, "is_error": is_error, "result": result},
                    status=status,
                    has_content=True,
                )
            continue
        if row.get("type") != "assistant" or not isinstance(content, list):
            continue
        message_id = _provider_response_id(message.get("id"))
        model = message.get("model")
        response_text = _message_text(message, home=home)
        model_event = model_events.get(message_id) if message_id is not None else None
        if message_id is not None:
            fragments.setdefault((len(turns), message_id), []).append((row, message))
        if message_id is not None and model_event is None:
            api_error = _claude_api_error(row)
            _event(
                active,
                occurred_at,
                AgentEventType.MODEL_CALL,
                "claude:assistant_message",
                {
                    "provider": "anthropic",
                    "request_model": model or "unknown",
                    "response_model": model or "unknown",
                    "operation": "chat",
                    "finish_reason": message.get("stop_reason") or "",
                    "input_tokens": None,
                    "output_tokens": None,
                    **({"error": api_error} if api_error is not None else {}),
                },
                status=(
                    ExecutionStatus.FAILED if api_error is not None
                    else ExecutionStatus.COMPLETED
                ),
                provider_response_id=message_id,
                response_text=response_text.value,
                legacy_response_text=response_text.legacy_value,
            )
            if occurred_at is not None:
                model_events[message_id] = active.events[-1]
        elif model_event is not None:
            # A later row for the same message can carry the provider error;
            # the call failed even though earlier rows streamed content.
            api_error = _claude_api_error(row)
            if api_error is not None and not model_event.attributes.get("error"):
                model_event.status = ExecutionStatus.FAILED
                model_event.attributes["error"] = api_error
            if response_text.value and not model_event.response_text:
                model_event.response_text = response_text.value
                model_event.legacy_response_text = response_text.legacy_value
        for item in content:
            block = _mapping(item)
            if block is None:
                continue
            if block.get("type") == "tool_use":
                call_id = _bounded_utf8(str(block.get("id") or ""), 256)
                if call_id and call_id in seen_tool_calls:
                    continue
                if call_id:
                    seen_tool_calls.add(call_id)
                name = _tool_name(block)
                tool_names[call_id] = name
                arguments = block.get("input")
                command = _command_from_arguments(arguments)
                _event(
                    active,
                    occurred_at,
                    AgentEventType.TOOL_CALL,
                    "claude:tool_use",
                    {"tool_name": name, "call_id": call_id, "arguments": arguments},
                    has_content=True,
                )
                if name.lower() in _COMMAND_TOOLS:
                    _event(
                        active,
                        occurred_at,
                        AgentEventType.COMMAND,
                        "claude:tool_use",
                        {"command": command},
                        has_content=True,
                    )
        if message.get("stop_reason") == "end_turn":
            if response_text.value:
                active.response = response_text.value
                active.legacy_response = response_text.legacy_value
                active.response_truncated = response_text.truncated
            active.status = ExecutionStatus.COMPLETED
            if active.ended_at is None:
                active.ended_at = occurred_at
    if active is not None:
        turns.append(active)
    if not session_id:
        raise ValueError("unsupported_history")
    excluded, incomplete = _claude_exclusions(
        records, turns, starts, session_id=session_id, parent_session_id=parent_session_id,
    )
    for (index, response), rows in fragments.items():
        turn = turns[index]
        usage = _claude_response_usage(
            turn, rows, trusted_owner=index not in excluded and (index, response) not in incomplete,
        )
        if usage is None:
            turn.usage_invalid = True
        else:
            turn.claude_usage_by_response_id[response] = usage
    for index, turn in enumerate(turns):
        for event in turn.events:
            if not event.provider_response_id:
                continue
            usage = turn.claude_usage_by_response_id.get(event.provider_response_id)
            if usage is not None:
                for name in ("input_tokens", "output_tokens"):
                    event.attributes[name] = usage.get(name)
                last = fragments[index, event.provider_response_id][-1][1]
                if not event.attributes["finish_reason"] and isinstance(last.get("stop_reason"), str):
                    event.attributes["finish_reason"] = last["stop_reason"]
        _finalize_claude_usage(turn)
    excluded.update(index for index, _ in incomplete)
    if revision.partial_final_line:
        excluded.add(len(turns) - 1)
    return _ParsedHistory(
        session_id, version, turns, parent_session_id, parent_session_id or session_id,
        revision.complete_prefix_bytes, revision.complete_prefix_sha256,
        source_count, revision, input_peaks=_claude_input_peaks(turns, excluded),
    )


def _redacted_turn_text(value: str, *, truncated: bool) -> _BoundedText:
    if not value:
        return _BoundedText("")
    encoded = value.encode("utf-8")
    return _BoundedText(
        _bounded_utf8(value, _MAX_TURN_CONTENT_BYTES),
        truncated or len(encoded) > _MAX_TURN_CONTENT_BYTES,
    )


def _turn_source_identity(bundle: AgentRunBundle, raw: _RawTurn) -> str:
    """Scope child-local turn IDs without changing published root identities."""
    return (
        f"{bundle.run.run_id}:{raw.source_id}"
        if bundle.run.parent_run_id is not None
        else raw.source_id
    )


def _local_event(
    raw_event: _RawEvent,
    *,
    source_kind: str,
    source_scope: str,
    source_turn_id: str,
    turn_id: str,
    event_sequence: int,
    capture_content: bool,
    home: Path | None,
    content_omission_reason: str,
    link_trace: bool = True,
) -> AgentEvent:
    metadata = dict(raw_event.attributes)
    content: dict[str, Any] = {}
    if raw_event.has_content:
        for key in ("arguments", "result", "command", "stdout", "stderr", "output", "text"):
            if key in metadata:
                content[key] = metadata.pop(key)
    attributes, privacy, omission = _content_attributes(
        metadata, content, capture_content=capture_content, home=home,
        omission_reason=content_omission_reason,
    )
    attributes = {key: redact_structure(value) for key, value in attributes.items()}
    event_id = stable_evidence_id(
        "event", source_kind, source_scope,
        f"{source_turn_id}:{event_sequence}:{raw_event.provenance}",
    )
    trace_id = (
        stable_evidence_id("trace", source_kind, source_scope, event_id)
        if link_trace and raw_event.event_type is AgentEventType.MODEL_CALL
        and raw_event.provider_response_id else None
    )
    try:
        return AgentEvent(
            event_id=event_id, turn_id=turn_id, sequence=event_sequence,
            occurred_at=raw_event.occurred_at, event_type=raw_event.event_type,
            status=raw_event.status, provenance=raw_event.provenance,
            attributes=attributes, privacy_classification=privacy,
            omission_reason=omission, trace_id=trace_id,
        )
    except ValueError:
        if not capture_content or not raw_event.has_content:
            raise
        return AgentEvent(
            event_id=event_id, turn_id=turn_id, sequence=event_sequence,
            occurred_at=raw_event.occurred_at, event_type=raw_event.event_type,
            status=raw_event.status, provenance=raw_event.provenance,
            attributes={key: redact_structure(value) for key, value in metadata.items()},
            privacy_classification=PrivacyClassification.OMITTED,
            omission_reason="content_exceeded_evidence_contract", trace_id=trace_id,
        )


def _recent_sample(
    bundle: AgentRunBundle,
    raw_turns: list[_RawTurn],
    *,
    source_kind: str,
    source_scope: str,
    capture_content: bool,
    home: Path | None,
    source_record_count: int,
    source_revision: str,
    partial_final_line: bool = False,
) -> tuple[dict[str, object] | None, tuple[LocalRecentFact, ...]]:
    total = sum(len(turn.events) for turn in raw_turns)
    if total < _MAX_STORED_EVENTS and len(raw_turns) <= AGENT_RUN_READ_MAX_TURNS:
        return None, ()
    first_turn = max(0, len(raw_turns) - 100)
    tail: deque[tuple[int, _RawTurn, int, _RawEvent, int]] = deque(
        maxlen=_MAX_RECENT_EVENTS,
    )
    ordinal = 0
    for turn_sequence, raw_turn in enumerate(raw_turns):
        for event_sequence, raw_event in enumerate(raw_turn.events):
            if turn_sequence >= first_turn:
                tail.append((turn_sequence, raw_turn, event_sequence, raw_event, ordinal))
            ordinal += 1
    recent_events = []
    recent_facts: deque[LocalRecentFact] = deque()
    for turn_sequence, raw_turn, event_sequence, raw_event, source_ordinal in tail:
        source_turn_id = _turn_source_identity(bundle, raw_turn)
        turn_id = stable_evidence_id("turn", source_kind, source_scope, source_turn_id)
        event = _local_event(
            raw_event, source_kind=source_kind, source_scope=source_scope,
            source_turn_id=source_turn_id, turn_id=turn_id,
            event_sequence=event_sequence, capture_content=capture_content,
            home=home, content_omission_reason="content_capture_disabled",
            link_trace=True,
        )
        recent_facts.append(LocalRecentFact(source_ordinal, turn_sequence, event))
        recent_events.append({
            "sourceOrdinal": source_ordinal,
            "eventId": event.event_id,
            "turnId": event.turn_id,
            "turnSequence": turn_sequence,
            "eventSequence": event.sequence,
        })
    def projection() -> dict[str, object]:
        selected_counts: dict[int, int] = {}
        for item in recent_events:
            sequence = int(item["turnSequence"])
            selected_counts[sequence] = selected_counts.get(sequence, 0) + 1
        turns = []
        for sequence in range(first_turn, len(raw_turns)):
            raw = raw_turns[sequence]
            turn_id = stable_evidence_id(
                "turn", source_kind, source_scope, _turn_source_identity(bundle, raw),
            )
            complete = (
                raw.ended_at is not None
                and raw.status in {ExecutionStatus.COMPLETED, ExecutionStatus.FAILED,
                                   ExecutionStatus.TIMED_OUT, ExecutionStatus.CANCELLED}
                and not (sequence == len(raw_turns) - 1 and partial_final_line)
            )
            selected = selected_counts.get(sequence, 0)
            fully_selected = complete and selected == len(raw.events)
            turns.append({
                "turnId": turn_id, "sourceSequence": sequence,
                "startedAt": raw.started_at.isoformat(),
                "endedAt": raw.ended_at.isoformat() if raw.ended_at else None,
                "status": raw.status.value,
                "totalTokens": raw.token_usage.get("total_tokens"),
                "sourceEventCount": len(raw.events),
                "selectedEventCount": selected,
                "eligibleForFindings": fully_selected,
            })
        first = recent_events[0]["sourceOrdinal"] if recent_events else None
        last = recent_events[-1]["sourceOrdinal"] if recent_events else None
        prefix_events = sum(
            event.provenance not in {"verdict:capture_limit", "verdict:partial_source_line"}
            for event in bundle.events
        )
        selected_after_prefix = sum(
            item["sourceOrdinal"] >= prefix_events for item in recent_events
        )
        return {
        "schema": "local-recent-window-v2",
        "durableFacts": True,
        "runId": bundle.run.run_id,
        "sourceKind": source_kind,
        "partial": True,
        "capturedAt": datetime.now(timezone.utc).isoformat(),
        "sourceRecordCount": source_record_count,
        "sourceRevision": source_revision,
        "sourceTurnCount": len(raw_turns),
        "sourceEventCount": total,
        "canonicalPrefixEvents": prefix_events,
        "firstOrdinal": first,
        "lastOrdinal": last,
        "omittedMiddleEvents": max(0, total - prefix_events - selected_after_prefix),
        "turns": turns,
        "events": recent_events,
        "findings": [],
        }

    result = projection()
    while len(json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode()) > 1_048_576:
        if recent_events:
            recent_events.pop(0)
            recent_facts.popleft()
        elif first_turn < len(raw_turns) - 1:
            first_turn += 1
        else:
            raise ValueError("recent_sample_limit")
        result = projection()
    return result, tuple(recent_facts)


def _preserve_codex_positions(
    turns: list[_RawTurn], positions: tuple[tuple[int, int, int, str], ...],
) -> bool:
    """Keep the source offsets of the previously retained window on upgrade.

    Older readers omitted independent completions. Each saved ordinal fixes
    the number of rows before its turn. Only the newly appended suffixes may
    be left out. The normal replay checks still verify every retained ID.
    """
    if not positions:
        return False
    ordinal, index, sequence, _ = max(positions)
    omitted = sum(len(t.events) for t in turns[:index]) + sequence - ordinal
    if not omitted:
        return False
    if omitted < 0:
        raise ValueError("local_source_reprojection_required")
    for turn in turns[:index]:
        while turn.events and turn.events[-1].provenance == "codex:item_completed":
            turn.events.pop()
            omitted -= 1
        if omitted == 0:
            return True
        if omitted < 0:
            break
    raise ValueError("local_source_reprojection_required")


def _reverified_recent_facts(
    bundle: AgentRunBundle, raw_turns: list[_RawTurn],
    *, positions: tuple[tuple[int, int, int, str], ...],
    source_kind: str, source_scope: str, capture_content: bool,
    home: Path | None, selected_ids: set[str], prefix_ids: set[str],
) -> tuple[LocalRecentFact, ...]:
    """Reproject retained facts that moved outside the bounded current window."""
    starts = []
    total = 0
    for turn in raw_turns:
        starts.append(total)
        total += len(turn.events)
    historical = []
    for source_ordinal, turn_sequence, event_sequence, event_id in positions:
        if event_id in selected_ids and source_kind != "codex":
            continue
        if (event_id in prefix_ids or turn_sequence >= len(raw_turns)
                or event_sequence >= len(raw_turns[turn_sequence].events)
                or source_ordinal != starts[turn_sequence] + event_sequence):
            raise ValueError("local_source_conflict")
        if event_id in selected_ids:
            continue
        raw_turn = raw_turns[turn_sequence]
        source_turn_id = _turn_source_identity(bundle, raw_turn)
        turn_id = stable_evidence_id(
            "turn", source_kind, source_scope, source_turn_id,
        )
        event = _local_event(
            raw_turn.events[event_sequence], source_kind=source_kind,
            source_scope=source_scope, source_turn_id=source_turn_id,
            turn_id=turn_id, event_sequence=event_sequence,
            capture_content=capture_content, home=home,
            content_omission_reason="content_capture_disabled", link_trace=True,
        )
        if event.event_id != event_id:
            raise ValueError("local_source_conflict")
        historical.append(LocalRecentFact(source_ordinal, turn_sequence, event))
    return tuple(historical)


def _project_turn(
    raw: _RawTurn, sequence: int, *, run_id: str,
    parent_run_id: str | None, source_kind: str, source_scope: str,
    capture_content: bool,
) -> tuple[AgentTurn, str]:
    source_turn_id = f"{run_id}:{raw.source_id}" if parent_run_id else raw.source_id
    turn_id = stable_evidence_id("turn", source_kind, source_scope, source_turn_id)
    request = _redacted_turn_text(
        raw.request, truncated=raw.request_truncated,
    ) if capture_content else _BoundedText("")
    response = _redacted_turn_text(
        raw.response, truncated=raw.response_truncated,
    ) if capture_content else _BoundedText("")
    progress = None
    if capture_content and source_kind == "codex":
        progress_lines = list(raw.progress)
        omitted = raw.progress_count - len(progress_lines)
        if omitted:
            progress_lines.insert(0, f"[{omitted} earlier recorded updates omitted]")
        progress = "\n".join(progress_lines)
    return AgentTurn(
        turn_id=turn_id, run_id=run_id, sequence=sequence,
        started_at=raw.started_at, ended_at=raw.ended_at, status=raw.status,
        user_request_redacted=request.value or None,
        final_response_redacted=response.value or None,
        request_state=(EvidenceState.PRESENT if capture_content and raw.request
                       else EvidenceState.MISSING if capture_content
                       else EvidenceState.NOT_CAPTURED),
        response_state=(EvidenceState.PRESENT if capture_content and raw.response
                        else EvidenceState.MISSING if capture_content
                        else EvidenceState.NOT_CAPTURED),
        input_tokens=raw.token_usage.get("input_tokens"),
        cached_input_tokens=raw.token_usage.get("cached_input_tokens"),
        cache_write_input_tokens=raw.token_usage.get("cache_write_input_tokens"),
        output_tokens=raw.token_usage.get("output_tokens"),
        reasoning_output_tokens=raw.token_usage.get("reasoning_output_tokens"),
        total_tokens=raw.token_usage.get("total_tokens"),
        token_usage_basis=raw.token_usage_basis or None,
        request_truncated=request.truncated if request.value else False,
        response_truncated=response.truncated if response.value else False,
        progress_redacted=progress,
    ), source_turn_id


def _projection_json_size(value: object) -> int:
    def encode(item: object) -> str:
        if isinstance(item, datetime):
            return item.astimezone(timezone.utc).isoformat()
        if isinstance(item, Enum):
            return str(item.value)
        raise TypeError("unsupported local projection value")

    return len(json.dumps(asdict(value), default=encode, ensure_ascii=False,
                          separators=(",", ":"), allow_nan=False).encode("utf-8"))


def _try_full_projection(
    bundle: AgentRunBundle, raw_turns: list[_RawTurn], *, source_kind: str,
    source_scope: str, capture_content: bool, home: Path | None,
    source_revision: LocalSourceRevision, source_record_count: int,
    selected: tuple[LocalRecentFact, ...], historical: tuple[LocalRecentFact, ...],
) -> tuple[LocalFullProjection | None, int]:
    """Admit only bounded, fully parsed source facts beyond the stable prefix."""
    total_events = sum(len(turn.events) for turn in raw_turns)
    if (source_revision.partial_final_line
            or source_revision.full_bytes > _MAX_FULL_RAW_BYTES
            or source_record_count > _MAX_FULL_RECORDS
            or len(raw_turns) > _MAX_FULL_PROJECTED_ROWS
            or total_events > _MAX_FULL_PROJECTED_ROWS):
        return None, 0
    existing = {event.event_id for event in bundle.events}
    existing.update(fact.event.event_id for fact in (*selected, *historical))
    tail = []
    payload_bytes = sum(len(tail_turn_json(turn).encode("utf-8"))
                        for turn in bundle.turns)
    payload_bytes += sum(_projection_json_size(event) for event in bundle.events)
    payload_bytes += sum(_projection_json_size(fact.event)
                         for fact in (*selected, *historical))
    if payload_bytes > _MAX_FULL_SANITIZED_BYTES:
        return None, 0
    for sequence, raw in enumerate(raw_turns[len(bundle.turns):], start=len(bundle.turns)):
        turn, _ = _project_turn(
            raw, sequence, run_id=bundle.run.run_id,
            parent_run_id=bundle.run.parent_run_id,
            source_kind=source_kind, source_scope=source_scope,
            capture_content=capture_content,
        )
        tail.append(turn)
        payload_bytes += len(tail_turn_json(turn).encode("utf-8"))
        if payload_bytes > _MAX_FULL_SANITIZED_BYTES:
            return None, 0
    facts = []
    source_ordinal = 0
    for sequence, raw in enumerate(raw_turns):
        source_turn_id = _turn_source_identity(bundle, raw)
        turn_id = stable_evidence_id("turn", source_kind, source_scope, source_turn_id)
        for event_sequence, raw_event in enumerate(raw.events):
            event_id = stable_evidence_id(
                "event", source_kind, source_scope,
                f"{source_turn_id}:{event_sequence}:{raw_event.provenance}",
            )
            if event_id not in existing:
                event = _local_event(
                    raw_event, source_kind=source_kind, source_scope=source_scope,
                    source_turn_id=source_turn_id, turn_id=turn_id,
                    event_sequence=event_sequence, capture_content=capture_content,
                    home=home, content_omission_reason="content_capture_disabled",
                    link_trace=True,
                )
                facts.append(LocalRecentFact(source_ordinal, sequence, event))
                payload_bytes += _projection_json_size(event)
                if payload_bytes > _MAX_FULL_SANITIZED_BYTES:
                    return None, 0
            source_ordinal += 1
    return LocalFullProjection(tuple(facts), tuple(tail)), payload_bytes


def _bundle(
    *,
    source_kind: str,
    source_scope: str,
    path: Path,
    session_id: str,
    parent_session_id: str | None,
    logical_session_id: str | None,
    version: str,
    raw_turns: list[_RawTurn],
    tenant_id: str,
    capture_content: bool,
    home: Path | None,
    content_omission_reason: str = "content_capture_disabled",
) -> AgentRunBundle:
    if not raw_turns:
        raise ValueError("no_root_turns")
    if len(raw_turns) > AGENT_RUN_READ_MAX_TURNS:
        raise ValueError("local_turn_limit")
    source_session_id = stable_evidence_id("session", source_kind, source_scope, session_id)
    run_id = stable_evidence_id("run", source_kind, source_scope, session_id)
    logical_run_session_id = stable_evidence_id(
        "session",
        source_kind,
        source_scope,
        logical_session_id or parent_session_id or session_id,
    )
    parent_run_id = (
        stable_evidence_id("run", source_kind, source_scope, parent_session_id)
        if parent_session_id is not None
        else None
    )
    observed_at = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
    session = SourceSession(
        source_session_id=source_session_id,
        tenant_id=tenant_id,
        source_kind=source_kind,
        source_locator_hash=_source_locator_hash(path),
        started_at=min(turn.started_at for turn in raw_turns),
        observed_at=observed_at,
    )
    run = AgentRun(
        run_id=run_id,
        source_session_id=source_session_id,
        tenant_id=tenant_id,
        started_at=session.started_at,
        status=ExecutionStatus.UNKNOWN,
        agent_name=source_kind,
        agent_version=version,
        session_id=logical_run_session_id,
        parent_run_id=parent_run_id,
        service_name=source_kind,
    )
    total_source_events = sum(len(turn.events) for turn in raw_turns)
    stored_event_count = min(total_source_events, _MAX_STORED_EVENTS - 1)
    omitted_event_count = total_source_events - stored_event_count
    turns: list[AgentTurn] = []
    events: list[AgentEvent] = []
    remaining_events = stored_event_count
    for turn_sequence, raw in enumerate(raw_turns):
        turn, source_turn_id = _project_turn(
            raw, turn_sequence, run_id=run_id, parent_run_id=parent_run_id,
            source_kind=source_kind, source_scope=source_scope,
            capture_content=capture_content,
        )
        turns.append(turn)
        turn_id = turn.turn_id
        selected_events = raw.events[:remaining_events]
        remaining_events -= len(selected_events)
        for event_sequence, raw_event in enumerate(selected_events):
            events.append(_local_event(
                raw_event, source_kind=source_kind, source_scope=source_scope,
                source_turn_id=source_turn_id, turn_id=turn_id,
                event_sequence=event_sequence, capture_content=capture_content,
                home=home, content_omission_reason=content_omission_reason,
            ))
        # The limit belongs to the turn containing the first omitted raw event,
        # even when an earlier turn ends exactly at the stored-event boundary.
        if omitted_event_count and len(selected_events) < len(raw.events):
            events.append(
                AgentEvent(
                    event_id=stable_evidence_id(
                        "event", source_kind, source_scope, f"{source_turn_id}:capture-limit"
                    ),
                    turn_id=turn_id,
                    sequence=len(selected_events),
                    occurred_at=raw.ended_at or raw.started_at,
                    event_type=AgentEventType.CONTEXT,
                    status=ExecutionStatus.UNKNOWN,
                    provenance="verdict:capture_limit",
                    attributes={
                        "name": "source_events_omitted",
                        "source": str(omitted_event_count),
                        "available": False,
                    },
                    privacy_classification=PrivacyClassification.METADATA,
                )
            )
            omitted_event_count = 0
    bundle = AgentRunBundle(session=session, run=run, turns=tuple(turns), events=tuple(events))
    return bundle


def _linked_traces(
    bundle: AgentRunBundle,
    raw_turns: list[_RawTurn],
    *,
    source_kind: str,
    source_scope: str,
    recent_events: tuple[AgentEvent, ...] = (),
    capture_content: bool = True,
) -> list[Trace]:
    """Project only explicit provider model-call boundaries into Trace rows."""
    raw_by_event_id: dict[str, tuple[_RawTurn, _RawEvent]] = {}
    for raw_turn in raw_turns:
        source_turn_id = _turn_source_identity(bundle, raw_turn)
        for event_sequence, raw_event in enumerate(raw_turn.events):
            event_id = stable_evidence_id(
                "event",
                source_kind,
                source_scope,
                f"{source_turn_id}:{event_sequence}:{raw_event.provenance}",
            )
            raw_by_event_id[event_id] = (raw_turn, raw_event)
    turns = {turn.turn_id: turn for turn in bundle.turns}
    traces: list[Trace] = []
    for event in (*bundle.events, *recent_events):
        if event.event_type is not AgentEventType.MODEL_CALL or event.trace_id is None:
            continue
        raw_pair = raw_by_event_id.get(event.event_id)
        turn = turns.get(event.turn_id)
        if raw_pair is None:
            continue
        raw_turn, raw_event = raw_pair
        content_present = (
            turn.request_state is EvidenceState.PRESENT if turn is not None
            else capture_content and bool(raw_turn.request)
        )
        attributes = event.attributes
        request_model = str(attributes.get("request_model") or "")
        response_model = str(attributes.get("response_model") or "")
        input_tokens = attributes.get("input_tokens")
        output_tokens = attributes.get("output_tokens")
        request = (
            _redacted_turn_text(raw_turn.request, truncated=raw_turn.request_truncated).value
            if content_present and raw_turn.request else None
        )
        response = (
            raw_event.response_text
            if content_present and raw_event.response_text else None
        )
        messages = []
        if request is not None:
            messages.append({"role": "user", "content": request})
        if response is not None:
            messages.append({"role": "assistant", "content": response})
        traces.append(Trace(
            trace_id=event.trace_id,
            started_at=event.occurred_at,
            ended_at=event.occurred_at,
            provider=str(attributes.get("provider") or ""),
            operation=Operation.CHAT,
            request_model=request_model,
            response_model=response_model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            finish_reason=str(attributes.get("finish_reason") or "") or None,
            error=str(attributes.get("error") or "") or None,
            prompt_redacted=request,
            response_redacted=response,
            raw_messages=messages or None,
            tenant_id=bundle.run.tenant_id,
            session_id=bundle.session.source_session_id,
            tags={
                "verdict.source": source_kind,
                "verdict.workload": "agent",
                "verdict.agent_run_id": bundle.run.run_id,
                "verdict.agent_event_id": event.event_id,
                "verdict.input_evidence": "turn_request_only",
                "verdict.time_evidence": "response_observed_at",
            },
        ))
    return traces


def _capture_text_compatibility(
    bundle: AgentRunBundle,
    raw_turns: list[_RawTurn],
    traces: list[Trace],
    *,
    source_kind: str,
    source_scope: str,
    capture_content: bool,
) -> _LegacyLocalTextUpgrade | None:
    """Build redacted, non-persistent a17 projections for exact upgrade checks."""
    if not capture_content:
        return None

    def boundary_projection(legacy: str, incoming: str) -> str | None:
        projected = redact_structure(legacy) if legacy else None
        if (
            projected is None
            or not incoming
            or projected == incoming
            or incoming.startswith(projected)
            or projected.startswith(incoming)
        ):
            return None
        return projected

    turn_previews: dict[str, tuple[str | None, str | None]] = {}
    raw_by_event_id: dict[str, tuple[_RawTurn, _RawEvent]] = {}
    for raw_turn in raw_turns:
        source_turn_id = _turn_source_identity(bundle, raw_turn)
        turn_id = stable_evidence_id("turn", source_kind, source_scope, source_turn_id)
        preview = (
            boundary_projection(raw_turn.legacy_request, raw_turn.request),
            boundary_projection(raw_turn.legacy_response, raw_turn.response),
        )
        if preview != (None, None):
            turn_previews[turn_id] = preview
        for event_sequence, raw_event in enumerate(raw_turn.events):
            event_id = stable_evidence_id(
                "event",
                source_kind,
                source_scope,
                f"{source_turn_id}:{event_sequence}:{raw_event.provenance}",
            )
            raw_by_event_id[event_id] = (raw_turn, raw_event)
    trace_previews = {}
    for trace in traces:
        raw_pair = raw_by_event_id.get(trace.tags.get("verdict.agent_event_id", ""))
        if raw_pair is None:
            continue
        raw_turn, raw_event = raw_pair
        preview = (
            boundary_projection(raw_turn.legacy_request, raw_turn.request),
            boundary_projection(
                raw_event.legacy_response_text,
                raw_event.response_text,
            ),
        )
        if preview != (None, None):
            trace_previews[trace.trace_id] = preview
    if not turn_previews and not trace_previews:
        return None
    return _LegacyLocalTextUpgrade(
        version="a17-truncate-before-redact-v1",
        turn_previews=turn_previews,
        trace_previews=trace_previews,
    )


def capture_local_agents(
    storage: Storage,
    *,
    tenant_id: str,
    claude_root: Path | None = None,
    codex_root: Path | None = None,
    capture_content: bool = True,
    home: Path | None = None,
    progress: Callable[[int, int], None] | None = None,
    should_cancel: Callable[[], bool] | None = None,
) -> LocalCaptureSummary:
    """Rescan selected local roots into the canonical agent capture boundary.

    ``progress(done, total)`` is called once before the first file with
    ``done == 0`` and once after each file. ``total`` counts the history files
    found under the selected roots; Codex model-call diagnostics are imported
    after the last file and are not part of the count.
    """
    if not tenant_id:
        raise ValueError("tenant_id is required")
    summary = LocalCaptureSummary()

    def check_cancelled() -> None:
        if should_cancel is not None and should_cancel():
            raise CaptureCancelled(summary)

    codex_parser = partial(
        _parse_codex, capture_content=capture_content,
        check_cancelled=check_cancelled if should_cancel is not None else None,
    )
    sources = (("claude-code", claude_root, _parse_claude), ("codex", codex_root, codex_parser))
    listed: dict[str, list[Path]] = {}
    for source_kind, root, _parser in sources:
        if root is not None:
            listed[source_kind] = list(iter_local_history_paths(root, source_kind) or ())
    total = sum(len(paths) for paths in listed.values())
    if progress is not None:
        progress(0, total)
    capture_service = AgentCaptureService(storage)
    diagnostic_path = codex_diagnostic_path(codex_root) if codex_root is not None else None
    codex_usage_by_thread: dict[str, list[tuple[float, int, int, int | None]]] = {}
    accepted_codex_sessions: set[str] = set()
    scan_work = []
    for source_kind, root, parser in sources:
        if root is None:
            continue
        source_scope = hashlib.sha256(str(root.resolve()).encode()).hexdigest()
        for path in listed[source_kind]:
            locator_hash = _source_locator_hash(path)
            scan_work.append((locator_hash, source_kind, path, parser, source_scope))
    scan_work.sort(key=lambda row: row[0])
    for locator_hash, source_kind, path, parser, source_scope in scan_work:
        check_cancelled()
        summary.files += 1
        try:
            stat = path.stat()
            observed_size, observed_mtime_ns = stat.st_size, stat.st_mtime_ns
        except OSError:
            observed_size, observed_mtime_ns = 0, 0
        started_at = datetime.now(timezone.utc).isoformat()
        generation = storage.claim_local_scan_attempt(
            tenant_id, source_kind, source_scope, locator_hash,
            started_at, observed_size, observed_mtime_ns,
        )
        accepted_revision = None
        source_line_complete = False
        source_partial_reason = None
        projection_complete = False
        outcome_code = "failed"
        try:
                    check_cancelled()
                    if observed_size > _physical_limit(source_kind == "claude-code"):
                        raise ValueError("history_file_too_large")
                    parsed = parser(path, home=home)
                    check_cancelled()
                    if source_kind == "codex" and diagnostic_path is not None:
                        codex_usage_by_thread.setdefault(parsed.session_id, []).extend(
                            _codex_model_usage(parsed)
                        )
                    if parsed.source_revision is None:
                        raise ValueError("local_source_revision_unavailable")
                    run_id = stable_evidence_id("run", source_kind, source_scope, parsed.session_id)
                    positions = storage.list_local_recent_fact_positions(tenant_id, run_id)
                    limited_upgrade = source_kind == "codex" and _preserve_codex_positions(
                        parsed.turns, positions,
                    )
                    prefix_turns = parsed.turns[:AGENT_RUN_READ_MAX_TURNS]
                    bundle = _bundle(
                        source_kind=source_kind,
                        source_scope=source_scope,
                        path=path,
                        session_id=parsed.session_id,
                        parent_session_id=parsed.parent_session_id,
                        logical_session_id=parsed.logical_session_id,
                        version=parsed.version,
                        raw_turns=prefix_turns,
                        tenant_id=tenant_id,
                        capture_content=capture_content,
                        home=home,
                    )
                    source_revision = replace(
                        parsed.source_revision,
                        source_turn_count=len(parsed.turns),
                        source_event_count=sum(len(turn.events) for turn in parsed.turns),
                        v1_turn_count=len(bundle.turns),
                        v1_event_count=sum(
                            event.provenance not in {
                                "verdict:capture_limit", "verdict:partial_source_line",
                            } for event in bundle.events
                        ),
                        min_turn_at=min(turn.started_at for turn in parsed.turns).isoformat(),
                        max_turn_at=max(
                            max(turn.started_at, turn.ended_at or turn.started_at)
                            for turn in parsed.turns
                        ).isoformat(),
                    )
                    recent_window, recent_facts = _recent_sample(
                        bundle, parsed.turns, source_kind=source_kind,
                        source_scope=source_scope, capture_content=capture_content,
                        home=home, source_record_count=parsed.source_record_count,
                        source_revision=source_revision.full_sha256,
                        partial_final_line=source_revision.partial_final_line,
                    )
                    if (source_revision.partial_final_line
                            and (path.name.endswith(".jsonl.zst")
                                 or source_revision.full_bytes > _decoded_limit(source_kind == "claude-code"))):
                        latest = _latest_source_sample(
                            path, source_revision, home=home,
                            capture_content=capture_content,
                        )
                        if recent_window is None:
                            recent_window = {
                                "schema": "local-recent-window-v2", "durableFacts": False,
                                "runId": bundle.run.run_id, "sourceKind": source_kind,
                                "partial": True,
                                "capturedAt": datetime.now(timezone.utc).isoformat(),
                                "sourceRecordCount": parsed.source_record_count,
                                "sourceRevision": source_revision.full_sha256,
                                "sourceTurnCount": source_revision.source_turn_count,
                                "sourceEventCount": source_revision.source_event_count,
                                "canonicalPrefixEvents": source_revision.v1_event_count,
                                "firstOrdinal": None, "lastOrdinal": None,
                                "omittedMiddleEvents": 0,
                                "turns": [], "events": [], "findings": [],
                            }
                        recent_window["latestSample"] = latest
                    prefix_event_ids = {event.event_id for event in bundle.events}
                    new_recent_facts = tuple(
                        fact for fact in recent_facts
                        if fact.event.event_id not in prefix_event_ids
                    )
                    historical_facts = _reverified_recent_facts(
                        bundle, parsed.turns, positions=positions, source_kind=source_kind,
                        source_scope=source_scope, capture_content=capture_content,
                        home=home,
                        selected_ids={fact.event.event_id for fact in new_recent_facts},
                        prefix_ids=prefix_event_ids,
                    )
                    if source_kind == "codex" and any(
                        e.provenance == "verdict:capture_limit" for e in bundle.events
                    ):
                        previous = storage.get_agent_run_bundle(tenant_id, run_id)
                        if previous and any(
                            e.event_id not in prefix_event_ids
                            and e.provenance not in {"verdict:capture_limit", "verdict:partial_source_line"}
                            for e in previous.events
                        ):
                            raise ValueError("local_source_reprojection_required")
                    full_projection, projection_bytes = _try_full_projection(
                        bundle, parsed.turns, source_kind=source_kind,
                        source_scope=source_scope, capture_content=capture_content,
                        home=home, source_revision=source_revision,
                        source_record_count=parsed.source_record_count,
                        selected=new_recent_facts, historical=historical_facts,
                    ) if not limited_upgrade else (None, 0)
                    traces = _linked_traces(
                        bundle, parsed.turns, source_kind=source_kind,
                        source_scope=source_scope,
                        recent_events=tuple(
                            fact.event for fact in (*new_recent_facts, *historical_facts,
                                                    *(full_projection.facts
                                                      if full_projection else ()))
                        ),
                        capture_content=capture_content,
                    )
                    if (full_projection is not None and projection_bytes
                            + sum(_projection_json_size(trace) for trace in traces)
                            > _MAX_FULL_SANITIZED_BYTES):
                        full_projection = None
                        traces = _linked_traces(
                            bundle, parsed.turns, source_kind=source_kind,
                            source_scope=source_scope,
                            recent_events=tuple(
                                fact.event for fact in (*new_recent_facts, *historical_facts)
                            ), capture_content=capture_content,
                        )
                    recent_trace_ids = {
                        fact.event.trace_id for fact in (*new_recent_facts, *historical_facts,
                                                        *(full_projection.facts
                                                          if full_projection else ()))
                        if fact.event.trace_id is not None
                    }
                    prefix_traces = [
                        trace for trace in traces if trace.trace_id not in recent_trace_ids
                    ]
                    recent_traces = tuple(
                        trace for trace in traces if trace.trace_id in recent_trace_ids
                    )
                    capture_service._capture_local_history(
                        bundle,
                        traces=prefix_traces,
                        recent_traces=recent_traces,
                        source_revision=source_revision,
                        source_path=path,
                        input_peaks={
                            bundle.turns[sequence].turn_id: peak
                            for sequence, peak in parsed.input_peaks.items()
                        },
                        recent_window_json=(
                            json.dumps(recent_window, ensure_ascii=False, separators=(",", ":"))
                            if recent_window is not None else None
                        ),
                        recent_facts=new_recent_facts,
                        historical_facts=historical_facts,
                        full_projection=full_projection,
                        automatic_turn_ids=tuple(
                            stable_evidence_id(
                                "turn", source_kind, source_scope,
                                _turn_source_identity(bundle, raw_turn),
                            )
                            for raw_turn in parsed.turns if raw_turn.automatic
                        ),
                        legacy_text_upgrade=_capture_text_compatibility(
                            bundle,
                            prefix_turns,
                            prefix_traces,
                            source_kind=source_kind,
                            source_scope=source_scope,
                            capture_content=capture_content,
                        ),
                    )
                    if source_kind == "codex":
                        accepted_codex_sessions.add(
                            hashlib.sha256(parsed.session_id.encode()).hexdigest()
                        )
                    accepted_revision = source_revision.full_sha256
                    source_line_complete = not source_revision.partial_final_line
                    if not source_line_complete:
                        source_partial_reason = ("bounded_source_prefix"
                                  if path.name.endswith(".jsonl.zst")
                                  or source_revision.full_bytes > _decoded_limit(source_kind == "claude-code")
                                  else "unfinished_final_record")
                        summary.source_partial_files += 1
                        summary.partial_reasons[source_partial_reason] = (
                            summary.partial_reasons.get(source_partial_reason, 0) + 1
                        )
                    projection_complete = full_projection is not None
                    outcome_code = (f"partial_{source_partial_reason}"
                                    if source_partial_reason else
                                    "complete_projection" if projection_complete
                                    else "partial_projection")
                    if any(event.provenance == "verdict:capture_limit" for event in bundle.events):
                        summary.event_limited_runs += 1
        except CaptureCancelled:
            outcome_code = "cancelled"
            raise
        except (OSError, ValueError) as exc:
            reason = _local_failure_reason(exc)
            summary.add_skip(reason)
            outcome_code = f"failed_{reason}"
        else:
            summary.stored += 1
        finally:
            storage.finish_local_scan_attempt(
                tenant_id, source_kind, source_scope, locator_hash, generation,
                datetime.now(timezone.utc).isoformat(), outcome_code,
                accepted_revision, projection_complete, source_line_complete,
            )
            if progress is not None:
                progress(summary.files, total)
    check_cancelled()
    if codex_root is not None and diagnostic_path is not None:
        try:
            context = ImportContext(
                adapter="codex",
                source_scope=hashlib.sha256(str(codex_root.resolve()).encode()).hexdigest(),
                tenant_id=tenant_id,
            )
            def diagnostic_results():
                for result in iter_codex_diagnostic_calls(
                    diagnostic_path,
                    context=context,
                    token_usage_by_thread={
                        thread_id: sorted(set(usage), key=lambda item: item[0])
                        for thread_id, usage in codex_usage_by_thread.items()
                    },
                ):
                    trace = result.trace
                    if trace is not None and trace.session_id not in accepted_codex_sessions:
                        existing = storage.get_trace(trace.trace_id)
                        if (existing is not None and existing.tenant_id == tenant_id
                                and (existing.input_tokens is not None
                                     or existing.output_tokens is not None
                                     or "verdict.cached_input_tokens" in existing.tags)):
                            # A rejected or deferred source cannot overwrite an older match.
                            yield MappingResult.skipped("prior_usage_retained")
                            continue
                    yield result

            summary.codex_model_calls = import_into_storage(diagnostic_results(), storage)
        except ImportRunError as exc:
            summary.codex_model_calls = exc.summary
            summary.codex_model_call_error = f"{exc.stage}_error"
        except (OSError, UnicodeError, ValueError):
            summary.codex_model_calls = ImportSummary()
            summary.codex_model_call_error = "source_error"
    return summary
