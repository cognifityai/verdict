"""Shared deterministic facts derived from one stored LLM trace."""

from __future__ import annotations

import hashlib
import json

from verdict.schema import Trace
from verdict.structural import (
    count_hedges,
    is_apology_start,
    is_refusal,
    is_valid_json,
)

_JUDGE_EVIDENCE_DIGEST_VERSION = "judge-evidence-v1"
_END_NOT_SUPPLIED = object()

# Capture records how many tool calls a provider response contained. Text
# capture keeps only answer text, so without this fact a tool-calling reply
# is indistinguishable from a blank one.
RESPONSE_TOOL_CALLS_TAG = "verdict.response_tool_calls"
# Finish reasons that name a tool call, for traces captured before the tag and
# for imports: OpenAI ``tool_calls``/``function_call``, Anthropic ``tool_use``,
# OpenTelemetry GenAI ``tool_call``.
_TOOL_CALL_FINISH_REASONS = frozenset({"tool_calls", "tool_use", "function_call", "tool_call"})


_TERMINAL_REASONS = _TOOL_CALL_FINISH_REASONS | {
    "stop", "end_turn", "completed", "stop_sequence", "refusal", "finishreason.stop",
}
_STREAM = "verdict.stream_completion"


def response_marker_updates(tags: dict) -> dict[str, str]:
    """A same-call update can correct response facts without changing routing.

    Missing keys make no assertion. An explicit malformed value stays unknown,
    since a JSON null in a merge patch would silently delete a partial marker.
    """
    return {
        key: tags[key] if isinstance(tags[key], str) else "unknown"
        for key in (_STREAM, RESPONSE_TOOL_CALLS_TAG) if key in tags
    }


def _reason(value: object) -> str:
    return value.strip(" ").lower() if isinstance(value, str) else ""


def response_is_terminal(*, tags: object, finish_reason: object) -> bool:
    """Positive evidence for completion-dependent content measurements."""
    return (_reason(finish_reason) in _TERMINAL_REASONS
            and isinstance(tags, dict) and tags.get(_STREAM, "complete") == "complete")


def _legacy_text(tags: object, finish_reason: object) -> bool:
    return (finish_reason is None and isinstance(tags, dict)
            and _STREAM not in tags and RESPONSE_TOOL_CALLS_TAG not in tags)


def response_admits_judgment(*, tags: object, finish_reason: object) -> bool:
    """Older text imports can be judged independently of native finish metadata."""
    return _legacy_text(tags, finish_reason) or response_is_terminal(
        tags=tags, finish_reason=finish_reason,
    )


# The same closed vocabulary is used in both current-judgment views. Never
# interpolate a stored or user-supplied finish reason in a view definition.
TERMINAL_REASON_SQL = ", ".join(repr(value) for value in sorted(_TERMINAL_REASONS))


def _recorded_tool_call_count(tags: object) -> int | None:
    count = tags.get(RESPONSE_TOOL_CALLS_TAG) if isinstance(tags, dict) else None
    # ASCII digits only: ``str.isdigit`` also accepts characters such as "²"
    # that ``int`` rejects, and the length bound keeps ``int`` within its limit.
    if isinstance(count, str) and len(count) <= 9 and count.isascii() and count.isdigit():
        return int(count)
    return None


def bounded_response_markers(tags: dict) -> dict[str, str]:
    """Allow only typed response facts when the full map exceeds the privacy budget."""
    markers = response_marker_updates(tags)
    if _STREAM in markers and markers[_STREAM] not in ("complete", "partial", "error"):
        markers[_STREAM] = "unknown"
    if RESPONSE_TOOL_CALLS_TAG in markers and _recorded_tool_call_count(markers) is None:
        markers[RESPONSE_TOOL_CALLS_TAG] = "unknown"
    return markers


def response_has_tool_calls(*, tags: object, finish_reason: object) -> bool:
    """Return whether the provider answered with at least one client tool call."""
    count = _recorded_tool_call_count(tags)
    return (count is not None and count > 0) or _reason(finish_reason) in _TOOL_CALL_FINISH_REASONS


def response_is_blank(*, response: object, tags: object, finish_reason: object) -> bool | None:
    """Classify a completed reply as blank, answered, or not decidable (None).

    A reply is blank only when it has no answer text or client tool call and
    capture establishes a final response. A zero count alone means no call was
    observed yet. Partial streams, pending responses, missing finish reasons,
    and cut-off replies remain unknown. A completed status also needs a zero
    count to distinguish an answer from an uncaptured tool call.
    """
    if not isinstance(response, str):
        return None
    if text_is_present(response) or response_has_tool_calls(
        tags=tags, finish_reason=finish_reason,
    ):
        return False
    if not response_is_terminal(tags=tags, finish_reason=finish_reason):
        return None
    if _reason(finish_reason) == "completed" and _recorded_tool_call_count(tags) != 0:
        return None
    return True


def trace_evidence_state(*, error: object, ended_at: object) -> str:
    """Classify recorded execution evidence without inferring provider success."""
    if error is not None:
        return "error_recorded"
    if ended_at is not None:
        return "ended_no_error_recorded"
    return "unfinished"


def text_is_present(value: object) -> bool:
    """Return whether captured text contains non-whitespace evidence."""
    return isinstance(value, str) and bool(value.strip())


def trace_evidence_reason(
    *, error: object, prompt: object, response: object,
    ended_at: object = _END_NOT_SUPPLIED,
    finish_reason: object = None, tags: object = None,
) -> str | None:
    """Return the first reason a trace is not eligible for response judging."""
    if error is not None:
        return "provider_call_failed"
    if ended_at is None:
        return "trace_unfinished"
    if not response_admits_judgment(
        tags={} if tags is None else tags, finish_reason=finish_reason,
    ):
        return "response_incomplete"
    if not text_is_present(prompt):
        return "prompt_not_captured"
    if not text_is_present(response):
        return "response_not_captured"
    return None


def trace_judge_evidence_digest(*, error: object, prompt: object, response: object) -> str:
    """Identify the exact response-judge evidence without retaining its content."""
    payload = [_JUDGE_EVIDENCE_DIGEST_VERSION, error, prompt, response]
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=True, separators=(",", ":")).encode()
    ).hexdigest()


def trace_evaluation_owner_prefix(tenant_id: str | None) -> str:
    """Versioned ownership binding for safe inspection of stale judgments."""
    owner = "__verdict_local__" if tenant_id in (None, "") else tenant_id
    return "trace-evidence-v2:" + hashlib.sha256(owner.encode()).hexdigest() + ":"


def trace_evaluation_fingerprint(trace: Trace) -> str:
    """Identify the owner and exact generic response-judge inputs/eligibility.

    Usage, model metadata and raw context are not inputs to this evaluation.
    The separate owner token lets history remain scoped after content changes.
    """
    evidence = trace_judge_evidence_digest(
        error=trace.error, prompt=trace.prompt_redacted, response=trace.response_redacted,
    )
    payload = [trace.trace_id, evidence, trace.ended_at is not None]
    content = hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()
    return trace_evaluation_owner_prefix(trace.tenant_id) + content


def deterministic_trace_facts(
    *,
    error: object,
    prompt: object,
    response: object,
    ended_at: object = _END_NOT_SUPPLIED,
    finish_reason: object = None, tags: object = None,
) -> dict[str, object]:
    """Return bounded, judge-free facts for one stored LLM trace."""
    prompt_present = text_is_present(prompt)
    response_present = text_is_present(response)
    reason = trace_evidence_reason(
        error=error, prompt=prompt, response=response, ended_at=ended_at,
        finish_reason=finish_reason, tags=tags,
    )
    # Older text-only APIs expose literal character counts. An explicit
    # unfinished capture cannot supply any completion-dependent fact.
    legacy = _legacy_text({} if tags is None else tags, finish_reason)
    complete = (error is None and ended_at is not None
                and response_is_terminal(tags=tags, finish_reason=finish_reason))
    response_text = response if isinstance(response, str) and (complete or legacy) else None
    # The text-only helper also accepts arbitrary snippets without a trace.
    inspect_text = text_is_present(response_text) and (
        tags is None or (error is None and ended_at is not None)
    )
    return {
        "provider_outcome": "failed" if error is not None else "no_error_recorded",
        "prompt_present": prompt_present,
        "response_present": response_present,
        "judge_eligible": reason is None,
        "not_evaluable_reason": reason,
        "response_characters": len(response_text) if response_text is not None else None,
        "valid_json": is_valid_json(response_text) if inspect_text else None,
        "refusal_signature": is_refusal(response_text) if inspect_text else None,
        "apology_start": is_apology_start(response_text) if inspect_text else None,
        "hedge_phrases": count_hedges(response_text) if inspect_text else None,
    }
