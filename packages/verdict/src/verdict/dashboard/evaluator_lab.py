"""Evidence-aware, budget-bounded evaluator execution for the dashboard."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
import re
import threading
from collections import Counter
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from verdict.agent_judgment import (
    MAX_TURN_SCAN,
    NEXT_MESSAGE_MODE,
    TOOL_EVIDENCE_MODE,
    AgentTurnJudgment,
    JudgeCallsHalted,
    NextUserMessage,
    TurnToolCounts,
    turn_evidence_fingerprint,
    turn_evidence_reason,
)
from verdict.judge_destination import ENDPOINT_ENV, endpoint_digest, resolve_endpoint
from verdict.monitor_inputs import LOCAL_TENANT
from verdict.pricing import PRICING_LAST_VERIFIED, compute_cost_usd, compute_exact_list_price_usd
from verdict.redaction import redact_structure
from verdict.schema import Judgment, JudgmentStatus, Trace, trace_tenant_matches
from verdict.storage.base import Storage
from verdict.trace_facts import trace_evaluation_fingerprint, trace_evidence_reason

_NAME = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
_PROVIDER_KEYS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google": "GOOGLE_API_KEY",
    "jev": "TYPESAFE_API_KEY",
}
_MAX_EVALUATION_TRACES = 10_000
_EVALUATION_LOCK = threading.Lock()


def _uses_public_list_price(provider: str) -> bool:
    endpoint_key = ENDPOINT_ENV.get(provider)
    return provider != "jev" and not (endpoint_key and os.environ.get(endpoint_key))


def _destination(provider: str, identity: dict[str, Any]) -> tuple[str, str, str]:
    if provider == "jev":
        from verdict_eval.jev_judge import resolve_jev_base_url

        raw = resolve_jev_base_url()
        digest = endpoint_digest(raw)
        if identity["evaluator_config"]["destination_v1"] != digest:
            raise ValueError("judge destination changed during preview")
        return raw, hashlib.sha256(raw.encode()).hexdigest(), digest
    endpoint = resolve_endpoint(provider)
    digest = endpoint_digest(endpoint)
    if identity["evaluator_config"].get("destination_v1", digest) != digest:
        raise ValueError("judge destination changed during preview")
    parts = urlsplit(endpoint)
    display = f"{parts.scheme}://{parts.netloc}"
    if parts.path not in ("/", "/v1/"):
        display += f" (path fingerprint {digest[:12]})"
    elif parts.path == "/v1/":
        display += "/v1"
    # Approval is deliberately stricter than compatible measurement reuse.
    raw = os.environ.get(ENDPOINT_ENV[provider], endpoint)
    return display, hashlib.sha256(raw.encode()).hexdigest(), digest


def evaluator_environment() -> dict[str, Any]:
    """Return only secret availability, never secret values."""
    try:
        import verdict_eval  # noqa: F401
        available = True
    except ImportError:
        available = False
    try:
        from verdict_eval import conversation_judge  # noqa: F401
        conversation_available = True
    except ImportError:
        conversation_available = False
    return {
        "evalPackageAvailable": available,
        "conversationEvalAvailable": conversation_available,
        "inspectPackageAvailable": importlib.util.find_spec("verdict_inspect") is not None,
        "providers": [
            {
                "provider": provider,
                "secretReference": key,
                "configured": bool(os.environ.get(key)),
                "sdkAvailable": (
                    importlib.util.find_spec("typesafe_sdk") is not None
                    if provider == "jev" else True
                ),
                "customEndpointConfigured": bool(
                    os.environ.get(ENDPOINT_ENV.get(provider, ""))
                ),
            }
            for provider, key in _PROVIDER_KEYS.items()
        ],
        "secretStorage": "environment_only",
        "pricingLastVerified": PRICING_LAST_VERIFIED.isoformat(),
    }


def _validated_config(config: dict[str, Any]):
    if not isinstance(config, dict):
        raise ValueError("evaluator config must be an object")
    if config.get("unit", "trace") not in ("trace", "agent_turn"):
        raise ValueError("unsupported evaluation unit")
    trace_id = config.get("traceId")
    if trace_id is not None and (
        config.get("unit", "trace") != "trace" or not isinstance(trace_id, str)
        or not trace_id or len(trace_id.encode("utf-8")) > 256
    ):
        raise ValueError("invalid selected Trace")
    if config.get("toolEvidence") not in (None, TOOL_EVIDENCE_MODE):
        raise ValueError("unsupported tool evidence mode")
    if config.get("toolEvidence") is not None and config.get("unit") != "agent_turn":
        raise ValueError("tool evidence requires Agent Turn evaluation")
    if config.get("nextMessageEvidence") not in (None, NEXT_MESSAGE_MODE):
        raise ValueError("unsupported next-message evidence mode")
    if config.get("nextMessageEvidence") is not None:
        if config.get("unit") != "agent_turn":
            raise ValueError("next-message evidence requires Agent Turn evaluation")
        if config.get("toolEvidence") is not None:
            raise ValueError("choose tool evidence or next-message evidence, not both")
    provider = config.get("provider")
    model = config.get("model")
    if provider not in _PROVIDER_KEYS:
        raise ValueError("unsupported judge provider")
    if provider == "jev" and config.get("toolEvidence") is not None:
        raise ValueError("Jev does not support recorded tool evidence")
    if provider == "jev" and config.get("nextMessageEvidence") is not None:
        raise ValueError("Jev does not support next-message evidence")
    if not isinstance(model, str) or not model or len(model.encode("utf-8")) > 256:
        raise ValueError("invalid judge model")
    if redact_structure(model) != model:
        raise ValueError("use a non-sensitive judge model identifier")
    if provider == "jev":
        from verdict_eval.jev_judge import validate_jev_model

        validate_jev_model(model)
    max_calls_value = config.get("maxCalls", "all")
    max_calls = None if max_calls_value == "all" else max_calls_value
    max_output = config.get("maxOutputTokens", 512)
    if (
        (
            max_calls is not None
            and (
                isinstance(max_calls, bool)
                or not isinstance(max_calls, int)
                or not 1 <= max_calls <= _MAX_EVALUATION_TRACES
            )
        )
        or isinstance(max_output, bool) or not isinstance(max_output, int)
        or not 64 <= max_output <= 4096
    ):
        raise ValueError("invalid evaluator budget")
    rubric_payload = config.get("rubric")
    if not isinstance(rubric_payload, dict):
        raise ValueError("rubric is required")
    name = rubric_payload.get("name")
    version = rubric_payload.get("version")
    dimensions = rubric_payload.get("dimensions")
    if not isinstance(name, str) or not _NAME.fullmatch(name):
        raise ValueError("invalid rubric name")
    if not isinstance(version, str) or not version or len(version.encode("utf-8")) > 64:
        raise ValueError("invalid rubric version")
    if redact_structure(version) != version:
        raise ValueError("use a non-sensitive rubric version")
    if not isinstance(dimensions, list) or not 1 <= len(dimensions) <= 12:
        raise ValueError("rubric must contain 1-12 dimensions")
    from verdict_eval.judge import Rubric, RubricDimension

    built = []
    seen = set()
    for item in dimensions:
        if not isinstance(item, dict):
            raise ValueError("invalid rubric dimension")
        dim_name = item.get("name")
        description = item.get("description")
        if not isinstance(dim_name, str) or not _NAME.fullmatch(dim_name) or dim_name in seen:
            raise ValueError("invalid or duplicate rubric dimension name")
        if (
            not isinstance(description, str)
            or not description.strip()
            or len(description.encode("utf-8")) > 2_000
        ):
            raise ValueError("invalid rubric dimension description")
        seen.add(dim_name)
        built.append(RubricDimension(
            dim_name,
            description.strip(),
            requires_context=item.get("requiresContext") is True,
        ))
    return provider, model, max_calls, max_output, Rubric(name, version, tuple(built))


def _eligibility(trace: Trace) -> str | None:
    if any(redact_structure(value) != value for value in (
        trace.prompt_redacted, trace.response_redacted,
    ) if value is not None):
        return "redacted_evidence"
    return trace_evidence_reason(
        error=trace.error,
        prompt=trace.prompt_redacted,
        response=trace.response_redacted,
        ended_at=trace.ended_at, tags=trace.tags, finish_reason=trace.finish_reason,
    )


def _selected(storage: Storage, tenant_id: str, trace_id: str | None = None):
    if trace_id is None:
        traces = storage.list_traces(tenant_id=tenant_id, limit=_MAX_EVALUATION_TRACES)
    else:
        selected = storage.get_trace(trace_id)
        traces = ([selected] if selected is not None
                  and trace_tenant_matches(selected.tenant_id, tenant_id) else [])
    reasons: Counter[str] = Counter()
    eligible = []
    for trace in traces:
        reason = _eligibility(trace)
        if trace_id is not None and reason is None and (
            len(trace.prompt_redacted or "") > 8_000
            or len(trace.response_redacted or "") > 8_000
        ):
            reason = "selected_evidence_too_large"
        if reason:
            reasons[reason] += 1
        else:
            eligible.append(trace)
    # Storage returns newest first. Keep selection deterministic and bounded.
    return traces, eligible, reasons


class _IdentityOnlyProvider:
    def __init__(self, name: str) -> None:
        self.name = name
        if name in ENDPOINT_ENV:
            self.destination_fingerprint = endpoint_digest(resolve_endpoint(name))
        if name == "anthropic":
            if importlib.util.find_spec("anthropic") is None:
                # Preserve offline preflight when the optional SDK is absent.
                self.supports_temperature = False
                return
            from verdict_eval.providers import AnthropicAdapter

            # The installed SDK determines whether the live adapter sends temperature.
            # Constructing the adapter does not make a provider request.
            adapter = AnthropicAdapter(api_key="unused-preview-key")
            try:
                self.supports_temperature = adapter.supports_temperature
            finally:
                adapter._client.close()
        elif name == "openai":
            from verdict_eval.providers import openai_temperature_supported

            # Reasoning families take no temperature; the live adapter applies
            # the same per-model rule, so preview and run share one identity.
            self.temperature_supported = openai_temperature_supported
            self.supports_temperature = True
        else:
            self.supports_temperature = True


def _judge(provider, model, rubric, max_output, *, tool_evidence=False,
           next_message=False, skip_context_dependent_when_missing=True):
    if provider.name == "jev":
        if tool_evidence:
            raise ValueError("Jev does not support recorded tool evidence")
        if next_message:
            raise ValueError("Jev does not support next-message evidence")
        from verdict_eval.jev_judge import JevJudge

        return JevJudge(
            model=model, rubric=rubric,
            skip_context_dependent_when_missing=skip_context_dependent_when_missing,
        )
    from verdict_eval.judge import Judge

    return Judge(
        provider=provider,
        model=model,
        rubric=rubric,
        skip_context_dependent_when_missing=skip_context_dependent_when_missing,
        max_tokens=max_output,
        tool_evidence_mode=TOOL_EVIDENCE_MODE if tool_evidence else None,
        tool_evidence_template=TurnToolCounts.PROMPT_TEMPLATE if tool_evidence else None,
        next_message_mode=NEXT_MESSAGE_MODE if next_message else None,
        next_message_template=NextUserMessage.PROMPT_TEMPLATE if next_message else None,
    )


def _turn_modes(config) -> tuple[bool, bool]:
    """Which one optional projection, if any, accompanies each Turn."""
    return (config.get("toolEvidence") == TOOL_EVIDENCE_MODE,
            config.get("nextMessageEvidence") == NEXT_MESSAGE_MODE)


def _judge_inputs(evidence) -> dict[str, str | None]:
    """Route the projection to the matching judge argument."""
    block = evidence.prompt_block() if evidence is not None else None
    return {
        "tool_evidence": block if isinstance(evidence, TurnToolCounts) else None,
        "next_message": block if isinstance(evidence, NextUserMessage) else None,
    }


def _output_maximum(provider: str, model: str, max_output: int, calls: int) -> int | None:
    """The output-token ceiling the adapters will send, summed over the planned calls.

    It includes the reasoning allowance the adapters add for models that think
    by default, so the consent screen shows the true maximum.
    """
    if provider == "jev":
        return None
    from verdict_eval.providers import output_token_ceiling

    return output_token_ceiling(max_output, model) * calls


def _upper_static_judge_cost(provider, model, max_output, rubric, evidence) -> float | None:
    """Price the exact text prompts Judge.score will send, with framing slack."""
    if not _uses_public_list_price(provider):
        return None
    from verdict_eval.judge import SYSTEM_PROMPT, _user_prompt

    effective = _judge(_IdentityOnlyProvider(provider), model, rubric,
                       max_output)._effective_rubric(None)
    system_bytes = len(SYSTEM_PROMPT.encode("utf-8"))
    # Each item is (query, response, tool evidence[, next message]).
    input_bound = sum(
        system_bytes + len(_user_prompt(query, response, None, effective, *extra).encode("utf-8"))
        + 1_024 for query, response, *extra in evidence
    )
    output_bound = _output_maximum(provider, model, max_output, len(evidence))
    return compute_exact_list_price_usd(model, input_bound, output_bound)


def _rubric_summary(rubric, identity):
    effective = identity["expected_dimensions"]
    effective_names = set(effective)
    return {
        "name": rubric.name,
        "version": rubric.version,
        "dimensions": effective,
        "skippedDimensions": [
            dimension.name
            for dimension in rubric.dimensions
            if dimension.name not in effective_names
        ],
    }


def _pending(
    storage, eligible, identity, max_calls, approved_trace_ids=None
):
    selected = []
    already_judged = 0
    for trace in eligible:
        if storage.has_completed_judgment(
            trace.trace_id, identity["evaluator_fingerprint"]
        ):
            already_judged += 1
            continue
        if approved_trace_ids is not None and trace.trace_id not in approved_trace_ids:
            continue
        if max_calls is None or len(selected) < max_calls:
            selected.append(trace)
    return selected, already_judged


def _planned_trace(trace: Trace) -> dict[str, str]:
    return {
        "traceId": trace.trace_id,
        "evidenceFingerprint": hashlib.sha256(trace_evaluation_fingerprint(trace).encode()).hexdigest(),
    }


def _plan_fingerprint(evaluator_fingerprint, destination_binding, max_calls, planned_traces):
    encoded = json.dumps(
        [
            evaluator_fingerprint,
            destination_binding,
            "all" if max_calls is None else max_calls,
            planned_traces,
        ],
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _turn_scan_options(config):
    run_id = config.get("runId")
    turn_id = config.get("turnId")
    if (run_id is None) != (turn_id is None):
        raise ValueError("selected Turn requires both runId and turnId")
    if run_id is not None and any(
        not isinstance(value, str) or not value or len(value.encode("utf-8")) > 256
        for value in (run_id, turn_id)
    ):
        raise ValueError("invalid selected Turn")
    limit = config.get("scanLimit", MAX_TURN_SCAN)
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= MAX_TURN_SCAN:
        raise ValueError("turn scan limit must be 1-100")
    raw = config.get("before")
    if run_id is not None and (raw is not None or "scanLimit" in config):
        raise ValueError("selected Turn cannot use a scan cursor")
    if raw is None:
        return limit, None
    if not isinstance(raw, dict) or set(raw) != {"startedAt", "runId", "turnId"}:
        raise ValueError("invalid turn cursor")
    try:
        started = datetime.fromisoformat(raw["startedAt"])
        before = (started, raw["runId"], raw["turnId"])
        if started.tzinfo is None or any(not isinstance(v, str) or not v or len(v.encode("utf-8")) > 256 for v in before[1:]):
            raise ValueError("invalid turn cursor")
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError("invalid turn cursor") from exc
    return limit, before


def _turn_plan_fingerprint(tenant_id, evaluator_fingerprint, destination_binding,
                           max_calls, limit, before, planned):
    return hashlib.sha256(json.dumps(
        ["agent_turn", tenant_id, evaluator_fingerprint, destination_binding, max_calls, limit,
         [before[0].isoformat(), *before[1:]] if before else None, planned],
        sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()


def _turn_candidates(storage, tenant_id, identity, config, max_calls):
    limit, before = _turn_scan_options(config)
    tool_mode, next_mode = _turn_modes(config)
    if config.get("runId") is not None:
        candidate = storage.get_agent_turn_evaluation_candidate(
            tenant_id, config["runId"], config["turnId"],
            identity["evaluator_fingerprint"], tool_evidence=tool_mode,
            next_message=next_mode,
        )
        rows, has_more = ([candidate] if candidate is not None else []), False
        limit = 1
    else:
        rows, has_more = storage.list_agent_turn_evaluation_candidates(
            tenant_id, identity["evaluator_fingerprint"], limit=limit, before=before,
            tool_evidence=tool_mode, next_message=next_mode,
        )
    reasons: Counter[str] = Counter()
    selected = []
    eligible = 0
    already = 0
    for item in rows:
        turn, judgment = item[:2]
        counts = item[2] if tool_mode or next_mode else None
        reason = turn_evidence_reason(turn) or (counts.unavailable_reason if counts else None)
        if reason is None and any(redact_structure(value) != value for value in (
            turn.user_request_redacted, turn.final_response_redacted,
            counts.prompt_block() if counts else None,
        ) if value is not None):
            reason = "redacted_evidence"
        if reason:
            reasons[reason] += 1
            continue
        eligible += 1
        if judgment is JudgmentStatus.COMPLETED:
            already += 1
            continue
        if max_calls is None or len(selected) < max_calls:
            selected.append((turn, counts))
    planned = [{"runId": turn.run_id, "turnId": turn.turn_id,
                "evidenceFingerprint": turn_evidence_fingerprint(turn, counts)}
               for turn, counts in selected]
    last = rows[-1][0] if rows else None
    next_cursor = ({"startedAt": last.started_at.isoformat(), "runId": last.run_id,
                    "turnId": last.turn_id} if has_more and last else None)
    return rows, selected, reasons, eligible, already, planned, next_cursor, limit, before


def _turn_preview(storage, tenant_id, config, provider, model, max_calls, max_output, rubric):
    tool_mode, next_mode = _turn_modes(config)
    identity = _judge(_IdentityOnlyProvider(provider), model, rubric, max_output,
                      tool_evidence=tool_mode,
                      next_message=next_mode).evaluator_identity(context=None)
    destination, destination_binding, _ = _destination(provider, identity)
    rows, selected, reasons, eligible, already, planned, next_cursor, limit, before = (
        _turn_candidates(storage, tenant_id, identity, config, max_calls)
    )
    effective = set(identity["expected_dimensions"])
    rubric_chars = sum(len(d.name) + len(d.description) for d in rubric.dimensions if d.name in effective)
    input_estimate = sum(math.ceil((len(turn.user_request_redacted or "") +
                    len(turn.final_response_redacted or "") + rubric_chars +
                    (len(counts.prompt_block()) if counts else 0)) / 4) + 400
                    for turn, counts in selected)
    return {
        "unit": "agent_turn", "provider": provider, "model": model,
        "toolEvidence": TOOL_EVIDENCE_MODE if tool_mode else "none",
        "nextMessageEvidence": NEXT_MESSAGE_MODE if next_mode else "none",
        "rubric": _rubric_summary(rubric, identity),
        "availableTurns": len(rows), "eligible": eligible,
        "notEvaluable": sum(reasons.values()), "notEvaluableReasons": dict(sorted(reasons.items())),
        "plannedCalls": len(selected), "plannedTurns": planned,
        "evidencePreview": [{
            "runId": turn.run_id, "turnId": turn.turn_id,
            "request": turn.user_request_redacted,
            "response": turn.final_response_redacted,
            "recordedToolEvidence": _judge_inputs(counts)["tool_evidence"],
            "nextUserMessage": _judge_inputs(counts)["next_message"],
        } for turn, counts in selected] if config.get("runId") is not None else [],
        "planFingerprint": _turn_plan_fingerprint(tenant_id, identity["evaluator_fingerprint"],
                                                    destination_binding, max_calls, limit, before, planned),
        "alreadyJudged": already, "maximumCalls": "all" if max_calls is None else max_calls,
        "scanLimit": limit, "hasMore": next_cursor is not None, "nextCursor": next_cursor,
        "estimatedInputTokens": input_estimate,
        "maximumOutputTokens": _output_maximum(provider, model, max_output, len(selected)),
        "estimatedMaximumCostUsd": (None if not _uses_public_list_price(provider) else
                                    compute_cost_usd(model, input_estimate,
                                                     _output_maximum(provider, model, max_output, len(selected)))),
        "upperStaticListPriceUsd": _upper_static_judge_cost(
            provider, model, max_output, rubric,
            [(turn.user_request_redacted or "", turn.final_response_redacted or "",
              *_judge_inputs(counts).values()) for turn, counts in selected],
        ),
        "costIsStaticEstimate": _uses_public_list_price(provider), "externalEgressRequired": True,
        "destination": destination,
    }


def _approved_trace_ids(config, evaluator_fingerprint, destination_binding, max_calls, eligible):
    fingerprint = config.get("planFingerprint")
    planned_traces = config.get("plannedTraces")
    if (
        not isinstance(fingerprint, str)
        or len(fingerprint) != 64
        or any(character not in "0123456789abcdef" for character in fingerprint)
        or not isinstance(planned_traces, list)
        or len(planned_traces) > _MAX_EVALUATION_TRACES
        or (max_calls is not None and len(planned_traces) > max_calls)
    ):
        raise ValueError("evaluator execution requires an approved preview")
    trace_ids = []
    for item in planned_traces:
        if (
            not isinstance(item, dict)
            or set(item) != {"traceId", "evidenceFingerprint"}
            or not isinstance(item["traceId"], str)
            or not item["traceId"]
            or len(item["traceId"].encode("utf-8")) > 256
            or not isinstance(item["evidenceFingerprint"], str)
            or len(item["evidenceFingerprint"]) != 64
        ):
            raise ValueError("invalid evaluator preview plan")
        trace_ids.append(item["traceId"])
    if len(set(trace_ids)) != len(trace_ids):
        raise ValueError("invalid evaluator preview plan")
    expected = _plan_fingerprint(evaluator_fingerprint, destination_binding, max_calls, planned_traces)
    if fingerprint != expected:
        raise ValueError("evaluator plan does not match the approved preview")
    eligible_by_id = {trace.trace_id: trace for trace in eligible}
    if any(
        item != _planned_trace(eligible_by_id[item["traceId"]])
        for item in planned_traces
        if item["traceId"] in eligible_by_id
    ) or any(item["traceId"] not in eligible_by_id for item in planned_traces):
        raise ValueError("evaluator preview plan is no longer current")
    return set(trace_ids)


def preview_evaluation(
    storage: Storage, *, tenant_id: str, config: dict[str, Any]
) -> dict[str, Any]:
    provider, model, max_calls, max_output, rubric = _validated_config(config)
    if config.get("unit") == "agent_turn":
        return _turn_preview(storage, tenant_id, config, provider, model, max_calls, max_output, rubric)
    traces, eligible, reasons = _selected(storage, tenant_id, config.get("traceId"))
    identity = _judge(
        _IdentityOnlyProvider(provider), model, rubric, max_output
    ).evaluator_identity(context=None)
    destination, destination_binding, _ = _destination(provider, identity)
    rubric_summary = _rubric_summary(rubric, identity)
    selected, already_judged = _pending(
        storage, eligible, identity, max_calls
    )
    planned_traces = [_planned_trace(trace) for trace in selected]
    effective_names = set(identity["expected_dimensions"])
    rubric_chars = sum(
        len(d.name) + len(d.description)
        for d in rubric.dimensions
        if d.name in effective_names
    )
    input_estimate = 0
    for trace in selected:
        input_estimate += math.ceil(
            (len(trace.prompt_redacted or "") + len(trace.response_redacted or "") + rubric_chars)
            / 4
        ) + 400
    output_maximum = _output_maximum(provider, model, max_output, len(selected))
    return {
        "provider": provider,
        "model": model,
        "rubric": rubric_summary,
        "availableTraces": len(traces),
        "eligible": len(traces) - sum(reasons.values()),
        "notEvaluable": sum(reasons.values()),
        "notEvaluableReasons": dict(sorted(reasons.items())),
        "plannedCalls": len(selected),
        "plannedTraces": planned_traces,
        "evidencePreview": [{
            "traceId": trace.trace_id,
            "prompt": trace.prompt_redacted,
            "response": trace.response_redacted,
        } for trace in selected] if config.get("traceId") is not None else [],
        "planFingerprint": _plan_fingerprint(
            identity["evaluator_fingerprint"], destination_binding, max_calls, planned_traces
        ),
        "alreadyJudged": already_judged,
        "maximumCalls": "all" if max_calls is None else max_calls,
        "estimatedInputTokens": input_estimate,
        "maximumOutputTokens": output_maximum,
        "estimatedMaximumCostUsd": (None if not _uses_public_list_price(provider) else
                                    compute_cost_usd(model, input_estimate, output_maximum)),
        "upperStaticListPriceUsd": _upper_static_judge_cost(
            provider, model, max_output, rubric,
            [(trace.prompt_redacted or "", trace.response_redacted or "", None)
             for trace in selected],
        ),
        "costIsStaticEstimate": _uses_public_list_price(provider),
        "externalEgressRequired": True,
        "destination": destination,
    }


def _provider(name: str):
    if not os.environ.get(_PROVIDER_KEYS[name]):
        raise ValueError(f"{_PROVIDER_KEYS[name]} is not configured")
    if name == "jev":
        if importlib.util.find_spec("typesafe_sdk") is None:
            raise ImportError("Install cognifity-verdict-eval[jev] to use Jev")
        return _IdentityOnlyProvider("jev")
    if name == "anthropic":
        from verdict_eval.providers import AnthropicAdapter
        return AnthropicAdapter(max_retries=1, sdk_max_retries=0)
    if name == "openai":
        from verdict_eval.providers import OpenAIAdapter
        return OpenAIAdapter(max_retries=1, sdk_max_retries=0)
    from verdict_eval.providers import GoogleAdapter
    return GoogleAdapter(max_retries=1)


def execute_evaluation(
    storage: Storage,
    *,
    tenant_id: str,
    config: dict[str, Any],
    confirm_external_egress: bool,
    provider=None,
) -> dict[str, Any]:
    with _EVALUATION_LOCK:
        return _execute_evaluation(
            storage,
            tenant_id=tenant_id,
            config=config,
            confirm_external_egress=confirm_external_egress,
            provider=provider,
        )


def _execute_evaluation(
    storage: Storage,
    *,
    tenant_id: str,
    config: dict[str, Any],
    confirm_external_egress: bool,
    provider=None,
) -> dict[str, Any]:
    if confirm_external_egress is not True:
        raise ValueError("external judge egress was not confirmed")
    provider_name, model, max_calls, _max_output, rubric = _validated_config(config)
    if config.get("unit") == "agent_turn":
        return _execute_turn_evaluation(storage, tenant_id, config, provider_name,
                                        model, max_calls, _max_output, rubric, provider)
    traces, eligible, reasons = _selected(storage, tenant_id, config.get("traceId"))
    preview_identity = _judge(
        _IdentityOnlyProvider(provider_name), model, rubric, _max_output
    ).evaluator_identity(context=None)
    _, destination_binding, _ = _destination(provider_name, preview_identity)
    approved_trace_ids = _approved_trace_ids(
        config, preview_identity["evaluator_fingerprint"], destination_binding, max_calls, eligible
    )
    judge = _judge(provider or _provider(provider_name), model, rubric, _max_output)
    identity = judge.evaluator_identity(context=None)
    if identity["evaluator_fingerprint"] != preview_identity["evaluator_fingerprint"]:
        raise ValueError("judge provider behavior changed after preview")
    from verdict.dashboard.app import evaluator_identity

    dashboard_identity = evaluator_identity({
        "evaluator_provider": identity["evaluator_provider"],
        "evaluator_config": identity["evaluator_config"],
        "evaluator_fingerprint": identity["evaluator_fingerprint"],
        "expected_dimensions": identity["expected_dimensions"],
        "rubric_name": identity["rubric_name"],
        "rubric_version": identity["rubric_version"],
        "judge_models": identity["judge_models"],
    })
    selected, already_judged = _pending(
        storage,
        eligible,
        identity,
        max_calls,
        approved_trace_ids,
    )
    completed = 0
    errors = 0
    stale = 0
    for trace in selected:
        current = storage.get_trace(trace.trace_id)
        if (current is None or not trace_tenant_matches(current.tenant_id, tenant_id) or
            _eligibility(current) is not None or
            _planned_trace(current) != _planned_trace(trace)):
            errors += 1
            continue
        evidence_fingerprint = trace_evaluation_fingerprint(current)
        try:
            if judge.evaluator_identity() != identity:
                raise ValueError("judge changed after approval")
            result = judge.judge(
                query=current.prompt_redacted or "",
                response=current.response_redacted or "",
                trace_id=trace.trace_id,
            )
            result.evaluated_trace_fingerprint = evidence_fingerprint
        except Exception as exc:
            result = Judgment(
                trace_id=trace.trace_id,
                status=JudgmentStatus.ERROR,
                error=redact_structure(str(exc)) or "judge error",
                evaluated_trace_fingerprint=evidence_fingerprint,
                **identity,
            )
        # Enqueueing a buffered write is not evidence that this exact result
        # persisted. Ordinary reads flush the buffer and apply current evidence
        # and owner checks; a prior compatible result cannot stand in for it.
        persisted = False
        try:
            storage.insert_judgment(result)
            persisted = any(
                row.judgment_id == result.judgment_id
                for row in storage.list_judgments_for_trace(trace.trace_id)
            )
        except Exception:
            # A storage error must not create a second write or provider call.
            persisted = False
        try:
            latest = storage.get_trace(trace.trace_id)
        except Exception:
            errors += 1
            continue
        if (latest is None or _eligibility(latest) is not None
                or trace_evaluation_fingerprint(latest) != evidence_fingerprint):
            stale += 1
        elif persisted and result.status is JudgmentStatus.COMPLETED:
            completed += 1
        else:
            errors += 1
    return {
        "availableTraces": len(traces),
        "eligible": len(eligible),
        "plannedCalls": len(selected),
        "alreadyJudged": already_judged,
        "completed": completed,
        "errors": errors,
        "stale": stale,
        "notEvaluable": sum(reasons.values()),
        "notEvaluableReasons": dict(sorted(reasons.items())),
        "evaluatorFingerprint": identity["evaluator_fingerprint"],
        "evaluatorId": dashboard_identity["id"],
        "rubric": _rubric_summary(rubric, identity),
    }


def _execute_turn_evaluation(storage, tenant_id, config, provider_name, model,
                             max_calls, max_output, rubric, provider):
    tool_mode, next_mode = _turn_modes(config)
    preview_identity = _judge(_IdentityOnlyProvider(provider_name), model, rubric,
                              max_output, tool_evidence=tool_mode,
                              next_message=next_mode).evaluator_identity(context=None)
    _, destination_binding, _ = _destination(provider_name, preview_identity)
    rows, selected, reasons, eligible, already, planned, next_cursor, limit, before = (
        _turn_candidates(storage, tenant_id, preview_identity, config, max_calls)
    )
    fingerprint = _turn_plan_fingerprint(tenant_id, preview_identity["evaluator_fingerprint"],
                                         destination_binding, max_calls, limit, before, planned)
    if (config.get("planFingerprint") != fingerprint or
        config.get("plannedTurns") != planned):
        raise ValueError("evaluator preview plan is no longer current")
    judge = _judge(provider or _provider(provider_name), model, rubric, max_output,
                   tool_evidence=tool_mode, next_message=next_mode)
    identity = judge.evaluator_identity(context=None)
    if identity["evaluator_fingerprint"] != preview_identity["evaluator_fingerprint"]:
        raise ValueError("judge provider behavior changed after preview")
    from verdict.dashboard.app import evaluator_identity
    dashboard_identity = evaluator_identity(identity)
    completed = errors = stale = in_progress = 0
    halted = False
    for turn, counts in selected:
        with storage.agent_turn_judge_guard(
            tenant_id, turn.run_id, turn.turn_id, identity["evaluator_fingerprint"],
        ) as acquired:
            if not acquired:
                in_progress += 1
                continue
            candidate = storage.get_agent_turn_evaluation_candidate(
                tenant_id, turn.run_id, turn.turn_id, identity["evaluator_fingerprint"],
                tool_evidence=tool_mode, next_message=next_mode,
            )
            current_counts = (
                candidate[2] if candidate is not None and (tool_mode or next_mode) else None
            )
            if (candidate is None or turn_evidence_reason(candidate[0]) is not None or
                (current_counts is not None and current_counts.unavailable_reason is not None) or
                any(redact_structure(value) != value for value in (
                    candidate[0].user_request_redacted,
                    candidate[0].final_response_redacted,
                    current_counts.prompt_block() if current_counts else None,
                ) if value is not None) or
                turn_evidence_fingerprint(candidate[0], current_counts) !=
                turn_evidence_fingerprint(turn, counts)):
                stale += 1
                continue
            if candidate[1] is JudgmentStatus.COMPLETED:
                already += 1
                continue
            try:
                if judge.evaluator_identity() != identity:
                    raise ValueError("judge changed after approval")
                dimensions = judge.score(query=turn.user_request_redacted or "",
                                         response=turn.final_response_redacted or "",
                                         **_judge_inputs(current_counts))
                record = AgentTurnJudgment(
                    tenant_id=tenant_id, run_id=turn.run_id, turn_id=turn.turn_id,
                    evidence_fingerprint=turn_evidence_fingerprint(turn, current_counts),
                    dimensions=dimensions,
                    **identity,
                )
            except JudgeCallsHalted:
                # Nothing was sent for this Turn, so nothing is recorded for it.
                halted = True
                break
            except Exception as exc:
                record = AgentTurnJudgment(
                    tenant_id=tenant_id, run_id=turn.run_id, turn_id=turn.turn_id,
                    evidence_fingerprint=turn_evidence_fingerprint(turn, current_counts),
                    status=JudgmentStatus.ERROR,
                    error=type(exc).__name__, **identity,
                )
            outcome = storage.save_agent_turn_judgment_if_current(record)
        if outcome == "saved":
            if record.status is JudgmentStatus.COMPLETED:
                completed += 1
            else:
                errors += 1
        elif outcome == "stale":
            stale += 1
        elif outcome == "already_error":
            # The retry still consumed a call and failed, even though the old
            # error slot is retained instead of rewritten.
            errors += 1
        elif outcome == "already_completed":
            already += 1
    return {
        "unit": "agent_turn", "toolEvidence": TOOL_EVIDENCE_MODE if tool_mode else "none",
        "nextMessageEvidence": NEXT_MESSAGE_MODE if next_mode else "none",
        "availableTurns": len(rows), "eligible": eligible,
        "plannedCalls": len(selected), "alreadyJudged": already,
        "completed": completed, "errors": errors, "stale": stale,
        "inProgress": in_progress, "halted": halted,
        "hasMore": next_cursor is not None, "nextCursor": next_cursor,
        "notEvaluable": sum(reasons.values()), "notEvaluableReasons": dict(sorted(reasons.items())),
        "evaluatorFingerprint": identity["evaluator_fingerprint"],
        "evaluatorId": dashboard_identity["id"], "rubric": _rubric_summary(rubric, identity),
    }


def _label_set(path: str | Path, rubric):
    source = Path(path).expanduser()
    if source.is_symlink() or not source.is_file() or source.stat().st_size > 10 * 1024 * 1024:
        raise ValueError("label set must be a bounded regular file")
    from verdict_eval.judge_health import load_sentinel_set
    set_name, examples = load_sentinel_set(source)
    if len(examples) > 500:
        raise ValueError("label set exceeds 500 examples")
    dimension_map = {dimension.name: dimension for dimension in rubric.dimensions}
    for example in examples:
        unknown = set(example.labels) - set(dimension_map)
        if unknown:
            raise ValueError("label set contains dimensions outside the rubric")
        for name in example.labels:
            if dimension_map[name].requires_context and not (example.context or "").strip():
                raise ValueError("context-required label has no context evidence")
    return set_name, examples


def _calibration_plan(path: str | Path, config: dict[str, Any]):
    provider_name, model, _max_calls, max_output, rubric = _validated_config(config)
    if config.get("toolEvidence") is not None:
        raise ValueError("calibration examples do not contain Agent Turn tool evidence")
    if config.get("nextMessageEvidence") is not None:
        raise ValueError("calibration examples do not contain next-message evidence")
    set_name, source_examples = _label_set(path, rubric)
    identity = _judge(
        _IdentityOnlyProvider(provider_name), model, rubric, max_output,
    ).evaluator_identity(context=None)
    production_dimensions = set(identity["expected_dimensions"])
    for example in source_examples:
        if set(example.labels) - production_dimensions:
            raise ValueError("label set contains dimensions absent from the production evaluator")
    # Dashboard Trace and Turn judging have no retrieved context. Keep the
    # calibration input and fingerprint on that same effective evidence path.
    examples = [replace(example, context=None) for example in source_examples]
    from verdict_eval.judge_health import sentinel_set_fingerprint

    plan = {
        "evaluator": identity["evaluator_fingerprint"],
        "setName": set_name,
        "setFingerprint": sentinel_set_fingerprint(examples),
    }
    fingerprint = hashlib.sha256(json.dumps(
        plan, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()
    return provider_name, model, max_output, rubric, set_name, examples, identity, fingerprint


def preview_calibration(*, path: str | Path, config: dict[str, Any]) -> dict[str, Any]:
    provider_name, model, max_output, _rubric, set_name, examples, identity, fingerprint = (
        _calibration_plan(path, config)
    )
    label_counts: Counter[str] = Counter()
    estimated_input = 0
    for example in examples:
        label_counts.update(example.labels.keys())
        estimated_input += math.ceil(
            (len(example.query) + len(example.response) + len(example.context or "")) / 4
        ) + 400
    maximum_output = _output_maximum(provider_name, model, max_output, len(examples))
    static_bound = _upper_static_judge_cost(
        provider_name, model, max_output, _rubric,
        [(example.query, example.response, None) for example in examples],
    )
    return {
        "setName": set_name,
        "examples": len(examples),
        "labelCounts": dict(sorted(label_counts.items())),
        "plannedCalls": len(examples),
        "estimatedMaximumCostUsd": (None if not _uses_public_list_price(provider_name) else
                                    compute_cost_usd(model, estimated_input, maximum_output)),
        "upperStaticListPriceUsd": static_bound,
        "externalEgressRequired": True,
        "rawLabelsPersisted": False,
        "planFingerprint": fingerprint,
        "destination": _destination(provider_name, identity)[0],
    }


def execute_calibration(
    storage: Storage,
    *,
    path: str | Path,
    config: dict[str, Any],
    confirm_external_egress: bool,
    minimum_examples: int = 30,
    agreement_threshold: float = 0.8,
    provider=None,
    tenant_id: str = LOCAL_TENANT,
) -> dict[str, Any]:
    if confirm_external_egress is not True:
        raise ValueError("external judge egress was not confirmed")
    provider_name, model, max_output, rubric, set_name, examples, identity, fingerprint = (
        _calibration_plan(path, config)
    )
    if config.get("planFingerprint") is not None and config["planFingerprint"] != fingerprint:
        raise ValueError("calibration plan does not match the approved preview")
    if "maxEstimatedUsd" in config:
        from verdict.dashboard.spend_limit import within_static_spend_limit

        bound = _upper_static_judge_cost(
            provider_name, model, max_output, rubric,
            [(example.query, example.response, None) for example in examples],
        )
        if not within_static_spend_limit(bound, config["maxEstimatedUsd"]):
            raise ValueError("calibration exceeds estimated-spend limit")
    from verdict_eval.judge_health import evaluate_judge_health
    judge = _judge(
        provider or _provider(provider_name), model, rubric, max_output,
    )
    if judge.evaluator_identity(context=None)["evaluator_fingerprint"] != (
        identity["evaluator_fingerprint"]
    ):
        raise ValueError("judge provider behavior changed after preview")
    health = evaluate_judge_health(
        judge,
        examples,
        set_name=set_name,
        minimum_examples=minimum_examples,
        agreement_threshold=agreement_threshold,
    )
    storage.insert_evaluator_health(replace(health, tenant_id=tenant_id))
    return {
        "setName": health.sentinel_set_name,
        "status": health.status.value,
        "correctExamples": health.correct_examples,
        "totalExamples": health.total_examples,
        "exampleAgreement": health.example_agreement,
        "exampleConfidenceLow": health.example_confidence_low,
        "exampleConfidenceHigh": health.example_confidence_high,
        "correctLabels": health.correct_labels,
        "totalLabels": health.total_labels,
        "labelAgreement": health.label_agreement,
        "errors": health.error_count,
        "evaluatorFingerprint": health.evaluator_fingerprint,
        "rawLabelsPersisted": False,
    }
