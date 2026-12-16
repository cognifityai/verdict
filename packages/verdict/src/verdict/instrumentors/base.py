"""Base class shared by every Verdict instrumentor."""

from __future__ import annotations

import abc
import asyncio
import inspect
import logging
import time
from datetime import datetime, timezone
from functools import wraps
from typing import TYPE_CHECKING, Any

from verdict.redaction import sanitize_error_text, sanitize_trace
from verdict.schema import Trace
from verdict.trace_facts import RESPONSE_TOOL_CALLS_TAG

if TYPE_CHECKING:
    from verdict.client import VerdictClient


log = logging.getLogger("verdict.instrumentors")


def is_verdict_wrapt_wrapper(obj: object, *, owner: object | None = None) -> bool:
    """Return True only for wrappers installed by Verdict instrumentors.

    Provider SDK methods may carry their own ``__wrapped__`` attributes from
    decorators/overloads. Those are not Verdict wrappers and must not cause us
    to skip installation or unwrap SDK-native functions on shutdown.
    """
    try:
        import wrapt
    except ImportError:
        return False

    if not isinstance(obj, (wrapt.FunctionWrapper, wrapt.BoundFunctionWrapper)):
        return False

    wrapper = getattr(obj, "_self_wrapper", None)
    wrapper_owner = getattr(wrapper, "__self__", None)
    if owner is not None:
        return wrapper_owner is owner

    owner_cls = type(wrapper_owner)
    return owner_cls.__module__.startswith("verdict.instrumentors.")


def apply_routing_context(client: VerdictClient, trace: Trace) -> None:
    """Stamp tenant_id (from client config) and session_id / user_id_hash (from
    the per-request contextvars) onto a freshly built trace.

    Best-effort: routing metadata is never worth crashing a request over.
    """
    try:
        trace.tenant_id = getattr(client, "tenant_id", None)
        trace.service_name = getattr(client, "service_name", "")
        trace.environment = getattr(client, "environment", "")
        # Imported lazily to avoid an import cycle (client imports instrumentors).
        from verdict.client import (
            _claim_model_call_correlation_id,
            get_context_intent_key,
            get_context_session_id,
            get_context_user_id_hash,
            get_context_workload,
        )

        correlation_id = _claim_model_call_correlation_id()
        if correlation_id is not None:
            trace.trace_id = correlation_id

        sid = get_context_session_id()
        if sid is not None:
            trace.session_id = sid
        uid = get_context_user_id_hash()
        if uid is not None:
            trace.user_id_hash = uid
        workload = get_context_workload()
        if workload is not None:
            trace.tags = {**trace.tags, "verdict.workload": workload}
        intent_key = get_context_intent_key()
        if intent_key is not None:
            trace.tags = {**trace.tags, "verdict.intent_key": intent_key}

        from verdict.agent import current_agent_trace_context

        agent_context = current_agent_trace_context()
        if agent_context is not None:
            trace.tenant_id = agent_context.tenant_id
            trace.session_id = agent_context.session_id
            trace.tags = {**trace.tags, "verdict.agent_run_id": agent_context.run_id}
            trace._verdict_agent_context = agent_context  # type: ignore[attr-defined]

        # Automatic provider/manual-span correlation is deliberately one-way.
        # Multiple provider traces can share one manual parent, so choosing one
        # Trace as a reverse SpanRecord.trace_id owner would be lossy.
        from verdict.trace import current_span

        parent_span = current_span()
        if parent_span is not None:
            trace.parent_span_id = parent_span.span_id
    except Exception:
        pass


def persist_trace(client: VerdictClient, trace: Trace) -> None:
    """Persist a provider trace; parent_span_id already carries correlation."""
    if trace.tenant_id is None and client.tenant_id is not None:
        trace.tenant_id = client.tenant_id
    # Provider response fields are filled after Trace.__post_init__, so repeat
    # the schema guard at the final synchronous persistence boundary.
    trace.normalize_scalars()
    from verdict.agent import trace_agent_context
    from verdict.agent_transport import StorageCaptureSink

    agent_context = trace_agent_context(trace)
    if agent_context is not None:
        try:
            delattr(trace, "_verdict_agent_context")
        except AttributeError:
            pass
        if not agent_context.sampled:
            return
        if agent_context.capture(trace):
            return
        # The normalized Agent stream cannot resume after an ambiguous append:
        # doing so could persist a sequence gap. Preserve the canonical provider
        # Trace independently instead of discarding all later LLM telemetry.
    sink = client._capture_sink
    if sink is not None:
        sink.capture_trace(trace)
    elif client.storage is not None:
        StorageCaptureSink(client.storage).capture_trace(trace)
    else:
        raise RuntimeError("Verdict capture transport is unavailable")


def should_sample_trace(instrumentor: object, trace: Trace) -> bool:
    """Apply one run decision, otherwise preserve instrumentor sampling."""
    from verdict.agent import trace_agent_context

    agent_context = trace_agent_context(trace)
    if agent_context is not None:
        return agent_context.sampled
    return bool(instrumentor._should_sample())  # type: ignore[attr-defined]


def _warn_persistence_failure_once(
    client: VerdictClient,
    trace: Trace,
    exc: BaseException,
) -> None:
    """Emit one non-sensitive warning for each provider/backend/error class."""
    provider = trace.provider if isinstance(trace.provider, str) else type(trace.provider).__name__
    target = client._capture_sink or client.storage
    client.runtime_metrics.warn_capture_failure_once(
        log,
        evidence=f"a {provider or 'unknown-provider'} trace",
        target=target,
        error=exc,
    )


def safe_persist_trace(client: VerdictClient, trace: Trace) -> None:
    """Sanitize and persist telemetry without raising into provider calls."""
    started = time.perf_counter()
    failed = False
    try:
        trace.error = sanitize_error_text(
            trace.error,
            capture_content=client.capture_content,
            mode=client.redaction_mode,  # type: ignore[arg-type]
            secret=client.redaction_secret,
        )
        sanitize_trace(
            trace,
            mode=client.redaction_mode,  # type: ignore[arg-type]
            secret=client.redaction_secret,
        )
        persist_trace(client, trace)
    except Exception as exc:
        failed = True
        client.runtime_metrics.record_dropped()
        _warn_persistence_failure_once(client, trace, exc)
    finally:
        client.runtime_metrics.record_capture(
            (time.perf_counter() - started) * 1000.0,
            failed=failed,
        )


class StreamIterator:
    """Keep the SDK cursor across loop breaks. Only its end settles capture."""

    _iterator: Any = None
    _finalize_on_iteration = True

    def __iter__(self):
        return self

    def __next__(self):
        try:
            if self._iterator is None:
                self._iterator = iter(self._inner)
            item = next(self._iterator)
        except StopIteration:
            if self._finalize_on_iteration:
                self._finalize()
            raise
        except Exception as exc:
            self._iteration_failed(exc)
            raise
        if not self._finalized:
            self._on_chunk(item)
        return item

    def _iteration_failed(self, exc: BaseException) -> None:
        if self._error is None:
            self._error = f"{type(exc).__name__}: {exc}"
        if self._finalize_on_iteration:
            self._finalize()


class AsyncStreamIterator:
    """Async cursor for the same stream owners, including task cancellation."""

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            if self._iterator is None:
                self._iterator = aiter(self._inner)
            item = await anext(self._iterator)
        except StopAsyncIteration:
            if self._finalize_on_iteration:
                self._finalize()
            raise
        except (asyncio.CancelledError, Exception) as exc:
            self._iteration_failed(exc)
            raise
        if not self._finalized:
            self._on_chunk(item)
        return item


def _native_envelope(value: Any) -> bool:
    return (type(value).__module__.startswith(("openai.", "anthropic."))
            and callable(getattr(value, "_parse", None))
            and hasattr(value, "http_response"))


def buffered_output(trace: Trace, response: Any) -> Any:
    """Observe a buffered SDK model without invoking the caller's post-parser."""
    if not _native_envelope(response):
        return response
    trace.ended_at = datetime.now(timezone.utc)
    # A lazy response belongs to its reader. Never call read() on its behalf.
    if not response.http_response.is_stream_consumed:
        return None
    try:
        # Both SDKs populate the public cache and run typed validators in
        # parse(), outside this synchronous, per-response conversion.
        return response._parse()
    except Exception:
        # Preserve the native exception for the application's own parse().
        trace.error = "SDK response decoding failed"
        return None


def capture_stream(owner: Any) -> Any:
    """Keep the native raw envelope and let its cache own one captured stream."""
    raw = owner._inner
    if not _native_envelope(raw):
        return owner
    parse = raw._parse

    @wraps(parse)
    def parse_stream(*args, **kwargs):
        if kwargs.get("to") is not None:
            return parse(*args, **kwargs)
        try:
            owner._inner = parse(*args, **kwargs)
        except Exception:
            owner._error = "SDK stream decoding failed"
            owner._finalize()
            raise
        return owner

    raw._parse = parse_stream
    # Some native envelopes also permit close before parsing or exhaustion.
    close = getattr(raw, "close", None)
    if close is not None:
        if inspect.iscoroutinefunction(close):
            @wraps(close)
            async def finish_async(*args, **kwargs):
                try:
                    return await close(*args, **kwargs)
                finally:
                    owner._finalize()
            raw.close = finish_async
        else:
            @wraps(close)
            def finish(*args, **kwargs):
                try:
                    return close(*args, **kwargs)
                finally:
                    owner._finalize()
            raw.close = finish
    return raw


def normalize_finish_reason(raw: object) -> str | None:
    """Normalize a provider finish-reason into a lowercase member name.

    Different SDKs report finish reasons differently:
      - Anthropic: plain strings like "end_turn"
      - OpenAI: plain strings like "stop"
      - Google: enum values whose ``str()`` is "FinishReason.STOP"

    This strips any "ClassName." enum prefix and lowercases the result so
    downstream code has a comparable token. It does NOT attempt to unify the
    provider vocabularies themselves (e.g. "end_turn" vs "stop").

    Returns None for None/empty input.
    """
    if raw is None:
        return None
    # Prefer the enum member's ``.name`` when present (handles enum instances
    # regardless of how their ``__str__`` is defined).
    name = getattr(raw, "name", None)
    if isinstance(name, str) and name:
        return name.lower()
    text = str(raw)
    if not text:
        return None
    # Strip a leading "ClassName." enum-style prefix (take the last segment).
    if "." in text:
        text = text.rsplit(".", 1)[-1]
    text = text.strip()
    if not text:
        return None
    return text.lower()


def record_response_tool_calls(trace: Trace, count: int) -> None:
    """Record how many client tool calls a completed provider response contained.

    Zero is recorded too: it is what lets an empty reply count as blank rather
    than as a call captured before this fact existed. The count is metadata, so
    it is kept even when content capture is off.
    """
    trace.tags = {**trace.tags, RESPONSE_TOOL_CALLS_TAG: str(max(count, 0))}


def decide_persist(raised: bool, should_sample: bool) -> tuple[bool, bool]:
    """Decide whether to persist a trace and whether it is an error trace.

    Centralizes the control-flow rule shared by every provider wrapper:
      - On exception (``raised`` True): always persist, marked as an error.
        Sampling is bypassed so failures are never dropped.
      - On success (``raised`` False): persist only if sampled, never an error.

    Returns ``(should_persist, is_error)``.
    """
    if raised:
        return True, True
    return should_sample, False


class BaseInstrumentor(abc.ABC):
    """Shared lifecycle for all instrumentors.

    Subclasses must declare `name` and implement `available`, `install`, `uninstall`.
    """

    name: str = ""

    def __init__(self, client: VerdictClient) -> None:
        self.client = client
        self._installed: bool = False
        self._disabled: bool = False

    def _safe_persist(self, trace: Trace) -> None:
        """Persist through the single non-raising instrumentor sink."""
        if self._disabled:
            return
        safe_persist_trace(self.client, trace)

    @abc.abstractmethod
    def available(self) -> bool:
        """Return True if the underlying SDK is importable in this process."""

    @abc.abstractmethod
    def install(self) -> None:
        """Patch the target SDK. Idempotent."""

    @abc.abstractmethod
    def uninstall(self) -> None:
        """Reverse the patch. Idempotent."""
