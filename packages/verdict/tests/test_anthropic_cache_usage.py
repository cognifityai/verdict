"""Anthropic capture records prompt-cache tokens and prices them.

Anthropic reports cache reads and cache writes separately from
``input_tokens``. Verdict stores input that includes them, as for other
providers, and prices each part at its own rate. These tests drive the real ``anthropic`` SDK through a mocked
HTTP transport, so the SDK's own response parsing and streaming helpers run.
"""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest
from test_provider_scalar_persistence import (
    _anthropic_mock_transport,
    _real_anthropic_client,
    _sqlite_client,
)
from verdict.pricing import anthropic_cache_cost_usd, compute_cost_usd

READ_TAG = "verdict.cached_input_tokens"
WRITE_TAG = "verdict.cache_write_input_tokens"

MODEL = "claude-sonnet-4-6"
CACHED_USAGE = {
    "input_tokens": 10,
    "output_tokens": 200,
    "cache_read_input_tokens": 9000,
    "cache_creation_input_tokens": 500,
}
# claude-sonnet-4-6 list price: $0.003 / 1K input, $0.015 / 1K output.
BASE_COST = 10 * 0.003 / 1000 + 200 * 0.015 / 1000
READ_COST = 9000 * 0.003 / 1000 * 0.1
WRITE_5M_COST = 500 * 0.003 / 1000 * 1.25
CACHED_COST = BASE_COST + READ_COST + WRITE_5M_COST
TOTAL_INPUT = 10 + 9000 + 500


def _message(model: str, usage: dict[str, object]) -> dict[str, object]:
    return {
        "id": "msg_cache", "type": "message", "role": "assistant", "model": model,
        "content": [{"type": "text", "text": "ok"}],
        "stop_reason": "end_turn", "stop_sequence": None, "usage": usage,
    }


def _sse(events: list[dict[str, object]]) -> httpx.Response:
    body = "".join(
        f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events
    )
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, content=body.encode(),
    )


def _responder(usage: dict[str, object], *, delta_usage: dict[str, object] | None = None):
    """Answer non-streaming and streaming requests with the given usage.

    In a stream, ``usage`` goes on ``message_start`` and ``delta_usage`` on
    ``message_delta``; by default the delta carries only the output count.
    """

    def respond(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content)
        model = payload["model"]
        if not payload.get("stream"):
            return httpx.Response(200, json=_message(model, usage))
        start = {**_message(model, {**usage, "output_tokens": 1}),
                 "content": [], "stop_reason": None}
        delta = delta_usage if delta_usage is not None else {
            "output_tokens": usage["output_tokens"]
        }
        return _sse([
            {"type": "message_start", "message": start},
            {"type": "content_block_start", "index": 0,
             "content_block": {"type": "text", "text": ""}},
            {"type": "content_block_delta", "index": 0,
             "delta": {"type": "text_delta", "text": "ok"}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta",
             "delta": {"stop_reason": "end_turn", "stop_sequence": None},
             "usage": delta},
            {"type": "message_stop"},
        ])

    return respond


def _call(provider, mode: str, model: str = MODEL) -> None:
    kwargs = {"model": model, "max_tokens": 16,
              "messages": [{"role": "user", "content": "hi"}]}
    if mode == "create":
        provider.messages.create(**kwargs)
    elif mode == "stream_true":
        for _ in provider.messages.create(stream=True, **kwargs):
            pass
    else:
        with provider.messages.stream(**kwargs) as stream:
            stream.get_final_message()


def _only_trace(storage):
    [trace] = storage.list_traces()
    return trace


def _cache_tags(trace) -> dict[str, str]:
    return {key: value for key, value in trace.tags.items() if "cache" in key}


MODES = ["create", "stream_true", "stream_helper"]


@pytest.mark.parametrize("mode", MODES)
def test_cache_tokens_are_recorded_and_priced(tmp_path, mode):
    with _real_anthropic_client(
        tmp_path, f"cache-{mode}", responder=_responder(CACHED_USAGE),
    ) as (_, provider, storage):
        _call(provider, mode)
        trace = _only_trace(storage)

    assert trace.input_tokens == TOTAL_INPUT
    assert trace.output_tokens == 200
    assert trace.finish_reason == "end_turn"
    assert _cache_tags(trace) == {READ_TAG: "9000", WRITE_TAG: "500"}
    assert trace.cost_usd == pytest.approx(CACHED_COST)


def test_async_create_records_and_prices_cache_tokens(tmp_path):
    anthropic = pytest.importorskip("anthropic")
    from verdict.instrumentors.anthropic import AnthropicInstrumentor

    verdict_client, storage = _sqlite_client(tmp_path, "cache-async")
    verdict_client.capture_content = False
    instrumentor = AnthropicInstrumentor(verdict_client)
    http_client = anthropic.DefaultAsyncHttpxClient(
        transport=_anthropic_mock_transport(anthropic, _responder(CACHED_USAGE))
    )

    async def run() -> None:
        provider = anthropic.AsyncAnthropic(
            api_key="test", base_url="http://provider.test/v1",
            max_retries=0, http_client=http_client,
        )
        await provider.messages.create(
            model=MODEL, max_tokens=16, messages=[{"role": "user", "content": "hi"}],
        )
        await http_client.aclose()

    instrumentor.install()
    try:
        asyncio.run(run())
        trace = _only_trace(storage)
    finally:
        instrumentor.uninstall()
        storage.close()

    assert trace.input_tokens == TOTAL_INPUT
    assert _cache_tags(trace) == {READ_TAG: "9000", WRITE_TAG: "500"}
    assert trace.cost_usd == pytest.approx(CACHED_COST)


@pytest.mark.parametrize("mode", ["stream_true", "stream_helper"])
def test_stream_delta_without_cache_fields_keeps_message_start_counts(tmp_path, mode):
    """The default responder's delta reports only output tokens."""
    with _real_anthropic_client(
        tmp_path, f"cache-delta-omits-{mode}", responder=_responder(CACHED_USAGE),
    ) as (_, provider, storage):
        _call(provider, mode)
        trace = _only_trace(storage)

    assert trace.input_tokens == TOTAL_INPUT
    assert _cache_tags(trace) == {READ_TAG: "9000", WRITE_TAG: "500"}


@pytest.mark.parametrize("mode", ["stream_true", "stream_helper"])
def test_stream_delta_cache_counts_are_cumulative(tmp_path, mode):
    """A later cumulative delta value replaces the message_start value."""
    start = {**CACHED_USAGE, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    delta = {"output_tokens": 200, "cache_read_input_tokens": 9000,
             "cache_creation_input_tokens": 500}
    with _real_anthropic_client(
        tmp_path, f"cache-delta-cumulative-{mode}",
        responder=_responder(start, delta_usage=delta),
    ) as (_, provider, storage):
        _call(provider, mode)
        trace = _only_trace(storage)

    assert trace.input_tokens == TOTAL_INPUT
    assert _cache_tags(trace) == {READ_TAG: "9000", WRITE_TAG: "500"}
    assert trace.cost_usd == pytest.approx(CACHED_COST)


@pytest.mark.parametrize("mode", MODES)
def test_one_hour_cache_writes_are_priced_at_twice_input(tmp_path, mode):
    usage = {**CACHED_USAGE, "cache_creation": {
        "ephemeral_5m_input_tokens": 200, "ephemeral_1h_input_tokens": 300,
    }}
    with _real_anthropic_client(
        tmp_path, f"cache-1h-{mode}", responder=_responder(usage),
    ) as (_, provider, storage):
        _call(provider, mode)
        trace = _only_trace(storage)

    write_cost = (200 * 1.25 + 300 * 2.0) * 0.003 / 1000
    assert _cache_tags(trace) == {READ_TAG: "9000", WRITE_TAG: "500"}
    assert trace.cost_usd == pytest.approx(BASE_COST + READ_COST + write_cost)


@pytest.mark.parametrize("mode", MODES)
def test_uncached_call_is_unchanged(tmp_path, mode):
    usage = {"input_tokens": 10, "output_tokens": 200}
    with _real_anthropic_client(
        tmp_path, f"uncached-{mode}", responder=_responder(usage),
    ) as (_, provider, storage):
        _call(provider, mode)
        trace = _only_trace(storage)

    assert trace.input_tokens == 10
    assert _cache_tags(trace) == {}
    assert trace.cost_usd == pytest.approx(BASE_COST)


@pytest.mark.parametrize("mode", MODES)
def test_zero_cache_counts_are_recorded_without_changing_cost(tmp_path, mode):
    usage = {**CACHED_USAGE, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}
    with _real_anthropic_client(
        tmp_path, f"zero-cache-{mode}", responder=_responder(usage),
    ) as (_, provider, storage):
        _call(provider, mode)
        trace = _only_trace(storage)

    assert trace.input_tokens == 10
    assert _cache_tags(trace) == {READ_TAG: "0", WRITE_TAG: "0"}
    assert trace.cost_usd == pytest.approx(BASE_COST)


# The SDK itself coerces ``True`` and ``"9000"`` to integers while parsing, so
# only values that survive SDK parsing are unusable on this path.
@pytest.mark.parametrize("bad", [-5, 1.5, None])
@pytest.mark.parametrize("mode", MODES)
def test_unusable_cache_counts_are_ignored_and_capture_completes(tmp_path, mode, bad):
    usage = {**CACHED_USAGE, "cache_read_input_tokens": bad,
             "cache_creation_input_tokens": bad,
             "cache_creation": {"ephemeral_1h_input_tokens": bad}}
    with _real_anthropic_client(
        tmp_path, f"bad-cache-{mode}", responder=_responder(usage),
    ) as (_, provider, storage):
        _call(provider, mode)
        trace = _only_trace(storage)

    assert trace.input_tokens == 10
    assert _cache_tags(trace) == {}
    assert trace.finish_reason == "end_turn"
    assert trace.cost_usd == pytest.approx(BASE_COST)


@pytest.mark.parametrize("mode", MODES)
def test_unknown_model_keeps_cache_evidence_without_a_price(tmp_path, mode):
    with _real_anthropic_client(
        tmp_path, f"unknown-model-{mode}", responder=_responder(CACHED_USAGE),
    ) as (_, provider, storage):
        _call(provider, mode, model="internal-proxy-model")
        trace = _only_trace(storage)

    assert trace.input_tokens == TOTAL_INPUT
    assert _cache_tags(trace) == {READ_TAG: "9000", WRITE_TAG: "500"}
    assert trace.cost_usd is None


@pytest.mark.parametrize("model", [
    "claude-opus-5-5",
    "us.anthropic.claude-opus-5-5-20261101-v1:0",
    "claude-opus-5-5@20261101",
])
def test_provider_prefixed_ids_use_the_model_cache_read_rate(tmp_path, model):
    """Bedrock and Vertex ids keep their base price and per-model read rate."""
    with _real_anthropic_client(
        tmp_path, "prefixed-model", responder=_responder(CACHED_USAGE),
    ) as (_, provider, storage):
        _call(provider, "create", model=model)
        trace = _only_trace(storage)

    base = compute_cost_usd(model, 10, 200)
    assert base is not None
    # claude-opus-5-5 reads cost 0.05x input ($0.004 / 1K), writes 1.25x.
    expected = base + 9000 * 0.004 / 1000 * 0.05 + 500 * 0.004 / 1000 * 1.25
    assert trace.cost_usd == pytest.approx(expected)


# 10 uncached input, 100,000 cache-read and 200 output tokens at $2 / $10 per
# million: Sonnet 5.5 reads cost 0.05x input, Sonnet 5 reads keep 0.1x.
SONNET_5_5_COST = 0.00002 + 0.002 + 100_000 * 0.002 / 1000 * 0.05
SONNET_5_COST = 0.00002 + 0.002 + 100_000 * 0.002 / 1000 * 0.1


@pytest.mark.parametrize(("model", "expected"), [
    ("claude-sonnet-5-5", SONNET_5_5_COST),
    ("anthropic.claude-sonnet-5-5", SONNET_5_5_COST),
    ("global.anthropic.claude-sonnet-5-5", SONNET_5_5_COST),
    ("claude-sonnet-5", SONNET_5_COST),
], ids=["sonnet-5-5", "bedrock", "bedrock-global", "sonnet-5"])
@pytest.mark.parametrize("mode", MODES)
def test_sonnet_5_5_cache_reads_use_the_published_rate(tmp_path, mode, model, expected):
    usage = {"input_tokens": 10, "output_tokens": 200,
             "cache_read_input_tokens": 100_000, "cache_creation_input_tokens": 0}
    with _real_anthropic_client(
        tmp_path, "sonnet-rate", responder=_responder(usage),
    ) as (_, provider, storage):
        _call(provider, mode, model=model)
        trace = _only_trace(storage)

    assert trace.cost_usd == pytest.approx(expected)


@pytest.mark.parametrize("bad", [True, "9000", -1, 1.5])
def test_non_sdk_usage_objects_with_unusable_counts_are_ignored(bad):
    """Wrapped or proxy clients may pass usage objects the SDK never parsed."""
    from verdict.instrumentors.anthropic import _cache_usage

    usage = SimpleNamespace(
        cache_read_input_tokens=bad, cache_creation_input_tokens=bad,
        cache_creation={"ephemeral_1h_input_tokens": bad},
    )
    assert _cache_usage(usage) == (None, None, None)
    assert _cache_usage(SimpleNamespace(input_tokens=1)) == (None, None, None)


def test_cache_cost_helper_contract():
    assert anthropic_cache_cost_usd(
        MODEL, cache_read_input_tokens=9000, cache_write_input_tokens=500,
    ) == pytest.approx(READ_COST + WRITE_5M_COST)
    # One-hour writes beyond the reported total are capped at the total.
    assert anthropic_cache_cost_usd(
        MODEL, cache_read_input_tokens=None, cache_write_input_tokens=100,
        cache_write_1h_input_tokens=400,
    ) == pytest.approx(100 * 0.003 / 1000 * 2.0)
    assert anthropic_cache_cost_usd(
        MODEL, cache_read_input_tokens=None, cache_write_input_tokens=None,
    ) is None
    assert anthropic_cache_cost_usd(
        "internal-proxy-model", cache_read_input_tokens=1, cache_write_input_tokens=1,
    ) is None
    assert anthropic_cache_cost_usd(
        MODEL, cache_read_input_tokens=-1, cache_write_input_tokens=0,
    ) is None


@pytest.mark.parametrize("mode", MODES)
def test_report_counts_captured_cache_tokens_without_double_pricing(tmp_path, mode):
    """The dashboard Report reads the captured trace through its existing fields."""
    from verdict.dashboard.app import build_bundle

    with _real_anthropic_client(
        tmp_path, f"report-{mode}", responder=_responder(CACHED_USAGE),
    ) as (_, provider, storage):
        _call(provider, mode)
        _only_trace(storage)

    scope = build_bundle(tmp_path / f"report-{mode}.db")["managementReport"]["scope"]
    assert scope["inputTokens"] == TOTAL_INPUT
    assert scope["totalTokens"] == TOTAL_INPUT + 200
    assert scope["cachedInputTokens"] == 9000
    # Cache writes are not cache hits, so they count as uncached input.
    assert scope["uncachedInputTokens"] == 10 + 500
    assert scope["inputBreakdownKnownCalls"] == 1
    assert scope["costUsd"] == pytest.approx(CACHED_COST)
