"""Use real SDK return objects, intercepting only provider HTTP."""

from __future__ import annotations

import asyncio
import inspect
import json
from contextlib import AsyncExitStack
from typing import Any

import httpx
import pytest
from test_provider_scalar_persistence import (
    _provider_response,
    _real_anthropic_client,
    _real_async_anthropic_client,
    _real_async_openai_client,
    _real_openai_client,
)
from verdict.storage import SQLiteStorage

_CHAT = {"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "Say OK"}]}


async def _resolve(value):
    return await value if inspect.isawaitable(value) else value


@pytest.mark.parametrize("endpoint", ["chat", "responses", "messages"])
@pytest.mark.parametrize(("stream", "pause"), [(False, False), (True, False), (True, True)])
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
async def test_default_raw_parse_is_cached_and_durable(
    tmp_path, endpoint, stream, pause, asynchronous, enabled,
):
    requests = []

    def reply(request):
        requests.append(request.url.path)
        return _provider_response(request)

    if endpoint == "messages":
        client = _real_async_anthropic_client if asynchronous else _real_anthropic_client
    else:
        client = _real_async_openai_client if asynchronous else _real_openai_client
    async with AsyncExitStack() as stack:
        context = client(tmp_path, "raw", responder=reply, capture_content=enabled)
        if asynchronous:
            _, provider, storage = await stack.enter_async_context(context)
        else:
            _, provider, storage = stack.enter_context(context)
        if endpoint == "responses" and not hasattr(provider, endpoint):
            pytest.skip("SDK predates Responses")
        resource = provider.chat.completions if endpoint == "chat" else getattr(provider, endpoint)
        options = dict(_CHAT)
        if endpoint == "responses":
            options = {"model": "gpt-4o-mini", "input": "Say OK"}
        elif endpoint == "messages":
            options.update(model="claude-test", max_tokens=20)
        raw = await _resolve(resource.with_raw_response.create(**options, stream=stream))
        assert raw.status_code == 200
        assert type(raw).__module__.split(".")[0] in ("openai", "anthropic")
        assert not raw._parsed_by_type
        assert len(storage.list_traces()) == (0 if stream else 1)
        result = await _resolve(raw.parse())
        assert await _resolve(raw.parse()) is result
        if stream:
            assert not storage.list_traces()
            if pause:
                if asynchronous:
                    async for _ in result:
                        break
                    # Allow async generator cleanup to run before resuming.
                    await asyncio.sleep(0)
                    await asyncio.sleep(0)
                else:
                    for _ in result:
                        break
                assert not storage.list_traces()
            chunks = [chunk async for chunk in result] if asynchronous else list(result)
            assert chunks
            await _resolve(result.close())
            await _resolve(result.close())
            if hasattr(raw, "close"):
                await _resolve(raw.close())
        else:
            assert result.usage is not None
    assert len(requests) == 1
    reopened = SQLiteStorage(str(tmp_path / "raw.db"))
    try:
        [trace] = reopened.list_traces()
        assert trace.input_tokens == 2
        assert trace.output_tokens == (3 if endpoint == "responses" or (
            endpoint == "messages" and stream) else 1)
        assert trace.finish_reason == {
            "chat": "stop", "messages": "end_turn", "responses": "completed",
        }[endpoint]
        assert trace.tags["verdict.response_tool_calls"] == "0"
        assert trace.error is None
        if enabled:
            assert trace.response_redacted.startswith("OK")
            assert "example.com" not in trace.response_redacted
        else:
            assert trace.response_redacted is None
    finally:
        reopened.close()


@pytest.mark.parametrize("raw", [False, True])
def test_typed_chat_defers_application_parsing(tmp_path, raw):
    from pydantic import BaseModel, model_validator

    events = []

    class Answer(BaseModel):
        value: int

        @model_validator(mode="after")
        def record_validation(self):
            events.append(self.value)
            return self

    def reply(request):
        body = _provider_response(request).json()
        body["choices"][0]["message"]["content"] = json.dumps({"value": 9})
        return httpx.Response(200, json=body)

    with _real_openai_client(tmp_path, "typed", responder=reply, capture_content=True) as (
        _, provider, storage,
    ):
        resource = provider.chat.completions
        if raw:
            resource = resource.with_raw_response
        if not hasattr(resource, "parse"):
            pytest.skip("SDK predates Chat parse")
        response = resource.parse(**_CHAT, response_format=Answer)
        if raw:
            assert events == []
            parsed = response.parse()
            assert response.parse() is parsed
        else:
            parsed = response
        assert events == [9]
        assert parsed.choices[0].message.parsed.value == 9
        [trace] = storage.list_traces()
        assert (trace.input_tokens, trace.output_tokens) == (2, 1)
        assert json.loads(trace.response_redacted) == {"value": 9}


@pytest.mark.parametrize("sample_rate", [0.0, 1.0])
def test_raw_decode_error_preserves_native_failure_and_records_no_body(tmp_path, sample_rate):
    def broken(request):
        return httpx.Response(200, content=b"private-broken-body",
                              headers={"content-type": "application/json"})

    with _real_openai_client(tmp_path, "broken", responder=broken, capture_content=True,
                             sample_rate=sample_rate) as (_, provider, storage):
        raw = provider.chat.completions.with_raw_response.create(**_CHAT)
        with pytest.raises(json.JSONDecodeError):
            raw.parse()
        [trace] = storage.list_traces()
        assert trace.error and "private-broken-body" not in trace.error
        assert trace.response_redacted is None
        assert trace.ended_at is not None


def test_raw_custom_type_does_not_replace_native_default_or_persist_twice(tmp_path):
    with _real_openai_client(tmp_path, "alternate", capture_content=True) as (_, provider, store):
        raw = provider.chat.completions.with_raw_response.create(**_CHAT)
        custom = raw.parse(to=dict[str, Any])
        assert custom["choices"][0]["message"]["content"] == "OK"
        assert raw.parse().choices[0].message.content == "OK"
        assert raw.parse(to=dict[str, Any]) is custom
        [trace] = store.list_traces()
        assert trace.response_redacted == "OK"


@pytest.mark.parametrize("before_parse", [False, True])
async def test_raw_envelope_close_marks_partial_without_draining(tmp_path, before_parse):
    async with _real_async_anthropic_client(tmp_path, "early") as (_, provider, store):
        raw = await provider.messages.with_raw_response.create(**_CHAT, max_tokens=12, stream=True)
        if not hasattr(raw, "close"):
            pytest.skip("SDK predates envelope close")
        if not before_parse:
            stream = await _resolve(raw.parse())
            await anext(stream)
        await _resolve(raw.close())
        await _resolve(raw.close())
        if not before_parse:
            await stream.close()
        [trace] = store.list_traces()
        assert trace.tags["verdict.stream_completion"] == "partial"
        assert trace.finish_reason is None
        assert trace.output_tokens in (0, None)


def test_raw_parse_after_uninstall_cannot_write_to_replacement(tmp_path):
    with _real_openai_client(tmp_path, "late") as (_, provider, store):
        raw = provider.chat.completions.with_raw_response.create(**_CHAT, stream=True)
        assert not store.list_traces()
    with _real_openai_client(tmp_path, "other") as (_, _, other):
        assert list(raw.parse())
        assert not other.list_traces()
    old = SQLiteStorage(str(tmp_path / "late.db"))
    try:
        assert not old.list_traces()
    finally:
        old.close()


def test_usage_is_observed_before_the_caller_changes_the_returned_chunk(tmp_path):
    with _real_openai_client(tmp_path, "usage") as (_, provider, store):
        raw = provider.chat.completions.with_raw_response.create(
            **_CHAT, stream=True, stream_options={"include_usage": True},
        )
        for chunk in raw.parse():
            if chunk.usage:
                assert (chunk.usage.prompt_tokens, chunk.usage.completion_tokens) == (2, 1)
                chunk.usage.prompt_tokens = 31
                chunk.usage.completion_tokens = 24
        [trace] = store.list_traces()
        assert (trace.input_tokens, trace.output_tokens) == (2, 1)


@pytest.mark.parametrize("messages", [False, True])
def test_transport_failure_after_usage_retains_observations_and_error(tmp_path, messages):
    import verdict
    from test_provider_scalar_persistence import _anthropic_transport_module
    from verdict.monitoring import trace_monitor_units

    sdk = pytest.importorskip("anthropic" if messages else "openai")
    http = _anthropic_transport_module(sdk)
    attempts = []

    class Interrupted(http.SyncByteStream):
        def __iter__(self):
            yield self.body
            raise http.ReadTimeout("timeout after usage")

    def reply(request):
        attempts.append(request.url.path)
        stream = Interrupted()
        body = _provider_response(request).content
        stream.body = body.partition(b"event: message_stop" if messages else b"data: [DONE]")[0]
        return http.Response(200, headers={"content-type": "text/event-stream"}, stream=stream)

    db = tmp_path / "timeout.db"
    verdict.init(storage=f"sqlite:///{db}", instrumentors=[sdk.__name__], capture_content=True)
    try:
        with http.Client(transport=http.MockTransport(reply)) as client:
            factory = sdk.Anthropic if messages else sdk.OpenAI
            provider = factory(api_key="test", base_url="http://provider.test/v1",
                               http_client=client, max_retries=0)
            api = provider.messages if messages else provider.chat.completions
            options = {"max_tokens": 8} if messages else {"stream_options": {"include_usage": True}}
            raw = api.with_raw_response.create(**_CHAT, stream=True, **options)
            with pytest.raises((sdk.APITimeoutError, http.ReadTimeout)):
                list(raw.parse())
    finally:
        verdict.shutdown()
    assert len(attempts) == 1
    reopened = SQLiteStorage(str(db))
    try:
        [trace] = reopened.list_traces()
        assert trace.error and trace.response_redacted.startswith("OK")
        assert (trace.input_tokens, trace.output_tokens) == (2, 3 if messages else 1)
        assert trace.finish_reason == ("end_turn" if messages else "stop")
        [unit] = trace_monitor_units([trace])
        assert unit.metrics["provider_error"]
        assert "response_empty" not in unit.metrics
    finally:
        reopened.close()
