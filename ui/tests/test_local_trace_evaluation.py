"""Local SDK ownership through the native evaluation and storage paths."""

import multiprocessing
import os
from contextlib import ExitStack
from dataclasses import replace

import httpx
import pytest
import verdict
from test_evaluator_lab import CountingProvider, _config, _trace
from verdict.dashboard.evaluator_lab import execute_evaluation, preview_evaluation
from verdict.monitor_inputs import LOCAL_TENANT
from verdict.storage import InMemoryStorage, PostgresStorage, SQLiteStorage

from packages.verdict.tests._postgres_test_safety import isolated_test_dsn, validate_test_dsn


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def local_store(request, tmp_path):
    with ExitStack() as stack:
        if request.param == "postgres":
            dsn, reason = validate_test_dsn(
                os.environ.get("VERDICT_TEST_POSTGRES_DSN"), allow_any_database=False,
            )
            if dsn is None:
                pytest.skip(reason)
            store = PostgresStorage(stack.enter_context(isolated_test_dsn(dsn)))
        elif request.param == "sqlite":
            store = SQLiteStorage(str(tmp_path / "local.db"))
        else:
            store = InMemoryStorage()
        stack.callback(store.close)
        yield store


@pytest.mark.parametrize("stored_tenant", [None, "", LOCAL_TENANT, "named-a"])
@pytest.mark.parametrize("single", [False, True])
def test_local_ownership_agrees_at_preview_execution_and_result(local_store, stored_tenant, single):
    tenant = "named-a" if stored_tenant == "named-a" else LOCAL_TENANT
    local_store.insert_trace(replace(_trace("selected"), tenant_id=stored_tenant))
    local_store.insert_trace(replace(_trace("foreign"), tenant_id="named-b"))
    config = {**_config(), **({"traceId": "selected"} if single else {})}
    preview = preview_evaluation(local_store, tenant_id=tenant, config=config)
    assert [row["traceId"] for row in preview["plannedTraces"]] == ["selected"]
    provider = CountingProvider()
    result = execute_evaluation(
        local_store, tenant_id=tenant,
        config={**config, "planFingerprint": preview["planFingerprint"],
                "plannedTraces": preview["plannedTraces"]},
        provider=provider, confirm_external_egress=True,
    )
    assert (result["completed"], result["errors"], provider.calls) == (1, 0, 1)
    assert len(local_store.list_latest_judgments_for_evaluator(
        tenant, result["evaluatorFingerprint"],
    )) == 1
    assert local_store.list_latest_judgments_for_evaluator(
        "named-b", result["evaluatorFingerprint"],
    ) == []
    assert preview_evaluation(local_store, tenant_id=tenant, config=config)["alreadyJudged"] == 1
    assert local_store.get_trace("selected").tenant_id == stored_tenant


def test_foreign_selection_is_rejected_without_judge_egress(local_store):
    local_store.insert_trace(replace(_trace("foreign"), tenant_id="named-a"))
    config = {**_config(), "traceId": "foreign"}
    preview = preview_evaluation(local_store, tenant_id=LOCAL_TENANT, config=config)
    assert preview["plannedCalls"] == 0
    provider = CountingProvider()
    result = execute_evaluation(
        local_store, tenant_id=LOCAL_TENANT,
        config={**config, "planFingerprint": preview["planFingerprint"],
                "plannedTraces": preview["plannedTraces"]},
        provider=provider, confirm_external_egress=True,
    )
    assert result["completed"] == 0
    assert provider.calls == 0
    assert local_store.list_judgments_for_trace("foreign") == []


def _default_sdk_capture_and_evaluation(tmp_path):
    from openai import OpenAI

    path = str(tmp_path / "sdk.db")

    def respond(request):
        return httpx.Response(200, json={
            "id": "chatcmpl-local", "object": "chat.completion", "created": 1,
            "model": "synthetic-model", "choices": [{"index": 0,
                "message": {"role": "assistant", "content": "Eight."}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        })

    verdict.init(storage="sqlite:///" + path, instrumentors=["openai"],
                 capture_content=True, buffered_writes=False)
    try:
        with OpenAI(api_key="synthetic", base_url="http://provider.test/v1", max_retries=0,
                    http_client=httpx.Client(transport=httpx.MockTransport(respond))) as client:
            client.chat.completions.create(model="synthetic-model", messages=[
                {"role": "user", "content": "What is three plus five?"},
            ])
    finally:
        verdict.shutdown()
    store = SQLiteStorage(path)
    try:
        [trace] = store.list_traces(tenant_id=LOCAL_TENANT)
        assert trace.tenant_id is None
        config = {**_config(), "traceId": trace.trace_id}
        preview = preview_evaluation(store, tenant_id=LOCAL_TENANT, config=config)
        assert preview["plannedCalls"] == 1
        provider = CountingProvider()
        result = execute_evaluation(
            store, tenant_id=LOCAL_TENANT,
            config={**config, "planFingerprint": preview["planFingerprint"],
                    "plannedTraces": preview["plannedTraces"]},
            provider=provider, confirm_external_egress=True,
        )
        assert (result["completed"], result["errors"], provider.calls) == (1, 0, 1)
        assert len(store.list_judgments_for_trace(trace.trace_id)) == 1
    finally:
        store.close()


def test_default_sdk_capture_can_be_evaluated_without_setting_a_tenant(tmp_path):
    # Provider patch state from other tests must not stand in for cold SDK init.
    child = multiprocessing.get_context("spawn").Process(
        target=_default_sdk_capture_and_evaluation, args=(tmp_path,),
    )
    child.start()
    child.join(timeout=30)
    if child.is_alive():
        child.terminate()
        child.join(timeout=5)
    assert child.exitcode == 0
