import copy
import hashlib
import json

import pytest
from verdict.dashboard.app import evaluator_identity
from verdict.schema import Judgment, Trace
from verdict.storage import InMemoryStorage, SQLiteStorage
from verdict_eval.judge import Judge, JudgeEnsemble, Rubric, RubricDimension
from verdict_eval.providers import FakeProvider, OpenAIAdapter

from packages.verdict.tests.judgment_fixtures import insert_current_judgment

RUBRIC = Rubric("tiny", "v1", (RubricDimension("novel", "Identify the shape."),))
ANSWER = '{"novel":{"reasoning":"ok","verdict":"PASS"}}'


def test_two_clients_same_model_do_not_share_an_endpoint(monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://first.example/v1")
    a = OpenAIAdapter(api_key="synthetic")
    first = Judge(a, "unknown").evaluator_identity()
    monkeypatch.setenv("OPENAI_BASE_URL", "https://second.example/v1")
    b = OpenAIAdapter(api_key="synthetic")
    second = Judge(b, "unknown").evaluator_identity()
    assert first == Judge(a, "unknown").evaluator_identity()
    assert first["evaluator_fingerprint"] != second["evaluator_fingerprint"]
    assert "private" not in json.dumps(first)
    a._client.base_url = "https://third.example/v1/"
    with pytest.raises(ValueError, match="destination changed"):
        Judge(a, "unknown").evaluator_identity()


@pytest.mark.parametrize("memory", [True, False])
def test_persisted_definition_recomputes_and_disagrees_loudly(tmp_path, memory):
    storage = InMemoryStorage() if memory else SQLiteStorage(str(tmp_path / "state.db"))
    storage.insert_trace(Trace(trace_id="t", tenant_id="one"))
    provider = FakeProvider(ANSWER)
    provider.name = "opaque-vendor"
    panel = JudgeEnsemble([Judge(provider, "new-model", RUBRIC), Judge(provider, "other", RUBRIC)])
    judgment = panel.judge(query="first", response="reply", trace_id="t")
    insert_current_judgment(storage, judgment)
    row = storage.list_judgments_for_trace("t")[0]
    definition = row.evaluator_config["definition"]
    assert definition["components"][1]["rubric"][0]["description"] == "Identify the shape."
    assert definition["components"][0]["system_prompt"]
    encoded = json.dumps(dict(reversed(list(definition.items()))), sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(encoded.encode()).hexdigest() == row.evaluator_fingerprint
    assert row.evaluator_fingerprint == panel.judge(query="other", response="different").evaluator_fingerprint
    assert evaluator_identity(vars(row))["definitionStatus"] == "exact"
    for field, value in (("rubric_version", "changed"), ("evaluator_fingerprint", "a"*64)):
        corrupt = copy.deepcopy(row)
        setattr(corrupt, field, value)
        with pytest.raises(ValueError):
            storage.insert_judgment(corrupt)
    corrupt = copy.deepcopy(row)
    corrupt.evaluator_config["definition"]["components"][0]["system_prompt"] = "wrong"
    with pytest.raises(ValueError):
        storage.insert_judgment(corrupt)
    storage.close()


def test_sensitive_definition_withheld_without_changing_instructions(tmp_path):
    calls = []
    def boundary(request):
        calls.append(request)
        return ANSWER
    provider = FakeProvider(boundary)
    secret = "hidden-fixture@example.com"
    judge = Judge(provider, "rare", Rubric("tiny", "1", (RubricDimension("novel", secret),)))
    judgment = judge.judge(query="test", response="test", trace_id="x")
    assert secret in calls[0].messages[1]["content"]
    path = tmp_path / "store.db"
    storage = SQLiteStorage(str(path))
    storage.insert_trace(Trace(trace_id="x"))
    insert_current_judgment(storage, judgment)
    read = storage.list_judgments_for_trace("x")[0]
    api = evaluator_identity(vars(read))
    assert api["definitionStatus"] == "digest_only"
    assert secret not in json.dumps(api)
    storage.close()
    assert secret.encode() not in path.read_bytes()


def test_legacy_records_are_never_backfilled():
    assert evaluator_identity(vars(Judgment()))["definitionStatus"] == "missing"
    historical = Judgment(evaluator_fingerprint="a" * 64, evaluator_provider="legacy",
                          judge_models=["new"], expected_dimensions=["dim"])
    assert evaluator_identity(vars(historical))["definitionStatus"] == "fingerprint_only"
    assert historical.evaluator_config == {}


def test_invalid_historical_fingerprint_is_incomplete():
    old = Judgment(evaluator_fingerprint="broken-fp", evaluator_provider="other",
                   judge_models=["unknown"], expected_dimensions=["unknown"])
    view = evaluator_identity(vars(old))
    assert view["definitionStatus"] == "missing"
    assert not view["complete"]
    assert "incomplete" in view["label"]


def test_litellm_judgment_requires_a_fixed_destination(monkeypatch):
    import sys
    from types import SimpleNamespace

    from verdict_eval.providers import LiteLLMAdapter

    monkeypatch.setitem(sys.modules, "litellm", SimpleNamespace())
    monkeypatch.setenv("VERDICT_LITELLM_API_BASE", "https://one.example/v1")
    with pytest.raises(ValueError, match="destination fingerprint"):
        Judge(LiteLLMAdapter(), "openai/new", RUBRIC).judge(query="q", response="a")


def test_historical_custom_config_named_definition_keeps_its_meaning(tmp_path):
    storage = SQLiteStorage(str(tmp_path / "old.db"))
    storage.insert_trace(Trace(trace_id="custom"))
    config = {"definition": {"revision": "custom1"}}
    historical = Judgment(trace_id="custom", evaluator_config=config, evaluator_fingerprint="a"*64)
    insert_current_judgment(storage, historical)
    read = storage.list_judgments_for_trace("custom")[0]
    assert read.evaluator_config == config
    assert evaluator_identity(vars(read))["definitionStatus"] == "fingerprint_only"
    storage.close()


@pytest.mark.parametrize("name", ["anthropic", "openai"])
def test_sdk_query_and_path_normalization_matches_preview(name, monkeypatch):
    pytest.importorskip(name)
    from verdict.dashboard.evaluator_lab import _destination, _IdentityOnlyProvider
    from verdict_eval.providers import AnthropicAdapter

    fingerprints = []
    for path in ("/v1/", "/v1//"):
        monkeypatch.setenv(name.upper()+"_BASE_URL", "https://127.0.0.1:18881"+path)
        provider = (AnthropicAdapter if name == "anthropic" else OpenAIAdapter)(api_key="synthetic")
        try:
            actual = Judge(provider, "u").evaluator_identity()
            preview = Judge(_IdentityOnlyProvider(name), "u").evaluator_identity()
            assert actual == preview
            assert "CANARY" not in json.dumps([preview, _destination(name, preview)])
            fingerprints.append(actual["evaluator_fingerprint"])
        finally:
            provider._client.close()
    assert len(set(fingerprints)) == 2


@pytest.mark.parametrize("endpoint", [
    "https://user:raw-private@first.example/v1", "https://first.example/v1?key=private-value",
])
def test_definition_does_not_relax_native_endpoint_validation(endpoint, monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.setenv("OPENAI_BASE_URL", endpoint)
    with pytest.raises(ValueError, match="without credentials, query or fragment"):
        OpenAIAdapter(api_key="synthetic")


def test_memory_completion_cache_does_not_trust_corrupt_definition():
    storage = InMemoryStorage()
    storage.insert_trace(Trace(trace_id="memory-definition"))
    result = Judge(FakeProvider(ANSWER), "offline", RUBRIC).judge(
        query="q", response="r", trace_id="memory-definition")
    insert_current_judgment(storage, result)
    assert storage.has_completed_judgment(result.trace_id, result.evaluator_fingerprint)
    storage._judgments[result.judgment_id].evaluator_config["definition"]["system_prompt"] += " Changed."
    assert not storage.has_completed_judgment(result.trace_id, result.evaluator_fingerprint)
    storage.close()


def test_buffered_definition_validation_precedes_queue_acknowledgement(tmp_path):
    from verdict.storage.buffered import BufferedStorage

    storage = BufferedStorage(SQLiteStorage(str(tmp_path / "buffered-definition.db")))
    try:
        storage.insert_trace(Trace(trace_id="buffered-definition"))
        result = Judge(FakeProvider(ANSWER), "offline", RUBRIC).judge(
            query="q", response="r", trace_id="buffered-definition")
        result.evaluator_config["definition"]["system_prompt"] += " Changed."
        with pytest.raises(ValueError, match="definition or fingerprint"):
            storage.insert_judgment(result)
        storage.flush()
        assert storage.list_judgments_for_trace(result.trace_id) == []
    finally:
        storage.close()
