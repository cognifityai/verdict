"""Destination identity is a property of the client that will send the request."""

import json
import socket

import pytest
from verdict_eval.judge import Judge
from verdict_eval.providers import AnthropicAdapter, CompletionRequest, OpenAIAdapter


@pytest.fixture(autouse=True)
def prevent_egress(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("unexpected outbound connection")

    monkeypatch.setattr(socket, "getaddrinfo", unexpected)
    monkeypatch.setattr(socket.socket, "connect", unexpected)


@pytest.fixture(params=[OpenAIAdapter, AnthropicAdapter])
def adapter(request, monkeypatch):
    cls = request.param
    pytest.importorskip(cls.name)
    monkeypatch.delenv(cls.name.upper() + "_BASE_URL", raising=False)
    return cls


def identity(client):
    return Judge(client, "model").evaluator_identity()


def test_effective_client_destination_survives_environment_change(adapter, monkeypatch):
    key = adapter.name.upper() + "_BASE_URL"
    original = adapter(api_key="synthetic")
    default = str(original._client.base_url)
    monkeypatch.setenv(key, default.rstrip("/"))
    same = adapter(api_key="synthetic")
    monkeypatch.setenv(key, "https://gateway.invalid/v1")
    changed = adapter(api_key="synthetic")
    try:
        assert identity(original) == identity(same)
        assert identity(original)["evaluator_fingerprint"] != identity(changed)["evaluator_fingerprint"]
        assert "gateway.invalid" not in json.dumps(identity(changed))
    finally:
        for client in (original, same, changed):
            client._client.close()


def test_wire_equivalence_and_no_redirect(adapter, monkeypatch):
    sdk = pytest.importorskip(adapter.name)
    http = getattr(sdk._base_client, "httpx2", None) or sdk._base_client.httpx
    requests = []

    def respond(request):
        requests.append(str(request.url))
        return http.Response(307, headers={"location": "https://other.invalid/redirect"})

    key = adapter.name.upper() + "_BASE_URL"
    monkeypatch.setenv(key, "https://ignored.invalid")
    fingerprints = []
    for base in ("https://GATEWAY.invalid:443/path", "https://gateway.invalid/path/",
                 "https://gateway.invalid/path//", "https://gateway.invalid/Path",
                 "https://gateway.invalid:444/path", "http://gateway.invalid/path",
                 "https://gateway.invalid/a%2Fb", "https://gateway.invalid/a/b"):
        client = adapter(api_key="synthetic", base_url=base, max_retries=1, sdk_max_retries=0)
        with client._client:
            transport = client._client._client
            monkeypatch.setattr(transport, "_transport", http.MockTransport(respond))
            monkeypatch.setattr(transport, "_mounts", {})
            fingerprints.append(identity(client)["evaluator_fingerprint"])
            with pytest.raises(RuntimeError, match="HTTP 307") as error:
                client.complete(CompletionRequest("model", [{"role": "user", "content": "test"}]))
            assert error.value.status_code == 307
    assert len(requests) == len(fingerprints)
    assert requests[0] == requests[1]
    assert fingerprints[0] == fingerprints[1]
    assert len(set(requests)) == len(set(fingerprints)) == 7
    assert all("gateway.invalid" in url for url in requests)


@pytest.mark.parametrize("value", [
    "http://[::1]CANARY", "", "ftp://gateway.invalid", "https://user:CANARY@gateway.invalid",
    "https://gateway.invalid?key=CANARY", "http://gateway.invalid:CANARY",
    "https://gateway.invalid/#CANARY", "https://gateway.invalid:0",
    "https://gateway.invalid/%xy", "https://gateway.invalid/../b",
    "https://gateway.invalid/\\CANARY", "https://gateway.invalid/\tCANARY",
])
def test_invalid_destination_never_reaches_sdk(adapter, monkeypatch, value):
    monkeypatch.setenv(adapter.name.upper() + "_BASE_URL", value)
    with pytest.raises(ValueError, match="destination") as error:
        adapter(api_key="synthetic")
    assert "CANARY" not in str(error.value)


def test_custom_adapter_cannot_alias_a_different_destination():
    class Custom:
        name = "external"
        base_url = "https://gateway.invalid/path/CANARY"

    first = identity(Custom())
    Custom.base_url = "https://gateway.invalid/changed"
    assert first != identity(Custom())
    assert "CANARY" not in json.dumps(first)


def test_opaque_routing_cannot_claim_an_unbound_identity_or_dispatch():
    class Router:
        name = "remote"

        def complete(self, request):
            pytest.fail("unbound adapter was dispatched")

    with pytest.raises(ValueError, match="destination"):
        identity(Router())
    with pytest.raises(ValueError, match="destination"):
        Judge(Router(), "model").score(query="sample", response="answer")


def test_actual_native_client_cannot_be_retargeted_silently(adapter):
    client = adapter(api_key="synthetic")
    with client._client:
        original = identity(client)
        client._client.base_url = "https://other.invalid/route"
        with pytest.raises(ValueError, match="destination"):
            identity(client)
        with pytest.raises(ValueError, match="destination"):
            client.complete(CompletionRequest("model", []))
        assert "other.invalid" not in str(original)


def test_google_preview_and_sdk_resolve_the_same_custom_destination(monkeypatch):
    genai = pytest.importorskip("google.genai")
    from verdict.dashboard.evaluator_lab import _destination, _IdentityOnlyProvider
    from verdict_eval.providers import GoogleAdapter

    monkeypatch.delenv("GOOGLE_GEMINI_BASE_URL", raising=False)
    original = identity(_IdentityOnlyProvider("google"))
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", "https://fixture.invalid/CANARY")
    if "client_args" not in genai.types.HttpOptions.model_fields:
        with pytest.raises(ValueError, match="redirect controls") as error:
            GoogleAdapter(api_key="synthetic")
        assert "CANARY" not in str(error.value)
        return
    actual = GoogleAdapter(api_key="synthetic")
    try:
        expected = identity(_IdentityOnlyProvider("google"))
        assert actual._client._api_client._http_options.base_url == "https://fixture.invalid/CANARY/"
        assert identity(actual) == expected != original
        assert "CANARY" not in str((expected, _destination("google", expected)))
    finally:
        actual._client.close()
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", "true")
    with pytest.raises(ValueError, match="destination"):
        GoogleAdapter(api_key="synthetic")


@pytest.mark.parametrize("route", [
    "https://gateway.invalid/token/SECRET_ROUTE",
    "https://gateway.invalid/api_key=SECRET_ROUTE",
    "https://gateway.invalid/%73k-proj-" + "w" * 24,
    "https://sk-proj-" + "w" * 24 + ".invalid",
    "https://gateway.invalid/%2574oken%252fSECRET_ROUTE",
])
def test_secrets_in_a_host_or_path_are_rejected_before_client_creation(adapter, route, caplog):
    with pytest.raises(ValueError, match="destination") as exc:
        adapter(api_key="synthetic", base_url=route)
    assert "SECRET_ROUTE" not in str(exc.value) + caplog.text
    assert "w" * 24 not in str(exc.value) + caplog.text


def test_custom_gateway_error_does_not_repeat_the_request_path(adapter, monkeypatch):
    sdk = pytest.importorskip(adapter.name)
    http = getattr(sdk._base_client, "httpx2", None) or sdk._base_client.httpx
    client = adapter(api_key="synthetic", base_url="https://gateway.invalid/private-route",
                     max_retries=1, sdk_max_retries=0)
    requests = []

    def missing(request):
        requests.append(request.url.path)
        return http.Response(404, json={"error": {"message": "Missing " + request.url.path,
                                                  "type": "not_found_error"}})

    with client._client:
        transport = client._client._client
        monkeypatch.setattr(transport, "_transport", http.MockTransport(missing))
        monkeypatch.setattr(transport, "_mounts", {})
        with pytest.raises(RuntimeError, match="HTTP 404") as exc:
            client.complete(CompletionRequest("model", [{"role": "user", "content": "test"}]))
        assert len(requests) == 1
        assert "private-route" not in str(exc.value)
        assert exc.value.status_code == 404
