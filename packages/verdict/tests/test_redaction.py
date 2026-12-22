
import json
import random
import re
import string
from copy import deepcopy
from datetime import datetime, timezone

import pytest
import verdict.redaction as redaction_module
from verdict.redaction import (
    redact,
    redact_messages,
    redact_structure,
    sanitize_agent_event_attributes,
    sanitize_error_text,
    sanitize_trace,
)

from packages.verdict.tests.judgment_fixtures import insert_current_judgment


def test_redact_messages_string_content():
    """raw_messages with string content must be redacted (PII must not leak into
    the stored structured payload even when content capture is on)."""
    out = redact_messages([{"role": "user", "content": "email jane@acme.com or call 415-555-0100"}])
    assert "jane@acme.com" not in out[0]["content"]
    assert "<EMAIL>" in out[0]["content"]
    assert "<PHONE>" in out[0]["content"]


def test_redact_messages_block_content_and_preserves_structure():
    msgs = [{"role": "assistant", "content": [
        {"type": "text", "text": "SSN 123-45-6789"},
        {"type": "image", "url": "keep-me"},
    ]}]
    out = redact_messages(msgs)
    assert "123-45-6789" not in out[0]["content"][0]["text"]
    assert "<SSN>" in out[0]["content"][0]["text"]
    # non-text blocks pass through untouched
    assert out[0]["content"][1] == {"type": "image", "url": "keep-me"}


def test_redact_messages_recurses_through_provider_structures():
    """P0-1: structured provider payloads are part of the content boundary.

    OpenAI tool arguments, Anthropic tool inputs/results, message metadata, and
    malformed mixed lists must not retain canary PII merely because it is not in
    a top-level ``content`` or ``text`` field.
    """
    canaries = [
        "nested@example.com",
        "123-45-6789",
        "4111 1111 1111 1111",
        "203.0.113.42",
        "2001:db8:ac1d:5eed::cafe",
        "https://example.com/private",
        "415-555-0199",
    ]
    messages = [{
        "role": "assistant",
        "content": [
            {
                "type": "tool_use",
                "name": "lookup_customer",
                "input": {
                    "email": canaries[0],
                    "identity": {"ssn": canaries[1], "card": canaries[2]},
                },
            },
            {
                "type": "tool_result",
                "content": [
                    {
                        "type": "text",
                        "text": f"IPs {canaries[3]} and {canaries[4]}: timeout",
                    },
                    {"mixed": [canaries[5], 7, None, {"phone": canaries[6]}]},
                ],
            },
        ],
        "tool_calls": [{
            "id": "call-1",
            "type": "function",
            "function": {
                "name": "notify",
                "arguments": json.dumps({
                    "email": canaries[0],
                    "phone": canaries[6],
                    "peer": f"{canaries[4]}:443: refused",
                }),
            },
        }],
        "metadata": {
            "audit_note": f"contact {canaries[0]} from {canaries[4]}: unavailable"
        },
    }]

    out = redact_messages(messages)
    serialized = json.dumps(out, sort_keys=True)

    for canary in canaries:
        assert canary not in serialized
    assert messages[0]["content"][0]["input"]["email"] == canaries[0]


def test_redact_messages_does_not_mutate_input():
    msgs = [{"role": "user", "content": "user@a.co"}]
    redact_messages(msgs)
    assert msgs[0]["content"] == "user@a.co"  # original untouched


def test_redact_messages_non_list_returns_none():
    assert redact_messages("not a list") is None
    assert redact_messages(None) is None


def test_redact_messages_drops_unknown_fields_and_fails_closed_on_malformed_values():
    class SecretObject:
        def __str__(self):
            return "object-secret@example.com"

    cyclic = {}
    cyclic["self"] = cyclic
    messages = [
        {"role": "user", "content": [SecretObject(), cyclic], "unknown": "drop@example.com"},
        "malformed@example.com",
    ]

    out = redact_messages(messages)
    serialized = json.dumps(out)

    assert "drop@example.com" not in serialized
    assert "object-secret@example.com" not in serialized
    assert "malformed@example.com" not in serialized
    # The cyclic container is multiply referenced and therefore cannot be
    # represented as a JSON tree without traversal-order dependence.
    assert out[0]["content"] == ["<REDACTED>", "<REDACTED>"]
    assert out[1] == {"role": "unknown", "content": "<REDACTED>"}


def test_recursive_hash_mode_uses_configured_secret():
    out = redact_structure(
        {"tool": {"arguments": ["hash-me@example.com"]}},
        mode="hash",
        secret="test-secret",
    )

    serialized = json.dumps(out)
    assert "hash-me@example.com" not in serialized
    assert "<EMAIL:" in serialized


def test_openai_json_tool_arguments_remain_valid_after_url_redaction():
    messages = [{
        "role": "assistant",
        "tool_calls": [{
            "type": "function",
            "function": {
                "name": "fetch",
                "arguments": json.dumps({"url": "https://example.com/private", "count": 2}),
            },
        }],
    }]

    out = redact_messages(messages)
    arguments = out[0]["tool_calls"][0]["function"]["arguments"]

    assert json.loads(arguments) == {"url": "<URL>", "count": 2}


def test_json_tool_arguments_apply_sensitive_field_semantics() -> None:
    messages = [{
        "role": "assistant",
        "tool_calls": [{
            "type": "function",
            "function": {
                "name": "login",
                "arguments": json.dumps({
                    "password": "opaque-json-canary",
                    "input_tokens": 12,
                }),
            },
        }],
    }]

    output = redact_messages(messages)
    arguments = output[0]["tool_calls"][0]["function"]["arguments"]
    assert json.loads(arguments) == {"password": "<SECRET>", "input_tokens": 12}


def test_recursive_redaction_fuzzes_arbitrary_json_shapes_without_mutation():
    rng = random.Random(20260815)
    canaries = [
        "fuzz@example.com",
        "123-45-6789",
        "4111111111111111",
        "203.0.113.99",
        "https://example.com/fuzz",
        "415-555-0101",
    ]

    def generate(depth=0):
        if depth >= 5 or rng.random() < 0.35:
            return rng.choice([None, True, 17, 3.5, rng.choice(canaries), "safe"])
        if rng.random() < 0.5:
            return [generate(depth + 1) for _ in range(rng.randrange(4))]
        return {f"key-{index}": generate(depth + 1) for index in range(rng.randrange(4))}

    for _ in range(200):
        value = {"generated": generate(), "forced": rng.choice(canaries)}
        original = deepcopy(value)
        sanitized = redact_structure(value)
        serialized = json.dumps(sanitized, sort_keys=True)
        for canary in canaries:
            assert canary not in serialized
        assert value == original


def test_larger_internal_redaction_budget_does_not_change_the_public_default():
    value = {"payload": "x" * 1_000_001}

    assert redact_structure(value) == "<REDACTED>"
    assert redact_structure(value, _max_characters=1_100_000) == value
    assert redact_structure(value) == "<REDACTED>"


def test_recursive_redaction_rejects_shared_dag_nodes_without_retraversal(monkeypatch):
    """Shared Python graphs fail closed instead of expanding at JSON storage."""
    shared = {"email": "shared@example.com"}
    for _ in range(18):
        shared = {"left": shared, "right": shared}

    redact_calls = 0
    real_redact = redaction_module.redact

    def counting_redact(*args, **kwargs):
        nonlocal redact_calls
        redact_calls += 1
        return real_redact(*args, **kwargs)

    monkeypatch.setattr(redaction_module, "redact", counting_redact)
    sanitized = redaction_module.redact_structure(shared)

    assert sanitized == {"left": "<REDACTED>", "right": "<REDACTED>"}
    assert redact_calls < 100


def test_ipv6_redaction_consumes_mapped_and_scoped_addresses_completely():
    cases = {
        "client ::ffff:203.0.113.42 connected": "client <IPV6> connected",
        "host fe80::1%eth0 down": "host <IPV6> down",
        "peer [2001:db8::1] ready": "peer [<IPV6>] ready",
    }

    for raw, expected in cases.items():
        assert redact(raw) == expected


def test_ipv6_redaction_preserves_surrounding_periods_without_leaking_the_address():
    cases = {
        "Connection from 2001:db8::1.": "Connection from <IPV6>.",
        "Peer ...2001:db8:85a3::8a2e:370:7334...": "Peer ...<IPV6>...",
        "Hosts 2001:db8::1, 2001:db8::2.": "Hosts <IPV6>, <IPV6>.",
        "Mapped ::ffff:203.0.113.42.": "Mapped <IPV6>.",
        "Scoped fe80::1%eth0.": "Scoped <IPV6>.",
        "Dotted scope fe80::1%eth0.1.": "Dotted scope <IPV6>.",
    }

    for raw, expected in cases.items():
        assert redact(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "Error: cannot reach 2001:db8::1: timeout",
            "Error: cannot reach <IPV6>: timeout",
        ),
        (
            "dial tcp 2001:db8::1:5432: connect refused",
            "dial tcp <IPV6>: connect refused",
        ),
        (
            "mapped ::ffff:203.0.113.42: refused",
            "mapped <IPV6>: refused",
        ),
        (
            "bare host-port 2001:db8::1:54321",
            "bare host-port <IPV6>:54321",
        ),
        (
            "two peers 2001:db8::1: then 2001:db8::2: done",
            "two peers <IPV6>: then <IPV6>: done",
        ),
    ],
)
def test_ipv6_redaction_preserves_non_address_colon_suffixes(raw, expected):
    assert redact(raw) == expected


def test_ipv6_hash_mode_hashes_only_the_valid_address_before_a_colon_suffix():
    address = "2001:db8:ac1d:5eed::cafe"

    output = redact(
        f"peer={address}:54321",
        mode="hash",
        secret="test-secret",
    )

    assert output is not None
    assert address not in output
    assert "ac1d:5eed::cafe" not in output
    assert output.startswith("peer=<IPV6:")
    assert output.endswith(">:54321")


def test_generated_ipv6_boundaries_preserve_suffixes_without_leaking_tails():
    import ipaddress

    rng = random.Random(20260821)
    suffixes = ("", ".", ".5", ": timeout", ":54321")

    for _ in range(200):
        address = ipaddress.IPv6Address(rng.getrandbits(128)).exploded
        hextets = address.split(":")
        for suffix in suffixes:
            output = redact(f"peer {address}{suffix}")
            assert output == f"peer <IPV6>{suffix}"
            for start in range(len(hextets) - 2):
                assert ":".join(hextets[start:]) not in output


def test_ipv6_redaction_does_not_corrupt_namespaced_source_code():
    examples = [
        "Use std::vector<int> v; then call v::size()",
        "In Rust: use std::collections::HashMap;",
        "PHP uses Foo::bar() and Perl can use Package::symbol",
        "dead::beef::codec()",
        "face::feed::detail",
        "a::b::c::Widget",
        "cafe::babe::f00d()",
    ]

    for source in examples:
        assert redact(source) == source


def test_hash_mode_hashes_the_complete_mapped_or_scoped_ipv6_token():
    for address in ("::ffff:203.0.113.42", "fe80::1%eth0"):
        output = redact(f"address={address}", mode="hash", secret="test-secret")
        assert address not in output
        assert "<IPV6:" in output
        assert "%eth0" not in output
        assert ".0.113.42" not in output


def test_ipv6_hash_mode_preserves_sentence_punctuation_outside_the_hash():
    address = "::ffff:203.0.113.42"

    output = redact(f"address={address}.", mode="hash", secret="test-secret")
    bare = redact(f"address={address}", mode="hash", secret="test-secret")

    assert output is not None
    assert bare is not None
    assert address not in output
    assert output.startswith("address=<IPV6:")
    assert output.endswith(">.")
    assert output == f"{bare}."


def test_redacted_mapping_key_collisions_preserve_every_entry_deterministically():
    first = {"a@x.com": {"value": 1}, "b@y.com": {"value": 2}}
    second = {"b@y.com": {"value": 2}, "a@x.com": {"value": 1}}

    sanitized_first = redact_structure(first)
    sanitized_second = redact_structure(second)

    assert sanitized_first == sanitized_second
    assert len(sanitized_first) == 2
    assert sorted(item["value"] for item in sanitized_first.values()) == [1, 2]
    assert all("@" not in key for key in sanitized_first)


def test_shared_graph_output_is_small_deterministic_and_not_aliased():
    leaf = {"email": "shared@example.com"}
    shared = leaf
    for _ in range(22):
        shared = {"left": shared, "right": shared}

    first = redact_structure(shared)
    second = redact_structure(shared)
    encoded = json.dumps(first, sort_keys=True)

    assert first == second
    assert "shared@example.com" not in encoded
    assert len(encoded.encode("utf-8")) < 100_000
    if isinstance(first, dict) and isinstance(first.get("left"), dict):
        assert first["left"] is not first["right"]


def test_cycle_and_shared_node_redaction_is_independent_of_mapping_order():
    root = {}
    shared = {"back": root, "data": "safe"}
    root["shared"] = shared

    first = redact_structure({"root": root, "other": {"shared": shared}})
    second = redact_structure({"other": {"shared": shared}, "root": root})

    assert first == second
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_sqlite_labeling_export_contains_only_sanitized_content(tmp_path):
    import sqlite3

    from verdict.schema import Trace
    from verdict.storage.sqlite import SQLiteStorage

    from scripts.sample_to_label import _write_rows, from_sqlite

    db_path = tmp_path / "export.db"
    out_path = tmp_path / "labels.jsonl"
    email_canary = "export-secret@example.com"
    ipv6_canary = "2001:db8:ac1d:5eed::cafe"
    storage = SQLiteStorage(str(db_path))
    trace = Trace(
        provider="custom",
        prompt_redacted="initial safe prompt",
        response_redacted="initial safe response",
    )
    storage.insert_trace(trace)
    storage.close()

    # Simulate a row persisted before storage-boundary redaction existed. This
    # isolates the exporter; inserting the canary through SQLiteStorage would
    # only prove that the earlier storage sink works.
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            "UPDATE traces SET prompt_redacted=?, response_redacted=? "
            "WHERE trace_id=?",
            (
                f"Prompt for {email_canary} from {ipv6_canary}: timeout",
                f"Response for {email_canary} via {ipv6_canary}:54321",
                trace.trace_id,
            ),
        )

    rows, skipped = from_sqlite(str(db_path), 10, "recent")
    assert skipped == 0
    assert ipv6_canary in rows[0]["query"]
    assert email_canary in rows[0]["response"]
    assert _write_rows(str(out_path), rows) == 1
    exported = out_path.read_text()
    assert email_canary not in exported
    assert ipv6_canary not in exported
    assert "ac1d:5eed::cafe" not in exported


def test_redact_email():
    out = redact("Email me at user@example.com please.")
    assert "<EMAIL>" in out
    assert "user@example.com" not in out


def test_redact_ssn():
    out = redact("My SSN is 123-45-6789.")
    assert "<SSN>" in out
    assert "123-45-6789" not in out


def test_redact_credit_card():
    # Luhn-valid PAN (test Visa 4111 1111 1111 1111) IS redacted. (The previous
    # fixture used 4012 1234 5678 9010, which is NOT Luhn-valid and was only
    # caught by the old over-eager regex.)
    out = redact("Card: 4111 1111 1111 1111 exp soon.")
    assert "<CREDIT_CARD>" in out
    assert "4111" not in out


def test_credit_card_non_luhn_not_redacted():
    """A 16-digit non-card run (e.g. an order id) must survive untouched — the
    old regex destroyed these irreversibly."""
    out = redact("Order id 1234567890123456 shipped.")
    assert "<CREDIT_CARD>" not in out
    assert "1234567890123456" in out


def test_credit_card_luhn_valid_15_digit_amex():
    # 15-digit Amex test number, Luhn-valid.
    out = redact("Amex 3782 822463 10005 on file.")
    assert "<CREDIT_CARD>" in out
    assert "3782" not in out


def test_credit_card_hash_mode_only_luhn():
    # Hash mode also gates on Luhn: valid card hashed, non-card left as-is.
    out = redact(
        "card 4111111111111111 vs id 1234567890123456",
        mode="hash",
        secret="topsecret",
    )
    assert "<CREDIT_CARD:" in out
    assert "4111111111111111" not in out
    assert "1234567890123456" in out


def test_redact_phone():
    out = redact("Call (415) 555-0199 anytime.")
    assert "<PHONE>" in out
    assert "555-0199" not in out


def test_redact_url():
    out = redact("See https://example.com/secret/path for details.")
    assert "<URL>" in out


def test_clock_time_is_not_misclassified_as_ipv6():
    assert redact("Meeting at 12:34:56 UTC") == "Meeting at 12:34:56 UTC"


def test_compressed_ipv6_is_redacted_after_address_validation():
    assert redact("Host 2001:db8::1 responded") == "Host <IPV6> responded"


def test_hash_mode():
    out = redact("My email is foo@example.com", mode="hash", secret="topsecret")
    assert "<EMAIL:" in out
    assert "foo@example.com" not in out
    # Same input → same hash with same secret
    out2 = redact("My email is foo@example.com", mode="hash", secret="topsecret")
    assert out == out2


def test_redact_none_passes_through():
    assert redact(None) is None


def test_redact_multiple_in_one_string():
    out = redact("Hi user@a.co and 415-555-0100, your SSN 123-45-6789 is unsafe.")
    assert "<EMAIL>" in out
    assert "<PHONE>" in out
    assert "<SSN>" in out


def test_redact_is_linear_on_pathological_text():
    """`redact` must not backtrack quadratically on attacker-controlled text.

    Both probes are free of `@` and `:`, so no pattern can legitimately match;
    every candidate start must therefore fail in constant time.
    """
    import time

    for probe in ("1." * 32000, "a" * 64000):
        start = time.perf_counter()
        redact(probe)
        elapsed = time.perf_counter() - start
        assert elapsed < 2.0, (
            f"redact() took {elapsed:.1f}s on {len(probe)} chars; "
            "a candidate matcher is backtracking quadratically"
        )


def test_assignment_scan_is_linear_on_pathological_escaping():
    import time

    probes = (
        ("a" + "\\" * 512) * 1000,
        "api_key" + "\\" * 256_000 + '"' + ":" + "\\" * 256_000,
    )
    for probe in probes:
        start = time.perf_counter()
        redact(probe)
        elapsed = time.perf_counter() - start
        assert elapsed < 2.0, (
            f"redact() took {elapsed:.1f}s on {len(probe)} escaped characters"
        )


def test_colon_free_text_never_enters_ipv6_candidate_search(monkeypatch):
    """A necessary delimiter must gate the permissive IPv6 candidate regex."""

    class UnexpectedIPv6Search:
        def sub(self, *_args, **_kwargs):
            raise AssertionError("IPv6 candidate search ran without a colon")

    monkeypatch.setitem(
        redaction_module._PATTERNS,
        "IPV6",
        UnexpectedIPv6Search(),
    )

    probe = "a" * 64_000
    assert redact(probe) == probe


def test_email_redaction_is_linear_when_malformed_text_contains_at_signs():
    """An at-sign must not re-enable the old quadratic candidate search."""
    import time

    for probe in ("a" * 64_000 + "@", "患" * 64_000 + "@"):
        start = time.perf_counter()
        assert redact(probe) == probe
        elapsed = time.perf_counter() - start
        assert elapsed < 0.1, (
            f"redact() took {elapsed:.3f}s on malformed {len(probe)}-char email"
        )


def test_email_scanner_redacts_long_and_adjacent_addresses_without_leaking_heads():
    long_address = f"{'x' * 512}@example.com"

    assert redact(long_address) == "<EMAIL>"
    adjacent = redact("a@b.co+c@d.co")
    assert adjacent == "<EMAIL><EMAIL>"
    assert "@" not in adjacent


def test_ipv6_redaction_boundaries_are_unchanged_by_the_candidate_bound():
    """Lock the redact/keep decision either side of the IPV6 candidate bound.

    Bounding the candidate length must not change which tokens reach
    `IPv6Address` validation. Every case here is a form whose handling is
    unambiguous; `dead::beef`-style hex words are deliberately excluded because
    their current over-redaction is a separate open defect, not behaviour worth
    enshrining.
    """
    expected = {
        # Real addresses — must be fully consumed, including mapped IPv4
        # tails, scope IDs and bracketed forms.
        "client ::ffff:203.0.113.42 ok": "client <IPV6> ok",
        "host fe80::1%eth0 down": "host <IPV6> down",
        "peer [2001:db8::1] ready": "peer [<IPV6>] ready",
        "v6 2001:db8::1 ok": "v6 <IPV6> ok",
        "loop ::1 here": "loop <IPV6> here",
        "full 1:2:3:4:5:6:7:8 ok": "full <IPV6> ok",
        # Colon-bearing non-addresses — must survive untouched.
        "time 12:34:56 ok": "time 12:34:56 ok",
        "Use std::vector<int> v": "Use std::vector<int> v",
        "mac 00:1A:2B:3C:4D:5E ok": "mac 00:1A:2B:3C:4D:5E ok",
        "ratio 3:4 ok": "ratio 3:4 ok",
        "time 12:34:56.": "time 12:34:56.",
        "Use std::vector<int>.": "Use std::vector<int>.",
        "mac 00:1A:2B:3C:4D:5E.": "mac 00:1A:2B:3C:4D:5E.",
        "ratio 3:4.": "ratio 3:4.",
        "time 12:34:56: logged": "time 12:34:56: logged",
        "Use std::vector<int>::size: now": "Use std::vector<int>::size: now",
        "mac 00:1A:2B:3C:4D:5E: active": "mac 00:1A:2B:3C:4D:5E: active",
        "ratio 16:9: display": "ratio 16:9: display",
        # IPv4 must still be handled by the IP pattern, not swallowed as a
        # partial IPv6 candidate.
        "ip 203.0.113.42 here": "ip <IP> here",
    }
    for text, want in expected.items():
        assert redact(text) == want, f"{text!r} redacted to {redact(text)!r}"


def test_ipv6_and_pii_canaries_are_absent_from_storage_api_and_dashboard_payload(
    tmp_path,
    caplog,
):
    """Nested privacy canaries must not survive any storage or UI boundary."""
    from fastapi.testclient import TestClient
    from verdict.dashboard import create_app
    from verdict.schema import Trace
    from verdict.storage.sqlite import SQLiteStorage

    from ui.server import build_bundle

    canary = "2001:db8:ac1d:5eed::cafe"
    email_canary = "sink-secret@example.com"
    # Asserting only on the full address can pass after partial redaction, so
    # progressively shorter address tails are checked too.
    leaked_fragments = (canary, "ac1d:5eed::cafe", "5eed::cafe", "::cafe")

    path = tmp_path / "verdict.db"
    storage = SQLiteStorage(str(path))
    trace = Trace(
        provider="openai",
        request_model="gpt-4o-mini",
        prompt_redacted=f"Prompt from {canary}: timeout for {email_canary}",
        response_redacted=f"Response to {canary}:54321 for {email_canary}",
        error=f"Error contacting {canary}: refused for {email_canary}",
        raw_messages=[{
            "role": "user",
            "content": [{
                "type": "tool_result",
                "content": f"peer {canary}:443: {email_canary}",
            }],
            "metadata": {"peer": f"{canary}: unavailable"},
        }],
        tags={"peer": f"{canary}: unavailable", "owner": email_canary},
    )
    storage.insert_trace(trace)
    stored = storage.get_trace(trace.trace_id)
    storage.close()

    assert stored is not None
    stored_repr = repr(stored)
    for fragment in (*leaked_fragments, email_canary):
        assert fragment not in stored_repr, (
            f"privacy canary fragment {fragment!r} survived into storage"
        )

    bundle = build_bundle(path)
    serialized = json.dumps(bundle, sort_keys=True, default=str)
    for fragment in (*leaked_fragments, email_canary):
        assert fragment not in serialized, (
            f"privacy canary fragment {fragment!r} reached the dashboard bundle"
        )

    response = TestClient(create_app(storage=str(path))).get("/api/data")
    assert response.status_code == 200
    payload = response.text
    for fragment in (*leaked_fragments, email_canary):
        assert fragment not in payload, (
            f"privacy canary fragment {fragment!r} reached the HTTP/UI payload"
        )
        assert fragment not in caplog.text


def test_common_provider_keys_and_secret_assignments_are_redacted() -> None:
    text = (
        "ANTHROPIC_API_KEY=sk-ant-abcdefghijklmnopqrstuv "
        "Authorization: Bearer abcdefghijklmnopqrstuvwxyz012345 "
        "password='correct-horse-battery-staple' "
        "AWS=AKIAABCDEFGHIJKLMNOP"
    )

    output = redact(text)

    assert output is not None
    assert "sk-ant-" not in output
    assert "abcdefghijklmnopqrstuvwxyz012345" not in output
    assert "correct-horse-battery-staple" not in output
    assert "AKIAABCDEFGHIJKLMNOP" not in output
    assert "<PROVIDER_KEY>" in output


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("password=P@ssw0rd!", "password=<SECRET>"),
        ("_api_key=opaquecredential123", "_api_key=<SECRET>"),
        (r"api\u005fkey=opaquecredential123", r"api\u005fkey=<SECRET>"),
        (
            r'{"api\u005fkey":"opaquecredential123"}',
            r'{"api\u005fkey":"<SECRET>"}',
        ),
        (
            r'{"\u0061pi_key":"opaquecredential123"}',
            r'{"\u0061pi_key":"<SECRET>"}',
        ),
        (
            r'{"\u0061\u0070\u0069\u005f\u006b\u0065\u0079":"opaquecredential123"}',
            r'{"\u0061\u0070\u0069\u005f\u006b\u0065\u0079":"<SECRET>"}',
        ),
        (
            r'"{\"api\u005cu005fkey\":\"opaquecredential123\"}"',
            r'"{\"api\u005cu005fkey\":\"<SECRET>\"}"',
        ),
        ('password: "correct horse battery staple"', 'password: "<SECRET>"'),
        (
            "password=hunter2!Xq#9$z status=ok",
            "password=<SECRET> status=ok",
        ),
        (
            '{"msg":"retrying with api_key=opaquecredential123"}',
            '{"msg":"retrying with api_key=<SECRET>"}',
        ),
    ],
)
def test_sensitive_assignments_remove_the_complete_value(
    text: str,
    expected: str,
) -> None:
    assert redact(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "To reset your password: open Settings and choose Security.",
        "Session token: expires after 30 minutes of inactivity.",
        "We use one cookie: it remembers your language preference.",
        "Password: must contain at least 12 characters.",
        "API key: use the Credentials page to create one.",
        "Access token: expires automatically after one hour.",
        "Client secret: rotate it from the administrator console.",
        "Passphrase: should be memorable but difficult to guess.",
        "Authorization: use OAuth for production integrations.",
        "Authorization: Basic authentication remains supported here.",
        "Authorization: Basic authentication",
        "Credentials: contact your administrator for access.",
    ],
)
def test_sensitive_words_in_natural_language_are_not_assignments(text: str) -> None:
    assert redact(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("password: hunter2", "password: <SECRET>"),
        ("api_key: opaquecredential123", "api_key: <SECRET>"),
        ('passphrase: "correct horse battery staple"', 'passphrase: "<SECRET>"'),
        ("password: hunter2 status=ok", "password: <SECRET> status=ok"),
    ],
)
def test_unambiguous_colon_assignments_still_redact(
    text: str,
    expected: str,
) -> None:
    assert redact(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "Authorization: Bearer abcdefghijklmnopqrstuvwxyz012345=",
            "Authorization: <SECRET>",
        ),
        (
            "Authorization:\tBearer\tabcdefghijklmnopqrstuvwxyz012345==",
            "Authorization:\t<SECRET>",
        ),
        (
            "Proxy-Authorization: Basic dXNlcjpwYXNzd29yZA==",
            "Proxy-Authorization: <SECRET>",
        ),
        (
            "authorization=Bearer abcdefghijklmnopqrstuvwxyz012345== status=ok",
            "authorization=<SECRET> status=ok",
        ),
    ],
)
def test_padded_authorization_values_are_fully_redacted(
    text: str,
    expected: str,
) -> None:
    assert redact(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "authorization: basic dXNlcjpwYXNzd29yZA==",
        "AUTHORIZATION = Bearer abcdefghijklmnopqrstuvwxyz012345=",
        "Proxy_Authorization:\tBasic\tdXNlcjpwYXNzd29yZA==",
        "level=debug Authorization: Bearer abcdefghijklmnopqrstuvwxyz012345==",
        "-H 'Authorization: Bearer abcdefghijklmnopqrstuvwxyz012345=='",
        r'{"message":"Authorization: Bearer abcdefghijklmnopqrstuvwxyz012345=="}',
        "Authorization: Bearer 012345678901234567890123456789==",
        "Authorization: Bearer +/abcdefghijklmnopqrstuvwxyz==",
        "Authorization: Bearer abcdefghijklmnopqrstuvwxyz%3D%3D",
    ],
)
def test_authorization_padding_variants_do_not_retain_credentials(text: str) -> None:
    output = redact(text)

    assert "dXNlcjpwYXNzd29yZA" not in output
    assert "abcdefghijklmnopqrstuvwxyz" not in output
    assert "012345678901234567890123456789" not in output


def test_padded_authorization_hash_is_complete_and_idempotent() -> None:
    text = "Authorization: Bearer abcdefghijklmnopqrstuvwxyz012345=="

    output = redact(text, mode="hash", secret="test-secret")

    assert output is not None
    assert "abcdefghijklmnopqrstuvwxyz012345" not in output
    assert re.fullmatch(r"Authorization: <SECRET:[0-9a-f]{12}>", output)
    assert redact(output, mode="hash", secret="test-secret") == output


def test_padded_authorization_stops_at_following_assignment_and_line() -> None:
    credential = "abcdefghijklmnopqrstuvwxyz012345=="
    text = (
        f"Authorization: Bearer {credential}, status=ok\n"
        "message=available"
    )

    output = redact(text)

    assert output == (
        "Authorization: <SECRET>, status=ok\n"
        "message=available"
    )


@pytest.mark.parametrize("punctuation", string.punctuation)
def test_unquoted_sensitive_values_do_not_leak_after_punctuation(
    punctuation: str,
) -> None:
    canary = f"opaqueA{punctuation}opaqueB"

    output = redact(f"password={canary} status=ok")

    assert output == "password=<SECRET> status=ok"
    assert "opaqueA" not in output
    assert "opaqueB" not in output


@pytest.mark.parametrize("encoding_depth", [1, 2, 3, 8])
def test_sensitive_assignment_inside_serialized_json_strings_is_redacted(
    encoding_depth: int,
) -> None:
    canary = "opaque-serialized-canary"
    serialized: object = {"msg": f"retrying with api_key={canary}"}
    for _ in range(encoding_depth):
        serialized = json.dumps(serialized)

    redacted: object = redact(serialized)

    assert isinstance(redacted, str)
    assert canary not in redacted
    for _ in range(encoding_depth):
        redacted = json.loads(redacted)
    assert redacted == {"msg": "retrying with api_key=<SECRET>"}


@pytest.mark.parametrize(
    "encoded_key",
    [
        r"\u0061pi_key",
        r"\u0061\u0070\u0069\u005f\u006b\u0065\u0079",
    ],
)
def test_deeply_serialized_unicode_escaped_leading_key_is_redacted(
    encoded_key: str,
) -> None:
    canary = "opaque-deep-leading-key-canary"
    serialized = rf'{{"{encoded_key}":"{canary}"}}'
    for _ in range(7):
        serialized = json.dumps(serialized)

    redacted: object = redact(serialized)

    assert isinstance(redacted, str)
    assert canary not in redacted
    for _ in range(7):
        redacted = json.loads(redacted)
    assert redacted == rf'{{"{encoded_key}":"<SECRET>"}}'


def test_excessively_recursive_unicode_key_fails_closed_in_bounded_time() -> None:
    import time

    layers = 200_000
    canary = "opaque-recursive-key-canary"
    key = r"\u005c" + "u005c" * (layers - 1) + "u0074oken"
    probe = f"{key}={canary}"

    started = time.perf_counter()
    output = redact(probe)
    elapsed = time.perf_counter() - started

    assert canary not in output
    assert output.endswith("=<SECRET>")
    assert elapsed < 2.0, (
        f"redact() took {elapsed:.1f}s on a {len(probe)}-character recursive key"
    )


@pytest.mark.parametrize(
    "value",
    [
        "<OPAQUE_CREDENTIAL>",
        "<OPAQUE_CREDENTIAL:deadbeefcafe>",
        "<REDACTED:deadbeefcafe>",
    ],
)
def test_arbitrary_placeholder_shaped_credential_is_not_trusted(value: str) -> None:
    assert redact(f"password={value}") == "password=<SECRET>"


@pytest.mark.parametrize(
    "field",
    [
        "password",
        "passwords",
        "passphrases",
        "api_keys",
        r"api\u005fkeys",
        "x-api-keys",
        "XAPIKeys",
        "XAPIKEYS",
        "api_tokens",
        "access_tokens",
        "auth_tokens",
        "bearer_tokens",
        "refresh_tokens",
        "session_tokens",
        "id_tokens",
        "x-id-tokens",
        "XIDTokens",
        "XIDTOKENS",
        "oidc_id_tokens",
        "OIDCIDTokens",
        "OIDCIDTOKENS",
        r"OIDC\u0049DTokens",
        "user_id_tokens",
        "USERIDTokens",
        "USERIDTOKENS",
        "githubTokens",
        "client_secrets",
        "private_keys",
        "AWS_SECRET_ACCESS_KEYS",
        "AWSSECRETACCESSKEYS",
        "secret_keys",
        "cookies",
        "passcodes",
        "clientSecret",
        "x-api-key",
        "AWS_SECRET_ACCESS_KEY",
        "github_token",
        "GITHUBToken",
        "GITHUBTOKEN",
        "AWSSecretAccessKey",
        "awssecretaccesskey",
        "AWSSECRETACCESSKEY",
        "HTTPAuthorization",
        "HTTPAUTHORIZATION",
        "Authorization",
        "proxy-authorization",
        "credentials",
        "token",
        "secret_key",
        "cookie",
        "passcode",
        "HF_TOKEN",
    ],
)
def test_sensitive_mapping_fields_redact_the_entire_opaque_value(field: str) -> None:
    canary = "opaque-field-canary-value"

    output = redact_structure({"outer": {field: canary}})

    assert canary not in json.dumps(output)
    if "\\u" in field:
        assert field not in output["outer"]
    else:
        assert output["outer"][field].startswith("<")


@pytest.mark.parametrize(
    "field",
    [
        "session_id",
        "trace_id",
        "token_count",
        "input_token",
        "output_token",
        "max_token",
        "prompt_token",
        "completion_token",
        "input_tokens",
        "max_tokens",
        "token_counts",
        "tokens",
        "valid_tokens",
        "invalid_tokens",
        "paid_tokens",
        "void_tokens",
        "VALIDTOKENS",
        "INVALIDTOKENS",
        "PAIDTOKENS",
        "VOIDTOKENS",
        "bypass_words",
        "compass_phrases",
        "compass_codes",
        "public_keys",
        "BYPASSWORDS",
        "COMPASSPHRASES",
        "COMPASSCODES",
        "PUBLICKEYS",
        "public_key",
        "key",
        "fingerprint",
    ],
)
def test_sensitive_field_matching_preserves_identifiers_and_metrics(field: str) -> None:
    assert redact_structure({field: "ordinary-value"}) == {field: "ordinary-value"}


def test_field_aware_hash_mode_is_deterministic_without_cleartext() -> None:
    value = {"password": "opaque-field-canary-value"}

    first = redact_structure(value, mode="hash", secret="first-secret")
    repeated = redact_structure(value, mode="hash", secret="first-secret")
    different = redact_structure(value, mode="hash", secret="second-secret")

    assert first == repeated
    assert first != different
    assert "opaque-field-canary-value" not in json.dumps(first)
    assert redact_structure(first) == first
    assert redact_structure(first, mode="hash", secret="first-secret") == first
    assignment = redact('password="opaque-field-canary-value"', mode="hash", secret="first-secret")
    assert redact(assignment) == assignment
    assert redact(assignment, mode="hash", secret="first-secret") == assignment


@pytest.mark.parametrize(
    ("event_type", "value"),
    [
        ("instruction", {"name": "password", "text": "opaque-semantic-canary"}),
        ("context", {"name": "api_key", "value": "opaque-semantic-canary"}),
        (
            "context",
            {
                "name": "PASSWORD",
                "text": "opaque-semantic-canary",
                "value": "opaque-semantic-canary",
            },
        ),
        ("outcome", {"name": "accessToken", "value": ["opaque-semantic-canary"]}),
        ("context", {"name": "user_id_tokens", "value": "opaque-semantic-canary"}),
        ("context", {"name": "OIDCIDTokens", "value": "opaque-semantic-canary"}),
        ("context", {"name": "USERIDTOKENS", "value": "opaque-semantic-canary"}),
    ],
)
def test_sensitive_agent_semantic_name_redacts_its_paired_content(
    event_type: str, value: dict[str, object]
) -> None:
    output = sanitize_agent_event_attributes(event_type, value)

    assert "opaque-semantic-canary" not in json.dumps(output)
    assert output["name"] == value["name"]


@pytest.mark.parametrize(
    "name",
    [
        "input_tokens",
        "valid_tokens",
        "invalid_tokens",
        "paid_tokens",
        "void_tokens",
        "bypass_words",
        "compass_phrases",
        "compass_codes",
    ],
)
def test_ordinary_semantic_name_preserves_its_paired_value(name: str) -> None:
    value = {"name": name, "value": 12345678}

    assert sanitize_agent_event_attributes("context", value) == value


def test_arbitrary_name_value_mapping_is_not_reinterpreted_as_agent_evidence() -> None:
    value = {"name": "password", "value": "ordinary-provider-schema-value"}

    assert redact_structure(value) == value


@pytest.mark.parametrize(
    "field",
    [
        "passwords",
        "api_keys",
        "access_tokens",
        "client_secrets",
        "secret_keys",
        "x-id-tokens",
        "XAPIKeys",
        "XIDTokens",
        "OIDCIDTokens",
        r"OIDC\u0049DTokens",
        "USERIDTokens",
        "AWSSECRETACCESSKEYS",
    ],
)
def test_plural_sensitive_assignments_remove_the_complete_value(field: str) -> None:
    canary = "opaque-plural-assignment-canary"

    output = redact(f"{field}={canary} status=ok")

    assert output == f"{field}=<SECRET> status=ok"
    assert canary not in output


def test_sensitive_agent_semantic_hash_is_terminal_across_storage_passes() -> None:
    value = {"name": "OIDCIDTokens", "value": "opaque-semantic-hash-canary"}

    first = sanitize_agent_event_attributes("context", value, mode="hash", secret="key")
    repeated = sanitize_agent_event_attributes("context", first, mode="hash", secret="key")

    assert first == repeated
    assert first["value"].startswith("<SECRET:")
    assert "opaque-semantic-hash-canary" not in json.dumps(first)


@pytest.mark.parametrize(
    "value",
    [
        "ghp_abcdefghijklmnopqrstuvwxyz0123456789",
        "sk-ant-abcdefghijklmnopqrstuvwxyz012345",
        "Bearer abcdefghijklmnopqrstuvwxyz012345",
        "user@example.com",
        "https://example.com/private",
        "123-45-6789",
        "4111111111111111",
        "203.0.113.42",
        "2001:db8::1",
    ],
)
def test_pattern_hash_placeholders_are_terminal_across_repeated_redaction(
    value: str,
) -> None:
    first = redact(value, mode="hash", secret="first-secret")

    assert first is not None
    assert value not in first
    assert redact(first) == first
    assert redact(first, mode="hash", secret="first-secret") == first


def test_pattern_hash_placeholder_survives_the_storage_redaction_pass() -> None:
    from verdict.schema import Trace
    from verdict.storage.memory import InMemoryStorage

    storage = InMemoryStorage()
    trace = Trace(
        provider="github-test",
        request_model="test-model",
        prompt_redacted="ghp_abcdefghijklmnopqrstuvwxyz0123456789",
    )
    sanitize_trace(trace, mode="hash", secret="first-secret")
    captured_placeholder = trace.prompt_redacted

    storage.insert_trace(trace)
    stored = storage.get_trace(trace.trace_id)

    assert captured_placeholder is not None
    assert stored is not None
    assert stored.prompt_redacted == captured_placeholder


def test_deeply_serialized_credential_is_removed_from_raw_messages_storage() -> None:
    from verdict.schema import Trace
    from verdict.storage.memory import InMemoryStorage

    canary = "opaque-raw-message-canary"
    serialized = json.dumps(json.dumps(json.dumps({"_api_key": canary})))
    storage = InMemoryStorage()
    trace = Trace(
        provider="test",
        request_model="test-model",
        raw_messages=[{"role": "user", "metadata": {"body": serialized}}],
    )

    storage.insert_trace(trace)
    stored = storage.get_trace(trace.trace_id)

    assert stored is not None
    assert canary not in repr(stored.raw_messages)


def test_json_escaped_provider_key_is_removed_from_content_fields_before_sqlite_storage(tmp_path):
    from verdict.evidence import (
        AgentRun,
        AgentRunBundle,
        AgentTurn,
        EvidenceState,
        ExecutionStatus,
        SourceSession,
    )
    from verdict.schema import DimensionScore, Judgment, SpanRecord, Trace, Verdict
    from verdict.storage.sqlite import SQLiteStorage

    canary = "sk-proj-BBBBBBBBBBBBBBBBBBBBBBBB"
    encoded = r'{"misc":"\u0073k-proj-BBBBBBBBBBBBBBBBBBBBBBBB","error":"schema mismatch"}'
    storage = SQLiteStorage(str(tmp_path / "json-escaped.db"))
    now = datetime(2026, 10, 19, tzinfo=timezone.utc)
    storage.insert_trace(Trace(trace_id="trace", tenant_id="local", started_at=now, ended_at=now,
                               prompt_redacted=encoded, response_redacted=encoded, error=encoded))
    storage.insert_span(SpanRecord(span_id="span", trace_id="trace", tenant_id="local",
                                   started_at=now, ended_at=now, error=encoded,
                                   attributes={r"\u0073k-proj-GGGGGGGGGGGGGGGGGGGGGGGG": "x"}))
    insert_current_judgment(storage, Judgment(trace_id="trace", error=encoded, dimensions=[
        DimensionScore(name="quality", verdict=Verdict.FAIL, reasoning=encoded)]))
    source = SourceSession("source", "local", "synthetic", "a" * 64, now, now)
    run = AgentRun("run", "source", "local", now, ExecutionStatus.COMPLETED, now)
    turn = AgentTurn("turn", "run", 0, now, ExecutionStatus.COMPLETED, now,
                     encoded, encoded, EvidenceState.PRESENT, EvidenceState.PRESENT)
    storage.replace_agent_run_bundle(AgentRunBundle(source, run, (turn,), ()))

    trace = storage.get_trace("trace")
    span = storage.list_spans(span_id="span", tenant_id="local")[0]
    assert not any("\\u0073k-proj" in key for key in span.attributes)
    judgment = storage.list_judgments_for_trace("trace")[0]
    stored_turn = storage.get_agent_run_bundle("local", "run").turns[0]
    for text in (trace.prompt_redacted, trace.response_redacted, trace.error,
                 span.error, judgment.error, judgment.dimensions[0].reasoning,
                 stored_turn.user_request_redacted, stored_turn.final_response_redacted):
        assert canary not in json.dumps(json.loads(text))
        assert json.loads(text) == {"error": "schema mismatch", "misc": "<PROVIDER_KEY>"}
    mixed = r'Here is data: {"misc":"\u0073k-proj-BBBBBBBBBBBBBBBBBBBBBBBB"}'
    storage.insert_trace(Trace(trace_id="mixed", tenant_id="local", started_at=now,
                               ended_at=now, prompt_redacted=mixed))
    assert storage.get_trace("mixed").prompt_redacted == 'Here is data: {"misc":"<PROVIDER_KEY>"}'
    storage.close()


def test_json_escaped_provider_key_is_removed_from_other_persisted_text_contracts(tmp_path):
    from verdict.agent_judgment import AgentTurnJudgment
    from verdict.conversation_assessments import validate_rubric
    from verdict.conversations import validate_conversation
    from verdict.schema import DimensionScore, Verdict
    from verdict.storage.sqlite import SQLiteStorage

    canary = "sk-proj-CCCCCCCCCCCCCCCCCCCCCCCC"
    mixed = r'Observed: {"misc":"\u0073k-proj-CCCCCCCCCCCCCCCCCCCCCCCC"}'
    judgment = AgentTurnJudgment(
        tenant_id="local", run_id="run", turn_id="turn",
        evaluator_fingerprint="a" * 64, evidence_fingerprint="b" * 64,
        evaluator_provider="openai", evaluator_config={}, judge_models=["model"],
        expected_dimensions=["quality"], rubric_name="quality", rubric_version="1",
        dimensions=[DimensionScore(name="quality", verdict=Verdict.FAIL, reasoning=mixed)],
        error=mixed,
    )
    safe_mixed = 'Observed: {"misc":"<PROVIDER_KEY>"}'
    assert judgment.error == safe_mixed
    assert judgment.dimensions[0].reasoning == safe_mixed
    conversation = validate_conversation({
        "id": "a" * 32, "tenant_id": "local", "source_scope": "b" * 16,
        "messages": [{"role": "user", "content": mixed}], "end_status": "complete",
        "input_issues": [], "labels": {"intent": mixed},
    })
    assert conversation["messages"][0]["content"] == safe_mixed
    assert conversation["labels"]["intent"] == safe_mixed
    storage = SQLiteStorage(str(tmp_path / "conversation-escaped.db"))
    storage.save_conversation(conversation)
    saved = storage.get_conversation("local", conversation["id"])
    assert saved["messages"][0]["content"] == safe_mixed
    storage.close()
    rubric = validate_rubric({
        "name": "quality", "version": "1", "target": "conversation",
        "instructions": mixed,
        "dimensions": [{"name": "answer", "description": mixed, "type": "binary"}],
    })
    assert rubric["instructions"] == safe_mixed
    assert rubric["dimensions"][0]["description"] == safe_mixed
    assert canary not in json.dumps([judgment.error, conversation, rubric])


def test_flat_github_and_basic_authorization_credentials_are_redacted() -> None:
    github = "ghp_abcdefghijklmnopqrstuvwxyz0123456789"
    basic = "QWxhZGRpbjpPcGVuU2VzYW1lMTIz"
    opaque = "opaque-assignment-canary"
    text = (
        f'GITHUB_TOKEN="{opaque} with spaces" '
        f"AWS_SECRET_ACCESS_KEY='{opaque}' "
        f'password="prefix\\\"{opaque}" '
        f"Authorization: Basic {basic} direct={github}"
    )

    output = redact(text)

    assert output is not None
    assert opaque not in output
    assert basic not in output
    assert github not in output

    short = redact("password=x Authorization: Bearer y")
    assert short == "password=<SECRET> Authorization: <SECRET>"


def test_flat_credential_near_misses_are_not_redacted() -> None:
    text = (
        "input_tokens=12345678 max_tokens=87654321 "
        "VALIDTOKENS=12345678 BYPASSWORDS=ordinary-value "
        "COMPASSPHRASES=ordinary-value COMPASSCODES=ordinary-value "
        "PUBLICKEYS=ordinary-value "
        "public_key=ordinary-public-key Basic programming "
        "ghp_short github_pat_short"
    )

    assert redact(text) == text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            r"password=hunter2 \u0074oken_count=123 trace_id=abc",
            r"password=<SECRET> \u0074oken_count=123 trace_id=abc",
        ),
        (
            r"password=hunter2 \u0074race_id=abc status=ok",
            r"password=<SECRET> \u0074race_id=abc status=ok",
        ),
    ],
)
def test_sensitive_value_stops_before_unicode_escaped_follow_on_assignment(
    text: str,
    expected: str,
) -> None:
    assert redact(text) == expected


def test_content_off_error_category_never_accepts_an_untyped_secret() -> None:
    token = "ghp_abcdefghijklmnopqrstuvwxyz0123456789"

    assert sanitize_error_text(token, capture_content=False) == "provider_error"
    assert (
        sanitize_error_text(f"RuntimeError: {token}", capture_content=False)
        == "RuntimeError"
    )
