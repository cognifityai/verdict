"""Unit tests for the static pricing table and cost computation.

No provider SDKs are imported — pure arithmetic against PRICE_PER_1K.
"""

from __future__ import annotations

import logging
import math
import random
import string
from datetime import date

import verdict.pricing as pricing
from verdict.pricing import (
    PRICE_PER_1K,
    PRICING_LAST_VERIFIED,
    PRICING_REVIEW_AFTER,
    compute_cost_usd,
    compute_exact_list_price_usd,
)


def test_spend_approval_prices_only_enumerated_model_ids():
    assert compute_exact_list_price_usd("gpt-4o-mini", 1000, 1000) == compute_cost_usd(
        "gpt-4o-mini", 1000, 1000,
    )
    assert compute_exact_list_price_usd("gpt-4.1-mini-2025-04-14", 1000, 1000) == (
        compute_cost_usd("gpt-4.1-mini-2025-04-14", 1000, 1000)
    )
    for derivative in (
        "custom-gpt-4o-mini-private", "ft:gpt-4o-mini-2024-07-18:org:task:id",
        "claude-haiku-4-5-unknown-date", "other/claude-haiku-4-5",
    ):
        assert compute_exact_list_price_usd(derivative, 1000, 1000) is None
    assert compute_cost_usd("custom-gpt-4o-mini-private", 1000, 1000) is not None


def test_known_model_exact_match():
    # gpt-4o: input 0.0025/1k, output 0.01/1k
    cost = compute_cost_usd("gpt-4o", 1000, 1000)
    assert cost is not None
    assert math.isclose(cost, 0.0025 + 0.01, rel_tol=1e-9)


def test_substring_match_versioned_model():
    # A versioned/suffixed id still resolves to the base entry.
    in_rate, out_rate = PRICE_PER_1K["claude-3-5-sonnet"]
    cost = compute_cost_usd("claude-3-5-sonnet-20241022", 2000, 500)
    expected = (2000 / 1000.0) * in_rate + (500 / 1000.0) * out_rate
    assert cost is not None
    assert math.isclose(cost, expected, rel_tol=1e-9)


def test_current_anthropic_haiku_45_pricing():
    in_rate, out_rate = PRICE_PER_1K["claude-haiku-4-5"]
    cost = compute_cost_usd("claude-haiku-4-5-20251001", 1000, 1000)
    assert cost is not None
    assert math.isclose(cost, in_rate + out_rate, rel_tol=1e-9)


def test_current_google_gemini_25_flash_pricing():
    in_rate, out_rate = PRICE_PER_1K["gemini-2.5-flash"]
    cost = compute_cost_usd("gemini-2.5-flash", 1000, 1000)
    assert cost is not None
    assert math.isclose(cost, in_rate + out_rate, rel_tol=1e-9)


def test_longest_substring_match_wins():
    # "gpt-4o-mini" must beat the shorter "gpt-4o" prefix.
    in_rate, out_rate = PRICE_PER_1K["gpt-4o-mini"]
    cost = compute_cost_usd("gpt-4o-mini-2024-07-18", 1000, 1000)
    expected = in_rate + out_rate
    assert cost is not None
    assert math.isclose(cost, expected, rel_tol=1e-9)
    # Sanity: it did NOT use gpt-4o's pricing.
    gpt4o_in, gpt4o_out = PRICE_PER_1K["gpt-4o"]
    assert not math.isclose(cost, gpt4o_in + gpt4o_out, rel_tol=1e-9)


def test_gpt_41_family_and_dated_aliases_use_current_base_text_rates():
    expected = {
        "gpt-4.1": (0.002, 0.008),
        "gpt-4.1-mini": (0.0004, 0.0016),
        "gpt-4.1-nano": (0.0001, 0.0004),
    }

    for model, rates in expected.items():
        assert PRICE_PER_1K[model] == rates
        for prefix in ("", "openai/", "openai:"):
            for suffix in ("", "-2025-04-14"):
                alias = f"{prefix}{model}{suffix}"
                assert math.isclose(
                    compute_cost_usd(alias, 1000, 1000) or 0.0,
                    sum(rates),
                    rel_tol=1e-9,
                ), alias


def test_gpt_41_specific_variant_wins_and_unknown_neighbor_stays_unpriced():
    assert math.isclose(
        compute_cost_usd("gpt-4.1-mini-2025-04-14", 1000, 1000) or 0.0,
        0.002,
        rel_tol=1e-9,
    )
    assert compute_cost_usd("gpt-4.2-mini-2025-04-14", 1000, 1000) is None


def test_gpt_41_unverified_derivatives_and_unknown_snapshots_stay_unpriced():
    for model in (
        "ft:gpt-4.1-mini-2025-04-14:org:custom:abc123",
        "custom/gpt-4.1-mini-replica",
        "custom/gpt-4.1-mini",
        "my-fine-tune/gpt-4.1-mini-2025-04-14",
        "azure/gpt-4.1-mini",
        "not-openai/gpt-4.1-mini",
        "custom/openai:gpt-4.1-mini",
        "gpt-4.1-mini-2026-01-01",
        "not-gpt-4.1",
    ):
        assert compute_cost_usd(model, 1000, 1000) is None, model


def test_gpt_41_random_derivative_suffixes_do_not_inherit_base_prices():
    rng = random.Random(41)
    for model in ("gpt-4.1", "gpt-4.1-mini", "gpt-4.1-nano"):
        for _ in range(10):
            suffix = "".join(rng.choices(string.ascii_lowercase + string.digits, k=12))
            assert compute_cost_usd(f"openai/{model}-{suffix}", 1000, 1000) is None


def test_gpt_41_random_custom_namespaces_do_not_inherit_base_prices():
    rng = random.Random(42)
    for model in ("gpt-4.1", "gpt-4.1-mini", "gpt-4.1-nano"):
        for _ in range(10):
            namespace = "".join(rng.choices(string.ascii_lowercase, k=12))
            assert compute_cost_usd(f"{namespace}/{model}", 1000, 1000) is None


def test_unknown_model_returns_none():
    assert compute_cost_usd("some-random-model", 100, 100) is None


def test_model_lookup_is_case_insensitive():
    assert compute_cost_usd("GPT-4O-MINI", 1000, 1000) == compute_cost_usd(
        "gpt-4o-mini", 1000, 1000,
    )


def test_negative_token_counts_return_none():
    assert compute_cost_usd("gpt-4o-mini", -1, 100) is None


def test_unknown_model_warns_that_cost_is_unavailable(caplog):
    with caplog.at_level(logging.WARNING, logger="verdict.pricing"):
        assert compute_cost_usd("never-seen-model-for-warning-test", 100, 100) is None
    assert "cost_usd will be unavailable" in caplog.text


def test_unknown_anthropic_opus_version_is_unpriced_and_warned(monkeypatch, caplog):
    model = "anthropic/claude-opus-4-9-20260901"
    monkeypatch.setattr(pricing, "_warned_unknown_models", set())

    with caplog.at_level(logging.WARNING, logger="verdict.pricing"):
        assert compute_cost_usd(model, 1000, 1000) is None

    assert "cost_usd will be unavailable" in caplog.text


def test_known_anthropic_opus_version_remains_priced():
    in_rate, out_rate = PRICE_PER_1K["claude-3-opus"]

    assert compute_cost_usd("claude-3-opus-20240229", 1000, 1000) == in_rate + out_rate


def test_opus_4_and_41_known_release_ids_keep_their_verified_rate():
    known_ids = (
        "claude-opus-4-1-20250805",
        "anthropic/claude-opus-4-1",
        "us.anthropic.claude-opus-4-1-20250805-v1:0",
        "claude-opus-4-1@20250805",
        "claude-opus-4-20250514",
        "anthropic/claude-opus-4",
        "claude-opus-4@20250514",
    )

    for model in known_ids:
        assert math.isclose(
            compute_cost_usd(model, 1000, 1000) or 0.0,
            0.09,
            rel_tol=1e-9,
        ), model

    assert math.isclose(
        compute_cost_usd("claude-opus-4-5-20251101", 1000, 1000) or 0.0,
        0.03,
        rel_tol=1e-9,
    )
    assert compute_cost_usd("claude-opus-4-9-20260901", 1000, 1000) is None


def test_sonnet_4_and_5_2_release_ids_use_their_published_rate():
    published = {
        # Sonnet 4: $3 / $15 per million tokens; Claude API and Google Cloud ids.
        "claude-sonnet-4-20250514": 0.018,
        "claude-sonnet-4@20250514": 0.018,
        # Fable and Mythos 5.2: $8 / $40, below Fable and Mythos 5 ($10 / $50).
        "claude-fable-5-2": 0.048,
        "anthropic.claude-fable-5-2": 0.048,
        "global.anthropic.claude-fable-5-2": 0.048,
        "claude-mythos-5-2": 0.048,
        "anthropic.claude-mythos-5-2": 0.048,
        "global.anthropic.claude-mythos-5-2": 0.048,
        "claude-fable-5": 0.06,
        "claude-mythos-5-1": 0.06,
    }
    for model, cost in published.items():
        assert math.isclose(
            compute_cost_usd(model, 1000, 1000) or 0.0, cost, rel_tol=1e-9,
        ), model

    # Only the documented Sonnet 4 release id is priced; unknown Sonnet 4.x
    # versions stay unpriced.
    assert compute_cost_usd("claude-sonnet-4-7", 1000, 1000) is None
    # Haiku 5.5 prices prompts over 100,000 tokens higher; one static rate
    # cannot represent it, so it stays unpriced.
    assert compute_cost_usd("claude-haiku-5-5", 1000, 1000) is None


def test_anthropic_family_catchalls_cannot_price_unknown_versions():
    forbidden_family_catchalls = {"claude-opus", "claude-sonnet", "claude-haiku"}

    assert forbidden_family_catchalls.isdisjoint(PRICE_PER_1K)


def test_pricing_table_has_a_visible_verification_date():
    assert PRICING_LAST_VERIFIED.isoformat() >= "2026-08-01"
    assert (PRICING_REVIEW_AFTER - PRICING_LAST_VERIFIED).days >= 60


def test_stale_pricing_snapshot_warns(monkeypatch, caplog):
    class FutureDate(date):
        @classmethod
        def today(cls):
            return cls(2026, 11, 16)

    monkeypatch.setattr(pricing, "date", FutureDate)
    monkeypatch.setattr(pricing, "_warned_stale", False)
    with caplog.at_level(logging.WARNING, logger="verdict.pricing"):
        assert compute_cost_usd("gpt-4o-mini", 100, 100) is not None
    assert "due for review" in caplog.text


def test_current_model_entries_use_base_text_rates():
    assert PRICE_PER_1K["claude-opus-5"] == (0.005, 0.025)
    assert PRICE_PER_1K["gpt-5.6-sol"] == (0.004, 0.020)
    assert PRICE_PER_1K["gpt-5.6-terra"] == (0.002, 0.012)
    assert PRICE_PER_1K["gpt-5.6-luna"] == (0.0002, 0.0012)
    assert PRICE_PER_1K["gpt-5.5-pro"] == (0.030, 0.180)
    assert PRICE_PER_1K["gpt-5.4"] == (0.0025, 0.015)
    assert PRICE_PER_1K["gemini-3.5-flash"] == (0.0015, 0.009)


def test_none_tokens_returns_none():
    assert compute_cost_usd("gpt-4o", None, None) is None


def test_empty_model_returns_none():
    assert compute_cost_usd("", 100, 100) is None


def test_partial_tokens_treated_as_zero():
    # Only output tokens known -> input treated as 0.
    _in_rate, out_rate = PRICE_PER_1K["gpt-4o-mini"]
    cost = compute_cost_usd("gpt-4o-mini", None, 1000)
    assert cost is not None
    assert math.isclose(cost, out_rate, rel_tol=1e-9)


if __name__ == "__main__":
    test_known_model_exact_match()
    test_substring_match_versioned_model()
    test_current_anthropic_haiku_45_pricing()
    test_current_google_gemini_25_flash_pricing()
    test_longest_substring_match_wins()
    test_unknown_model_returns_none()
    test_none_tokens_returns_none()
    test_empty_model_returns_none()
    test_partial_tokens_treated_as_zero()
    print("test_pricing OK")
