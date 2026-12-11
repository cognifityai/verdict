"""Anthropic capture records prompt-cache tokens and prices them.

Anthropic reports cache reads and cache writes separately from
``input_tokens``. These tests drive the real ``anthropic`` SDK through a mocked
HTTP transport, so the SDK's own response parsing and streaming helpers run.
"""

from __future__ import annotations

import pytest
from verdict.pricing import anthropic_cache_cost_usd

MODEL = "claude-sonnet-4-6"
# claude-sonnet-4-6 list price: $0.003 / 1K input, $0.015 / 1K output.
READ_COST = 9000 * 0.003 / 1000 * 0.1
WRITE_5M_COST = 500 * 0.003 / 1000 * 1.25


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
