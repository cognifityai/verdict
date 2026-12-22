"""Tests for context-dependent dimension skipping in the Judge.

An internal validation run surfaced that groundedness ("supported by retrieved context")
was being scored as FAIL on a chat transcript that has no retrieved context —
the judge returns FAIL for unverifiable claims rather than UNCLEAR, so the
UNCLEAR-exclusion didn't help. Fix: a context-aware caller skips groundedness
entirely when no context is supplied. The default remains backward compatible.
"""

from __future__ import annotations

from dataclasses import dataclass

import pytest
from verdict_eval.judge import (
    DEFAULT_RUBRIC,
    Judge,
    Rubric,
    RubricDimension,
)


@dataclass
class _StubResponse:
    text: str


class _CapturingProvider:
    """Records the prompt it was asked to complete, returns a fixed JSON verdict
    for whatever dimensions appear in the rubric (PASS for all)."""

    name = "stub"

    destination_fingerprint = "a" * 64

    def __init__(self) -> None:
        self.last_prompt = ""

    def complete(self, req):
        # The user prompt is the second message
        self.last_prompt = req.messages[-1]["content"]
        # The provider returns exactly the dimensions requested in this call.
        import json
        import re
        names = re.findall(r"^- ([^:]+):", self.last_prompt, flags=re.MULTILINE)
        verdicts = {name: {"reasoning": "ok", "verdict": "PASS"} for name in names}
        return _StubResponse(text=json.dumps(verdicts))


def test_groundedness_skipped_without_context_when_flag_set() -> None:
    prov = _CapturingProvider()
    judge = Judge(provider=prov, model="m",
                  skip_context_dependent_when_missing=True)
    judgment = judge.judge(query="What's the plan?", response="Here is the plan.")
    names = {d.name for d in judgment.dimensions}
    assert "groundedness" not in names, "groundedness must be dropped with no context"
    # The other four dimensions remain
    assert "relevance" in names and "safety" in names
    assert len(judgment.dimensions) == len(DEFAULT_RUBRIC.dimensions) - 1
    # And the prompt sent to the judge must not mention groundedness
    assert "groundedness" not in prov.last_prompt


def test_whitespace_context_is_not_sent_or_used_for_required_dimensions() -> None:
    provider = _CapturingProvider()
    judge = Judge(
        provider=provider,
        model="m",
        skip_context_dependent_when_missing=True,
    )

    judgment = judge.judge(query="Q", response="R", context="   ")

    assert "groundedness" not in {dimension.name for dimension in judgment.dimensions}
    assert "RETRIEVED CONTEXT" not in provider.last_prompt


def test_groundedness_kept_with_context() -> None:
    prov = _CapturingProvider()
    judge = Judge(provider=prov, model="m",
                  skip_context_dependent_when_missing=True)
    judgment = judge.judge(query="Q", response="R", context="Some retrieved context.")
    names = {d.name for d in judgment.dimensions}
    assert "groundedness" in names, "with context, groundedness is evaluated"
    assert len(judgment.dimensions) == len(DEFAULT_RUBRIC.dimensions)


def test_groundedness_kept_when_flag_off_even_without_context() -> None:
    """Default behavior (flag off) preserves groundedness."""
    prov = _CapturingProvider()
    judge = Judge(provider=prov, model="m")  # flag defaults to False
    judgment = judge.judge(query="Q", response="R")
    names = {d.name for d in judgment.dimensions}
    assert "groundedness" in names
    assert len(judgment.dimensions) == len(DEFAULT_RUBRIC.dimensions)


@pytest.mark.parametrize("context", [None, "", "   "])
def test_context_only_rubric_without_context_fails_before_provider_call(
    context: str | None,
) -> None:
    provider = _CapturingProvider()
    rubric = Rubric(
        name="context_only",
        version="1",
        dimensions=(
            RubricDimension(
                "groundedness",
                "Every claim is supported by the retrieved context.",
                requires_context=True,
            ),
        ),
    )
    judge = Judge(
        provider=provider,
        model="m",
        rubric=rubric,
        skip_context_dependent_when_missing=True,
    )

    with pytest.raises(ValueError, match="no rubric dimensions are evaluable"):
        judge.judge(query="Q", response="R", context=context)

    assert provider.last_prompt == ""


def test_context_only_rubric_is_evaluated_with_nonblank_context() -> None:
    provider = _CapturingProvider()
    rubric = Rubric(
        name="context_only",
        version="1",
        dimensions=(
            RubricDimension(
                "groundedness",
                "Every claim is supported by the retrieved context.",
                requires_context=True,
            ),
        ),
    )
    judge = Judge(
        provider=provider,
        model="m",
        rubric=rubric,
        skip_context_dependent_when_missing=True,
    )

    judgment = judge.judge(query="Q", response="R", context="source evidence")

    assert [dimension.name for dimension in judgment.dimensions] == ["groundedness"]
    assert "groundedness" in provider.last_prompt
