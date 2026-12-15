"""One decoder for every judge reply.

A judge asks a model for JSON and receives it wrapped the way models wrap
things: in a Markdown fence, after a sentence of prose, inside an outer
``{"dimensions": ...}`` object, or with the per-dimension results as a list of
objects that each carry ``name`` instead of an object keyed by name. Both
judge paths decode through this module so that a new wrapper is fixed once,
and both reject the same things: duplicate keys, duplicate dimension names,
non-finite numbers, and oversized replies.

``OUTPUT_CONTRACT_VERSION`` is part of every evaluator identity. Bump it when
the decode rules or the field contract change: a different decoder turns the
same provider reply into a different judgment, so it is a different evaluator.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

OUTPUT_CONTRACT_VERSION = "judge_output_v4"
MAX_OUTPUT_BYTES = 64_000
_MAX_CANDIDATE_STARTS = 64
_TRUNCATED_FINISH_REASONS = frozenset({"LENGTH", "MAX_TOKENS"})
_REASON_KEYS = ("reason", "reasoning")
_SCALARS = (str, int, float, bool)


class JudgeOutputError(ValueError):
    """The judge reply cannot be read as a result for the declared dimensions."""


class JudgeOutputUnusable(JudgeOutputError):
    """The reply is not a judgment at all: cut off at the output ceiling or oversized.

    Callers record this as a judge error (retryable) rather than as UNCLEAR
    dimensions, because the provider never delivered a complete answer.
    """


@dataclass(frozen=True)
class DimensionFields:
    """The fields a judge may report for one dimension, in canonical form."""

    verdict: str | None
    score: object
    reason: str
    findings: list


def is_truncated(finish_reason: object) -> bool:
    """True when the provider stopped at its output ceiling, in any provider's spelling.

    OpenAI and LiteLLM report ``length``, Anthropic ``max_tokens``, and Gemini
    ``MAX_TOKENS`` (sometimes as ``FinishReason.MAX_TOKENS``).
    """
    if finish_reason is None:
        return False
    name = str(finish_reason).rsplit(".", 1)[-1].strip().upper()
    return name in _TRUNCATED_FINISH_REASONS


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise JudgeOutputError("duplicate judge output key")
        result[key] = value
    return result


def _reject_constant(name: str) -> object:
    raise JudgeOutputError(f"non-finite judge output number: {name}")


_DECODER = json.JSONDecoder(
    object_pairs_hook=_reject_duplicate_keys, parse_constant=_reject_constant,
)


def _candidates(text: str) -> Iterator[object]:
    """Yield every JSON object or array that starts in the text, in order.

    ``raw_decode`` finds the structural end of each value, so fences, prose,
    and braces inside JSON strings are never mistaken for structure. The scan
    is bounded so malformed output cannot force unbounded decode attempts. A
    duplicate key or non-finite number anywhere in a decodable value rejects
    the whole reply: continuing the scan could otherwise select an inner
    object of a value that contradicted itself. A malformed object or array
    also rejects the reply rather than exposing an inner answer. Closed
    textual notes such as ``[see below]`` are consumed whole as prose; they
    cannot contain nested object/array structure or start with a JSON value.
    """
    starts = 0
    index = 0
    while index < len(text):
        character = text[index]
        if character not in "{[":
            index += 1
            continue
        starts += 1
        if starts > _MAX_CANDIDATE_STARTS:
            raise JudgeOutputError("judge output has too many candidate values")
        try:
            candidate, end = _DECODER.raw_decode(text, index)
        except json.JSONDecodeError as exc:
            end = text.find("]", index + 1)
            note = text[index + 1:end].strip() if end != -1 else ""
            if (character == "[" and note and note[0].isalpha()
                    and not any(mark in note for mark in "{}[")
                    and not re.match(r"(?:true|false|null)\b", note)):
                index = end + 1
                continue
            kind = "object" if character == "{" else "array"
            raise JudgeOutputError(f"malformed judge JSON {kind}") from exc
        yield candidate
        index = end


def _named_items(items: list) -> dict[str, object] | None:
    """Key a list of dimension results by their ``name``; None when it is not one."""
    if not all(isinstance(item, dict) and isinstance(item.get("name"), str) for item in items):
        return None
    result: dict[str, object] = {}
    for item in items:
        if item["name"] in result:
            raise JudgeOutputError("duplicate judge dimension")
        result[item["name"]] = {key: item[key] for key in item if key != "name"}
    return result


def _by_name(value: object) -> dict[str, object]:
    """Normalize the dimension results to one mapping keyed by dimension name."""
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, list):
        named = _named_items(value)
        if named is None:
            raise JudgeOutputError("judge dimension list item requires a name")
        return named
    raise JudgeOutputError("judge dimensions must be an object or a list")


def decode_judge_dimensions(
    text: object, expected: Iterable[str], *, max_bytes: int = MAX_OUTPUT_BYTES,
) -> dict[str, object]:
    """Return ``{dimension_name: raw result}`` from a judge reply.

    Accepted shapes, anywhere in the text: an object keyed by dimension name;
    ``{"dimensions": <that object>}``; ``{"dimensions": [<objects with "name">]}``;
    or a bare list of objects with ``name``. An object with a ``dimensions``
    key is the judge's answer even when it names no expected dimension; a flat
    object or bare list is selected only when it names at least one expected
    dimension, so unrelated JSON in surrounding prose is skipped. Values are
    returned as the judge wrote them; use :func:`dimension_fields` to read one.

    Raises :class:`JudgeOutputError` when nothing usable is found or the reply
    is oversized, self-contradictory (duplicate keys or names), or non-finite.
    """
    if not isinstance(text, str):
        raise JudgeOutputError("judge output is not text")
    if len(text.encode("utf-8")) > max_bytes:
        raise JudgeOutputUnusable("judge output exceeds size limit")
    expected_names = set(expected)
    results = []
    for candidate in _candidates(text):
        if isinstance(candidate, dict):
            if "dimensions" in candidate:
                results.append(_by_name(candidate["dimensions"]))
                continue
            named: dict[str, object] | None = candidate
        elif isinstance(candidate, list):
            named = _named_items(candidate)
        else:
            continue
        if named is not None and expected_names.intersection(named):
            results.append(named)
    if len(results) > 1:
        raise JudgeOutputError("multiple judge answers")
    if results:
        return results[0]
    raise JudgeOutputError("judge output contains no result for the rubric dimensions")


def dimension_fields(item: object) -> DimensionFields:
    """Read one dimension result, tolerating the field spellings judges use.

    ``verdict`` is upper-cased text (``None`` when absent); ``reason`` accepts
    ``reasoning`` as an alias and is empty when absent; ``findings`` is a list,
    empty when absent. Keys the judge echoes from the rubric, such as ``type``,
    are ignored. Structural mistakes raise :class:`JudgeOutputError`.
    """
    if not isinstance(item, dict):
        raise JudgeOutputError("judge dimension result must be an object")
    if (item.get("reason") is not None and item.get("reasoning") is not None
            and item["reason"] != item["reasoning"]):
        raise JudgeOutputError("contradictory judge reasons")
    verdict = item.get("verdict")
    if verdict is not None:
        if not isinstance(verdict, _SCALARS):
            raise JudgeOutputError("judge verdict must be text")
        verdict = str(verdict).strip().upper()
    reason = ""
    for key in _REASON_KEYS:
        if item.get(key) is not None:
            if not isinstance(item[key], _SCALARS):
                raise JudgeOutputError("judge reason must be text")
            reason = str(item[key]).strip()
            break
    findings = item.get("findings")
    if findings is None:
        findings = []
    if not isinstance(findings, list):
        raise JudgeOutputError("judge findings must be a list")
    return DimensionFields(verdict=verdict, score=item.get("score"), reason=reason, findings=findings)


def decode_judge_object(text: object) -> dict:
    """The single JSON object of a historical-audit reply.

    Uses the same bounded scan as the trace judge, so a Markdown fence or a
    sentence around the object is tolerated. Only an object with the audit's
    top-level ``turns`` key is an answer. A malformed envelope is an error;
    its inner objects cannot replace it. Exactly one answer is required: a
    draft followed by a correction is two answers, not one.
    """
    if not isinstance(text, str) or len(text.encode("utf-8")) > MAX_OUTPUT_BYTES:
        raise JudgeOutputError("invalid audit output size or type")
    try:
        candidates = list(_candidates(text))
    except (RecursionError, JudgeOutputError) as exc:
        raise JudgeOutputError("invalid audit JSON") from exc
    answers = [candidate for candidate in candidates if isinstance(candidate, dict) and "turns" in candidate]
    if len(answers) > 1:
        raise JudgeOutputError("multiple audit answers")
    if len(candidates) != 1 or not answers:
        raise JudgeOutputError("invalid audit JSON")
    # Notes cannot contain braces and malformed containers already failed, so
    # this is the sole object's opener. Decode again to find its structural end.
    start = text.index("{")
    _, end = _DECODER.raw_decode(text, start)
    for wrapper in (text[:start], text[end:]):
        prose = re.sub(r"```[A-Za-z0-9_-]*", "", wrapper)
        prose = re.sub(r"\[[^{}\[\]]*\]", "", prose)
        if any(mark in prose for mark in "{}[]"):
            raise JudgeOutputError("invalid audit JSON envelope")
        for line in prose.splitlines():
            line = line.strip()
            # Bare scalar-looking lines are ambiguous extra values, including
            # numeric prefaces. Ordinary prose and fences remain supported.
            if line and (line[0] in '\"-0123456789'
                         or re.match(r"(?:true|false|null)\b", line)):
                raise JudgeOutputError("extra audit JSON value")
    return answers[0]
