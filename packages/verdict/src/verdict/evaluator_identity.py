"""Canonical evaluator definition carried in the existing judgment JSON.

No evidence, SDK objects, credentials or execution timestamps belong here.
"""
from __future__ import annotations

import hashlib
import json
import re
from copy import deepcopy

from verdict.redaction import redact_structure

SCHEMA = "verdict.evaluator.v2"
_MAX_DEFINITION = 32768


def canonical(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def fingerprint(value: object) -> str:
    return hashlib.sha256(canonical(value)).hexdigest()


def _metadata(definition: dict) -> dict:
    return {
        "evaluator_provider": definition["provider"],
        "judge_models": definition["models"],
        "rubric_name": definition["rubric_name"],
        "rubric_version": definition["rubric_version"],
        "expected_dimensions": [item["name"] for item in definition["rubric"]],
        "evaluator_config": definition["config"],
    }


def definition_status(definition: dict | None, digest: str) -> str:
    if definition is None:
        return "fingerprint_only" if re.fullmatch("[0-9a-f]{64}", digest or "") else "missing"
    if (not isinstance(definition, dict) or definition.get("schema") != SCHEMA
            or fingerprint(definition) != digest or len(canonical(definition)) > _MAX_DEFINITION
            or redact_structure(definition) != definition):
        raise ValueError("invalid evaluator definition or fingerprint")
    return "digest_only" if "withheld" in definition or any(
        "withheld" in component for component in definition.get("components", [])
    ) else "exact"


def retained_definition(payload: dict) -> dict:
    """Retain either the original safe definition or a bound digest and safe metadata."""
    original = {"schema": SCHEMA, **payload}
    encoded = canonical(original)
    if len(encoded) <= _MAX_DEFINITION and redact_structure(original) == original:
        return original
    # Never substitute sanitized prompts for the ones actually sent.
    safe = redact_structure(_metadata(original))
    if not isinstance(safe, dict) or len(canonical(safe)) > 12288:
        raise ValueError("evaluator metadata exceeds safe storage limits")
    return {"schema": SCHEMA, "withheld": fingerprint(original), "metadata": safe}


def identity(payload: dict) -> dict:
    # The marker distinguishes our envelope from older custom evaluators
    # that already used an arbitrary configuration key named "definition".
    definition = retained_definition({**payload, "config": {**payload["config"], "identity_schema": SCHEMA}})
    metadata = deepcopy(definition["metadata"] if "withheld" in definition else _metadata(definition))
    metadata["evaluator_config"]["definition"] = definition
    return {**metadata, "evaluator_fingerprint": fingerprint(definition)}


def validate_identity(row: dict) -> str:
    """Reject a mutated definition, digest, or duplicated selection field."""
    config = row["evaluator_config"]
    if not isinstance(config, dict):
        raise ValueError("invalid evaluator configuration")
    digest = row.get("evaluator_fingerprint")
    definition = config.get("definition")
    if config.get("identity_schema") != SCHEMA:
        if isinstance(definition, dict) and definition.get("schema") == SCHEMA:
            raise ValueError("missing evaluator schema marker")
        return definition_status(None, digest)
    if not isinstance(definition, dict):
        raise ValueError("missing evaluator definition")
    try:
        status = definition_status(definition, digest)
        metadata = definition["metadata"] if "withheld" in definition else _metadata(definition)
        actual = {key: row[key] for key in (
            "evaluator_provider", "judge_models", "rubric_name", "rubric_version",
            "expected_dimensions",
        )}
        actual["evaluator_config"] = {k: v for k, v in config.items() if k != "definition"}
        if canonical(metadata) != canonical(actual):
            raise ValueError("evaluator metadata differs from definition")
        return status
    except (TypeError, KeyError, AttributeError, RecursionError) as exc:
        raise ValueError("invalid evaluator definition") from exc
