"""Compare independently prepared coding references with saved predictions offline."""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

from verdict.evaluator_identity import fingerprint
from verdict.metrics import count_scores
from verdict.statistics import gwet_ac1, wilson_interval
from verify_rubric_alignment import bootstrap_ci

_KEYS = ("taskId", "taskFingerprint", "evidenceFingerprint", "checkFingerprint")
_HEX = re.compile("[0-9a-f]{64}")


def _unique(pairs):
    if len(pairs) != len(dict(pairs)):
        raise ValueError("duplicate field")
    return dict(pairs)


def _load(path: Path, field: str):
    indexed = {}
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line, object_pairs_hook=_unique)
            key = tuple(row[k] for k in _KEYS)
            allowed = {"PASS", "FAIL"}
            if field == "predictions":
                allowed.update({"ERROR", "MISSING", "UNCLEAR"})
                if not _HEX.fullmatch(row["evaluatorFingerprint"]):
                    raise ValueError("invalid evaluator fingerprint")
            if (key in indexed or not isinstance(key[0], str) or not key[0].strip()
                    or not all(_HEX.fullmatch(d) for d in key[1:])
                    or not isinstance(row[field], dict)
                    or any(not re.fullmatch("[a-z][a-z0-9_]{0,63}", name) or value not in allowed
                           for name, value in row[field].items())):
                raise ValueError(f"invalid or duplicate {field} record at line {number}")
            indexed[key] = row
    if not indexed:
        raise ValueError(f"empty {field} file")
    return indexed


def _rate(numerator, n):
    return {"n": n, "value": numerator / n if n else None,
            "interval95": wilson_interval(numerator, n)}


def _criterion(rows):
    scores = count_scores(
        (p for _, p in rows if p not in ("MISSING", "ERROR")),
        missing=sum(p == "MISSING" for _, p in rows), errors=sum(p == "ERROR" for _, p in rows),
    )
    pairs = [(int(label == "PASS"), int(prediction == "PASS"))
             for label, prediction in rows if prediction in ("PASS", "FAIL")]
    tp, tn = pairs.count((1, 1)), pairs.count((0, 0))
    fp, fn = pairs.count((0, 1)), pairs.count((1, 0))
    ac1 = None
    if len({left for left, _ in pairs}) == 2:
        left, right = zip(*pairs, strict=True)
        ac1 = {"n": len(pairs), "value": gwet_ac1(left, right, 2),
               "interval95": bootstrap_ci(pairs, gwet_ac1, 2)}
    return {"n": len(rows), "evaluable": scores.evaluable, "pass": scores.passed,
            "fail": scores.failed, "unclear": scores.unclear, "errors": scores.errors,
            "missing": scores.missing, "coverage": _rate(scores.evaluable, len(rows)),
            "truePasses": tp, "trueFailures": tn, "falsePasses": fp, "falseFailures": fn,
            "falsePassRate": _rate(fp, fp + tn), "falseFailureRate": _rate(fn, fn + tp),
            "agreement": _rate(tp + tn, scores.evaluable), "ac1": ac1}


def evaluate(references: Path, predictions: Path):
    labels, observed = _load(references, "labels"), _load(predictions, "predictions")
    if not observed.keys() <= labels.keys():
        raise ValueError("prediction lacks a matching task, artifact or check identity")
    for field in ("taskId", "taskFingerprint", "evidenceFingerprint"):
        if len({r[field] for r in labels.values()}) != len(labels):
            raise ValueError("use one independent observation per task and disjoint splits")
    sources = {r["labelSource"] for r in labels.values()}
    judges = {row["evaluatorFingerprint"] for row in observed.values()}
    checks = {row["checkFingerprint"] for row in labels.values()}
    if (sources not in ({"independent"}, {"synthetic"}) or len(judges) != 1 or len(checks) != 1
            or {row["split"] for row in labels.values()} != {"development", "held_out"}):
        raise ValueError("supply both splits with one label source, check version and evaluator")
    splits = {"development": defaultdict(list), "held_out": defaultdict(list)}
    for key, row in sorted(labels.items()):
        actual = observed.get(key, {}).get("predictions", {})
        if not row["labels"] or not actual.keys() <= row["labels"].keys():
            raise ValueError("supply independent references for each assessed criterion")
        for name, label in row["labels"].items():
            splits[row["split"]][name].append((label, actual.get(name, "MISSING")))
    return {"schema": "coding-alignment-v1", "labelSource": sources.pop(),
            "referenceSet": fingerprint([labels[k] for k in sorted(labels)]),
            "predictionSet": fingerprint([observed[k] for k in sorted(observed)]),
            "evaluatorFingerprint": judges.pop(), "checkFingerprint": checks.pop(),
            "splits": {split: {name: _criterion(rows) for name, rows in dimensions.items()}
                       for split, dimensions in splits.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path, help="independent reference JSONL with development and held_out splits")
    parser.add_argument("predictions", type=Path, help="separate frozen predictions JSONL for one evaluator")
    args = parser.parse_args()
    try:
        print(json.dumps(evaluate(args.references, args.predictions), indent=2, sort_keys=True))
    except (TypeError, OSError, ValueError, KeyError, RecursionError) as exc:
        parser.error(str(exc) if type(exc) is ValueError else "invalid or unavailable alignment inputs")
