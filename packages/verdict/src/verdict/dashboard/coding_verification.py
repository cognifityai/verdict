"""Trusted local coding attempts, stored as immutable experiments with an embedded case."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from fastapi import Request
from fastapi.responses import JSONResponse

from verdict.dashboard.coding_checks import (
    MAX_SCRIPT,
    Unavailable,
    change_scope,
    execution_environment,
    file_bytes,
    run_check,
    snapshot,
    unique_object,
)
from verdict.dashboard.control_plane import ControlStore, _safe_json
from verdict.dashboard.usage import model_from_event, turn_list_price_usd
from verdict.evaluator_identity import canonical, fingerprint
from verdict.pricing import PRICING_LAST_VERIFIED
from verdict.redaction import redact_structure
from verdict.service import CycleBusy, cycle_guard

_ROOT = "/api/experiments/coding"
_SELECTION = {"runId", "turnId", "attemptId", "checkIds"}
_DIGEST = re.compile("[0-9a-f]{64}")
_NAME = re.compile("[a-zA-Z0-9][a-zA-Z0-9._-]{0,63}")


def _source(setup, payload):
    from verdict.dashboard.app import build_agent_run_detail

    run, turn_id = payload["runId"], payload["turnId"]
    detail = build_agent_run_detail(setup.storage_url, tenant=setup.tenant_id, run_id=run,
                                    turn_id=turn_id, turn_limit=1, event_limit=200)
    turn = next((item for item in detail["turns"] if item["turnId"] == turn_id), None)
    if turn is None:
        raise KeyError("unknown turn")
    source = {"runId": run, "turnId": turn_id, "sourceKind": detail["sourceKind"],
              "startedAt": turn["startedAt"], "endedAt": turn["endedAt"],
              "request": turn["request"], "claim": turn["response"],
              "claimTruncated": turn["responseTruncated"], "status": turn["status"]}
    if (turn["requestTruncated"] or turn["requestState"] != "present"
            or not (turn["request"] or "").strip()
            or len(turn["request"].encode()) > 4096):
        raise Unavailable("A complete captured task request of up to 4 KiB is required.")
    source["sourceFingerprint"] = fingerprint(["coding-turn-v1", setup.tenant_id, source,
                                                turn["sequence"], turn["responseState"]])
    if source["claim"] and len(source["claim"]) > 1000:
        source.update(claim=source["claim"][:1000], claimTruncated=True)
    evaluation = turn["evaluation"]
    if evaluation:
        source["conversationJudge"] = {k: evaluation[k] for k in
            ("status", "dimensions", "evaluatorFingerprint", "definitionStatus")}
    usage = turn["tokenUsage"]
    source["usage"] = {key.removesuffix("Tokens"): value for key, value in usage.items()}
    models = {model_from_event(item["type"], item["attributes"])
              for item in detail["events"] if item["turnId"] == turn_id
              and (item["type"] == "model_call" or item["attributes"].get("name") == "model_configuration")}
    if not detail["page"]["truncated"] and None not in models:
        source["estimatedUsd"] = turn_list_price_usd(SimpleNamespace(
            token_usage_basis=usage["basis"], input_tokens=usage["inputTokens"],
            cached_input_tokens=usage["cachedInputTokens"], output_tokens=usage["outputTokens"],
            cache_write_input_tokens=usage["cacheWriteInputTokens"],
        ), frozenset(models))
        source["priceDate"] = PRICING_LAST_VERIFIED.isoformat()
    return source


def _configuration(setup, source):
    location = os.environ.get("VERDICT_CODING_CHECKS")
    if not location:
        return {}, [], []
    config = json.loads(file_bytes(Path(location), 65536), object_pairs_hook=unique_object)
    if not isinstance(config, dict) or not isinstance(config.get("attempts"), list):
        raise ValueError("invalid host configuration")
    attempts = [a for a in config["attempts"] if a["tenant"] == setup.tenant_id
                and all(a[k] == source[k] for k in ("runId", "turnId", "sourceFingerprint"))]
    if not attempts:
        return {}, [], []
    checks = config["checks"]
    if (not isinstance(checks, list) or not 1 <= len(checks) <= 8 or len(attempts) > 20
            or type(config["timeoutSeconds"]) is not int or not 1 <= config["timeoutSeconds"] <= 30
            or any(not _NAME.fullmatch(config[key]) for key in ("version", "environment"))):
        raise ValueError("invalid host configuration")
    for rows in (attempts, checks):
        if len({row["id"] for row in rows if _NAME.fullmatch(row["id"])}) != len(rows):
            raise ValueError("invalid or duplicate identifiers")
    for check in checks:
        if (check["kind"] not in ("acceptance", "regression")
                or not isinstance(check["criterion"], str) or not check["criterion"].strip()
                or len(check["criterion"].encode()) > 512 or not _DIGEST.fullmatch(check["digest"])):
            raise ValueError("invalid protected check")
    return config, attempts, checks


def _public_check(item):
    return {key: item[key] for key in ("id", "kind", "criterion", "digest")}


def _task(setup, data):
    source = _source(setup, data)
    config, attempts, checks = _configuration(setup, source)
    return redact_structure({
        **source, "version": config.get("version"),
        "attempts": [a["id"] for a in attempts], "checks": [_public_check(c) for c in checks],
        "unverified": None if attempts else "No host-pinned result for this exact turn. Register its original artifact and protected checks.",
    })


def _plan(setup, data, request_id):
    source = _source(setup, data)
    config, attempts, checks = _configuration(setup, source)
    attempt = next((a for a in attempts if a["id"] == data["attemptId"]), None)
    if attempt is None:
        raise Unavailable("No matching result for the current turn.")
    chosen = data["checkIds"]
    if not isinstance(chosen, list) or not 1 <= len(chosen) <= len(checks):
        raise ValueError("invalid check selection")
    selected = [c for c in checks if c["id"] in chosen]
    if len(selected) != len(chosen):
        raise ValueError("unknown or duplicate check")
    roots = []
    def capture(item):
        if not item:
            raise Unavailable("Required snapshot unavailable.")
        root = Path(item["path"])
        if not root.is_absolute() or root.is_symlink():
            raise Unavailable("Snapshots require absolute, non-symlink directories.")
        roots.append(root.resolve(strict=True))
        tree = snapshot(root)
        if tree.digest != item["digest"]:
            raise Unavailable("Snapshot changed. Review the original artifact before retrying.")
        return tree

    result = capture(attempt["result"])
    base = capture(attempt["base"]) if attempt.get("base") is not None else None
    config_path = Path(os.environ["VERDICT_CODING_CHECKS"]).resolve()
    scripts = []
    for check in selected:
        path = Path(check["script"])
        if (not path.is_absolute() or any(
                path.resolve().is_relative_to(root) or config_path.is_relative_to(root) for root in roots)):
            raise Unavailable("Keep configuration and protected checks outside both snapshots.")
        content = file_bytes(path, MAX_SCRIPT)
        if hashlib.sha256(content).hexdigest() != check["digest"]:
            raise Unavailable("Protected check changed. Review it again on the host.")
        scripts.append(content)
    case = {"task": source["request"], "taskFingerprint": fingerprint(source["request"]), "baseDigest": base.digest if base else None,
            "version": config["version"], "checks": [_public_check(c) for c in selected],
            "environment": execution_environment(config["environment"], config["timeoutSeconds"])}
    if redact_structure(case) != case:
        raise Unavailable("Case identifiers or criteria require redaction. Review the host configuration.")
    plan = {"case": case, "caseId": fingerprint(case), "source": source,
            "attemptId": attempt["id"], "resultDigest": result.digest,
            "requestId": request_id, "changeScope": change_scope(base, result),
            "omittedChecks": [c["id"] for c in checks if c not in selected],
            "excluded": ["root .git"], "checkFingerprint": fingerprint([case["version"], case["checks"]]),
            "environmentFingerprint": fingerprint(case["environment"])}
    safe = redact_structure(json.loads(_safe_json(plan)))
    if safe["source"] != source:
        raise Unavailable("Captured source contains unsafe metadata. Review the saved evidence.")
    if len(canonical(safe)) > 20000:
        raise Unavailable("Selection exceeds the bounded coding report allowance.")
    return {**safe, "planFingerprint": fingerprint([setup.tenant_id, safe])}, base, result, scripts


def _attribution(before, after):
    if before is None or before["status"] not in ("pass", "fail") or after["status"] not in ("pass", "fail"):
        return "unverified"
    if before["status"] == "fail":
        return "fixed" if after["status"] == "pass" else "pre_existing_failure"
    return "new_regression" if after["status"] == "fail" else "unchanged_pass"


def _evidence_digest(report):
    return fingerprint(["coding-evidence-v1", report["planFingerprint"], report["results"],
                        report["acceptance"], report["verifiedAt"]])


def validate_report(tenant, report_id, report):
    """Check the saved plan and outcomes before exposing summary or detail."""
    plan = {k: value for k, value in report.items() if k not in {
        "planFingerprint", "reportId", "type", "results", "verifiedAt", "acceptance", "evidenceFingerprint",
    }}
    if (report["planFingerprint"] != fingerprint([tenant, plan])
            or report["reportId"] != report_id or report["caseId"] != fingerprint(report["case"])
            or report_id != fingerprint([tenant, report["requestId"]])
            or report["evidenceFingerprint"] != _evidence_digest(report)):
        raise Unavailable("Stored report identity is inconsistent.")


def _report(setup, store, report_id):
    rows = store.history(setup.tenant_id, "experiment", report_id)
    if not rows or rows[0]["payload"].get("type") != "coding_report":
        raise KeyError("report unavailable")
    report = rows[0]["payload"]
    validate_report(setup.tenant_id, report_id, report)
    try:
        current = _source(setup, report["source"])
    except (ValueError, KeyError):
        current = None
    return {**report, "sourceCurrent": current == report["source"]}


def _save(store, tenant, document_id, result):
    clean = redact_structure(json.loads(_safe_json(result)))
    return store.append(tenant, kind="experiment", state="completed", document_id=document_id,
                        payload=clean, expected_revision=None)["payload"]


def _execute(setup, store, data, cancel):
    if (set(data) != _SELECTION | {"confirmExecution", "requestId", "planFingerprint"}
            or data.get("confirmExecution") is not True or not _DIGEST.fullmatch(data["requestId"])):
        raise ValueError("explicit confirmation and a current preview are required")
    report_id = fingerprint([setup.tenant_id, data["requestId"]])
    if store.history(setup.tenant_id, "experiment", report_id):
        saved = _report(setup, store, report_id)
        if (saved["planFingerprint"] != data["planFingerprint"] or saved["attemptId"] != data["attemptId"]
                or any(saved["source"][k] != data[k] for k in ("runId", "turnId"))
                or sorted(data["checkIds"]) != sorted(c["id"] for c in saved["case"]["checks"])):
            raise Unavailable("Confirmation belongs to a different selection.")
        return saved
    plan, base, result, scripts = _plan(setup, data, data["requestId"])
    if plan["planFingerprint"] != data["planFingerprint"]:
        raise Unavailable("Evidence or checks changed. Preview again.")
    case = plan["case"]
    timeout = case["environment"]["timeoutSeconds"]
    results = []
    for check, script in zip(case["checks"], scripts, strict=True):
        if cancel.is_set():
            raise Unavailable("Verification cancelled.")
        before = run_check(base, script, timeout, cancel) if base else None
        after = run_check(result, script, timeout, cancel)
        results.append({"id": check["id"], "kind": check["kind"], "base": before, "result": after,
                        "attribution": _attribution(before, after)})
    if cancel.is_set():
        raise Unavailable("Verification cancelled.")
    acceptance = {r["result"]["status"] for r in results if r["kind"] == "acceptance"}
    state = ("fail" if "fail" in acceptance else "pass" if acceptance == {"pass"}
             else "error" if "error" in acceptance else "unverified")
    report = {**plan, "type": "coding_report", "reportId": report_id,
              "verifiedAt": datetime.now(timezone.utc).isoformat(), "results": results,
              "acceptance": state}
    report["evidenceFingerprint"] = _evidence_digest(report)
    _save(store, setup.tenant_id, report_id, report)
    return _report(setup, store, report_id)


def _report_ids(data):
    if set(data) != {"baseline", "candidate"} or any(
        not isinstance(ids, list) or not 1 <= len(ids) <= 3 for ids in data.values()
    ):
        raise ValueError("choose one to three reports per side")
    ids = data["baseline"] + data["candidate"]
    if len(set(ids)) != len(ids) or not all(_DIGEST.fullmatch(i) for i in ids):
        raise ValueError("choose distinct attempts")
    return ids


def comparison_payload(tenant, data, reports):
    """Derive a comparison solely from the referenced immutable trials."""
    from verdict.dashboard.experiments import _comparison

    reports = {i: reports[i] for i in _report_ids(data)}
    first = reports[data["baseline"][0]]
    if (not first["case"]["baseDigest"] or any(
            r["caseId"] != first["caseId"] for r in reports.values())):
        raise Unavailable("Select current attempts with the same task, base, checks and environment.")
    rows = []
    for index, check in enumerate(first["case"]["checks"]):
        row = {"id": check["id"]}
        for side, selected in data.items():
            states = {reports[i]["results"][index]["result"]["status"] for i in selected}
            row[side] = {"status": next(iter(states)) if states in ({"pass"}, {"fail"}) else "unverified"}
        rows.append(row)
    return {"type": "coding_comparison", "caseId": first["caseId"], **data,
            "comparisonId": fingerprint(["coding-comparison-v1", tenant, data]),
            "comparison": _comparison(rows), "comparableMetrics": _metrics(reports, data)}


def _compare(setup, store, data):
    reports = {i: _report(setup, store, i) for i in _report_ids(data)}
    if not all(r["sourceCurrent"] for r in reports.values()):
        raise Unavailable("The captured evidence changed. Review the saved trials.")
    result = comparison_payload(setup.tenant_id, data, reports)
    comparison_id = result["comparisonId"]
    previous = store.history(setup.tenant_id, "experiment", comparison_id)
    if previous:
        if canonical(previous[0]["payload"]) != canonical(result):
            raise Unavailable("Stored comparison disagrees with the saved trials.")
        return result
    return _save(store, setup.tenant_id, comparison_id, result)


def coding_history(tenant, experiments):
    """Validate all referenced trials before limiting the two history lists."""
    reports, comparisons = [], []
    invalid_reports = invalid_comparisons = 0
    for item in experiments:
        if item["payload"].get("type") == "coding_report":
            try:
                validate_report(tenant, item["documentId"], item["payload"])
            except (KeyError, TypeError, ValueError):
                invalid_reports += 1
                continue
            reports.append(item)
    indexed = {item["documentId"]: item["payload"] for item in reports}
    for item in experiments:
        saved = item["payload"]
        if saved.get("type") == "coding_comparison":
            try:
                data = {key: saved[key] for key in ("baseline", "candidate")}
                expected = comparison_payload(tenant, data, indexed)
                if expected["comparisonId"] != item["documentId"] or canonical(saved) != canonical(expected):
                    raise ValueError("inconsistent comparison")
            except (KeyError, TypeError, ValueError, IndexError):
                invalid_comparisons += 1
                continue
            comparisons.append(item)
    return {
        "invalidCodingReports": invalid_reports, "invalidCodingComparisons": invalid_comparisons,
        "codingReports": reports[:40], "codingReportsTruncated": len(reports) > 40,
        "codingComparisons": comparisons[:20], "codingComparisonsTruncated": len(comparisons) > 20,
    }


def _metrics(reports, sides):
    if any(r["acceptance"] != "pass" or r["omittedChecks"] or any(
            row["result"]["status"] != "pass" or row["attribution"] == "unverified"
            for row in r["results"]) for r in reports.values()):
        return None
    sources = [r["source"] for r in reports.values()]
    if len({(s["sourceKind"], s["usage"]["basis"], s.get("priceDate")) for s in sources}) != 1:
        return None
    metrics = {}
    for label, selected in sides.items():
        rows = [reports[i]["source"] for i in selected]
        times = [(datetime.fromisoformat(s["endedAt"])-datetime.fromisoformat(s["startedAt"])).total_seconds()
                 for s in rows if s["endedAt"] and s["startedAt"]]
        costs = [s.get("estimatedUsd") for s in rows]
        metrics[label] = {"turnSeconds": times if len(times) == len(rows) and min(times) >= 0 else None,
                          "estimatedUsd": costs if None not in costs else None}
    for key in ("estimatedUsd", "turnSeconds"):
        if any(m[key] is None for m in metrics.values()):
            for m in metrics.values():
                m[key] = None
    return metrics if any(v is not None for v in metrics["baseline"].values()) else None


def register_coding_routes(app, setup, store: ControlStore, lock):
    def perform(action, data, cancel):
        try:
            if action == "task" and set(data) == {"runId", "turnId"}:
                return _task(setup, data)
            if action == "report":
                return _report(setup, store, data["reportId"])
            if action not in ("preview", "run", "compare"):
                raise ValueError("invalid action")
            if not lock.acquire(blocking=False):
                raise CycleBusy
            try:
                if action == "preview" and set(data) == _SELECTION:
                    return _plan(setup, data, secrets.token_hex(32))[0]
                with cycle_guard(setup.storage_url):
                    if action == "compare":
                        return _compare(setup, store, data)
                    return _execute(setup, store, data, cancel)
            finally:
                lock.release()
        except CycleBusy:
            return JSONResponse({"error": "Another verification or local cycle is running."}, status_code=409)
        except KeyError:
            return JSONResponse({"error": "Task, configuration or report unavailable."}, status_code=404)
        except Unavailable as exc:
            return JSONResponse({"error": str(exc)}, status_code=409)
        except OSError:
            return JSONResponse({"error": "Check host configuration and original artifact availability."}, status_code=409)
        except (ValueError, TypeError, AttributeError, RecursionError):
            return JSONResponse({"error": "Invalid selection, confirmation or host check configuration."}, status_code=400)

    @app.get(_ROOT + "/reports/{report_id}")
    def read_report(request: Request, report_id: str):
        if not setup.request_matches_tenant(request):
            return JSONResponse({"error": "Report unavailable."}, status_code=403)
        return perform("report", {"reportId": report_id}, None)

    @app.post(_ROOT + "/{action}")
    async def coding_action(action: str, request: Request, payload: dict):
        if not setup.authorized(request):
            return JSONResponse({"error": "Verification authorization required."}, status_code=403)
        if action not in ("task", "preview", "run", "compare"):
            return JSONResponse({"error": "Unknown coding action."}, status_code=404)
        if action != "run":
            return await asyncio.to_thread(perform, action, payload, None)

        cancel = threading.Event()

        async def watch_disconnect():
            # FastAPI consumed the body. Await the remaining ASGI message
            # through the dashboard middleware instead of polling receive.
            try:
                while (await request.receive())["type"] != "http.disconnect":
                    pass
            finally:
                cancel.set()

        watcher = asyncio.create_task(watch_disconnect())
        try:
            return await asyncio.to_thread(perform, action, payload, cancel)
        finally:
            cancel.set()
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
