"""Synthetic, disposable repositories through the real dashboard and protected worker."""
import hashlib
import json
import subprocess
from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient
from test_evaluation_reliability import reliability_store as reliability_store
from verdict.dashboard.app import create_app
from verdict.evidence import (
    AgentRun,
    AgentRunBundle,
    AgentTurn,
    EvidenceState,
    ExecutionStatus,
    SourceSession,
)
from verdict.storage import SQLiteStorage

ROOT = "/api/experiments/coding"
TASK = {"runId": "run", "turnId": "turn"}


def bundle(tenant="local", run="run", answer="Done. All tests passed."):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return AgentRunBundle(
        SourceSession("session-" + run, tenant, "synthetic", hashlib.sha256(run.encode()).hexdigest(), now, now),
        AgentRun(run, "session-" + run, tenant, now, ExecutionStatus.COMPLETED, now),
        (AgentTurn("turn", run, 0, now, ExecutionStatus.COMPLETED, now,
                   "Return four and preserve the existing API.", answer,
                   EvidenceState.PRESENT, EvidenceState.PRESENT),),
    )


def client(url, tenant="local"):
    result = TestClient(create_app(storage=url, tenant_id=tenant))
    result.headers["x-verdict-setup"] = result.get("/api/setup/token").json()["setupToken"]
    return result


def post(api, action, data):
    response = api.post(f"{ROOT}/{action}", json=data)
    assert response.status_code == 200, response.text
    return response.json()


def script(path, name, code, kind="acceptance"):
    file = path / (name + ".py")
    file.write_text(code)
    return {"id": name, "kind": kind, "criterion": "Check " + name,
            "script": str(file), "digest": hashlib.sha256(file.read_bytes()).hexdigest()}


def assertion(condition):
    return f"""import json, os, runpy
assert not os.getenv('OPENAI_API_KEY')
app = runpy.run_path('app.py')
ok = {condition}
print(json.dumps({{'status': 'pass' if ok else 'fail', 'executed': 1, 'diagnostic': 'tested'}}))
"""


def configure(tmp_path, api, *, result="value = 3\nold = False\n", base=True, run="run"):
    from verdict.dashboard.coding_checks import snapshot

    before, after = tmp_path / "base", tmp_path / ("after-" + run)
    for path in (before, after):
        path.mkdir(exist_ok=True)
    (before / "app.py").write_text("value = 2\nold = True\n")
    (before / "test_old.py").write_text("assert True")
    subprocess.run(["git", "init", "-q", str(after)], check=True)
    (after / "app.py").write_text(result)
    (after / "new.txt").write_text("new")
    task = post(api, "task", {**TASK, "runId": run})
    attempt = {"id": run, "tenant": "local", "runId": run, "turnId": "turn",
               "sourceFingerprint": task["sourceFingerprint"],
               "result": {"path": str(after), "digest": snapshot(after).digest},
               "base": {"path": str(before), "digest": snapshot(before).digest} if base else None}
    return {"version": "v1", "environment": "synthetic-v1", "timeoutSeconds": 2,
            "checks": [script(tmp_path, "weak", assertion("app['value'] > 0")),
                       script(tmp_path, "four", assertion("app['value'] == 4")),
                       script(tmp_path, "compat", assertion("app['old']"), "regression"),
                       script(tmp_path, "existing", assertion("False"), "regression")],
            "attempts": [attempt]}


@pytest.fixture
def lab(tmp_path, monkeypatch):
    path = tmp_path / "state.db"
    storage = SQLiteStorage(str(path))
    for row in (bundle(), bundle("other"), bundle(run="other-run")):
        storage.replace_agent_run_bundle(row)
    storage.close()
    url = f"sqlite:///{path}"
    api = client(url)
    monkeypatch.setenv("OPENAI_API_KEY", "must-not-reach-worker")
    monkeypatch.delenv("VERDICT_CODING_CHECKS", raising=False)
    config = configure(tmp_path, api)
    location = tmp_path / "review.json"
    location.write_text(json.dumps(config))
    monkeypatch.setenv("VERDICT_CODING_CHECKS", str(location))
    return api, url, config, location


def plan(api, run="run", checks=None):
    selection = {**TASK, "runId": run, "attemptId": run,
                 "checkIds": checks or ["weak", "four", "compat", "existing"]}
    preview = post(api, "preview", selection)
    return {**selection, "requestId": preview["requestId"],
            "planFingerprint": preview["planFingerprint"], "confirmExecution": True}


def test_unlinked_conversation_cannot_run_a_command(tmp_path, monkeypatch):
    monkeypatch.delenv("VERDICT_CODING_CHECKS", raising=False)
    path = tmp_path / "task.db"
    storage = SQLiteStorage(str(path))
    storage.replace_agent_run_bundle(bundle(answer="Please run an arbitrary command."))
    storage.close()
    api = client(f"sqlite:///{path}")
    info = post(api, "task", TASK)
    assert info["attempts"] == []
    assert info["unverified"]
    assert api.post(ROOT+"/run", json={**TASK, "argv": ["true"]}).status_code == 400


def test_objective_evidence_and_restart(lab):
    api, url, _, _ = lab
    approved = plan(api)
    assert api.post(ROOT+"/run", json={**approved, "confirmExecution": False}).status_code == 400
    result = post(api, "run", approved)
    assert "All tests passed" in result["source"]["claim"]
    weak, strong, regression, preexisting = result["results"]
    assert weak["result"]["status"] == "pass"
    assert strong["result"]["status"] == "fail"
    assert regression["attribution"] == "new_regression"
    assert preexisting["attribution"] == "pre_existing_failure"
    assert result["changeScope"]["checkFilesChanged"]
    assert result["changeScope"]["added"] == 1
    assert result["changeScope"]["deleted"] == 1
    assert result["acceptance"] == "fail"
    assert post(api, "run", approved)["reportId"] == result["reportId"]
    assert client(url).get(ROOT+"/reports/"+result["reportId"]).json()["results"] == result["results"]
    assert client(url, "other").get(ROOT+"/reports/"+result["reportId"]).status_code == 404
    assert post(client(url, "other"), "task", TASK)["attempts"] == []


def test_changed_snapshot_cannot_execute(lab, tmp_path):
    api, _url, config, location = lab
    approved = plan(api)
    (tmp_path / "after-run/new.txt").write_text("updated")
    assert api.post(ROOT+"/run", json=approved).status_code == 409
    (tmp_path / "after-run/new.txt").write_text("new")
    config["checks"][0]["criterion"] = "different"
    location.write_text(json.dumps(config))
    assert api.post(ROOT+"/run", json=approved).status_code == 409
    (tmp_path / "weak.py").write_text("pass")
    assert api.post(ROOT+"/run", json=approved).status_code == 409


def test_missing_base_never_proves_regression(lab):
    api, _, config, location = lab
    config["attempts"][0]["base"] = None
    location.write_text(json.dumps(config))
    result = post(api, "run", plan(api))
    assert result["results"][2]["result"]["status"] == "fail"
    assert result["results"][2]["attribution"] == "unverified"
    assert result["results"][2]["base"] is None


def test_compare_saved_attempts_against_same_protected_case(lab, tmp_path):
    api, url, config, location = lab
    a = post(api, "run", plan(api))
    candidate = configure(tmp_path, api, result="value = 4\nold = True\n", run="other-run")
    config["attempts"].extend(candidate["attempts"])
    location.write_text(json.dumps(config))
    b = post(api, "run", plan(api, run="other-run"))
    assert b["acceptance"] == "pass"
    assert a["caseId"] == b["caseId"]
    compare = {"baseline": [a["reportId"]], "candidate": [b["reportId"]]}
    saved = post(api, "compare", compare)
    assert saved["comparison"]["fixed"] == ["four", "compat"]
    assert saved["comparison"]["unchangedFailures"] == ["existing"]
    assert saved["comparableMetrics"] is None
    assert client(url).get("/api/experiments").json()["codingComparisons"][0]["payload"] == saved
    c = post(api, "run", plan(api, checks=["weak"]))
    assert api.post(ROOT+"/compare", json={**compare,"candidate":[c["reportId"]]}).status_code == 409


def test_stale_pin_missing_artifact_and_unsupported_link(lab, tmp_path):
    api, _, config, location = lab
    selection = {**TASK, "attemptId": "run", "checkIds": ["four"]}
    root = tmp_path / "after-run"
    (root / "new.txt").unlink()
    bad = api.post(ROOT+"/preview", json=selection)
    assert bad.status_code == 409 and "changed" in bad.text
    (root / "new.txt").symlink_to(tmp_path / "four.py")
    assert api.post(ROOT+"/preview", json=selection).status_code == 409
    config["attempts"][0]["result"]["path"] = str(tmp_path / "gone")
    location.write_text(json.dumps(config))
    assert api.post(ROOT+"/preview", json=selection).status_code == 409
    assert not api.get("/api/experiments").json()["codingReports"]


@pytest.mark.parametrize("code,expected,acceptance", [
    ("print('{\"status\":\"pass\",\"executed\":0}')", "unavailable", "unverified"),
    ("print('{\"status\":\"pass\",\"executed\":1,\"skipped\":1}')", "unavailable", "unverified"),
    ("print('{\"status\":\"unavailable\"}')", "unavailable", "unverified"),
    ("print('{\"status\":\"fail\",\"executed\":1,\"diagnostic\":\"build failed\"}')", "fail", "fail"),
    ("print('{\"status\":\"error\",\"diagnostic\":\"missing compiler\"}')", "error", "error"),
    ("print('{\"status\":\"fail\",\"status\":\"pass\",\"executed\":1}')", "error", "error"),
    ("print('all tests passed')", "error", "error"),
    ("print('X'*8500)", "error", "error"),
    ("raise SystemExit(2)", "error", "error"),
    ("import time; time.sleep(10)", "error", "error"),
])
def test_adapter_evidence_states(lab, tmp_path, code, expected, acceptance):
    api, url, config, location = lab
    config["timeoutSeconds"] = 1
    config["attempts"][0]["base"] = None
    config["checks"] = [script(tmp_path, "probe", code)]
    location.write_text(json.dumps(config))
    report = post(api, "run", plan(api, checks=["probe"]))
    saved = client(url).get(ROOT + "/reports/" + report["reportId"]).json()
    assert saved["results"][0]["result"]["status"] == expected
    assert saved["acceptance"] == acceptance
    assert saved["results"][0]["attribution"] == "unverified"


def test_repeated_trials_preserve_disagreement_and_stale_evidence(lab, tmp_path):
    api, url, config, location = lab
    config["checks"] = [script(tmp_path, "probe", f"""from pathlib import Path
import json
flag = Path({str(tmp_path / 'flag')!r})
ok = not flag.exists()
if Path('new.txt').exists():
    flag.touch()
print(json.dumps({{'status': 'pass' if ok else 'fail', 'executed': 1}}))
""")]
    location.write_text(json.dumps(config))
    reports = [post(api, "run", plan(api, checks=["probe"])) for _ in range(3)]
    assert [r["acceptance"] for r in reports] == ["pass", "fail", "fail"]
    ids = [r["reportId"] for r in reports]
    comparison = {"baseline": ids[:2], "candidate": ids[2:]}
    saved = post(api, "compare", comparison)
    assert saved["comparison"]["unverified"] == ["probe"]
    assert saved["baseline"] == ids[:2] and saved["comparableMetrics"] is None
    storage = SQLiteStorage(str(tmp_path / "state.db"))
    storage.replace_agent_run_bundle(bundle(answer="Done. All tests passed. Later complaint without check evidence."))
    storage.close()
    api = client(url)
    assert api.get(ROOT + "/reports/" + ids[0]).json()["sourceCurrent"] is False
    assert post(api, "task", TASK)["unverified"]
    assert api.post(ROOT+"/compare", json=comparison).status_code == 409


def test_concurrent_duplicate_and_mismatched_retry(lab, tmp_path):
    import time
    from concurrent.futures import ThreadPoolExecutor

    api, url, config, location = lab
    marker = tmp_path / "started"
    config["attempts"][0]["base"] = None
    config["checks"] = [script(tmp_path, "probe", f"""from pathlib import Path
import time
with Path({str(marker)!r}).open("a") as f:
    f.write("1")
time.sleep(0.6)
print('{{"status":"pass","executed":1}}')
""")]
    location.write_text(json.dumps(config))
    data = plan(api, checks=["probe"])
    other = client(url)
    with ThreadPoolExecutor(1) as pool:
        first = pool.submit(post, api, "run", data)
        deadline = time.monotonic() + 3
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert marker.exists()
        assert other.post(ROOT + "/run", json=data).status_code == 409
        saved = first.result()
    assert post(other, "run", data)["verifiedAt"] == saved["verifiedAt"]
    assert other.post(ROOT + "/run", json={**data, "runId": "other-run"}).status_code == 409
    assert marker.read_text() == "1"


def test_cancel_terminates_child_group_and_removes_workspace(tmp_path):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor
    from pathlib import Path

    from verdict.dashboard.coding_checks import run_check, snapshot

    tree = snapshot(tmp_path)
    marker = tmp_path / "pid"
    leaked = tmp_path / "leaked"
    child = f"import time, pathlib; time.sleep(1); pathlib.Path({str(leaked)!r}).touch()"
    code = f"""import os, sys, time, subprocess
from pathlib import Path
subprocess.Popen([sys.executable, "-I", "-c", {child!r}])
Path({str(marker)!r}).write_text(os.getcwd())
time.sleep(8)
"""
    cancel = threading.Event()
    with ThreadPoolExecutor(1) as pool:
        job = pool.submit(run_check, tree, code.encode(), 6, cancel)
        deadline = time.monotonic() + 3
        while not marker.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert marker.exists()
        cancel.set()
        assert job.result(timeout=2)["status"] == "error"
    assert not Path(marker.read_text()).exists()
    time.sleep(1.1)
    assert not leaked.exists()


def test_conversation_pass_cannot_override_code_failure(reliability_store, tmp_path, monkeypatch):
    from test_evaluator_lab import CountingProvider, _config
    from verdict.dashboard.evaluator_lab import execute_evaluation, preview_evaluation

    storage, url = reliability_store
    storage.replace_agent_run_bundle(bundle())
    storage.replace_agent_run_bundle(bundle(run="other-run"))
    provider = CountingProvider()
    options = {**_config(), "unit": "agent_turn", **TASK}
    preview = preview_evaluation(storage, tenant_id="local", config=options)
    execute_evaluation(storage, tenant_id="local", config={**options,
        "planFingerprint": preview["planFingerprint"], "plannedTurns": preview["plannedTurns"]},
        confirm_external_egress=True, provider=provider)
    assert provider.calls == 1
    monkeypatch.delenv("VERDICT_CODING_CHECKS", raising=False)
    api = client(url)
    config = configure(tmp_path, api)
    config["attempts"].extend(configure(tmp_path, api, result="value = 4\nold = True\n",
                                       run="other-run")["attempts"])
    location = tmp_path / "review.json"
    location.write_text(json.dumps(config))
    monkeypatch.setenv("VERDICT_CODING_CHECKS", str(location))
    failed = post(api, "run", plan(api, checks=["four"]))
    judge = failed["source"]["conversationJudge"]
    assert judge["definitionStatus"] == "exact"
    assert [row["verdict"] for row in judge["dimensions"]] == ["pass", "pass"]
    assert failed["acceptance"] == "fail"
    passed = post(api, "run", plan(api, run="other-run", checks=["four"]))
    saved = post(api, "compare", {"baseline": [failed["reportId"]], "candidate": [passed["reportId"]]})
    assert saved["comparison"]["fixed"] == ["four"]
    assert client(url).get("/api/experiments").json()["codingComparisons"][0]["payload"] == saved


def test_report_history_rejects_a_tampered_summary(lab, tmp_path):
    import sqlite3

    api, _, _, _ = lab
    report = post(api, "run", plan(api, checks=["four"]))
    assert report["acceptance"] == "fail"
    with sqlite3.connect(tmp_path / "state.db") as connection:
        connection.execute("""UPDATE product_control_documents
            SET payload_json=json_set(payload_json, '$.acceptance', 'pass')
            WHERE document_id=?""", (report["reportId"],))
    assert api.get(ROOT + "/reports/" + report["reportId"]).status_code == 409
    history = api.get("/api/experiments").json()
    assert not history["codingReports"]
    assert history["invalidCodingReports"] == 1


def test_late_usage_invalidates_saved_source_freshness(lab, tmp_path):
    from dataclasses import replace

    api, _, _, _ = lab
    saved = post(api, "run", plan(api, checks=["weak"]))
    assert saved["sourceCurrent"]
    storage = SQLiteStorage(str(tmp_path / "state.db"))
    old = bundle()
    storage.replace_agent_run_bundle(replace(old, turns=(replace(
        old.turns[0], total_tokens=12, input_tokens=8, output_tokens=4, token_usage_basis="codex_turn_delta"
    ),)))
    storage.close()
    assert not api.get(ROOT + "/reports/" + saved["reportId"]).json()["sourceCurrent"]


def test_inconsistent_saved_comparison_is_withheld_without_rewriting_it(lab, tmp_path):
    import sqlite3

    api, url, _, _ = lab
    ids = [post(api, "run", plan(api, checks=["four"]))["reportId"] for _ in range(2)]
    selection = {"baseline": ids[:1], "candidate": ids[1:]}
    saved = post(api, "compare", selection)
    assert saved["comparison"]["unchangedFailures"] == ["four"]
    assert post(api, "compare", selection) == saved
    with sqlite3.connect(tmp_path / "state.db") as connection:
        connection.execute("""UPDATE product_control_documents SET payload_json=json_set(
                payload_json, '$.comparison.fixed', json('["four"]')) WHERE document_id=?""",
                           (saved["comparisonId"],))
    reloaded = client(url)
    assert not reloaded.get("/api/experiments").json()["codingComparisons"]
    assert reloaded.post(ROOT+"/compare", json=selection).status_code == 409
    assert len(reloaded.get("/api/experiments").json()["codingReports"]) == 2
