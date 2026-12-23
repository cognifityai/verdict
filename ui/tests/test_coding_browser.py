"""Optional installed-browser coverage of the packaged dashboard on loopback."""
import asyncio
import json
import socket
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from test_coding_verification import configure, script
from test_coding_verification import lab as lab
from verdict.dashboard.app import create_app


@pytest.mark.parametrize("width", [1440, 390])
def test_verify_compare_reload_in_browser(width, lab, tmp_path):
    playwright = pytest.importorskip("playwright.sync_api")
    from test_evaluator_lab import CountingProvider, _config
    from verdict.dashboard.evaluator_lab import execute_evaluation, preview_evaluation
    from verdict.storage import SQLiteStorage

    api, url, config, location = lab
    storage = SQLiteStorage(str(tmp_path / "state.db"))
    for run in ("run", "other-run"):
        options = {**_config(), "unit": "agent_turn", "runId": run, "turnId": "turn"}
        if run == "run":
            options["rubric"]["dimensions"][0]["description"] = 'Review {"api_key":"BROWSER-CANARY-123"}'
        preview = preview_evaluation(storage, tenant_id="local", config=options)
        execute_evaluation(storage, tenant_id="local", config={**options,
            "planFingerprint": preview["planFingerprint"], "plannedTurns": preview["plannedTurns"]},
            confirm_external_egress=True, provider=CountingProvider())
    storage.close()
    assert b"BROWSER-CANARY-123" not in (tmp_path / "state.db").read_bytes()
    other = configure(tmp_path, api, result="value = 4\nold = True\n", run="other-run")
    config["attempts"].extend(other["attempts"])
    config["checks"].extend([
        script(tmp_path, "dependency", "raise SystemExit(1)"),
        script(tmp_path, "skipped", """print('{"status":"pass","executed":0}')"""),
    ])
    location.write_text(json.dumps(config))
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    origin = f"http://127.0.0.1:{listener.getsockname()[1]}"
    app = create_app(storage=url, tenant_id="local")
    pending, release = threading.Event(), threading.Event()

    @app.middleware("http")
    async def delay_first_task(request, call_next):
        response = await call_next(request)
        if request.url.path.endswith("/coding/task") and not pending.is_set():
            pending.set()
            await asyncio.to_thread(release.wait, 12)
        return response

    server = uvicorn.Server(uvicorn.Config(app, log_level="error", ws="none"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]}, daemon=True)
    thread.start()
    try:
        with playwright.sync_playwright() as session:
            options = {} if Path(session.chromium.executable_path).exists() else {"channel": "chrome"}
            browser = session.chromium.launch(**options)
            page = browser.new_page(viewport={"width": width, "height": 900})
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("console", lambda msg: errors.append((msg.text, msg.location)) if msg.type == "error" else None)
            page.set_default_timeout(7500)
            def button(title):
                return page.get_by_role("button", name=title, exact=True)
            def visible(text):
                playwright.expect(page.get_by_text(text, exact=False).first).to_be_visible()
            def fits():
                assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            try:
                # Reorder real API responses while changing the selected run.
                page.goto(origin + "/dashboard#tab=explore&section=runs&run=run&turn_id=turn")
                button("Verify this coding task").click()
                assert pending.wait(5)
                page.goto(origin + "/dashboard#tab=explore&section=runs&run=other-run&turn_id=turn")
                visible("View saved evaluator definition")
                button("Verify this coding task").click()
                choice = page.get_by_label("Host-approved attempt")
                playwright.expect(choice).to_have_value("other-run")
                release.set()
                button("Preview snapshots and checks").click()
                playwright.expect(button("Run checks and save report")).to_be_disabled()
                playwright.expect(choice).to_have_value("other-run")
                page.reload()
                for run in ("run", "other-run"):
                    page.goto(origin + "/dashboard#tab=explore&section=runs&run=" + run + "&turn_id=turn")
                    visible("Definition withheld" if run == "run" else "View saved evaluator definition")
                    assert "BROWSER-CANARY-123" not in page.content()
                    button("Verify this coding task").click()
                    visible("Check four")
                    if run == "run":
                        artifact = tmp_path / "after-run/new.txt"
                        artifact.write_text("changed")
                        with page.expect_response("**/api/experiments/coding/preview") as rejected:
                            button("Preview snapshots and checks").click()
                        assert rejected.value.status == 409
                        visible("Snapshot changed")
                        # Chrome may log the intentional HTTP conflict. Only this
                        # exact request is expected to fail during the test.
                        if errors:
                            assert len(errors) == 1
                            message, source = errors.pop()
                            assert source["url"] == rejected.value.url and "409" in message
                        playwright.expect(button("Run checks and save report")).to_have_count(0)
                        artifact.write_text("new")
                        config["checks"][0]["criterion"] = "Updated protected criterion"
                        location.write_text(json.dumps(config))
                        button("Preview snapshots and checks").click()
                        visible("Updated protected criterion")
                        playwright.expect(button("Run checks and save report")).to_have_count(0)
                    page.get_by_label("weak · acceptance").uncheck()
                    button("Preview snapshots and checks").click()
                    visible("Excluded checks")
                    page.get_by_label("weak · acceptance").check()
                    playwright.expect(button("Run checks and save report")).to_have_count(0)
                    button("Preview snapshots and checks").click()
                    playwright.expect(button("Run checks and save report")).to_be_disabled()
                    page.get_by_label("I trust this code").check()
                    button("Run checks and save report").click()
                    visible("Saved verification · " + run)
                    visible("relevance pass")
                    assert "BROWSER-CANARY-123" not in page.content()
                    visible("new regression" if run == "run" else "Protected acceptance checks · Execution error")
                    visible("Evidence unavailable")
                    visible("Execution error")
                    fits()
                page.goto(origin + "/dashboard#tab=evaluate&section=cases")
                page.get_by_label("Compare run ").select_option("baseline")
                page.get_by_label("Compare other-run ").select_option("candidate")
                button("Compare saved attempts").click()
                visible("fixed · four, compat")
                fits()
                page.reload()
                page.get_by_label("Saved coding comparison").select_option(index=1)
                visible("fixed · four, compat")
                page.get_by_role("button", name="run ·").first.click()
                visible("Saved verification")
                fits()
                # Use a real browser disconnect, including the app's middleware.
                marker = tmp_path / "running"
                config["timeoutSeconds"] = 10
                config["checks"] = [script(tmp_path, "long", f"""import time
from pathlib import Path
Path({str(marker)!r}).write_text(str(Path.cwd()))
time.sleep(8)
print('{{"status":"pass","executed":1}}')
""")]
                location.write_text(json.dumps(config))
                page.goto(origin + "/dashboard#tab=explore&section=runs&run=run&turn_id=turn")
                button("Verify this coding task").click()
                button("Preview snapshots and checks").click()
                page.get_by_label("I trust this code").check()
                button("Run checks and save report").click()
                deadline = time.monotonic() + 4
                while not marker.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                assert marker.exists()
                button("Cancel verification").click()
                temp_copy = Path(marker.read_text())
                deadline = time.monotonic() + 3
                while temp_copy.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                assert not temp_copy.exists()
                assert len(api.get("/api/experiments").json()["codingReports"]) == 2
                assert not errors
            except Exception:
                page.screenshot(path=str(tmp_path / f"failure-{width}.png"), full_page=True)
                print(page.locator("body").inner_text()[-2600:], errors)
                raise
            finally:
                browser.close()
    finally:
        release.set()
        server.should_exit = True
        thread.join(5)
        listener.close()
