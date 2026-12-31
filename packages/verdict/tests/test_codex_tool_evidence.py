"""Synthetic Codex evidence through local capture, storage and turn analysis."""

import json
from contextlib import closing

import pytest
from verdict.dashboard.app import build_agent_turn_analysis
from verdict.storage import SQLiteStorage
from verdict.telemetry.local_agents import capture_local_agents


def _row(kind, **fields):
    outer = "response_item" if "call" in kind else "event_msg"
    return {"type": outer, "timestamp": "2026-01-01T12:00:00Z",
            "payload": {"type": kind, **fields}}


def _completed(key, **fields):
    return _row("item_completed", turn_id="alpha", item={"id": key, **fields})


def _capture(root, rows, *, content=True, close=True):
    history = root / "sessions"
    history.mkdir(exist_ok=True)
    records = [{"type": "session_meta", "payload": {"id": "example"}},
               _row("task_started", turn_id="alpha"), *rows]
    if close:
        records.append(_row("task_complete", turn_id="alpha"))
    (history / "example.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    with closing(SQLiteStorage(str(root / "store.db"))) as store:
        summary = capture_local_agents(store, tenant_id="local", codex_root=history,
                                       capture_content=content)
        assert summary.stored == 1, summary
        [bundle] = store.list_agent_run_bundles("local")
        assert not store.list_agent_run_bundles("other")
        return bundle


def _analysis(root, bundle):
    return build_agent_turn_analysis(
        f"sqlite:///{root / 'store.db'}", tenant="local",
        run_id=bundle.run.run_id, turn_id=bundle.turns[0].turn_id,
    )


@pytest.mark.parametrize("content", [True, False])
def test_mcp_same_tool_distinct_servers_and_failed_result(tmp_path, content):
    rows = []
    for server, error in [("archive", True), ("garden", False)]:
        completion = _completed(server, type="McpToolCall", server=server, tool="find",
                                status="failed" if error else "completed",
                                result={"isError": error, "data": {"key": "never-persist"}})
        rows += [_row("function_call", name="find", namespace=f"mcp__{server}", call_id=server),
                 _row("function_call_output", call_id=server, output="opaque"),
                 completion, completion]
    bundle = _capture(tmp_path, rows, content=content)
    assert len(bundle.events) == 4
    assert [e.attributes.get("mcp_server") for e in bundle.events] == [
        "archive", "archive", "garden", "garden",
    ]
    assert [e.attributes["tool_origin"] for e in bundle.events[::2]] == ["mcp", "mcp"]
    assert [e.status.value for e in bundle.events[1::2]] == ["failed", "completed"]
    assert "never-persist" not in repr(bundle)
    report = _analysis(tmp_path, bundle)
    assert [s["code"] for s in report["reviewSignals"]] == ["tool_error"]
    assert "archive.find" in str(report) and "garden.find" in str(report)
    assert "never-persist" not in str(report)


@pytest.mark.parametrize(("name", "text", "expected"), [
    ("exec", "Script failed\nWall time 0.2 seconds\nOutput:\n", "failed"),
    ("wait", "Script completed\nWall time 1 seconds\nOutput:\nScript failed", "completed"),
    ("exec", "Script running with cell ID 4", "unknown"),
    ("exec", "log: Script failed", "unknown"),
    ("different", "Script failed\nWall time 2 seconds\nOutput:\n", "unknown"),
    ("exec_command", "Chunk ID: aaa\nWall time: 0.1 seconds\nProcess exited with code -1\n"
                     "Original token count: 0\nOutput:\n", "failed"),
    ("write_stdin", "Process exited with code 2\nOutput:\n", "failed"),
    ("exec_command", "Process running with session ID 4\nOutput:\nProcess exited with code 1",
     "unknown"),
    ("exec_command", "Process exited with code 2147483648\nOutput:\n", "unknown"),
])
def test_tool_specific_terminal_headers(tmp_path, name, text, expected):
    rows = [_row("function_call", name=name, call_id="op"),
            _row("function_call_output", call_id="op",
                 output=[{"type": "input_text", "text": text}])]
    bundle = _capture(tmp_path, rows, content=False)
    [result] = [e for e in bundle.events if e.event_type.value == "tool_result"]
    assert result.status.value == expected
    assert "result" not in result.attributes


def test_child_failure_does_not_fail_wrapper_or_move_saved_ids(tmp_path):
    command = _completed("inner", type="CommandExecution", exit_code=7, status="failed",
                         command="never-persist", aggregated_output="never-persist")
    rows = [_row("custom_tool_call", name="exec", call_id="outer"), command, command,
            _completed("second", type="McpToolCall", server="atlas", tool="fetch",
                       status="completed", result={"isError": False}),
            _row("custom_tool_call_output", call_id="outer",
                 output="Script completed\nWall time 0.5 seconds\nOutput:\n")]
    early = _capture(tmp_path, rows, close=False)
    final = _capture(tmp_path, rows)
    assert [e.event_id for e in early.events] == [e.event_id for e in final.events[:2]]
    assert final.events[1].status.value == "completed"
    assert [e.attributes.get("exit_code") for e in final.events
            if e.event_type.value == "command"] == [7]
    assert [e.attributes.get("mcp_server") for e in final.events
            if e.event_type.value == "tool_call"] == [None, "atlas"]
    assert "never-persist" not in repr(final)
    assert [s["code"] for s in _analysis(tmp_path, final)["reviewSignals"]] == ["command_failed"]
    assert _capture(tmp_path, rows).events == final.events


def test_late_command_bound_by_turn_id_reused_tool_id_and_cancel(tmp_path):
    rows = [_row("task_complete", turn_id="alpha"), _row("task_started", turn_id="beta"),
            _row("function_call", name="fetch", call_id="key", namespace="mcp__ocean__"),
            _completed("key", type="CommandExecution", status="failed", exit_code=3),
            _row("item_completed", turn_id="beta",
                 item={"type": "McpToolCall", "id": "key", "tool": "fetch",
                       "server": "ocean", "status": "cancelled"}),
            _row("function_call_output", call_id="key", output="opaque"),
            _row("task_complete", turn_id="beta")]
    bundle = _capture(tmp_path, rows, close=False)
    first, second = bundle.turns
    [child] = [e for e in bundle.events if e.turn_id == first.turn_id]
    assert child.status.value == "failed"
    call, result = [e for e in bundle.events if e.turn_id == second.turn_id]
    assert call.status.value == "unknown" and result.status.value == "cancelled"
    assert result.attributes["mcp_server"] == "ocean"


def test_conflicting_and_ambiguous_ids_do_not_associate(tmp_path):
    rows = []
    for key in ("a", "b", "c", "d"):
        rows += [_row("function_call", name="read", call_id=key),
                 _row("function_call_output", call_id=key, output="opaque")]
    rows += [_row("function_call", name="read", call_id="a"),
             _completed("a", type="McpToolCall", server="atlas", tool="read", status="failed"),
             _completed("b", type="McpToolCall", server="atlas", tool="read", status="failed"),
             _completed("b", type="McpToolCall", server="atlas", tool="read", status="completed"),
             _completed("c", type="McpToolCall", server="atlas", tool="different", status="failed"),
             _completed("d", type="McpToolCall", server="private@example.com", tool="read",
                        status="failed"),
             _completed("too-big", type="CommandExecution", exit_code=True, status="failed"),
             _completed("none", type="CommandExecution", status="inProgress"),
             _completed("", type="CommandExecution", status="failed", exit_code=7)]
    bundle = _capture(tmp_path, rows)
    assert len(bundle.events) == 9
    assert all(e.status.value == "unknown" for e in bundle.events)
    assert "private@example.com" not in repr(bundle)


def test_same_command_completion_and_echo_report_one_failure(tmp_path):
    rows = [_row("function_call", name="exec_command", call_id="echo"),
            _completed("echo", type="CommandExecution", status="failed", exit_code=2),
            _row("function_call_output", call_id="echo",
                 output="Process exited with code 2\nOutput:\n")]
    bundle = _capture(tmp_path, rows)
    assert len(_analysis(tmp_path, bundle)["reviewSignals"]) == 1
    [result] = [event for event in bundle.events if event.event_type.value == "tool_result"]
    assert result.status.value == "failed" and result.attributes["exit_code"] == 2


def test_namespace_works_without_completion_and_does_not_parse_script_text(tmp_path):
    rows = [_row("function_call", name="exec", call_id="outer", namespace="mcp__painter"),
            _row("function_call_output", call_id="outer",
                 output="Script failed\nWall time 1 seconds\nOutput:\n")]
    bundle = _capture(tmp_path, rows, content=False)
    assert [e.attributes.get("mcp_server") for e in bundle.events] == ["painter", "painter"]
    assert bundle.events[1].status.value == "unknown"


def test_rescan_enriches_direct_results_without_moving_retained_window(tmp_path, monkeypatch):
    from verdict.telemetry import local_agents

    monkeypatch.setattr(local_agents, "_MAX_STORED_EVENTS", 4)
    rows = [_row("function_call", name="query", call_id="one"),
            _row("function_call_output", call_id="one", output="opaque"),
            _row("task_complete", turn_id="alpha"), _row("task_started", turn_id="beta"),
            _row("function_call", name="read", call_id="two"),
            _row("function_call_output", call_id="two", output="ok"),
            _row("task_complete", turn_id="beta")]
    before = _capture(tmp_path, rows, close=False)
    extra = [_completed("one", type="McpToolCall", server="sky", tool="query", status="failed"),
             _completed("inner", type="CommandExecution", status="failed", exit_code=5)]
    after = _capture(tmp_path, rows + extra, close=False)
    assert [e.event_id for e in before.events] == [e.event_id for e in after.events]
    assert any(e.attributes.get("mcp_server") == "sky" and e.status.value == "failed"
               for e in after.events)
    with closing(SQLiteStorage(str(tmp_path / "store.db"))) as store:
        assert store._conn.execute("SELECT local_projection_complete FROM import_sources").fetchone()[0] == 0
    assert _capture(tmp_path, rows + extra, close=False).events == after.events


def test_untrusted_header_and_metadata_cannot_create_tool_error(tmp_path):
    rows = [_row("function_call", name="exec", call_id="a", namespace="mcp__private@example.com"),
            _row("function_call_output", call_id="a", output="Script failed\nWall time . seconds\nOutput:\n"),
            _completed("long", type="McpToolCall", server="x" * 129, tool="page",
                       result={"isError": True}),
            _completed("a", type="McpToolCall", server="atlas", tool="exec",
                       result={"isError": "false"})]
    bundle = _capture(tmp_path, rows)
    assert len(bundle.events) == 2
    assert "private@example.com" not in repr(bundle)
    assert all(e.status.value == "unknown" for e in bundle.events)


def test_result_before_call_repeated_completion_and_disagreeing_server(tmp_path):
    fact = _completed("a", type="McpToolCall", server="library", tool="read",
                      status="completed", result={"isError": True})
    rows = [fact, _row("function_call_output", call_id="a", output="opaque"),
            _row("function_call", name="read", call_id="a"),
            {**fact, "timestamp": "2026-01-01T12:00:01Z"},
            _row("function_call", name="read", call_id="b", namespace="mcp__north"),
            _completed("b", type="McpToolCall", server="south", tool="read", status="failed"),
            _row("function_call_output", call_id="b", output="opaque")]
    result, call, other, unknown = _capture(tmp_path, rows).events
    assert result.status.value == "failed"
    assert result.attributes["mcp_server"] == call.attributes["mcp_server"] == "library"
    assert other.attributes["mcp_server"] == "north"
    assert unknown.status.value == "unknown"


def test_result_record_id_is_not_a_call_id(tmp_path):
    rows = [_row("function_call", name="wait", call_id="collision"),
            _row("function_call_output", id="collision",
                 output="Script failed\nWall time 2 seconds\nOutput:\n")]
    _, result = _capture(tmp_path, rows).events
    assert not result.attributes["call_id"]
    assert result.status.value == "unknown"


def test_duplicate_completion_keys_and_malformed_header_prefixes(tmp_path):
    from verdict.telemetry.codex_tools import terminal_header

    for prefix in (" ", "0", "{", "output\n", "\u200b", "<tag>", "\r", "done" * 1000):
        assert terminal_header("exec", prefix + "Script failed\nWall time 1 seconds\nOutput:\n") == (
            None, None,
        )
    path = tmp_path / "duplicate.jsonl"
    item = _completed("key", type="CommandExecution", status="failed", exit_code=9)
    row = json.dumps(item).replace('"exit_code": 9', '"exit_code": 0, "exit_code": 9')
    path.write_text(json.dumps({"type": "session_meta", "payload": {"id": "dup"}}) + "\n"
                    + json.dumps(_row("task_started", turn_id="alpha")) + "\n" + row + "\n"
                    + json.dumps(_row("task_complete", turn_id="alpha")) + "\n")
    with closing(SQLiteStorage(str(tmp_path / "store.db"))) as store:
        assert capture_local_agents(store, tenant_id="local", codex_root=tmp_path).stored == 1
        [bundle] = store.list_agent_run_bundles("local")
        assert not bundle.events
