"""Read only Codex's explicit tool metadata, never arbitrary result prose."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime

from verdict.evidence import ExecutionStatus
from verdict.redaction import redact_structure

_IDENTIFIER = re.compile(r"[A-Za-z0-9_.-]{1,128}")
_SCRIPT = re.compile(r"Script (failed|completed)\nWall time [0-9]+(?:\.[0-9]+)? seconds\nOutput:(?:\n|$)")
_PROCESS = re.compile(
    r"(?:Chunk ID: [a-fA-F0-9]+\n)?(?:Wall time: [0-9]+(?:\.[0-9]+)? seconds\n)?"
    r"Process exited with code (-?[0-9]{1,10})\n"
    r"(?:Original token count: [0-9]+\n)?Output:(?:\n|$)"
)


def _identifier(value: object) -> str | None:
    if isinstance(value, str) and _IDENTIFIER.fullmatch(value) and redact_structure(value) == value:
        return value
    return None


def server_from_namespace(value: object) -> str | None:
    if isinstance(value, str) and value.startswith("mcp__"):
        return _identifier(value[5:].removesuffix("__"))
    return None


def bounded_exit_code(value: object) -> int | None:
    return value if type(value) is int and abs(value) <= 2**31 - 1 else None


def terminal_header(name: str, output: object) -> tuple[int | None, bool | None]:
    if isinstance(output, list) and output and isinstance(output[0], dict):
        first = output[0]
        output = first.get("text") if first.get("type") == "input_text" else None
    if isinstance(output, str):
        header = output[:512].replace("\r\n", "\n")
        if name in ("exec", "wait") and (match := _SCRIPT.match(header)):
            return None, match[1] == "failed"
        if name in ("exec_command", "write_stdin") and (match := _PROCESS.match(header)):
            code = bounded_exit_code(int(match[1]))
            if code is not None:
                return code, code != 0
    return None, None


@dataclass(frozen=True)
class Completion:
    at: datetime = field(compare=False)
    status: ExecutionStatus
    code: int | None
    server: str | None
    tool: str | None

    @property
    def error(self) -> bool | None:
        if self.status in (ExecutionStatus.COMPLETED, ExecutionStatus.FAILED):
            return self.status is ExecutionStatus.FAILED
        return None


def completion(item: dict, at: datetime) -> Completion | None:
    server = tool = code = None
    error = None
    if item.get("type") == "McpToolCall":
        server = _identifier(item.get("server"))
        tool = _identifier(item.get("tool"))
        if not server or not tool:
            return None
        result = item.get("result")
        if isinstance(result, dict) and "isError" in result:
            if not isinstance(result["isError"], bool):
                return None
            error = result["isError"]
    elif item.get("type") == "CommandExecution":
        code = bounded_exit_code(item.get("exit_code"))
        if item.get("exit_code") is not None and code is None:
            return None
        if code is not None:
            error = code != 0
    else:
        return None
    state = item.get("status")
    if state in ("cancelled", "canceled"):
        return Completion(at, ExecutionStatus.CANCELLED, None, server, tool)
    if state not in ("completed", "failed", None):
        return None
    if state == "failed" or error is True:
        status = ExecutionStatus.FAILED
    elif state == "completed" or error is False:
        status = ExecutionStatus.COMPLETED
    else:
        return None
    return Completion(at, status, code, server, tool)
