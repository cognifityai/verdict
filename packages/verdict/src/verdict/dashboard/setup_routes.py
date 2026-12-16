"""Setup and historical-import routes for the local dashboard.

This capability owns the in-process preview approvals.  It deliberately keeps
those ephemeral approvals separate from durable schedule configuration.
"""

from __future__ import annotations

import logging
import secrets
import threading
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse

from verdict.dashboard.analysis_service import run_analysis
from verdict.dashboard.control_plane import normalize_source_root
from verdict.dashboard.query import has_table, read_connection
from verdict.dashboard.storage_url import is_postgres_storage
from verdict.storage.sqlite import sqlite_path
from verdict.telemetry.files import SUPPORTED_FORMATS, iter_telemetry_file
from verdict.telemetry.local_agents import (
    _LOCAL_FAILURE_REASONS,
    CaptureCancelled,
    capture_local_agents,
    iter_local_history_paths,
)
from verdict.telemetry.model import ImportContext
from verdict.telemetry.runner import ImportRunError, import_into_storage
from verdict.telemetry.sources.codex import codex_diagnostic_path

_MAX_FILES_PREVIEW = 10_000
LOCAL_SCOPE = "__verdict_local__"
_log = logging.getLogger("verdict.dashboard.setup")


@dataclass
class CaptureJob:
    """One local-history capture running on a background thread.

    States move forward only: ``running`` (files are being imported) ->
    ``analyzing`` (deterministic analysis of the result) -> ``completed`` or
    ``failed``. One job exists per dashboard process at a time; a finished job
    stays readable until the next one starts. The thread owns its own storage
    handle and closes it before the job leaves ``running``.
    """

    job_id: str
    started_at: str
    state: str = "running"
    files_done: int = 0
    files_total: int | None = None
    finished_at: str | None = None
    summary: dict[str, Any] | None = None
    analysis: dict[str, Any] | None = None
    error: str | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
    cancel_requested: threading.Event = field(default_factory=threading.Event, repr=False)

    def as_dict(self) -> dict[str, Any]:
        with self.lock:
            return {
                "jobId": self.job_id,
                "state": self.state,
                "startedAt": self.started_at,
                "finishedAt": self.finished_at,
                "filesDone": self.files_done,
                "filesTotal": self.files_total,
                "summary": self.summary,
                "analysis": self.analysis,
                "error": self.error,
                "cancelRequested": self.cancel_requested.is_set(),
            }

    @property
    def active(self) -> bool:
        with self.lock:
            return self.state in {"running", "analyzing"}


def _is_postgres(storage_url: str) -> bool:
    return is_postgres_storage(storage_url)


def _sqlite_path(storage_url: str) -> Path:
    return sqlite_path(storage_url)


class SetupRoutes:
    """Register setup routes and expose their shared authorization boundary."""

    def __init__(
        self,
        storage_url: str,
        setup_token: str,
        *,
        tenant_id: str = LOCAL_SCOPE,
    ) -> None:
        self.storage_url = storage_url
        self.setup_token = setup_token
        self.tenant_id = tenant_id
        self._previewed_local_roots: set[tuple[str | None, str | None]] = set()
        self._previewed_imports: set[tuple[str, str]] = set()
        self._capture_job: CaptureJob | None = None
        self._last_imported_capture_summary: dict[str, Any] | None = None
        self._capture_start_lock = threading.Lock()

    def authorized(self, request: Request) -> bool:
        if not self.request_matches_tenant(request):
            return False
        supplied = request.headers.get("x-verdict-setup", "")
        return bool(supplied) and secrets.compare_digest(supplied, self.setup_token)

    def request_matches_tenant(self, request: Request) -> bool:
        host_tenant = getattr(request.state, "verdict_registry_tenant", None)
        return host_tenant is None or host_tenant == self.tenant_id

    def roots(self, payload: dict[str, Any]) -> tuple[Path | None, Path | None]:
        roots: list[Path | None] = []
        for key in ("claudeRoot", "codexRoot"):
            value = normalize_source_root(payload.get(key))
            if value is None:
                roots.append(None)
                continue
            roots.append(Path(value).expanduser())
        return roots[0], roots[1]

    def has_table(self, name: str) -> bool:
        with read_connection(self.storage_url) as conn:
            return has_table(conn, name)

    def read_storage(self):
        return self._storage(read_only=True)

    def writable_storage(self):
        return self._storage(read_only=False)

    def _storage(self, *, read_only: bool):
        if _is_postgres(self.storage_url):
            from verdict.storage.postgres import PostgresStorage

            return PostgresStorage(self.storage_url, _read_only=read_only)
        from verdict.storage.sqlite import SQLiteStorage

        return SQLiteStorage(str(_sqlite_path(self.storage_url)), _read_only=read_only)

    @staticmethod
    def _approved_path(path: Path | None) -> str | None:
        return str(path.resolve()) if path is not None else None

    @staticmethod
    def _import_candidates(payload: dict[str, Any]) -> tuple[Path, str, list[Path]]:
        raw_path = payload.get("path")
        file_format = payload.get("format", "auto")
        if (
            not isinstance(raw_path, str)
            or not raw_path
            or len(raw_path.encode("utf-8")) > 4096
            or file_format not in SUPPORTED_FORMATS
        ):
            raise ValueError("invalid import request")
        path = Path(raw_path).expanduser()
        if path.is_symlink() or not (path.is_file() or path.is_dir()):
            raise ValueError("approved import path is unavailable")
        if path.is_dir():
            candidates = [
                item
                for item in sorted(path.rglob("*"))
                if item.is_file()
                and not item.is_symlink()
                and item.suffix.lower() in {".json", ".jsonl", ".ndjson"}
            ]
            if len(candidates) > _MAX_FILES_PREVIEW:
                raise ValueError("approved import directory exceeds the file limit")
        else:
            candidates = [path]
        return path, file_format, candidates

    def register(self, app) -> None:
        @app.get("/api/setup/token")
        def setup_token_response(request: Request):
            if not self.request_matches_tenant(request):
                return JSONResponse({"error": "setup unavailable"}, status_code=403)
            return {"setupToken": self.setup_token}

        def setup_preview(request, payload: dict[str, Any]):
            if not self.authorized(request):
                return JSONResponse(
                    {"error": "setup authorization required"}, status_code=403
                )
            try:
                claude_root, codex_root = self.roots(payload)
            except (TypeError, UnicodeError, ValueError):
                return JSONResponse({"error": "invalid setup request"}, status_code=400)

            def preview(root: Path | None, source_kind: str) -> dict[str, Any]:
                if root is None:
                    return {"approvedPath": None, "exists": False, "files": 0}
                files: list[Path] = []
                file_limit_reached = False
                if root.is_dir() and not root.is_symlink():
                    for path in iter_local_history_paths(root, source_kind):
                        if len(files) == _MAX_FILES_PREVIEW:
                            file_limit_reached = True
                            break
                        files.append(path)
                modified = [path.stat().st_mtime for path in files]
                return {
                    "approvedPath": str(root),
                    "exists": root.is_dir(),
                    "files": len(files),
                    "modifiedFrom": (
                        datetime.fromtimestamp(
                            min(modified), timezone.utc
                        ).isoformat()
                        if modified
                        else None
                    ),
                    "modifiedTo": (
                        datetime.fromtimestamp(
                            max(modified), timezone.utc
                        ).isoformat()
                        if modified
                        else None
                    ),
                    "fileLimitReached": file_limit_reached,
                }

            result = {
                "claude": preview(claude_root, "claude-code"),
                "codex": preview(codex_root, "codex"),
            }
            diagnostic = codex_diagnostic_path(codex_root) if codex_root else None
            result["codex"]["modelCallDiagnostics"] = {
                "path": str(diagnostic) if diagnostic else None,
                "exists": bool(
                    diagnostic
                    and diagnostic.is_file()
                    and not diagnostic.is_symlink()
                ),
            }
            self._previewed_local_roots.clear()
            self._previewed_local_roots.add(
                (self._approved_path(claude_root), self._approved_path(codex_root))
            )
            return result

        setup_preview.__annotations__["request"] = Request
        app.post("/api/setup/preview")(setup_preview)

        def setup_capture(request, payload: dict[str, Any]):
            if not self.authorized(request):
                return JSONResponse(
                    {"error": "setup authorization required"}, status_code=403
                )
            try:
                claude_root, codex_root = self.roots(payload)
                if claude_root is None and codex_root is None:
                    raise ValueError("source approval required")
                root_key = (
                    self._approved_path(claude_root),
                    self._approved_path(codex_root),
                )
                capture_content = payload.get("captureContent", True)
                if not isinstance(capture_content, bool):
                    raise ValueError("captureContent must be boolean")
                with self._capture_start_lock:
                    if self._capture_job is not None and self._capture_job.active:
                        return JSONResponse(
                            {"error": "a capture is already running", "job": self._capture_job.as_dict()},
                            status_code=409,
                        )
                    if root_key not in self._previewed_local_roots:
                        return JSONResponse(
                            {"error": "preview these exact source paths before capture"},
                            status_code=409,
                        )
                    job = CaptureJob(
                        job_id=secrets.token_hex(8),
                        started_at=datetime.now(timezone.utc).isoformat(),
                    )
                    thread = threading.Thread(
                        target=self._run_capture_job,
                        args=(job, claude_root, codex_root, capture_content),
                        name="verdict-local-capture",
                        daemon=True,
                    )
                    try:
                        thread.start()
                    except (OSError, RuntimeError):
                        return JSONResponse(
                            {"error": "capture could not start"}, status_code=503
                        )
                    # Register only a started job and consume approval only then.
                    self._capture_job = job
                    self._previewed_local_roots.discard(root_key)
                return JSONResponse({"job": job.as_dict()}, status_code=202)
            except (OSError, TypeError, UnicodeError, ValueError):
                return JSONResponse({"error": "invalid setup request"}, status_code=400)

        def setup_capture_status(request, job: str | None = None):
            """The current job, or 404 when the caller asks for a job that is no longer current."""
            if not self.request_matches_tenant(request):
                return JSONResponse({"error": "setup unavailable"}, status_code=403)
            with self._capture_start_lock:
                current = self._capture_job
                last_imported = self._last_imported_capture_summary
                current_payload = None if current is None else current.as_dict()
            payload = {"job": current_payload}
            if last_imported is not None:
                payload["lastImportedSummary"] = last_imported
            if current_payload is None or current_payload["state"] in {"completed", "failed", "cancelled"}:
                attempts = setup_capture_attempts(request)
                if isinstance(attempts, dict) and attempts["trackedFiles"]:
                    payload["attempts"] = attempts
            if job is not None and (current is None or current.job_id != job):
                return JSONResponse(
                    {"error": "capture job is no longer current", **payload},
                    status_code=404,
                )
            return payload

        setup_capture_status.__annotations__["request"] = Request
        app.get("/api/setup/capture/status")(setup_capture_status)

        def setup_capture_cancel(request, job_id: str):
            if not self.authorized(request):
                return JSONResponse({"error": "setup authorization required"}, status_code=403)
            with self._capture_start_lock:
                current = self._capture_job
                if current is None or current.job_id != job_id:
                    return JSONResponse({"error": "capture job is no longer current"}, status_code=404)
                with current.lock:
                    if current.state != "running":
                        return JSONResponse({"error": "capture is no longer importing files"}, status_code=409)
                    current.cancel_requested.set()
                payload = current.as_dict()
            return JSONResponse({"job": payload}, status_code=202)

        setup_capture_cancel.__annotations__["request"] = Request
        app.post("/api/setup/capture/{job_id}/cancel")(setup_capture_cancel)

        def setup_capture_attempts(request):
            """Show durable latest attempt counts after a dashboard restart."""
            if not self.request_matches_tenant(request):
                return JSONResponse({"error": "setup unavailable"}, status_code=403)
            try:
                rows = []
                if self.has_table("local_source_scan_attempts"):
                    storage = self.read_storage()
                    try:
                        rows = storage.local_scan_attempt_summary(self.tenant_id)
                    finally:
                        storage.close()
            except Exception:
                _log.exception("failed to read local capture attempts")
                return JSONResponse({"error": "capture attempts unavailable"}, status_code=503)
            result = {
                "trackedFiles": 0, "completeFiles": 0, "partialFiles": 0,
                "sourcePartialFiles": 0, "partialReasons": {},
                "failedFiles": 0, "unfinishedFiles": 0, "cancelledFiles": 0,
                "lastAttemptAt": None, "failureReasons": {},
            }
            for code, count, started in rows:
                result["trackedFiles"] += count
                if result["lastAttemptAt"] is None or started > result["lastAttemptAt"]:
                    result["lastAttemptAt"] = started
                if code == "complete_projection":
                    result["completeFiles"] += count
                elif code in {"partial_projection", "partial_bounded_source_prefix",
                              "partial_unfinished_final_record"}:
                    result["partialFiles"] += count
                    if code in {"partial_bounded_source_prefix",
                                "partial_unfinished_final_record"}:
                        reason = code.removeprefix("partial_")
                        result["sourcePartialFiles"] += count
                        result["partialReasons"][reason] = count
                elif code is None:
                    result["unfinishedFiles"] += count
                elif code == "cancelled":
                    result["cancelledFiles"] += count
                else:
                    result["failedFiles"] += count
                    reason = code[7:] if code.startswith("failed_") else "invalid_local_source"
                    if reason not in _LOCAL_FAILURE_REASONS | {
                        "source_io_error", "invalid_local_source",
                    }:
                        reason = "invalid_local_source"
                    result["failureReasons"][reason] = (
                        result["failureReasons"].get(reason, 0) + count
                    )
            result["failureReasons"] = dict(sorted(result["failureReasons"].items()))
            return result

        setup_capture_attempts.__annotations__["request"] = Request
        app.get("/api/setup/capture/attempts")(setup_capture_attempts)

        setup_capture.__annotations__["request"] = Request
        app.post("/api/setup/capture")(setup_capture)

        def setup_import_preview(request, payload: dict[str, Any]):
            if not self.authorized(request):
                return JSONResponse(
                    {"error": "setup authorization required"}, status_code=403
                )
            try:
                path, file_format, candidates = self._import_candidates(payload)
                modified = [candidate.stat().st_mtime for candidate in candidates]
                total_bytes = sum(candidate.stat().st_size for candidate in candidates)
                self._previewed_imports.clear()
                self._previewed_imports.add((str(path.resolve()), file_format))
                return {
                    "approvedPath": str(path),
                    "format": file_format,
                    "files": len(candidates),
                    "bytes": total_bytes,
                    "modifiedFrom": (
                        datetime.fromtimestamp(
                            min(modified), timezone.utc
                        ).isoformat()
                        if modified
                        else None
                    ),
                    "modifiedTo": (
                        datetime.fromtimestamp(
                            max(modified), timezone.utc
                        ).isoformat()
                        if modified
                        else None
                    ),
                }
            except (OSError, TypeError, UnicodeError, ValueError):
                return JSONResponse({"error": "invalid import request"}, status_code=400)

        setup_import_preview.__annotations__["request"] = Request
        app.post("/api/setup/import/preview")(setup_import_preview)

        def setup_import(request, payload: dict[str, Any]):
            if not self.authorized(request):
                return JSONResponse(
                    {"error": "setup authorization required"}, status_code=403
                )
            try:
                path, file_format, candidates = self._import_candidates(payload)
                import_key = (str(path.resolve()), file_format)
                if import_key not in self._previewed_imports:
                    return JSONResponse(
                        {"error": "preview this exact import path and format first"},
                        status_code=409,
                    )
                writable = self.writable_storage()
                try:
                    seen = stored = skipped = 0
                    reasons: Counter[str] = Counter()
                    for candidate in candidates:
                        context = ImportContext(
                            adapter="file",
                            source_scope=str(candidate.resolve()),
                            tenant_id=self.tenant_id,
                        )
                        summary = import_into_storage(
                            iter_telemetry_file(
                                candidate, file_format=file_format, context=context
                            ),
                            writable,
                        )
                        seen += summary.seen
                        stored += summary.stored
                        skipped += summary.skipped
                        reasons.update(summary.skip_reasons)
                finally:
                    writable.close()
                self._previewed_imports.discard(import_key)
                analysis = self._run_analysis()
                return {
                    "summary": {
                        "files": len(candidates),
                        "seen": seen,
                        "stored": stored,
                        "skipped": skipped,
                        "skipReasons": dict(sorted(reasons.items())),
                    },
                    "analysis": analysis["analysisState"],
                }
            except (ImportRunError, OSError, TypeError, UnicodeError, ValueError):
                return JSONResponse({"error": "invalid import request"}, status_code=400)

        setup_import.__annotations__["request"] = Request
        app.post("/api/setup/import")(setup_import)

    def _run_capture_job(
        self,
        job: CaptureJob,
        claude_root: Path | None,
        codex_root: Path | None,
        capture_content: bool,
    ) -> None:
        """Thread body: import, then analyze, then record the terminal state.

        Every exit path sets a terminal state. The error text is a category,
        never the exception message, because that could carry a path.
        """

        def progress(done: int, total: int) -> None:
            with job.lock:
                job.files_done, job.files_total = done, total

        try:
            writable = self.writable_storage()
            try:
                summary = capture_local_agents(
                    writable,
                    tenant_id=self.tenant_id,
                    claude_root=claude_root,
                    codex_root=codex_root,
                    capture_content=capture_content,
                    progress=progress,
                    should_cancel=job.cancel_requested.is_set,
                )
            finally:
                writable.close()
            with self._capture_start_lock:
                with job.lock:
                    job.summary = summary.as_dict()
                    self._last_imported_capture_summary = job.summary
                    if job.cancel_requested.is_set():
                        job.state = "cancelled"
                        job.error = "capture_cancelled"
                        return
                    job.state = "analyzing"
            analysis = self._run_analysis()["analysisState"]
            with job.lock:
                job.analysis = analysis
                # The analysis service reports a builder failure as a returned
                # error status rather than by raising; that is still a failed job.
                if analysis.get("status") == "error":
                    job.error = "analysis_failed"
                    job.state = "failed"
                elif (
                    summary.scan_incomplete or summary.skipped
                    or summary.recent_sample_errors or summary.codex_model_call_error
                    or (summary.codex_model_calls is not None
                        and summary.codex_model_calls.skipped)
                ):
                    job.error = "capture_incomplete"
                    job.state = "failed"
                else:
                    job.state = "completed"
        except CaptureCancelled as exc:
            with self._capture_start_lock:
                with job.lock:
                    job.summary = exc.summary.as_dict()
                    self._last_imported_capture_summary = job.summary
                    job.error = "capture_cancelled"
                    job.state = "cancelled"
        except BaseException as exc:
            if isinstance(exc, Exception):
                _log.exception("local history capture failed")
            with job.lock:
                job.error = "capture_failed" if job.state == "running" else "analysis_failed"
                job.state = "failed"
            if not isinstance(exc, Exception):
                raise
        finally:
            with job.lock:
                job.finished_at = datetime.now(timezone.utc).isoformat()

    def _run_analysis(self) -> dict[str, Any]:
        # Import at execution time to avoid coupling the route capability back
        # to the application factory during module initialization.
        from verdict.dashboard.app import build_agent_insights_bundle

        return run_analysis(
            self.storage_url,
            tenant=self.tenant_id,
            build=lambda: build_agent_insights_bundle(
                self.storage_url,
                tenant=self.tenant_id,
                _include_input_fingerprint=True,
            ),
        )
