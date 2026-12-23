"""Hash and execute explicitly reviewed local coding checks (trusted POSIX hosts only)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import stat
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path

from verdict.evaluator_identity import fingerprint
from verdict.redaction import redact_structure

MAX_BYTES = 32 * 1024 * 1024
MAX_ENTRIES = 4096
MAX_SCRIPT = 65536
CONTRACT = "coding-check-v1"


class Unavailable(ValueError):
    """A pinned artifact is missing, unsupported or no longer current."""


def file_bytes(path: Path, limit: int) -> bytes:
    if not stat.S_ISREG(path.lstat().st_mode):
        raise Unavailable("Only regular files are supported.")
    with path.open("rb") as handle:
        content = handle.read(limit + 1)
    if len(content) > limit:
        raise Unavailable("Artifact exceeds the verification size limit.")
    return content


@dataclass(frozen=True)
class Snapshot:
    digest: str
    files: dict[str, tuple[bool, bytes | None]]

    def write(self, root: Path) -> None:
        for name, (executable, data) in self.files.items():
            target = root / name
            if data is None:
                target.mkdir()
            else:
                target.write_bytes(data)
                target.chmod(0o755 if executable else 0o644)


def snapshot(root: Path) -> Snapshot:
    """Capture every regular file and directory except root .git, independently of Git's index."""
    if not stat.S_ISDIR(root.lstat().st_mode):
        raise Unavailable("A plain snapshot directory is required.")
    files = {}
    remaining = MAX_BYTES
    manifest = []
    for directory, dirs, names in os.walk(root, onerror=_unreadable):
        parent = Path(directory)
        for name in sorted(dirs + names):
            if name == ".git":
                if parent != root:
                    raise Unavailable("Nested repositories are unsupported.")
                if name in dirs:
                    dirs.remove(name)
                continue
            path = parent / name
            relative = path.relative_to(root).as_posix()
            if len(files) >= MAX_ENTRIES or len(relative.encode()) > 1024:
                raise Unavailable("Snapshot has too many entries or overly long paths.")
            mode = path.lstat().st_mode
            if stat.S_ISDIR(mode):
                files[relative] = (False, None)
                manifest.append((relative, "dir", None))
            else:
                data = file_bytes(path, remaining)
                remaining -= len(data)
                executable = bool(mode & 0o111)
                files[relative] = (executable, data)
                manifest.append((relative, "exec" if executable else "file", hashlib.sha256(data).hexdigest()))
    return Snapshot(fingerprint(["source-tree-v1", sorted(manifest)]), files)


def _unreadable(error: OSError) -> None:
    raise Unavailable("Snapshot contains unreadable paths.") from error


def change_scope(before: Snapshot | None, after: Snapshot) -> dict | None:
    if before is None:
        return None
    left, right = before.files, after.files
    added, deleted = right.keys() - left.keys(), left.keys() - right.keys()
    edited = {name for name in left.keys() & right.keys() if left[name] != right[name]}
    paths = sorted(added | deleted | edited)
    return {"added": len(added), "deleted": len(deleted), "modified": len(edited),
            "paths": [name[:120] for name in paths[:12]], "otherPaths": max(0, len(paths)-12),
            "checkFilesChanged": any(
                any(word in name.lower() for word in ("test", "check", "spec", "ci/", "workflow", "tox.ini", "pyproject.toml"))
                for name in paths
            )}


def execution_environment(label: str, timeout: int) -> dict:
    return {"version": label, "platform": platform.system(), "architecture": platform.machine(),
            "python": platform.python_version(), "interpreter": sys.implementation.name,
            "executableDigest": hashlib.sha256(Path(sys.executable).read_bytes()).hexdigest(),
            "timeoutSeconds": timeout, "contract": CONTRACT, "mode": "trusted-local-posix"}


def unique_object(pairs: list) -> dict:
    if len(dict(pairs)) != len(pairs):
        raise ValueError("duplicate JSON field")
    return dict(pairs)


def parse_result(raw: bytes) -> dict:
    result = json.loads(raw.decode("utf-8"), object_pairs_hook=unique_object)
    if not isinstance(result, dict) or set(result) - {"status", "diagnostic", "executed", "skipped"}:
        raise ValueError("unexpected check result")
    status = result.get("status")
    message = result.get("diagnostic", "")
    executed, skipped = result.get("executed", 0), result.get("skipped", 0)
    if (status not in ("pass", "fail", "error", "unavailable") or not isinstance(message, str)
            or any(type(n) is not int or not 0 <= n <= 1000000 for n in (executed, skipped))):
        raise ValueError("malformed check result")
    if (status in ("pass", "fail") and not executed) or (status == "pass" and skipped):
        status, message = "unavailable", "No executed checks or required checks skipped."
    if not message and status in ("error", "unavailable"):
        message = "The adapter supplied no diagnostic."
    safe = redact_structure(message).replace("\0", "")[:384]
    # Respect the JSON envelope budget even for supplementary Unicode.
    while len(json.dumps(safe)) > 1536:
        safe = safe[:len(safe) // 2]
    return {"status": status, "diagnostic": safe, "executed": executed, "skipped": skipped}


def run_check(tree: Snapshot, script: bytes, timeout: int, cancel: threading.Event) -> dict:
    """Execute a separate copy of the reviewed adapter against a fresh tree."""
    from verdict.dashboard.experiments import _run_worker

    if cancel.is_set():
        return {"status": "error", "diagnostic": "Verification cancelled."}
    try:
        with tempfile.TemporaryDirectory(prefix="verdict-check-") as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            tree.write(source)
            adapter = root / "check.py"
            adapter.write_bytes(script)
            if cancel.is_set():
                raise InterruptedError("verification cancelled")
            code, output = _run_worker(
                b"", timeout, argv=[sys.executable, "-I", "-B", str(adapter)], cwd=source,
                env={"HOME": directory, "TMPDIR": directory, "PATH": os.defpath, "LC_ALL": "C"},
                cancel=cancel,
            )
            if code:
                return {"status": "error", "diagnostic": "Adapter failed to return a result."}
            return parse_result(output)
    except subprocess.TimeoutExpired:
        reason = "Check timed out."
    except OSError:
        reason = "Check workspace or interpreter unavailable."
    except (ValueError, RecursionError):
        reason = "Malformed or excessive adapter output."
    return {"status": "error", "diagnostic": reason}


def main() -> None:
    parser = argparse.ArgumentParser(description=(
        "Print the digest of a trusted result/base directory or protected Python check. "
        "Includes untracked and ignored files. Only root .git is excluded. No code runs."
    ))
    parser.add_argument("path", type=Path)
    args = parser.parse_args()
    try:
        print(snapshot(args.path).digest if args.path.is_dir()
              else hashlib.sha256(file_bytes(args.path, MAX_SCRIPT)).hexdigest())
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
