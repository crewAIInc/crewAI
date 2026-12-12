from __future__ import annotations

import base64
from builtins import type as type_
import json
import logging
import posixpath
from typing import Any, Literal
import uuid

from pydantic import BaseModel, Field, model_validator

from crewai_tools.tools.instabox_sandbox_tool.instabox_base_tool import (
    InstaboxBaseTool,
)


logger = logging.getLogger(__name__)


FileAction = Literal[
    "read",
    "write",
    "append",
    "list",
    "delete",
    "mkdir",
    "info",
    "exists",
]

_SAFE_EXEC_ENV = {"PATH": "/usr/bin:/bin"}
_SAFE_PYTHON_ENV = {"PYTHONSAFEPATH": "1", "PATH": "/usr/bin:/bin"}

_APPEND_SCRIPT = (
    'tmp="$1"; target="$2"; parent="$3"; '
    'if [ -n "$parent" ] && [ "$parent" != "/" ] && [ "$parent" != "." ]; then '
    '/bin/mkdir -p -- "$parent" || { rc=$?; /bin/rm -f -- "$tmp"; exit $rc; }; '
    "fi; "
    '/bin/cat -- "$tmp" >> "$target"; rc=$?; /bin/rm -f -- "$tmp"; '
    'if [ $rc -eq 0 ]; then /usr/bin/wc -c < "$target" 2>/dev/null || true; fi; '
    "exit $rc"
)

_INFO_SCRIPT = (
    "import datetime, json, os, stat, sys; "
    "p = sys.argv[1]; "
    "target = p if os.path.isabs(p) else os.path.join(os.path.expanduser('~'), p); "
    "st = os.lstat(target); "
    "m = st.st_mode; "
    "t = 'dir' if stat.S_ISDIR(m) else "
    "('symlink' if stat.S_ISLNK(m) else "
    "('file' if stat.S_ISREG(m) else 'other')); "
    "print(json.dumps({"
    "'path': p, "
    "'name': os.path.basename(p.rstrip('/')) or p, "
    "'type': t, "
    "'size': st.st_size, "
    "'mode': oct(stat.S_IMODE(m))[2:].zfill(4), "
    "'mod_time': datetime.datetime.fromtimestamp("
    "st.st_mtime, tz=datetime.timezone.utc).isoformat(), "
    "'is_dir': stat.S_ISDIR(m)"
    "}))"
)


class InstaboxFileToolSchema(BaseModel):
    action: FileAction = Field(
        ...,
        description=(
            "The filesystem action to perform: 'read' (returns file contents), "
            "'write' (create or replace a file with content), 'append' (append "
            "content to an existing file — use this for writing large files in "
            "chunks to avoid hitting tool-call size limits), 'list' (lists a "
            "directory), 'delete' (removes a file or directory recursively), "
            "'mkdir' (creates a directory), 'info' (returns file metadata), "
            "'exists' (returns whether the path exists)."
        ),
    )
    path: str = Field(
        ...,
        description=(
            "Path inside the sandbox (absolute, or relative to the sandbox "
            "home directory)."
        ),
    )
    content: str | None = Field(
        default=None,
        description=(
            "Content to write or append. If omitted for 'write', an empty file "
            "is created. For files larger than a few KB, prefer one 'write' "
            "with empty content followed by multiple 'append' calls of ~4KB "
            "each to stay within tool-call payload limits."
        ),
    )
    binary: bool = Field(
        default=False,
        description=(
            "For 'write'/'append': treat content as base64 and upload raw "
            "bytes. For 'read': return contents as base64 instead of decoded "
            "utf-8."
        ),
    )
    mode: str | None = Field(
        default=None,
        description=(
            "Optional octal permission string (for example '0755') applied "
            "when creating/writing a file with 'write' or a directory with "
            "'mkdir'. Ignored for other actions."
        ),
    )

    @model_validator(mode="after")
    def _validate_action_args(self) -> InstaboxFileToolSchema:
        if self.action == "append" and self.content is None:
            raise ValueError(
                "action='append' requires 'content'. Pass the chunk to append "
                "in the 'content' field."
            )
        return self


class InstaboxFileTool(InstaboxBaseTool):
    """Read, write, and manage files inside an InstaBox cloud sandbox.

    Notes:
      - Most useful with `persistent=True` or an explicit `sandbox_id`. With
        the default ephemeral mode, files disappear when this tool call
        finishes.
    """

    name: str = "InstaBox Sandbox Files"
    description: str = (
        "Perform filesystem operations inside an InstaBox cloud sandbox: read "
        "a file, write content to a path, append content to a file, list a "
        "directory, delete a path, create a directory, fetch file metadata, or "
        "check whether a path exists. For files larger than a few KB, create "
        "the file with action='write' and empty content, then send the body "
        "via multiple 'append' calls of ~4KB each to stay within tool-call "
        "payload limits."
    )
    args_schema: type_[BaseModel] = InstaboxFileToolSchema
    max_read_bytes: int = Field(
        default=10 * 1024 * 1024,
        ge=1,
        description=(
            "Maximum number of bytes to read in a single 'read' action "
            "(default 10 MiB). Larger files raise the SDK's file_too_large error."
        ),
    )

    def _run(
        self,
        action: FileAction,
        path: str,
        content: str | None = None,
        binary: bool = False,
        mode: str | None = None,
    ) -> dict[str, Any]:
        client, machine_id, should_delete = self._acquire_sandbox()
        try:
            if action == "read":
                return self._read(client, machine_id, path, binary=binary)
            if action == "write":
                return self._write(
                    client,
                    machine_id,
                    path,
                    content or "",
                    binary=binary,
                    mode=mode,
                )
            if action == "append":
                return self._append(
                    client,
                    machine_id,
                    path,
                    content or "",
                    binary=binary,
                )
            if action == "list":
                return self._list(client, machine_id, path)
            if action == "delete":
                self._call_with_resume(
                    client,
                    machine_id,
                    lambda: client.files.remove(machine_id, path),
                )
                return {"status": "deleted", "path": path}
            if action == "mkdir":
                return self._mkdir(client, machine_id, path, mode=mode)
            if action == "info":
                return self._info(client, machine_id, path)
            if action == "exists":
                exists = self._call_with_resume(
                    client,
                    machine_id,
                    lambda: client.files.exists(machine_id, path),
                )
                return {"path": path, "exists": bool(exists)}
            raise ValueError(f"Unknown action: {action}")
        finally:
            self._release_sandbox(client, machine_id, should_delete)

    def _read(
        self, client: Any, machine_id: str, path: str, *, binary: bool
    ) -> dict[str, Any]:
        data: bytes = self._call_with_resume(
            client,
            machine_id,
            lambda: client.files.read_bytes(
                machine_id, path, max_bytes=self.max_read_bytes
            ),
        )
        if binary:
            return {
                "path": path,
                "encoding": "base64",
                "content": base64.b64encode(data).decode("ascii"),
            }
        try:
            return {"path": path, "encoding": "utf-8", "content": data.decode("utf-8")}
        except UnicodeDecodeError:
            return {
                "path": path,
                "encoding": "base64",
                "content": base64.b64encode(data).decode("ascii"),
                "note": "File was not valid utf-8; returned as base64.",
            }

    def _write(
        self,
        client: Any,
        machine_id: str,
        path: str,
        content: str,
        *,
        binary: bool,
        mode: str | None,
    ) -> dict[str, Any]:
        payload = base64.b64decode(content) if binary else content.encode("utf-8")
        written = self._call_with_resume(
            client,
            machine_id,
            lambda: client.files.write(
                machine_id,
                path,
                payload,
                mode=mode,
                parents=True,
            ),
        )
        return {
            "status": "written",
            "path": getattr(written, "path", None) or path,
            "bytes": len(payload),
        }

    def _append(
        self,
        client: Any,
        machine_id: str,
        path: str,
        content: str,
        *,
        binary: bool,
    ) -> dict[str, Any]:
        chunk = base64.b64decode(content) if binary else content.encode("utf-8")
        # Server-side `cat >>` keeps this O(chunk_size) per call rather than
        # O(N^2) download-concat-reupload. /tmp/ is on the sandbox filesystem.
        temp_path = f"/tmp/.crewai-append-{uuid.uuid4().hex}"  # noqa: S108
        self._call_with_resume(
            client,
            machine_id,
            lambda: client.files.write(
                machine_id,
                temp_path,
                chunk,
                mode="0600",
                parents=True,
            ),
        )

        parent = posixpath.dirname(path)
        try:
            response = self._exec_with_resume(
                client,
                machine_id,
                ["/bin/bash", "-c", _APPEND_SCRIPT, "_", temp_path, path, parent],
                env=_SAFE_EXEC_ENV,
            )
        except Exception:
            self._best_effort_remove(client, machine_id, temp_path)
            raise

        exit_code = getattr(response, "exit_code", 0)
        if exit_code != 0 or getattr(response, "timed_out", False):
            self._best_effort_remove(client, machine_id, temp_path)
            raise RuntimeError(
                f"append failed: exit_code={exit_code}, "
                f"stderr={getattr(response, 'stderr', '')!r}"
            )

        total_bytes: int | None = None
        raw_size = str(getattr(response, "stdout", "") or "").strip()
        if raw_size.isdigit():
            total_bytes = int(raw_size)

        return {
            "status": "appended",
            "path": path,
            "appended_bytes": len(chunk),
            "total_bytes": total_bytes,
        }

    def _best_effort_remove(self, client: Any, machine_id: str, path: str) -> None:
        try:
            client.files.remove(machine_id, path)
        except Exception:
            logger.debug(
                "Best-effort temp-file cleanup failed for %s after append error; "
                "the file may need manual deletion.",
                path,
                exc_info=True,
            )

    def _list(self, client: Any, machine_id: str, path: str) -> dict[str, Any]:
        entries = self._call_with_resume(
            client,
            machine_id,
            lambda: client.files.list(machine_id, path),
        )
        return {
            "path": path,
            "entries": [self._file_entry_to_dict(entry) for entry in entries],
        }

    def _mkdir(
        self,
        client: Any,
        machine_id: str,
        path: str,
        *,
        mode: str | None,
    ) -> dict[str, Any]:
        result = self._exec_with_resume(
            client,
            machine_id,
            ["/bin/mkdir", "-p", "--", path],
            env=_SAFE_EXEC_ENV,
        )
        exit_code = getattr(result, "exit_code", 0)
        if exit_code != 0 or getattr(result, "timed_out", False):
            raise RuntimeError(
                f"mkdir failed for {path!r}: exit_code={exit_code}, "
                f"stderr={getattr(result, 'stderr', '')!r}"
            )
        if mode is not None:
            chmod_result = self._exec_with_resume(
                client,
                machine_id,
                ["/bin/chmod", mode, "--", path],
                env=_SAFE_EXEC_ENV,
            )
            chmod_rc = getattr(chmod_result, "exit_code", 0)
            if chmod_rc != 0 or getattr(chmod_result, "timed_out", False):
                raise RuntimeError(
                    f"chmod failed for {path!r}: exit_code={chmod_rc}, "
                    f"stderr={getattr(chmod_result, 'stderr', '')!r}"
                )
        out: dict[str, Any] = {"status": "created", "path": path}
        if mode is not None:
            out["mode"] = mode
        return out

    def _info(self, client: Any, machine_id: str, path: str) -> dict[str, Any]:
        result = self._exec_with_resume(
            client,
            machine_id,
            ["/usr/bin/python3", "-I", "-c", _INFO_SCRIPT, path],
            cwd="/",
            env=_SAFE_PYTHON_ENV,
        )
        exit_code = getattr(result, "exit_code", 0)
        stderr = str(getattr(result, "stderr", "") or "")
        if exit_code != 0 or getattr(result, "timed_out", False):
            if "FileNotFoundError" in stderr or "No such file" in stderr:
                raise FileNotFoundError(f"No such file or directory: {path}")
            raise RuntimeError(
                f"info failed for {path!r}: exit_code={exit_code}, stderr={stderr!r}"
            )
        parsed = json.loads(str(getattr(result, "stdout", "") or ""))
        if not isinstance(parsed, dict):
            raise RuntimeError(f"Unexpected info response for {path!r}")
        return {
            "path": parsed.get("path", path),
            "name": parsed.get("name"),
            "type": parsed.get("type"),
            "size": parsed.get("size"),
            "mode": parsed.get("mode"),
            "mod_time": parsed.get("mod_time"),
            "is_dir": bool(parsed.get("is_dir", False)),
        }

    @staticmethod
    def _file_entry_to_dict(entry: Any) -> dict[str, Any]:
        fields = ("name", "type", "size", "mode", "mod_time", "target")
        return {field: getattr(entry, field, None) for field in fields}
