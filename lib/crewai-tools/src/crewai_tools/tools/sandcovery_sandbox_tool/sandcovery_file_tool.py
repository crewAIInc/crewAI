from __future__ import annotations

import base64
from builtins import type as type_
from typing import Any, Literal

from pydantic import BaseModel, Field

from crewai_tools.tools.sandcovery_sandbox_tool.sandcovery_base_tool import (
    SandcoveryBaseTool,
)


FileAction = Literal["read", "write", "list", "delete"]


class SandcoveryFileToolSchema(BaseModel):
    action: FileAction = Field(
        ...,
        description=(
            "The filesystem action to perform: 'read' (returns file contents), "
            "'write' (create or replace a file with content, creating missing "
            "parent directories), 'list' (lists a directory), 'delete' "
            "(removes a file or directory)."
        ),
    )
    path: str = Field(..., description="Absolute path inside the sandbox.")
    content: str | None = Field(
        default=None,
        description="Content to write. If omitted for 'write', an empty file is created.",
    )
    binary: bool = Field(
        default=False,
        description=(
            "For 'write': treat content as base64 and upload raw bytes. For "
            "'read': return contents as base64 instead of decoded utf-8."
        ),
    )


class SandcoveryFileTool(SandcoveryBaseTool):
    """Read, write, list, and delete files inside a Sandcovery sandbox.

    Most useful with `persistent=True` or an explicit `sandbox_id`. With the
    default per-call mode, files disappear when this tool call finishes.
    """

    name: str = "Sandcovery Sandbox Files"
    description: str = (
        "Perform filesystem operations inside a Sandcovery sandbox: read a "
        "file, write content to a path, list a directory, or delete a path."
    )
    args_schema: type_[BaseModel] = SandcoveryFileToolSchema

    def _run(
        self,
        action: FileAction,
        path: str,
        content: str | None = None,
        binary: bool = False,
    ) -> Any:
        sandbox_id, should_destroy = self._acquire_sandbox()
        sandboxes = self._sandcovery().sandboxes
        try:
            if action == "read":
                data: bytes = sandboxes.read_file(sandbox_id, path)
                if not binary:
                    try:
                        return {
                            "path": path,
                            "encoding": "utf-8",
                            "content": data.decode("utf-8"),
                        }
                    except UnicodeDecodeError:
                        pass
                return {
                    "path": path,
                    "encoding": "base64",
                    "content": base64.b64encode(data).decode("ascii"),
                }
            if action == "write":
                payload = (
                    base64.b64decode("".join((content or "").split()), validate=True)
                    if binary
                    else (content or "").encode("utf-8")
                )
                sandboxes.write_file(sandbox_id, path, payload)
                return {"status": "written", "path": path, "bytes": len(payload)}
            if action == "list":
                listing = sandboxes.list_files(sandbox_id, path)
                return {
                    "path": listing.path,
                    "entries": [
                        {
                            "name": entry.name,
                            "path": entry.path,
                            "type": entry.type,
                            "size_bytes": entry.size_bytes,
                        }
                        for entry in listing.entries
                    ],
                }
            sandboxes.delete_file(sandbox_id, path)
            return {"status": "deleted", "path": path}
        finally:
            self._release_sandbox(sandbox_id, should_destroy)
