from __future__ import annotations

import base64
import os
from typing import Any, Literal

from crewai.tools import EnvVar
from pydantic import BaseModel, Field, SecretStr

from crewai_tools.tools.e2b_sandbox_tool import E2BExecTool, E2BFileTool
from crewai_tools.tools.e2b_sandbox_tool.e2b_base_tool import E2BBaseTool
from crewai_tools.tools.e2b_sandbox_tool.e2b_exec_tool import E2BExecToolSchema
from crewai_tools.tools.e2b_sandbox_tool.e2b_file_tool import E2BFileToolSchema


class BeadBaseTool(E2BBaseTool):
    """Connect the shared sandbox tools to bead using bead's E2B-compatible API."""

    api_key: SecretStr | None = Field(
        default_factory=lambda: (
            SecretStr(key) if (key := os.getenv("BEAD_API_KEY")) else None
        ),
        description="bead API key. Falls back to BEAD_API_KEY.",
        json_schema_extra={"required": False},
        repr=False,
    )
    domain: Literal["bead.run"] = Field(
        default="bead.run", frozen=True, description="bead sandbox domain."
    )
    template: str | None = Field(
        default="base", description="bead template or snapshot to start from."
    )
    sandbox_timeout: int = Field(
        default=300,
        description="Sandbox lifetime in seconds, set when creating or attaching.",
    )
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(name="BEAD_API_KEY", description="API key for bead", required=True)
        ]
    )

    def _connect_kwargs(self) -> dict[str, Any]:
        if self.api_key is None or not self.api_key.get_secret_value():
            raise ValueError("Set BEAD_API_KEY or pass a bead API key.")
        if os.getenv("E2B_SANDBOX_URL"):
            raise ValueError("Unset E2B_SANDBOX_URL before connecting to bead.")
        return {
            "api_key": self.api_key.get_secret_value(),
            "domain": "bead.run",
            "api_url": "https://api.bead.run",
            "debug": False,
            "timeout": self.sandbox_timeout,
        }


class BeadExecTool(BeadBaseTool, E2BExecTool):
    """Run shell commands inside a bead sandbox."""

    args_schema: type[BaseModel] = E2BExecToolSchema
    name: str = "bead Sandbox Exec"
    description: str = (
        "Execute a shell command in a bead sandbox and return its exit code, "
        "stdout, and stderr."
    )


class BeadFileTool(BeadBaseTool, E2BFileTool):
    """Read, write, and manage files inside a bead sandbox."""

    args_schema: type[BaseModel] = E2BFileToolSchema
    name: str = "bead Sandbox Files"
    description: str = (
        "Read, write, append, list, delete, or inspect files in a bead sandbox. "
        "You can also create directories and check whether a path exists."
    )

    def _append(
        self, sandbox: Any, path: str, content: str, *, binary: bool
    ) -> dict[str, Any]:
        from e2b.exceptions import NotFoundException

        chunk = base64.b64decode(content) if binary else content.encode("utf-8")
        self._ensure_parent_dir(sandbox, path)
        try:
            existing = bytes(sandbox.files.read(path, format="bytes"))
        except NotFoundException:
            existing = b""
        payload = existing + chunk
        sandbox.files.write(path, payload)
        return {
            "status": "appended",
            "path": path,
            "appended_bytes": len(chunk),
            "total_bytes": len(payload),
        }
