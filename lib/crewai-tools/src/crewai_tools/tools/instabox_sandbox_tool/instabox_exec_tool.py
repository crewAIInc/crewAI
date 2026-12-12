from __future__ import annotations

from builtins import type as type_
from typing import Any

from pydantic import BaseModel, Field

from crewai_tools.tools.instabox_sandbox_tool.instabox_base_tool import (
    InstaboxBaseTool,
)


class InstaboxExecToolSchema(BaseModel):
    command: str = Field(
        ...,
        description="Shell command to execute inside the sandbox (run via bash -lc).",
    )
    cwd: str | None = Field(
        default=None,
        description="Working directory to run the command in. Defaults to the sandbox home directory.",
    )
    env: dict[str, str] | None = Field(
        default=None,
        description="Optional environment variables to set for this command.",
    )
    timeout: int | None = Field(
        default=None,
        description=(
            "Maximum seconds to wait for the command to finish "
            "(clamped to 1..600; defaults to 60)."
        ),
    )


class InstaboxExecTool(InstaboxBaseTool):
    """Run a shell command inside an InstaBox cloud sandbox."""

    name: str = "InstaBox Sandbox Exec"
    description: str = (
        "Execute a shell command inside an InstaBox cloud sandbox and return "
        "the exit code, stdout, stderr, and timeout/truncation flags. Use this "
        "to run builds, package installs, git operations, or any shell command."
    )
    args_schema: type_[BaseModel] = InstaboxExecToolSchema

    def _run(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout: int | None = None,
    ) -> dict[str, Any]:
        client, machine_id, should_delete = self._acquire_sandbox()
        try:
            result = self._exec_with_resume(
                client,
                machine_id,
                command,
                cwd=cwd,
                env=env,
                timeout=timeout,
            )
            return {
                "exit_code": getattr(result, "exit_code", None),
                "stdout": getattr(result, "stdout", ""),
                "stderr": getattr(result, "stderr", ""),
                "timed_out": bool(getattr(result, "timed_out", False)),
                "truncated": bool(getattr(result, "truncated", False)),
            }
        finally:
            self._release_sandbox(client, machine_id, should_delete)
