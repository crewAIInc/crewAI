from __future__ import annotations

from builtins import type as type_
from typing import Any

from pydantic import BaseModel, Field

from crewai_tools.tools.sandcovery_sandbox_tool.sandcovery_base_tool import (
    SandcoveryBaseTool,
)


class SandcoveryExecToolSchema(BaseModel):
    command: str = Field(..., description="Shell command to execute in the sandbox.")
    cwd: str | None = Field(
        default=None,
        description="Working directory to run the command in. Defaults to the sandbox's default directory.",
    )
    envs: dict[str, str] | None = Field(
        default=None,
        description="Optional environment variables to set for this command.",
    )
    timeout: int | None = Field(
        default=None,
        description="Seconds after which the command is killed and reports exit code 137.",
    )


class SandcoveryExecTool(SandcoveryBaseTool):
    """Run a shell command inside a Sandcovery sandbox."""

    name: str = "Sandcovery Sandbox Exec"
    description: str = (
        "Execute a shell command inside a Sandcovery sandbox and return the "
        "exit code, stdout, and stderr. Use this to run builds, package "
        "installs, scripts, or any one-off shell command."
    )
    args_schema: type_[BaseModel] = SandcoveryExecToolSchema

    def _run(
        self,
        command: str,
        cwd: str | None = None,
        envs: dict[str, str] | None = None,
        timeout: int | None = None,
    ) -> Any:
        sandbox_id, should_destroy = self._acquire_sandbox()
        try:
            result = self._sandcovery().sandboxes.exec(
                sandbox_id, command, cwd=cwd, env=envs, timeout_seconds=timeout
            )
            return {
                "exit_code": result.exit_code,
                "stdout": result.stdout,
                "stderr": result.stderr,
            }
        finally:
            self._release_sandbox(sandbox_id, should_destroy)
