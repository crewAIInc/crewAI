from __future__ import annotations

from builtins import type as type_
from typing import Any

from pydantic import BaseModel, Field

from crewai_tools.tools.daytona_sandbox_tool.daytona_base_tool import (
    DEFAULT_COMMAND_TIMEOUT,
    DaytonaBaseTool,
    outside_event_loop,
)


class DaytonaExecToolSchema(BaseModel):
    command: str = Field(..., description="Shell command to execute in the sandbox.")
    cwd: str | None = Field(
        default=None,
        description="Working directory to run the command in. Defaults to the sandbox work dir.",
    )
    env: dict[str, str] | None = Field(
        default=None,
        description="Optional environment variables to set for this command.",
    )
    timeout: int | None = Field(
        default=None,
        description=(
            "Maximum seconds the command may run before it is killed. Defaults to "
            f"{DEFAULT_COMMAND_TIMEOUT}; 0 means no limit."
        ),
    )


class DaytonaExecTool(DaytonaBaseTool):
    """Run a shell command inside a Daytona sandbox."""

    name: str = "Daytona Sandbox Exec"
    description: str = (
        "Execute a shell command inside a Daytona sandbox and return the exit "
        "code and combined output. Use this to run builds, package installs, "
        "git operations, or any one-off shell command."
    )
    args_schema: type_[BaseModel] = DaytonaExecToolSchema

    @outside_event_loop
    def _run(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout: int | None = None,
    ) -> Any:
        return self._run_process(command, cwd=cwd, env=env, timeout=timeout)
