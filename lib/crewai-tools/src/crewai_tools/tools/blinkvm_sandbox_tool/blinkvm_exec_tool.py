from __future__ import annotations

from builtins import type as type_
from typing import Any

from pydantic import BaseModel, Field

from crewai_tools.tools.blinkvm_sandbox_tool.blinkvm_base_tool import BlinkVMBaseTool


class BlinkVMExecToolSchema(BaseModel):
    command: str = Field(..., description="Shell command to execute in the sandbox.")
    cwd: str | None = Field(
        default=None,
        description="Working directory to run the command in. Defaults to the sandbox user's home dir.",
    )
    envs: dict[str, str] | None = Field(
        default=None,
        description="Optional environment variables to set for this command.",
    )
    timeout: float | None = Field(
        default=None,
        description="Maximum seconds to wait for the command to finish.",
    )


class BlinkVMExecTool(BlinkVMBaseTool):
    """Run a shell command inside a BlinkVM sandbox."""

    name: str = "BlinkVM Sandbox Exec"
    description: str = (
        "Execute a shell command inside a BlinkVM sandbox and return the exit "
        "code, stdout, and stderr. Use this to run builds, package installs, "
        "git operations, or any one-off shell command."
    )
    args_schema: type_[BaseModel] = BlinkVMExecToolSchema

    def _run(
        self,
        command: str,
        cwd: str | None = None,
        envs: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> Any:
        sandbox, should_kill = self._acquire_sandbox()
        try:
            from blinkvm import (  # type: ignore[import-untyped,unused-ignore]
                CommandExitException,
            )

            run_kwargs: dict[str, Any] = {}
            if cwd is not None:
                run_kwargs["cwd"] = cwd
            if envs is not None:
                run_kwargs["envs"] = envs
            if timeout is not None:
                run_kwargs["timeout"] = timeout
            try:
                result = sandbox.commands.run(command, **run_kwargs)
            except CommandExitException as exc:
                # A non-zero exit is a normal outcome for the agent to read.
                result = exc
            return {
                "exit_code": getattr(result, "exit_code", None),
                "stdout": getattr(result, "stdout", None),
                "stderr": getattr(result, "stderr", None),
                "error": getattr(result, "error", None),
            }
        finally:
            self._release_sandbox(sandbox, should_kill)
