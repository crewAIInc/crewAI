from __future__ import annotations

from builtins import type as type_
from typing import Any

from pydantic import BaseModel, Field

from crewai_tools.tools.daytona_sandbox_tool.daytona_base_tool import (
    DEFAULT_COMMAND_TIMEOUT,
    DaytonaBaseTool,
    outside_event_loop,
)


class DaytonaPythonToolSchema(BaseModel):
    code: str = Field(
        ...,
        description="Python source to execute inside the sandbox.",
    )
    argv: list[str] | None = Field(
        default=None,
        description="Optional arguments for the script, available in sys.argv[1:].",
    )
    env: dict[str, str] | None = Field(
        default=None,
        description="Optional environment variables for the run.",
    )
    timeout: int | None = Field(
        default=None,
        description=(
            "Maximum seconds the code may run before it is killed. Defaults to "
            f"{DEFAULT_COMMAND_TIMEOUT}; 0 means no limit."
        ),
    )


class DaytonaPythonTool(DaytonaBaseTool):
    """Run Python source inside a Daytona sandbox."""

    name: str = "Daytona Sandbox Python"
    description: str = (
        "Execute a block of Python code inside a Daytona sandbox and return the "
        "exit code and everything the code printed. Use this for data "
        "processing, quick scripts, or analysis that should run in an isolated "
        "environment."
    )
    args_schema: type_[BaseModel] = DaytonaPythonToolSchema

    @outside_event_loop
    def _run(
        self,
        code: str,
        argv: list[str] | None = None,
        env: dict[str, str] | None = None,
        timeout: int | None = None,
    ) -> Any:
        # A plain interpreter process, not Daytona's code interpreter: that one is
        # a notebook kernel, where argv, argparse, sys.exit() and asyncio.run() fail.
        return self._run_process(
            argv=["python3", "-u", "-c", code, *(argv or [])],
            env=env,
            timeout=timeout,
        )
