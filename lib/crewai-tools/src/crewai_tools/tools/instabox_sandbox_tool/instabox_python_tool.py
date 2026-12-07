from __future__ import annotations

from builtins import type as type_
from typing import Any

from pydantic import BaseModel, Field

from crewai_tools.tools.instabox_sandbox_tool.instabox_base_tool import (
    InstaboxBaseTool,
)


class InstaboxPythonToolSchema(BaseModel):
    code: str = Field(
        ...,
        description="Python source code to execute inside the sandbox.",
    )
    argv: list[str] | None = Field(
        default=None,
        description=(
            "Optional command-line arguments passed to the Python script "
            "(available in sys.argv[1:])."
        ),
    )
    env: dict[str, str] | None = Field(
        default=None,
        description="Optional environment variables to set for this Python run.",
    )
    timeout: int | None = Field(
        default=None,
        description=(
            "Maximum seconds to wait for execution to finish "
            "(clamped to 1..600; defaults to 60)."
        ),
    )


class InstaboxPythonTool(InstaboxBaseTool):
    """Run Python source code inside an InstaBox cloud sandbox."""

    name: str = "InstaBox Sandbox Python"
    description: str = (
        "Execute a block of Python code inside an InstaBox cloud sandbox and "
        "return the exit code, stdout, stderr, and timeout/truncation flags. "
        "Use this for data processing, quick scripts, or analysis that should "
        "run in an isolated cloud environment."
    )
    args_schema: type_[BaseModel] = InstaboxPythonToolSchema

    def _run(
        self,
        code: str,
        argv: list[str] | None = None,
        env: dict[str, str] | None = None,
        timeout: int | None = None,
    ) -> dict[str, Any]:
        client, machine_id, should_delete = self._acquire_sandbox()
        try:
            cmd = ["python3", "-", *(argv or [])]
            result = self._exec_with_resume(
                client,
                machine_id,
                cmd,
                env=env,
                stdin=code,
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
