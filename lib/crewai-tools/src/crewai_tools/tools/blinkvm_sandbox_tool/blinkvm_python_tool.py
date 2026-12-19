from __future__ import annotations

from builtins import type as type_
from typing import Any

from pydantic import BaseModel, Field

from crewai_tools.tools.blinkvm_sandbox_tool.blinkvm_base_tool import BlinkVMBaseTool


CODE_INTERPRETER_TEMPLATE = "code-interpreter-v1"


class BlinkVMPythonToolSchema(BaseModel):
    code: str = Field(
        ...,
        description="Python source to execute inside the sandbox.",
    )
    language: str | None = Field(
        default=None,
        description=(
            "Override the execution language (e.g. 'python', 'javascript', "
            "'typescript', 'r', 'java', 'bash'). Defaults to Python when omitted."
        ),
    )
    envs: dict[str, str] | None = Field(
        default=None,
        description="Optional environment variables for the run.",
    )
    timeout: float | None = Field(
        default=None,
        description="Maximum seconds to wait for the code to finish.",
    )


class BlinkVMPythonTool(BlinkVMBaseTool):
    """Run Python code inside a BlinkVM code interpreter sandbox.

    Uses BlinkVM's `code-interpreter-v1` template (unless `template` is set),
    which runs cells in a persistent Jupyter-style kernel, so state (imports,
    variables) carries across calls when `persistent=True`.
    """

    name: str = "BlinkVM Sandbox Python"
    description: str = (
        "Execute a block of Python code inside a BlinkVM code interpreter "
        "sandbox and return captured stdout, stderr, the final expression "
        "value, and any rich results (charts, dataframes). Use this for data "
        "processing, quick scripts, or analysis that should run in an "
        "isolated environment."
    )
    args_schema: type_[BaseModel] = BlinkVMPythonToolSchema

    def _default_template(self) -> str | None:
        return CODE_INTERPRETER_TEMPLATE

    def _run(
        self,
        code: str,
        language: str | None = None,
        envs: dict[str, str] | None = None,
        timeout: float | None = None,
    ) -> Any:
        sandbox, should_kill = self._acquire_sandbox()
        try:
            run_kwargs: dict[str, Any] = {}
            if language is not None:
                run_kwargs["language"] = language
            if envs is not None:
                run_kwargs["envs"] = envs
            if timeout is not None:
                run_kwargs["timeout"] = timeout
            execution = sandbox.run_code(code, **run_kwargs)
            return self._serialize_execution(execution)
        finally:
            self._release_sandbox(sandbox, should_kill)

    @staticmethod
    def _serialize_execution(execution: Any) -> dict[str, Any]:
        logs = getattr(execution, "logs", None)
        error = getattr(execution, "error", None)
        results = getattr(execution, "results", None) or []
        return {
            "text": getattr(execution, "text", None),
            "stdout": list(getattr(logs, "stdout", []) or []) if logs else [],
            "stderr": list(getattr(logs, "stderr", []) or []) if logs else [],
            "error": (
                {
                    "name": getattr(error, "name", None),
                    "value": getattr(error, "value", None),
                    "traceback": getattr(error, "traceback", None),
                }
                if error
                else None
            ),
            "results": [BlinkVMPythonTool._serialize_result(r) for r in results],
            "execution_count": getattr(execution, "execution_count", None),
        }

    @staticmethod
    def _serialize_result(result: Any) -> dict[str, Any]:
        fields = (
            "text",
            "html",
            "markdown",
            "svg",
            "png",
            "jpeg",
            "pdf",
            "latex",
            "json",
            "javascript",
            "is_main_result",
            "extra",
        )
        return {field: getattr(result, field, None) for field in fields}
