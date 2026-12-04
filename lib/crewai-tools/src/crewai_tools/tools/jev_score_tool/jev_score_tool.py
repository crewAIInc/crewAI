"""Jev Score ratings through the official TypeSafe Python SDK."""

from __future__ import annotations

from contextlib import suppress
import importlib
from typing import TYPE_CHECKING, Annotated, Any

from crewai.tools import BaseTool, EnvVar, ToolFailure
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr

from crewai_tools.tools.jev_decision_tool.jev_decision_tool import _JsonArray


if TYPE_CHECKING:
    from typesafe_sdk import SystemOneResponse, TypeSafeClient


_QUESTION_NAME = "score"


def _rating(response: SystemOneResponse) -> dict[str, Any] | ToolFailure:
    """Turn a System One response into the tool's result or a ``ToolFailure``."""
    from typesafe_sdk import TypeSafeError

    answer = response.scores.get(_QUESTION_NAME)
    if answer is None:
        return ToolFailure(
            message=f"TypeSafe returned no Score answer named {_QUESTION_NAME!r}.",
            code="missing_score_answer",
        )

    request_id: str | None = None
    with suppress(TypeSafeError):  # raised when the response has no request id
        request_id = response.request_id
    return {
        "score": answer.score,
        "confidence": answer.confidence,
        "probabilities": answer.probabilities,
        "legend": answer.legend,
        "model": response.model,
        "usage": response.usage.model_dump(),
        "request_id": request_id,
    }


class JevScoreToolSchema(BaseModel):
    """Input schema for JevScoreTool."""

    model_config = ConfigDict(strict=True)  # reject values instead of coercing them

    state: str | dict[str, Any] | _JsonArray = Field(
        ..., description="Text, JSON object, or array for Jev to evaluate."
    )
    question: str = Field(
        ...,
        pattern=r"\S",
        description="The non-empty question or instruction to rate the state against.",
    )
    criteria: list[Annotated[str, Field(pattern=r"\S")]] = Field(
        ...,
        description=(
            "Non-empty descriptions of the score levels, lowest first. "
            "Each level's position is its score, starting at 0."
        ),
    )


class JevScoreResult(BaseModel):
    """Shape of a successful result; an agent receives it as JSON."""

    score: float = Field(
        description=(
            "Expected score: the probability-weighted average of the levels. "
            "It may fall between levels and is not a pass/fail verdict."
        )
    )
    confidence: float = Field(description="TypeSafe's confidence in the score.")
    probabilities: dict[int, float] = Field(description="Probability by level.")
    legend: dict[int, str] = Field(description="Description by level.")
    model: str = Field(description="The model that answered.")
    usage: dict[str, int | None] = Field(description="Token counts.")
    request_id: str | None = Field(default=None, description="The TypeSafe request id.")


class JevScoreTool(BaseTool):
    """Rate a state on one Score rubric with TypeSafe's Jev model.

    Credentials and endpoint come from the SDK's own configuration
    (``TYPESAFE_API_KEY``, ``TYPESAFE_BASE_URL``), or from ``client``.
    """

    name: str = "Jev Score Tool"
    description: str = (
        "Asks TypeSafe's Jev model to rate a state on an ordered list of levels, "
        "lowest first, and returns the expected score, its confidence, and the "
        "probability of each level."
    )
    args_schema: type[BaseModel] = JevScoreToolSchema
    result_schema: type[BaseModel] | None = JevScoreResult
    model: str | None = Field(
        default=None, description="Jev model name. None uses the SDK default."
    )
    package_dependencies: list[str] = Field(default_factory=lambda: ["typesafe-sdk"])
    env_vars: list[EnvVar] = Field(
        default_factory=lambda: [
            EnvVar(
                name="TYPESAFE_API_KEY",
                description="API key for the TypeSafe API",
                required=True,
            ),
        ]
    )
    _client: TypeSafeClient | None = PrivateAttr(default=None)

    def __init__(self, *, client: TypeSafeClient | None = None, **kwargs: Any) -> None:
        """Create the tool.

        Args:
            client: A configured SDK client to reuse. The caller keeps ownership
                and closes it. When omitted, each call creates and closes its own.
            **kwargs: Tool fields, such as ``model``.

        Raises:
            ImportError: If the optional ``typesafe-sdk`` package is not installed.
        """
        super().__init__(**kwargs)
        try:
            importlib.import_module("typesafe_sdk")
        except ImportError as error:
            raise ImportError(
                "The 'typesafe-sdk' package is required to use JevScoreTool. "
                "Install it with: uv add 'crewai-tools[typesafe-sdk]'"
            ) from error
        self._client = client

    def _run(
        self,
        state: str | dict[str, Any] | list[Any],
        question: str,
        criteria: list[str],
    ) -> dict[str, Any] | ToolFailure:
        """Return a ``JevScoreResult`` as a dict, or a ``ToolFailure``."""
        from typesafe_sdk import Score, TypeSafeClient

        try:
            ask = Score(instructions=question, criteria=criteria)
            questions = {_QUESTION_NAME: ask}
            if self._client is not None:
                response = self._client.system_one(state, questions, model=self.model)
            else:
                with TypeSafeClient() as client:
                    response = client.system_one(state, questions, model=self.model)
        except Exception as error:  # the SDK lets some errors through unwrapped
            return ToolFailure(
                message=f"Jev score failed: {error}", code=type(error).__name__
            )
        return _rating(response)
