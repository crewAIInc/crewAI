"""Jev Choice and Score questions through the official TypeSafe Python SDK."""

from __future__ import annotations

from contextlib import suppress
import importlib
from typing import TYPE_CHECKING, Annotated, Any

from crewai.tools import BaseTool, EnvVar, ToolFailure
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    WithJsonSchema,
    model_validator,
)


if TYPE_CHECKING:
    from typesafe_sdk import (
        AsyncTypeSafeClient,
        Choice,
        Score,
        SystemOneResponse,
        TypeSafeClient,
    )


_QUESTION_NAME = "decision"
# Any list is accepted. The schema types the items because strict function calling
# rejects an array whose items have no type.
_ITEM_TYPES = ("string", "number", "boolean", "object", "null")
_JsonArray = Annotated[
    list[Any],
    WithJsonSchema(
        {"type": "array", "items": {"anyOf": [{"type": t} for t in _ITEM_TYPES]}}
    ),
]


def _questions(
    question: str, choices: dict[str, str | None] | None, levels: list[str] | None
) -> dict[str, Choice | Score]:
    """Build the single SDK question shared by run and arun."""
    from typesafe_sdk import Choice, Score

    if choices is not None:
        return {_QUESTION_NAME: Choice(instructions=question, criteria=choices)}
    return {_QUESTION_NAME: Score(instructions=question, criteria=levels or [])}


def _metadata(response: SystemOneResponse) -> dict[str, Any]:
    """Return the request metadata every successful result carries."""
    from typesafe_sdk import TypeSafeError

    request_id: str | None = None
    with suppress(TypeSafeError):  # raised when the response has no request id
        request_id = response.request_id
    return {
        "model": response.model,
        "usage": response.usage.model_dump(),
        "request_id": request_id,
    }


def _decision(
    response: SystemOneResponse, choices: dict[str, str | None]
) -> dict[str, Any] | ToolFailure:
    """Turn a Choice response into the tool's result or a ``ToolFailure``."""
    answer = response.choices.get(_QUESTION_NAME)
    if answer is None:
        return ToolFailure(
            message=f"TypeSafe returned no Choice answer named {_QUESTION_NAME!r}.",
            code="missing_choice_answer",
        )
    if answer.choice not in choices:
        return ToolFailure(
            message=(
                f"TypeSafe selected {answer.choice!r}, which is not one of "
                "the supplied choices."
            ),
            code="unknown_choice_label",
        )

    return {
        "choice": answer.choice,
        "confidence": answer.confidence,
        "probabilities": answer.probabilities,
        **_metadata(response),
    }


def _rating(
    response: SystemOneResponse, levels: list[str]
) -> dict[str, Any] | ToolFailure:
    """Turn a Score response into the tool's result or a ``ToolFailure``."""
    answer = response.scores.get(_QUESTION_NAME)
    if answer is None:
        return ToolFailure(
            message=f"TypeSafe returned no Score answer named {_QUESTION_NAME!r}.",
            code="missing_score_answer",
        )
    # The Score counterpart of the unknown-label check: the API reports one
    # probability per requested level, keyed by its position. Any other key set
    # means the answer is not about the levels that were asked.
    if set(answer.probabilities) != set(range(len(levels))):
        return ToolFailure(
            message=(
                f"TypeSafe reported probabilities for levels "
                f"{sorted(answer.probabilities)}, but {len(levels)} levels were "
                "supplied."
            ),
            code="unexpected_score_levels",
        )

    return {
        "score": answer.score,
        "confidence": answer.confidence,
        "probabilities": answer.probabilities,
        "legend": answer.legend,
        **_metadata(response),
    }


class JevDecisionToolSchema(BaseModel):
    """Input schema for JevDecisionTool."""

    model_config = ConfigDict(strict=True)  # reject values instead of coercing them

    state: str | dict[str, Any] | _JsonArray = Field(
        ..., description="Text, JSON object, or array for Jev to evaluate."
    )
    question: str = Field(
        ...,
        pattern=r"\S",
        description="The non-empty question or instruction to answer about the state.",
    )
    choices: dict[str, str | None] | None = Field(
        default=None,
        description=(
            "For a Choice question: labels mapped to a description of when each "
            "applies, or null to let the label speak for itself. "
            "Null when levels is given."
        ),
    )
    levels: list[Annotated[str, Field(pattern=r"\S")]] | None = Field(
        default=None,
        description=(
            "For a Score question: non-empty descriptions of the score levels, "
            "lowest first. Each level's position is its score, starting at 0. "
            "Null when choices is given."
        ),
    )

    @model_validator(mode="after")
    def _one_question_type(self) -> JevDecisionToolSchema:
        if (self.choices is None) == (self.levels is None):
            raise ValueError(
                "Give exactly one of choices (a Choice question) "
                "or levels (a Score question)."
            )
        return self


class JevDecisionResult(BaseModel):
    """Shape of a successful result; an agent receives it as JSON.

    A Choice question fills ``choice``; a Score question fills ``score`` and
    ``legend``. The other question type's fields stay null.
    """

    choice: str | None = Field(
        default=None, description="Choice only: the selected label."
    )
    score: float | None = Field(
        default=None,
        description=(
            "Score only: the expected score, the probability-weighted average of "
            "the levels. It may fall between levels and is not a pass/fail verdict."
        ),
    )
    # Matches the SDK's ScoreAnswer.legend, which may echo non-text descriptions.
    legend: dict[int, str | dict[str, Any] | list[Any]] | None = Field(
        default=None, description="Score only: description by level."
    )
    confidence: float = Field(description="TypeSafe's confidence in the answer.")
    probabilities: dict[str, float] | dict[int, float] = Field(
        description="Probability by label (Choice) or by level (Score)."
    )
    model: str = Field(description="The model that answered.")
    usage: dict[str, int | None] = Field(description="Token counts.")
    request_id: str | None = Field(default=None, description="The TypeSafe request id.")


class JevDecisionTool(BaseTool):
    """Answer one Choice or Score question with TypeSafe's Jev model.

    ``choices`` asks a Choice question, which picks one unordered label.
    ``levels`` asks a Score question, which rates the state on ordered levels.

    Credentials and endpoint come from the SDK's own configuration
    (``TYPESAFE_API_KEY``, ``TYPESAFE_BASE_URL``), or from an injected client.
    """

    name: str = "Jev Decision Tool"
    description: str = (
        "Asks TypeSafe's Jev model one question about a state. Give choices to "
        "pick one label (returns the selected label), or levels, lowest first, to "
        "rate the state (returns the expected score, which may fall between "
        "levels). Both return a confidence and the probability of each option."
    )
    args_schema: type[BaseModel] = JevDecisionToolSchema
    result_schema: type[BaseModel] | None = JevDecisionResult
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
    _async_client: AsyncTypeSafeClient | None = PrivateAttr(default=None)

    def __init__(
        self,
        *,
        client: TypeSafeClient | None = None,
        async_client: AsyncTypeSafeClient | None = None,
        **kwargs: Any,
    ) -> None:
        """Create the tool.

        Args:
            client: A configured SDK client to reuse. The caller keeps ownership
                and closes it. When omitted, each call creates and closes its own.
            async_client: A caller-owned SDK client for async execution. When
                omitted, each async call creates and closes its own client.
            **kwargs: Tool fields, such as ``model``.

        Raises:
            ImportError: If the optional ``typesafe-sdk`` package is not installed.
        """
        super().__init__(**kwargs)
        try:
            importlib.import_module("typesafe_sdk")
        except ImportError as error:
            raise ImportError(
                "The 'typesafe-sdk' package is required to use JevDecisionTool. "
                "Install it with: uv add 'crewai-tools[typesafe-sdk]'"
            ) from error
        self._client = client
        self._async_client = async_client

    def _run(
        self,
        state: str | dict[str, Any] | list[Any],
        question: str,
        choices: dict[str, str | None] | None = None,
        levels: list[str] | None = None,
    ) -> dict[str, Any] | ToolFailure:
        """Return a ``JevDecisionResult`` as a dict, or a ``ToolFailure``.

        ``run`` has already checked that exactly one of ``choices`` and
        ``levels`` is given.
        """
        from typesafe_sdk import TypeSafeClient

        try:
            questions = _questions(question, choices, levels)
            if self._client is not None:
                response = self._client.system_one(state, questions, model=self.model)
            else:
                with TypeSafeClient() as client:
                    response = client.system_one(state, questions, model=self.model)
        except Exception as error:  # the SDK lets some errors through unwrapped
            return ToolFailure(
                message=f"Jev decision failed: {error}", code=type(error).__name__
            )
        if choices is not None:
            return _decision(response, choices)
        return _rating(response, levels or [])

    async def _arun(
        self,
        state: str | dict[str, Any] | list[Any],
        question: str,
        choices: dict[str, str | None] | None = None,
        levels: list[str] | None = None,
    ) -> dict[str, Any] | ToolFailure:
        """Await the SDK and return the same result shape as synchronous execution."""
        from typesafe_sdk import AsyncTypeSafeClient

        try:
            questions = _questions(question, choices, levels)
            if self._async_client is not None:
                response = await self._async_client.system_one(
                    state, questions, model=self.model
                )
            else:
                async with AsyncTypeSafeClient() as client:
                    response = await client.system_one(
                        state, questions, model=self.model
                    )
        except Exception as error:  # preserve cancellation
            return ToolFailure(
                message=f"Jev decision failed: {error}", code=type(error).__name__
            )
        if choices is not None:
            return _decision(response, choices)
        return _rating(response, levels or [])
