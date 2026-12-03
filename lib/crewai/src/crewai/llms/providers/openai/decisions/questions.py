"""Question types: what we ask the Decisions API.

The names and field docs follow OpenAI's Python SDK (``decision_create_params``).
Each question serialises to the JSON object the API expects with ``to_api()``.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field, field_validator

from crewai.llms.providers.openai.decisions.base import (
    ChoiceValue,
    DecisionModel,
    require_text,
)


MIN_CHOICES = 2
MAX_CHOICES = 255
MAX_QUESTIONS = 200


class ChoiceOption(DecisionModel):
    """One option of a ``ChoiceQuestion``.

    Choice values are typed: a string and a boolean with the same text are
    distinct.
    """

    value: ChoiceValue
    description: str | None = None


class Level(DecisionModel):
    """One level of a ``ScoreQuestion``. Levels are indexed in order from 0."""

    label: str
    description: str | None = None


class _Question(DecisionModel):
    """Base for questions. ``name`` is optional, as the API allows."""

    name: str | None = None
    instructions: str

    _check_instructions = field_validator("instructions")(require_text)

    def to_api(self) -> dict[str, Any]:
        """Return the JSON object the API expects for this question."""
        return self.model_dump(exclude_none=True)


class PredicateQuestion(_Question):
    """Estimate how likely it is that a statement about the input is true."""

    type: Literal["predicate"] = "predicate"


class ChoiceQuestion(_Question):
    """Choose from the supplied options based on the input.

    Provide between 2 and 255 choices. Each choice must be unique.
    """

    type: Literal["choice"] = "choice"
    choices: list[ChoiceOption] = Field(min_length=MIN_CHOICES, max_length=MAX_CHOICES)

    @field_validator("choices")
    @classmethod
    def _choices_are_unique(cls, choices: list[ChoiceOption]) -> list[ChoiceOption]:
        values = [choice.value for choice in choices]
        if len(set(values)) != len(values):
            raise ValueError("each choice must be unique")
        return choices


class ScoreQuestion(_Question):
    """Rate the input against the supplied ordered levels."""

    type: Literal["score"] = "score"
    levels: list[Level] = Field(min_length=1)


Question = Annotated[
    PredicateQuestion | ChoiceQuestion | ScoreQuestion, Field(discriminator="type")
]
