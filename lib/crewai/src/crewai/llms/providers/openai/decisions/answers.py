"""Answer types: what the Decisions API returns for each question.

The names and field docs follow OpenAI's Python SDK (``decision``). Answers
come back in the order of the questions, and any question can be answered with
a ``Refusal`` instead.
"""

from __future__ import annotations

from typing import Literal

from crewai.llms.providers.openai.decisions.base import (
    ChoiceValue,
    DecisionModel,
    FiniteNumber,
    Probability,
)


class PredicateAnswer(DecisionModel):
    """How likely it is that the statement of a ``PredicateQuestion`` is true."""

    type: Literal["predicate"] = "predicate"
    name: str | None = None
    probability: Probability


class ChoiceProbability(DecisionModel):
    """Probability of one option of a ``ChoiceQuestion``.

    Choice values are typed: a string and a boolean with the same text are
    distinct.
    """

    value: ChoiceValue
    probability: Probability


class ChoiceAnswer(DecisionModel):
    """The option selected for a ``ChoiceQuestion``, with every option's probability."""

    type: Literal["choice"] = "choice"
    name: str | None = None
    choice: ChoiceValue
    probabilities: list[ChoiceProbability]
    confidence: Probability


class ScoreProbability(DecisionModel):
    """Probability of one level of a ``ScoreQuestion``.

    ``value`` is the level's index and ``label`` is the label it was given.
    """

    value: int
    label: str
    probability: Probability


class ScoreAnswer(DecisionModel):
    """The rating of the input against the levels of a ``ScoreQuestion``.

    ``score`` is the probability-weighted average of the level indices, so it
    falls between 0 and the last level's index.
    """

    type: Literal["score"] = "score"
    name: str | None = None
    score: FiniteNumber
    probabilities: list[ScoreProbability]
    confidence: Probability


class Refusal(DecisionModel):
    """The model declined to answer this question.

    Other questions in the same request can still receive answers.
    """

    type: Literal["refusal"] = "refusal"
    name: str | None = None


Answer = PredicateAnswer | ChoiceAnswer | ScoreAnswer | Refusal

ANSWER_TYPES: dict[str, type[Answer]] = {
    "predicate": PredicateAnswer,
    "choice": ChoiceAnswer,
    "score": ScoreAnswer,
    "refusal": Refusal,
}
