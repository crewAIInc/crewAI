"""Typed questions and answers for the OpenAI Decisions API.

``POST /v1/decisions`` takes some text and a list of questions and returns a
probability for each one. This package holds the request and response models
and the parser. It makes no network calls.

* ``questions``: what we ask (``PredicateQuestion``, ``ChoiceQuestion``,
  ``ScoreQuestion``).
* ``answers``: what comes back (``PredicateAnswer``, ``ChoiceAnswer``,
  ``ScoreAnswer``, ``Refusal``).
* ``response``: the whole ``Decision`` and ``parse_decision``.

Names follow OpenAI's own SDK and docs, so each class maps to the API type of
the same name.
"""

from crewai.llms.providers.openai.decisions.answers import (
    Answer,
    ChoiceAnswer,
    ChoiceProbability,
    PredicateAnswer,
    Refusal,
    ScoreAnswer,
    ScoreProbability,
)
from crewai.llms.providers.openai.decisions.base import DecisionResponseError
from crewai.llms.providers.openai.decisions.questions import (
    MAX_QUESTIONS,
    ChoiceOption,
    ChoiceQuestion,
    Level,
    PredicateQuestion,
    Question,
    ScoreQuestion,
)
from crewai.llms.providers.openai.decisions.response import (
    Decision,
    InputTokensDetails,
    OutputTokensDetails,
    Usage,
    parse_decision,
)


__all__ = [
    "MAX_QUESTIONS",
    "Answer",
    "ChoiceAnswer",
    "ChoiceOption",
    "ChoiceProbability",
    "ChoiceQuestion",
    "Decision",
    "DecisionResponseError",
    "InputTokensDetails",
    "Level",
    "OutputTokensDetails",
    "PredicateAnswer",
    "PredicateQuestion",
    "Question",
    "Refusal",
    "ScoreAnswer",
    "ScoreProbability",
    "ScoreQuestion",
    "Usage",
    "parse_decision",
]
