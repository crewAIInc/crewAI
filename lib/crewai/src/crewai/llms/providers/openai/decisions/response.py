"""The whole Decisions response, and the parser that builds it."""

from __future__ import annotations

from pydantic import ValidationError

from crewai.llms.providers.openai.decisions.answers import ANSWER_TYPES, Answer
from crewai.llms.providers.openai.decisions.base import (
    DecisionModel,
    DecisionResponseError,
)


class InputTokensDetails(DecisionModel):
    """Breakdown of the input tokens."""

    cached_tokens: int = 0
    cache_write_tokens: int = 0


class OutputTokensDetails(DecisionModel):
    """Breakdown of the output tokens."""

    reasoning_tokens: int = 0


class Usage(DecisionModel):
    """Token usage for the request."""

    input_tokens: int = 0
    input_tokens_details: InputTokensDetails = InputTokensDetails()
    output_tokens: int = 0
    output_tokens_details: OutputTokensDetails = OutputTokensDetails()
    total_tokens: int = 0


class Decision(DecisionModel):
    """The parsed response of one ``POST /v1/decisions`` call.

    Attributes:
        answers: Answers in question order. Any question can return a refusal
            instead of an answer; other questions can still receive answers.
        model: The model used.
        usage: Token usage for the request.
    """

    answers: list[Answer]
    model: str
    usage: Usage | None = None

    def answer(self, name: str) -> Answer:
        """Return the first answer with this name.

        Raises:
            KeyError: No answer carries that name.
        """
        for answer in self.answers:
            if answer.name == name:
                return answer
        raise KeyError(name)


def parse_decision(payload: object) -> Decision:
    """Turn a Decisions JSON response into a ``Decision``.

    Raises:
        DecisionResponseError: The payload is not an object, has no ``answers``
            list, holds an answer type this package does not know, or holds an
            answer with an invalid field such as a probability outside 0 to 1.
    """
    if not isinstance(payload, dict):
        raise DecisionResponseError("Decisions response must be a JSON object.")
    raw_answers = payload.get("answers")
    if not isinstance(raw_answers, list):
        raise DecisionResponseError(
            "Decisions response field 'answers' must be a list."
        )

    answers = [_parse_answer(raw, index) for index, raw in enumerate(raw_answers)]

    try:
        return Decision(
            answers=answers,
            model=payload.get("model"),
            usage=payload.get("usage"),
        )
    except ValidationError as exc:
        raise DecisionResponseError(f"Invalid Decisions response: {exc}") from exc


def _parse_answer(raw: object, index: int) -> Answer:
    if not isinstance(raw, dict):
        raise DecisionResponseError(f"Answer {index} must be a JSON object.")
    answer_type = raw.get("type")
    answer_class = (
        ANSWER_TYPES.get(answer_type) if isinstance(answer_type, str) else None
    )
    if answer_class is None:
        raise DecisionResponseError(f"Answer {index} has unknown type {answer_type!r}.")
    try:
        return answer_class.model_validate(raw)
    except ValidationError as exc:
        raise DecisionResponseError(
            f"Answer {index} ({answer_type}) is invalid: {exc}"
        ) from exc
