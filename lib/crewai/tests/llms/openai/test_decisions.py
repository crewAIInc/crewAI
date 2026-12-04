"""Tests for the OpenAI Decisions question and answer models.

The payloads below were captured from live ``POST /v1/decisions`` calls to
``gpt-6-luna``. The refusal payload is written by hand: it could not be
triggered, so its shape comes from the API reference.
"""

import math
from typing import Any

import pytest

from crewai.llms.providers.openai.decisions import (
    ChoiceOption,
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionResponseError,
    Level,
    Refusal,
    ScoreAnswer,
    ScoreQuestion,
    PredicateAnswer,
    PredicateQuestion,
    parse_decision,
)


USAGE = {
    "input_tokens": 172,
    "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
    "output_tokens": 0,
    "output_tokens_details": {"reasoning_tokens": 0},
    "total_tokens": 172,
}


def payload(*answers: dict[str, Any]) -> dict[str, Any]:
    return {"model": "gpt-6-luna", "answers": list(answers), "usage": USAGE}


YES_NO = {"type": "predicate", "name": "damaged", "probability": 1.0}
CHOICE = {
    "type": "choice",
    "name": "department",
    "choice": "billing",
    "probabilities": [
        {"value": "billing", "probability": 0.94},
        {"value": "technical", "probability": 0.05},
        {"value": "shipping", "probability": 0.01},
    ],
    "confidence": 0.91,
}
BOOLEAN_CHOICE = {
    "type": "choice",
    "name": "urgent",
    "choice": True,
    "probabilities": [
        {"value": True, "probability": 0.76},
        {"value": False, "probability": 0.24},
    ],
    "confidence": 0.52,
}
RUBRIC = {
    "type": "score",
    "name": "severity",
    "score": 1.45,
    "probabilities": [
        {"value": 0, "label": "Cosmetic", "probability": 0.09},
        {"value": 1, "label": "Workaround", "probability": 0.37},
        {"value": 2, "label": "Blocked", "probability": 0.54},
    ],
    "confidence": 0.17,
}


class TestParsingAnswers:
    def test_predicate_answer(self) -> None:
        decision = parse_decision(payload(YES_NO))

        answer = decision.answer("damaged")
        assert isinstance(answer, PredicateAnswer)
        assert answer.type == "predicate"
        assert answer.probability == 1.0

    def test_choice_answer_keeps_every_option_probability(self) -> None:
        decision = parse_decision(payload(CHOICE))

        answer = decision.answer("department")
        assert isinstance(answer, ChoiceAnswer)
        assert answer.choice == "billing"
        assert answer.confidence == 0.91
        assert [(o.value, o.probability) for o in answer.probabilities] == [
            ("billing", 0.94),
            ("technical", 0.05),
            ("shipping", 0.01),
        ]

    def test_boolean_choice_stays_a_boolean(self) -> None:
        answer = parse_decision(payload(BOOLEAN_CHOICE)).answer("urgent")

        assert isinstance(answer, ChoiceAnswer)
        assert answer.choice is True
        assert [o.value for o in answer.probabilities] == [True, False]

    def test_score_answer(self) -> None:
        answer = parse_decision(payload(RUBRIC)).answer("severity")

        assert isinstance(answer, ScoreAnswer)
        assert answer.score == 1.45
        assert answer.confidence == 0.17
        assert [(lv.value, lv.label) for lv in answer.probabilities] == [
            (0, "Cosmetic"),
            (1, "Workaround"),
            (2, "Blocked"),
        ]

    def test_refusal_does_not_hide_other_answers(self) -> None:
        decision = parse_decision(
            payload({"type": "refusal", "name": "x"}, YES_NO)
        )

        assert isinstance(decision.answer("x"), Refusal)
        assert isinstance(decision.answer("damaged"), PredicateAnswer)

    def test_unnamed_answer_is_allowed(self) -> None:
        decision = parse_decision(
            payload({"type": "predicate", "name": None, "probability": 0.25})
        )

        assert decision.answers[0].name is None

    def test_answers_keep_question_order(self) -> None:
        decision = parse_decision(payload(RUBRIC, YES_NO, CHOICE))

        assert [a.name for a in decision.answers] == [
            "severity",
            "damaged",
            "department",
        ]

    def test_model_and_usage_are_kept(self) -> None:
        decision = parse_decision(payload(YES_NO))

        assert decision.model == "gpt-6-luna"
        assert decision.usage is not None
        assert decision.usage.input_tokens == 172
        assert decision.usage.output_tokens == 0

    def test_missing_usage_is_allowed(self) -> None:
        body = payload(YES_NO)
        del body["usage"]

        assert parse_decision(body).usage is None

    def test_answer_lookup_raises_for_unknown_name(self) -> None:
        with pytest.raises(KeyError):
            parse_decision(payload(YES_NO)).answer("missing")


class TestRejectingBadResponses:
    @pytest.mark.parametrize("body", [None, [], "text", 3])
    def test_payload_must_be_an_object(self, body: object) -> None:
        with pytest.raises(DecisionResponseError):
            parse_decision(body)

    @pytest.mark.parametrize("answers", [None, {}, "x"])
    def test_answers_must_be_a_list(self, answers: object) -> None:
        with pytest.raises(DecisionResponseError):
            parse_decision({"model": "m", "answers": answers})

    def test_unknown_answer_type_is_an_error_not_skipped(self) -> None:
        with pytest.raises(DecisionResponseError, match="unknown type 'ranking'"):
            parse_decision(payload(YES_NO, {"type": "ranking", "name": "r"}))

    def test_answer_without_type_is_an_error(self) -> None:
        with pytest.raises(DecisionResponseError):
            parse_decision(payload({"name": "a", "probability": 0.5}))

    def test_answer_must_be_an_object(self) -> None:
        with pytest.raises(DecisionResponseError):
            parse_decision(payload("not an object"))  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "probability",
        [None, "0.5", True, False, 1.5, -0.1, math.nan, math.inf, 10**400],
    )
    def test_invalid_probability_is_an_error(self, probability: object) -> None:
        answer = {"type": "predicate", "name": "a", "probability": probability}

        with pytest.raises(DecisionResponseError):
            parse_decision(payload(answer))

    def test_missing_probability_is_an_error(self) -> None:
        with pytest.raises(DecisionResponseError):
            parse_decision(payload({"type": "predicate", "name": "a"}))

    def test_invalid_confidence_is_an_error(self) -> None:
        with pytest.raises(DecisionResponseError):
            parse_decision(payload({**CHOICE, "confidence": 2}))

    def test_string_is_not_accepted_as_a_boolean_choice(self) -> None:
        answer = {**BOOLEAN_CHOICE, "choice": 1}

        with pytest.raises(DecisionResponseError):
            parse_decision(payload(answer))

    def test_model_must_be_present(self) -> None:
        with pytest.raises(DecisionResponseError):
            parse_decision({"answers": [YES_NO]})


class TestBuildingQuestions:
    def test_predicate_question_body(self) -> None:
        question = PredicateQuestion(name="damaged", instructions="Is it damaged?")

        assert question.to_api() == {
            "type": "predicate",
            "name": "damaged",
            "instructions": "Is it damaged?",
        }

    def test_unnamed_question_leaves_name_out(self) -> None:
        body = PredicateQuestion(instructions="Is it damaged?").to_api()

        assert "name" not in body

    def test_choice_question_body_keeps_value_types(self) -> None:
        question = ChoiceQuestion(
            name="urgent",
            instructions="Is this urgent?",
            choices=[ChoiceOption(value=True, description="Yes"), ChoiceOption(value="no", description="No")],
        )

        assert question.to_api() == {
            "type": "choice",
            "name": "urgent",
            "instructions": "Is this urgent?",
            "choices": [
                {"value": True, "description": "Yes"},
                {"value": "no", "description": "No"},
            ],
        }

    def test_score_question_body(self) -> None:
        question = ScoreQuestion(
            name="severity",
            instructions="How severe?",
            levels=[Level(label="Low", description="Minor"), Level(label="High", description="Major")],
        )

        assert question.to_api() == {
            "type": "score",
            "name": "severity",
            "instructions": "How severe?",
            "levels": [
                {"label": "Low", "description": "Minor"},
                {"label": "High", "description": "Major"},
            ],
        }

    @pytest.mark.parametrize("instructions", ["", "   "])
    def test_blank_instructions_are_rejected(self, instructions: str) -> None:
        with pytest.raises(ValueError):
            PredicateQuestion(name="a", instructions=instructions)

    def test_description_is_optional_and_left_out(self) -> None:
        choice = ChoiceQuestion(
            instructions="Pick one.",
            choices=[ChoiceOption(value="a"), ChoiceOption(value="b")],
        )
        score = ScoreQuestion(instructions="Grade it.", levels=[Level(label="Low")])

        assert choice.to_api()["choices"] == [{"value": "a"}, {"value": "b"}]
        assert score.to_api()["levels"] == [{"label": "Low"}]

    @pytest.mark.parametrize("count", [0, 1, 256])
    def test_choice_count_must_be_between_2_and_255(self, count: int) -> None:
        choices = [ChoiceOption(value=f"c{i}") for i in range(count)]

        with pytest.raises(ValueError):
            ChoiceQuestion(name="a", instructions="Pick one.", choices=choices)

    @pytest.mark.parametrize("count", [2, 255])
    def test_choice_count_limits_are_inclusive(self, count: int) -> None:
        choices = [ChoiceOption(value=f"c{i}") for i in range(count)]

        assert len(ChoiceQuestion(instructions="Pick one.", choices=choices).choices) == count

    def test_choices_must_be_unique(self) -> None:
        with pytest.raises(ValueError, match="unique"):
            ChoiceQuestion(
                instructions="Pick one.",
                choices=[ChoiceOption(value="a"), ChoiceOption(value="a")],
            )

    def test_string_and_boolean_with_the_same_text_are_distinct_choices(self) -> None:
        question = ChoiceQuestion(
            instructions="Pick one.",
            choices=[ChoiceOption(value="true"), ChoiceOption(value=True)],
        )

        assert [c.value for c in question.choices] == ["true", True]

    def test_score_question_needs_levels(self) -> None:
        with pytest.raises(ValueError):
            ScoreQuestion(name="a", instructions="Grade it.", levels=[])

    def test_questions_are_frozen(self) -> None:
        question = PredicateQuestion(name="a", instructions="Is it?")

        with pytest.raises(ValueError):
            question.name = "b"  # type: ignore[misc]
