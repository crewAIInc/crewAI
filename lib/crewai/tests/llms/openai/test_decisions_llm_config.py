"""Tests for the ``api="decisions"`` settings of ``OpenAICompletion``.

These cover only how the LLM is configured. Making the call is tested apart.
"""

import asyncio

import pytest
from pydantic import ValidationError

from crewai import LLM
from crewai.llms.providers.openai.completion import OpenAICompletion
from crewai.llms.providers.openai.decisions import (
    ChoiceOption,
    ChoiceQuestion,
    Level,
    PredicateQuestion,
    ScoreQuestion,
)


QUESTION = PredicateQuestion(name="damaged", instructions="Is the item damaged?")
INPUT = "The package arrived with a broken screen."


@pytest.fixture(autouse=True)
def _openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")


def decisions_llm(**overrides: object) -> OpenAICompletion:
    settings: dict[str, object] = {
        "model": "gpt-6-luna",
        "api": "decisions",
        "questions": [QUESTION],
        "decision_input": INPUT,
    }
    settings.update(overrides)
    return OpenAICompletion(**settings)  # type: ignore[arg-type]


class TestCreatingADecisionsLLM:
    def test_keeps_the_questions_in_order_and_the_input(self) -> None:
        questions = [
            QUESTION,
            ChoiceQuestion(
                name="department",
                instructions="Who handles this?",
                choices=[ChoiceOption(value="billing"), ChoiceOption(value="shipping")],
            ),
            ScoreQuestion(
                name="severity",
                instructions="How severe?",
                levels=[Level(label="Low"), Level(label="High")],
            ),
        ]

        llm = decisions_llm(questions=questions)

        assert llm.api == "decisions"
        assert llm.questions == questions
        assert llm.decision_input == INPUT

    def test_builds_typed_questions_from_plain_dicts(self) -> None:
        llm = decisions_llm(
            questions=[
                {"type": "predicate", "instructions": "Is it damaged?"},
                {
                    "type": "choice",
                    "instructions": "Pick one.",
                    "choices": [{"value": "a"}, {"value": "b"}],
                },
                {
                    "type": "score",
                    "instructions": "How severe?",
                    "levels": [{"label": "Low"}, {"label": "High"}],
                },
            ]
        )

        assert llm.questions is not None
        assert [type(q) for q in llm.questions] == [
            PredicateQuestion,
            ChoiceQuestion,
            ScoreQuestion,
        ]

    def test_works_through_the_llm_factory(self) -> None:
        llm = LLM(
            model="gpt-6-luna",
            provider="openai",
            api="decisions",
            questions=[QUESTION],
            decision_input=INPUT,
        )

        assert isinstance(llm, OpenAICompletion)
        assert llm.api == "decisions"

    @pytest.mark.parametrize("count", [1, 200])
    def test_accepts_from_1_to_200_questions(self, count: int) -> None:
        llm = decisions_llm(questions=[QUESTION] * count)

        assert len(llm.questions or []) == count


class TestRejectingBadSettings:
    def test_questions_are_required(self) -> None:
        with pytest.raises(ValidationError, match="requires a non-empty questions"):
            OpenAICompletion(model="gpt-6-luna", api="decisions", decision_input=INPUT)

    def test_empty_questions_are_rejected(self) -> None:
        with pytest.raises(ValidationError, match="requires a non-empty questions"):
            decisions_llm(questions=[])

    def test_more_than_200_questions_are_rejected(self) -> None:
        with pytest.raises(ValidationError, match="at most 200 questions, got 201"):
            decisions_llm(questions=[QUESTION] * 201)

    def test_unknown_question_type_is_rejected(self) -> None:
        with pytest.raises(ValidationError):
            decisions_llm(questions=[{"type": "ranking", "instructions": "Rank."}])

    def test_decision_input_is_required(self) -> None:
        with pytest.raises(ValidationError, match="requires a decision_input"):
            OpenAICompletion(model="gpt-6-luna", api="decisions", questions=[QUESTION])

    @pytest.mark.parametrize("text", ["", "   \n"])
    def test_blank_decision_input_is_rejected(self, text: str) -> None:
        with pytest.raises(ValidationError, match="requires a decision_input"):
            decisions_llm(decision_input=text)

    def test_streaming_is_rejected(self) -> None:
        with pytest.raises(ValidationError, match="does not support stream"):
            decisions_llm(stream=True)

    @pytest.mark.parametrize("api", ["completions", "responses"])
    @pytest.mark.parametrize(
        "setting",
        [{"questions": [QUESTION]}, {"decision_input": INPUT}],
        ids=["questions", "decision_input"],
    )
    def test_decisions_settings_are_rejected_with_other_apis(
        self, api: str, setting: dict[str, object]
    ) -> None:
        with pytest.raises(ValidationError, match='only be used with api="decisions"'):
            OpenAICompletion(model="gpt-4o", api=api, **setting)  # type: ignore[arg-type]


class TestOtherApisAreUnchanged:
    def test_completions_is_still_the_default(self) -> None:
        llm = OpenAICompletion(model="gpt-4o")

        assert llm.api == "completions"
        assert llm.questions is None
        assert llm.decision_input is None

    def test_responses_still_needs_no_decisions_settings(self) -> None:
        llm = OpenAICompletion(model="gpt-4o", api="responses")

        assert llm.questions is None
        assert llm.decision_input is None


class TestAsyncCallIsNotImplementedYet:
    """Stops a decisions LLM from silently making a chat completions call."""

    def test_acall_raises(self) -> None:
        with pytest.raises(NotImplementedError):
            asyncio.run(decisions_llm().acall("ignored"))
