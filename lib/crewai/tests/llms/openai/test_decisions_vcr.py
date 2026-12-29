"""Tests for ``api="decisions"`` against recorded OpenAI Decisions responses.

The cassettes hold real ``POST /v1/decisions`` responses from ``gpt-6-luna``.
Assertions describe what an answer must look like (type, range, ordering),
not exact numbers, so re-recording a cassette does not break them.
"""

import pytest

from crewai import LLM
from crewai.llms.providers.openai.completion import OpenAICompletion
from crewai.llms.providers.openai.decisions import (
    ChoiceAnswer,
    ChoiceOption,
    ChoiceQuestion,
    Decision,
    Level,
    PredicateAnswer,
    PredicateQuestion,
    ScoreAnswer,
    ScoreQuestion,
)


MODEL = "gpt-6-luna"

DAMAGED = PredicateQuestion(
    name="damaged", instructions="Does the customer report a damaged item?"
)
DEPARTMENT = ChoiceQuestion(
    name="department",
    instructions="Which department should handle this?",
    choices=[
        ChoiceOption(value="billing", description="Payments and refunds."),
        ChoiceOption(value="shipping", description="Delivery and tracking."),
        ChoiceOption(value="technical", description="Problems using the product."),
    ],
)
URGENT = ChoiceQuestion(
    name="urgent",
    instructions="Does the customer need action urgently?",
    choices=[
        ChoiceOption(value=True, description="Urgent."),
        ChoiceOption(value=False, description="Not urgent."),
    ],
)
SEVERITY = ScoreQuestion(
    name="severity",
    instructions="How severe is this issue?",
    levels=[
        Level(label="Cosmetic", description="No lost functionality."),
        Level(label="Workaround", description="Another way works."),
        Level(label="Blocked", description="A task fails with no workaround."),
    ],
)


def decisions_llm(text: str, *questions: object) -> OpenAICompletion:
    llm = LLM(
        model=MODEL,
        provider="openai",
        api="decisions",
        decision_input=text,
        questions=list(questions),
        # Cassettes are stored decoded, and the repo's recording filter only
        # decodes gzip. Without this the SDK accepts brotli, and the recorded
        # body cannot be read back.
        default_headers={"Accept-Encoding": "identity"},
    )
    assert isinstance(llm, OpenAICompletion)
    return llm


def probabilities_sum_to_one(probabilities: list[float]) -> bool:
    """The API rounds each probability to 2 decimals, so allow a little slack."""
    return abs(sum(probabilities) - 1.0) <= 0.05


@pytest.mark.vcr()
class TestPredicate:
    def test_a_damage_report_is_very_likely_damaged(self) -> None:
        decision = decisions_llm(
            "The package arrived with a broken screen.", DAMAGED
        ).call("ignored")

        answer = decision.answer("damaged")
        assert isinstance(answer, PredicateAnswer)
        assert answer.probability > 0.8

    def test_a_happy_customer_is_very_unlikely_damaged(self) -> None:
        decision = decisions_llm(
            "Thanks, everything arrived perfectly!", DAMAGED
        ).call("ignored")

        answer = decision.answer("damaged")
        assert isinstance(answer, PredicateAnswer)
        assert answer.probability < 0.2

    def test_an_unnamed_question_gets_an_answer_with_no_name(self) -> None:
        question = PredicateQuestion(instructions="Is the customer upset?")

        decision = decisions_llm("This is the third time it broke!", question).call(
            "ignored"
        )

        assert len(decision.answers) == 1
        answer = decision.answers[0]
        assert isinstance(answer, PredicateAnswer)
        assert answer.name is None
        assert 0.0 <= answer.probability <= 1.0


@pytest.mark.vcr()
class TestChoice:
    def test_selects_the_option_with_the_highest_probability(self) -> None:
        decision = decisions_llm("I was charged twice for my order.", DEPARTMENT).call(
            "ignored"
        )

        answer = decision.answer("department")
        assert isinstance(answer, ChoiceAnswer)
        assert answer.choice == "billing"
        top = max(answer.probabilities, key=lambda option: option.probability)
        assert top.value == answer.choice
        assert 0.0 <= answer.confidence <= 1.0

    def test_gives_a_probability_for_every_option(self) -> None:
        decision = decisions_llm("I was charged twice for my order.", DEPARTMENT).call(
            "ignored"
        )

        answer = decision.answer("department")
        assert isinstance(answer, ChoiceAnswer)
        assert {o.value for o in answer.probabilities} == {
            "billing",
            "shipping",
            "technical",
        }
        assert probabilities_sum_to_one([o.probability for o in answer.probabilities])

    def test_boolean_choices_stay_booleans(self) -> None:
        decision = decisions_llm(
            "My order is a week late and I need it tomorrow.", URGENT
        ).call("ignored")

        answer = decision.answer("urgent")
        assert isinstance(answer, ChoiceAnswer)
        assert isinstance(answer.choice, bool)
        assert all(isinstance(o.value, bool) for o in answer.probabilities)
        assert {o.value for o in answer.probabilities} == {True, False}


@pytest.mark.vcr()
class TestScore:
    def test_rates_the_input_against_the_levels(self) -> None:
        decision = decisions_llm(
            "Export fails in Safari but works in Chrome.", SEVERITY
        ).call("ignored")

        answer = decision.answer("severity")
        assert isinstance(answer, ScoreAnswer)
        assert [(p.value, p.label) for p in answer.probabilities] == [
            (0, "Cosmetic"),
            (1, "Workaround"),
            (2, "Blocked"),
        ]
        assert 0.0 <= answer.score <= 2.0
        assert 0.0 <= answer.confidence <= 1.0
        assert probabilities_sum_to_one([p.probability for p in answer.probabilities])

    def test_the_score_is_the_probability_weighted_average_of_the_levels(self) -> None:
        decision = decisions_llm(
            "Export fails in Safari but works in Chrome.", SEVERITY
        ).call("ignored")

        answer = decision.answer("severity")
        assert isinstance(answer, ScoreAnswer)
        weighted = sum(p.value * p.probability for p in answer.probabilities)
        assert answer.score == pytest.approx(weighted, abs=0.05)


@pytest.mark.vcr()
class TestSeveralQuestions:
    def test_answers_come_back_in_question_order(self) -> None:
        decision = decisions_llm(
            "I was charged twice and the screen arrived broken.",
            SEVERITY,
            DAMAGED,
            DEPARTMENT,
        ).call("ignored")

        assert isinstance(decision, Decision)
        assert [a.name for a in decision.answers] == [
            "severity",
            "damaged",
            "department",
        ]
        assert [type(a) for a in decision.answers] == [
            ScoreAnswer,
            PredicateAnswer,
            ChoiceAnswer,
        ]


@pytest.mark.vcr()
class TestUsage:
    def test_tracks_input_tokens_and_no_output_tokens(self) -> None:
        llm = decisions_llm("The package arrived with a broken screen.", DAMAGED)

        decision = llm.call("ignored")

        usage = llm.get_token_usage_summary()
        assert usage.prompt_tokens > 0
        assert usage.completion_tokens == 0
        assert usage.successful_requests == 1
        assert decision.usage is not None
        assert decision.usage.input_tokens == usage.prompt_tokens


@pytest.mark.vcr()
class TestAsync:
    @pytest.mark.asyncio
    async def test_acall_returns_a_typed_decision(self) -> None:
        llm = decisions_llm(
            "I was charged twice for my order.", DAMAGED, DEPARTMENT
        )

        decision = await llm.acall("ignored")

        assert isinstance(decision, Decision)
        assert decision.model.startswith(MODEL)
        damaged = decision.answer("damaged")
        assert isinstance(damaged, PredicateAnswer)
        assert 0.0 <= damaged.probability <= 1.0
        department = decision.answer("department")
        assert isinstance(department, ChoiceAnswer)
        assert department.choice == "billing"
