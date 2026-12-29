"""Tests for ``OpenAICompletion.call`` with ``api="decisions"``.

The SDK client is replaced by a fake, so no request leaves the process. The
response payloads were captured from live ``POST /v1/decisions`` calls.
"""

from typing import Any

import pytest
from pydantic import BaseModel

from crewai.events.types.llm_events import LLMCallType
from crewai.llms.providers.openai.completion import OpenAICompletion
from crewai.llms.providers.openai.decisions import (
    ChoiceAnswer,
    ChoiceOption,
    ChoiceQuestion,
    Decision,
    DecisionResponseError,
    PredicateAnswer,
    PredicateQuestion,
    Refusal,
)


INPUT = "The package arrived with a broken screen."

PAYLOAD: dict[str, Any] = {
    "model": "gpt-6-luna",
    "answers": [
        {"type": "predicate", "name": "damaged", "probability": 1.0},
        {
            "type": "choice",
            "name": "department",
            "choice": "billing",
            "probabilities": [
                {"value": "billing", "probability": 0.94},
                {"value": "shipping", "probability": 0.06},
            ],
            "confidence": 0.91,
        },
    ],
    "usage": {
        "input_tokens": 172,
        "input_tokens_details": {"cached_tokens": 100, "cache_write_tokens": 5},
        "output_tokens": 0,
        "output_tokens_details": {"reasoning_tokens": 0},
        "total_tokens": 172,
    },
}

QUESTIONS = [
    PredicateQuestion(name="damaged", instructions="Is the item damaged?"),
    ChoiceQuestion(
        name="department",
        instructions="Who should handle this?",
        choices=[ChoiceOption(value="billing"), ChoiceOption(value="shipping")],
    ),
]


class FakeClient:
    """Stands in for ``OpenAI``. It only has ``post``, so any other use fails."""

    def __init__(self, payload: object = PAYLOAD) -> None:
        self.payload = payload
        self.requests: list[tuple[str, dict[str, Any]]] = []

    def post(self, path: str, *, body: dict[str, Any], cast_to: object) -> object:
        self.requests.append((path, body))
        return self.payload


class FakeAsyncClient:
    """Stands in for ``AsyncOpenAI``. It only has an async ``post``."""

    def __init__(self, payload: object = PAYLOAD) -> None:
        self.payload = payload
        self.requests: list[tuple[str, dict[str, Any]]] = []

    async def post(
        self, path: str, *, body: dict[str, Any], cast_to: object
    ) -> object:
        self.requests.append((path, body))
        return self.payload


@pytest.fixture(autouse=True)
def _openai_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")


def make_llm(client: FakeClient | None = None) -> tuple[OpenAICompletion, FakeClient]:
    client = client or FakeClient()
    llm = OpenAICompletion(
        model="gpt-6-luna",
        api="decisions",
        questions=QUESTIONS,
        decision_input=INPUT,
    )
    llm._client = client
    return llm, client


class TestCall:
    def test_posts_the_input_and_the_questions(self) -> None:
        llm, client = make_llm()

        llm.call("ignored")

        assert client.requests == [
            (
                "/decisions",
                {
                    "model": "gpt-6-luna",
                    "input": INPUT,
                    "questions": [
                        {
                            "type": "predicate",
                            "name": "damaged",
                            "instructions": "Is the item damaged?",
                        },
                        {
                            "type": "choice",
                            "name": "department",
                            "instructions": "Who should handle this?",
                            "choices": [{"value": "billing"}, {"value": "shipping"}],
                        },
                    ],
                },
            )
        ]

    def test_returns_a_typed_decision(self) -> None:
        llm, _ = make_llm()

        decision = llm.call("ignored")

        assert isinstance(decision, Decision)
        damaged = decision.answer("damaged")
        assert isinstance(damaged, PredicateAnswer)
        assert damaged.probability == 1.0
        department = decision.answer("department")
        assert isinstance(department, ChoiceAnswer)
        assert department.choice == "billing"

    def test_a_refusal_is_returned_not_raised(self) -> None:
        payload = {
            **PAYLOAD,
            "answers": [
                {"type": "refusal", "name": "damaged"},
                PAYLOAD["answers"][1],
            ],
        }
        llm, _ = make_llm(FakeClient(payload))

        decision = llm.call("ignored")

        assert isinstance(decision.answer("damaged"), Refusal)
        assert isinstance(decision.answer("department"), ChoiceAnswer)

    @pytest.mark.parametrize(
        "messages",
        [
            "something else entirely",
            "",
            [{"role": "system", "content": "You are helpful."}],
            [{"role": "user", "content": [{"type": "text", "text": "parts"}]}],
        ],
    )
    def test_the_calls_messages_are_ignored(self, messages: Any) -> None:
        llm, client = make_llm()

        llm.call(messages)

        assert client.requests[0][1]["input"] == INPUT

    def test_tools_and_response_model_are_ignored(self) -> None:
        llm, client = make_llm()

        llm.call("ignored", tools=[{"name": "t"}], response_model=BaseModel)  # type: ignore[list-item]

        assert client.requests[0][1]["input"] == INPUT

    def test_each_call_is_independent(self) -> None:
        llm, client = make_llm()

        llm.call("one")
        llm.call("two")

        assert len(client.requests) == 2
        assert client.requests[0] == client.requests[1]

    def test_tracks_token_usage(self) -> None:
        llm, _ = make_llm()

        llm.call("ignored")

        usage = llm.get_token_usage_summary()
        assert usage.prompt_tokens == 172
        assert usage.completion_tokens == 0
        assert usage.cached_prompt_tokens == 100
        assert usage.cache_creation_tokens == 5
        assert usage.successful_requests == 1

    def test_emits_the_completed_event_with_the_decision(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[dict[str, Any]] = []
        monkeypatch.setattr(
            OpenAICompletion,
            "_emit_call_completed_event",
            lambda self, **kwargs: events.append(kwargs),
        )
        llm, _ = make_llm()

        decision = llm.call("ignored")

        assert len(events) == 1
        assert events[0]["response"] is decision
        assert events[0]["call_type"] == LLMCallType.LLM_CALL
        assert events[0]["messages"] == INPUT
        assert events[0]["usage"]["prompt_tokens"] == 172


class TestFailures:
    def test_an_unknown_answer_type_is_an_error(self) -> None:
        payload = {**PAYLOAD, "answers": [{"type": "ranking", "name": "r"}]}
        llm, _ = make_llm(FakeClient(payload))

        with pytest.raises(DecisionResponseError, match="unknown type"):
            llm.call("ignored")

    def test_a_failed_call_emits_the_failed_event_and_tracks_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        failures: list[dict[str, Any]] = []
        monkeypatch.setattr(
            OpenAICompletion,
            "_emit_call_failed_event",
            lambda self, **kwargs: failures.append(kwargs),
        )
        llm, _ = make_llm(FakeClient({"answers": "not a list", "model": "gpt-6-luna"}))

        with pytest.raises(DecisionResponseError):
            llm.call("ignored")

        assert len(failures) == 1
        assert llm.get_token_usage_summary().successful_requests == 0


def make_async_llm(
    client: FakeAsyncClient | None = None,
) -> tuple[OpenAICompletion, FakeAsyncClient]:
    client = client or FakeAsyncClient()
    llm = OpenAICompletion(
        model="gpt-6-luna",
        api="decisions",
        questions=QUESTIONS,
        decision_input=INPUT,
    )
    llm._async_client = client
    return llm, client


class TestAsyncCall:
    @pytest.mark.asyncio
    async def test_posts_the_same_request_as_the_sync_call(self) -> None:
        sync_llm, sync_client = make_llm()
        llm, client = make_async_llm()

        sync_llm.call("ignored")
        await llm.acall("ignored")

        assert client.requests == sync_client.requests
        assert client.requests[0][0] == "/decisions"
        assert client.requests[0][1]["input"] == INPUT

    @pytest.mark.asyncio
    async def test_returns_a_typed_decision(self) -> None:
        llm, _ = make_async_llm()

        decision = await llm.acall("ignored")

        assert isinstance(decision, Decision)
        damaged = decision.answer("damaged")
        assert isinstance(damaged, PredicateAnswer)
        assert damaged.probability == 1.0
        department = decision.answer("department")
        assert isinstance(department, ChoiceAnswer)
        assert department.choice == "billing"

    @pytest.mark.asyncio
    async def test_the_calls_arguments_are_ignored(self) -> None:
        llm, client = make_async_llm()

        await llm.acall(
            [{"role": "system", "content": "ignored"}],  # type: ignore[list-item]
            tools=[{"name": "t"}],  # type: ignore[list-item]
            response_model=BaseModel,
        )

        assert client.requests[0][1]["input"] == INPUT

    @pytest.mark.asyncio
    async def test_tracks_token_usage(self) -> None:
        llm, _ = make_async_llm()

        await llm.acall("ignored")

        usage = llm.get_token_usage_summary()
        assert usage.prompt_tokens == 172
        assert usage.cached_prompt_tokens == 100
        assert usage.cache_creation_tokens == 5
        assert usage.successful_requests == 1

    @pytest.mark.asyncio
    async def test_emits_the_completed_event_with_the_decision(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        events: list[dict[str, Any]] = []
        monkeypatch.setattr(
            OpenAICompletion,
            "_emit_call_completed_event",
            lambda self, **kwargs: events.append(kwargs),
        )
        llm, _ = make_async_llm()

        decision = await llm.acall("ignored")

        assert len(events) == 1
        assert events[0]["response"] is decision
        assert events[0]["call_type"] == LLMCallType.LLM_CALL

    @pytest.mark.asyncio
    async def test_a_failed_call_emits_the_failed_event_and_tracks_nothing(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        failures: list[dict[str, Any]] = []
        monkeypatch.setattr(
            OpenAICompletion,
            "_emit_call_failed_event",
            lambda self, **kwargs: failures.append(kwargs),
        )
        llm, _ = make_async_llm(
            FakeAsyncClient({"answers": "not a list", "model": "gpt-6-luna"})
        )

        with pytest.raises(DecisionResponseError):
            await llm.acall("ignored")

        assert len(failures) == 1
        assert llm.get_token_usage_summary().successful_requests == 0
