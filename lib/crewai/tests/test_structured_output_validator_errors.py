"""Structured output keeps the raw answer when a model validator raises a non-ValidationError."""

from __future__ import annotations

import asyncio

import pytest
from pydantic import BaseModel, model_validator

from crewai import Agent, Crew, Task
from crewai.agents.agent_executor import _fit_response_model
from crewai.hooks.dispatch import HookAborted
from crewai.llms.base_llm import BaseLLM

RAW = '{"what": "Which region?"}'


class OfflineLLM(BaseLLM):
    def call(self, *args, **kwargs):
        return RAW


class Question(BaseModel):
    question: str

    @model_validator(mode="before")
    @classmethod
    def require_question(cls, data):
        return {**data, "question": data["question"].strip()}


class Aborting(BaseModel):
    question: str

    @model_validator(mode="before")
    @classmethod
    def abort(cls, data):
        raise HookAborted("policy denied", source="test-policy")


def _crew(model: type[BaseModel], *, json_output: bool = False) -> Crew:
    agent = Agent(role="r", goal="g", backstory="b", llm=OfflineLLM(model="offline"))
    kwargs = {"output_json": model} if json_output else {"output_pydantic": model}
    task = Task(description="d", expected_output="e", agent=agent, **kwargs)
    return Crew(agents=[agent], tasks=[task], verbose=False)


@pytest.mark.parametrize("json_output", [False, True])
@pytest.mark.parametrize("async_path", [False, True])
def test_crew_finishes_when_validator_raises_key_error(
    json_output: bool, async_path: bool
) -> None:
    crew = _crew(Question, json_output=json_output)

    out = asyncio.run(crew.kickoff_async()) if async_path else crew.kickoff()

    assert out.raw == RAW
    assert out.pydantic is None
    assert out.json_dict is None


def test_hook_abort_from_validator_still_propagates() -> None:
    crew = _crew(Aborting)

    with pytest.raises(HookAborted, match="policy denied"):
        crew.kickoff()


def test_fit_response_model_returns_none_when_validator_raises_key_error() -> None:
    assert _fit_response_model(Question, RAW) is None


def test_fit_response_model_lets_hook_abort_through() -> None:
    with pytest.raises(HookAborted, match="policy denied"):
        _fit_response_model(Aborting, RAW)
