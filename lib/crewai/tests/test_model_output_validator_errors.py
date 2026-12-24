from crewai import Agent, Crew, Task
from crewai.agents.agent_executor import _fit_response_model
from crewai.hooks.dispatch import HookAborted
from crewai.llms.base_llm import BaseLLM
from pydantic import BaseModel, model_validator
import pytest


class OfflineLLM(BaseLLM):
    def call(self, *args, **kwargs) -> str:
        return '{"what": "Which region?"}'

    async def acall(self, *args, **kwargs) -> str:
        return '{"what": "Which region?"}'


class Question(BaseModel):
    question: str

    @model_validator(mode="before")
    @classmethod
    def strip_question(cls, data):
        return {**data, "question": data["question"].strip()}


class AbortingModel(BaseModel):
    value: str

    @model_validator(mode="before")
    @classmethod
    def abort(cls, data):
        raise HookAborted(reason="denied by hook")


def _crew(output_pydantic=None, output_json=None) -> Crew:
    agent = Agent(role="r", goal="g", backstory="b", llm=OfflineLLM(model="offline"))
    task = Task(
        description="d",
        expected_output="e",
        agent=agent,
        output_pydantic=output_pydantic,
        output_json=output_json,
    )
    return Crew(agents=[agent], tasks=[task])


@pytest.mark.parametrize("json_output", [False, True])
def test_kickoff_keeps_raw_when_output_validator_raises(json_output: bool) -> None:
    crew = _crew(
        output_pydantic=None if json_output else Question,
        output_json=Question if json_output else None,
    )
    output = crew.kickoff()

    assert output.pydantic is None
    assert output.json_dict is None
    assert output.raw == '{"what": "Which region?"}'


@pytest.mark.asyncio
@pytest.mark.parametrize("json_output", [False, True])
async def test_akickoff_keeps_raw_when_output_validator_raises(
    json_output: bool,
) -> None:
    crew = _crew(
        output_pydantic=None if json_output else Question,
        output_json=Question if json_output else None,
    )
    output = await crew.akickoff()

    assert output.pydantic is None
    assert output.json_dict is None
    assert output.raw == '{"what": "Which region?"}'


@pytest.mark.parametrize("exc_type", [KeyError, TypeError, AttributeError])
def test_fit_response_model_returns_none_on_validator_error(
    exc_type: type[Exception],
) -> None:
    class FailingModel(BaseModel):
        value: str

        @model_validator(mode="before")
        @classmethod
        def fail(cls, data):
            raise exc_type("bad validator")

    assert _fit_response_model(FailingModel, '{"value": "x"}') is None


def test_fit_response_model_propagates_hook_aborted() -> None:
    with pytest.raises(HookAborted):
        _fit_response_model(AbortingModel, '{"value": "x"}')


def test_unpack_model_output_propagates_hook_aborted() -> None:
    with pytest.raises(HookAborted):
        Task._unpack_model_output('{"value": "x"}', AbortingModel, is_json_output=False)
