"""Provider credentials must not leak from an LLM's repr or serialized form."""

import pytest

from crewai import LLM

SECRET = "sk-test-secret-value"


@pytest.fixture
def llm() -> LLM:
    return LLM(model="gpt-4o-mini", api_key=SECRET)


def test_api_key_hidden_from_repr_and_str(llm: LLM) -> None:
    assert SECRET not in repr(llm)
    assert SECRET not in str(llm)


def test_api_key_hidden_from_serialization(llm: LLM) -> None:
    assert SECRET not in str(llm.model_dump())
    assert SECRET not in llm.model_dump_json()
    assert "api_key" not in llm.model_dump()


def test_api_key_still_usable(llm: LLM) -> None:
    assert llm.api_key == SECRET
    assert llm.model_copy().api_key == SECRET


def test_bedrock_credentials_hidden_and_usable() -> None:
    from crewai.llms.providers.bedrock.completion import BedrockCompletion

    llm = BedrockCompletion(
        model="anthropic.claude-3-5-sonnet-20241022-v2:0",
        aws_access_key_id="AKIA-test-id",
        aws_secret_access_key="aws-test-secret",
        aws_session_token="aws-test-token",
        region_name="us-east-1",
    )
    exposed = repr(llm) + str(llm.model_dump()) + llm.model_dump_json()
    for value in ("AKIA-test-id", "aws-test-secret", "aws-test-token"):
        assert value not in exposed
    assert llm.aws_secret_access_key == "aws-test-secret"


def _crew_with_keyed_llms():  # type: ignore[no-untyped-def]
    from crewai import Agent, Crew, Task

    def keyed() -> LLM:
        return LLM(model="gpt-4o-mini", api_key=SECRET)

    agent = Agent(
        role="r",
        goal="g",
        backstory="b",
        llm=keyed(),
        function_calling_llm=keyed(),
    )
    task = Task(description="d", expected_output="e", agent=agent)
    crew = Crew(
        agents=[agent],
        tasks=[task],
        manager_llm=keyed(),
        planning_llm=keyed(),
        chat_llm=keyed(),
    )
    return agent, task, crew


@pytest.mark.parametrize("mode", ["python", "json"])
def test_agent_task_and_crew_dumps_hide_api_key(mode: str) -> None:
    agent, task, crew = _crew_with_keyed_llms()
    for entity in (agent, task, crew):
        assert SECRET not in str(entity.model_dump(mode=mode))
        assert SECRET not in repr(entity)


def test_crew_and_agent_llm_fields_keep_working_key() -> None:
    agent, _, crew = _crew_with_keyed_llms()
    assert agent.llm.api_key == SECRET
    assert crew.manager_llm.api_key == SECRET
    assert crew.planning_llm.api_key == SECRET
    assert crew.chat_llm.api_key == SECRET
