import gc
from typing import Any, ClassVar, cast
from unittest.mock import Mock, create_autospec, patch
import weakref

import pytest
from crewai.agent import Agent
from crewai.agents.agent_builder.base_agent import BaseAgent
from crewai.crew import Crew
from crewai.llm import LLM
from crewai.llms.base_llm import BaseLLM
from crewai.project import (
    CrewBase,
    after_kickoff,
    agent,
    before_kickoff,
    crew,
    llm,
    task,
)
from crewai.task import Task
from crewai.tools import tool


class SimpleCrew:
    @agent
    def simple_agent(self):
        return Agent(
            role="Simple Agent", goal="Simple Goal", backstory="Simple Backstory"
        )

    @task
    def simple_task(self):
        return Task(description="Simple Description", expected_output="Simple Output")

    @task
    def custom_named_task(self):
        return Task(
            description="Simple Description",
            expected_output="Simple Output",
            name="Custom",
        )


@CrewBase
class InternalCrew:
    agents_config = "config/agents.yaml"
    tasks_config = "config/tasks.yaml"

    agents: list[BaseAgent]
    tasks: list[Task]

    @llm
    def local_llm(self):
        return LLM(
            model="openai/model_name",
            api_key="None",
            base_url="http://xxx.xxx.xxx.xxx:8000/v1",
        )

    @agent
    def researcher(self):
        return Agent(config=self.agents_config["researcher"])  # type: ignore[index]

    @agent
    def reporting_analyst(self):
        return Agent(config=self.agents_config["reporting_analyst"])  # type: ignore[index]

    @task
    def research_task(self):
        return Task(config=self.tasks_config["research_task"])  # type: ignore[index]

    @task
    def reporting_task(self):
        return Task(config=self.tasks_config["reporting_task"])  # type: ignore[index]

    @before_kickoff
    def modify_inputs(self, inputs):
        if inputs:
            inputs["topic"] = "Bicycles"
        return inputs

    @after_kickoff
    def modify_outputs(self, outputs):
        outputs.raw = outputs.raw + " post processed"
        return outputs

    @crew
    def crew(self):
        return Crew(agents=self.agents, tasks=self.tasks, verbose=True)


@CrewBase
class InternalCrewWithMCP(InternalCrew):
    mcp_server_params: ClassVar[dict[str, Any]] = {"host": "localhost", "port": 8000}
    mcp_connect_timeout = 120

    @agent
    def reporting_analyst(self):
        return Agent(
            config=self.agents_config["reporting_analyst"], tools=self.get_mcp_tools()
        )  # type: ignore[index]

    @agent
    def researcher(self):
        return Agent(
            config=self.agents_config["researcher"],
            tools=self.get_mcp_tools("simple_tool"),
        )  # type: ignore[index]


def test_agent_memoization():
    crew = SimpleCrew()
    first_call_result = crew.simple_agent()
    second_call_result = crew.simple_agent()

    assert first_call_result is second_call_result, (
        "Agent memoization is not working as expected"
    )


def test_task_memoization():
    crew = SimpleCrew()
    first_call_result = crew.simple_task()
    second_call_result = crew.simple_task()

    assert first_call_result is second_call_result, (
        "Task memoization is not working as expected"
    )


@CrewBase
class _SameRoleCrew:
    # No YAML config: the default config/ paths would resolve to the
    # test fixtures for InternalCrew, whose tasks reference other agents.
    agents_config = None  # type: ignore[assignment]
    tasks_config = None  # type: ignore[assignment]

    @agent
    def writer_a(self):
        return Agent(role="Writer", goal="write short", backstory="a")

    @agent
    def writer_b(self):
        return Agent(role="Writer", goal="write long", backstory="b")

    @task
    def short_task(self):
        return Task(
            description="short", expected_output="o", agent=self.writer_a()
        )

    @task
    def long_task(self):
        return Task(description="long", expected_output="o", agent=self.writer_b())

    @crew
    def crew(self):
        return Crew(agents=self.agents, tasks=self.tasks)


def test_crew_keeps_distinct_agents_sharing_a_role():
    """Two agents with the same role string must both reach crew.agents.

    Regression: the @crew wrapper deduplicated agents by role, silently
    dropping the second distinct agent even though its task used it.
    """
    crew_instance = _SameRoleCrew().crew()

    assert [a.goal for a in crew_instance.agents] == ["write short", "write long"]
    # The same instance reached via task and @agent method is listed once.
    assert len({id(a) for a in crew_instance.agents}) == 2


def test_crew_memoization():
    crew = InternalCrew()
    first_call_result = crew.crew()
    second_call_result = crew.crew()

    assert first_call_result is second_call_result, (
        "Crew references should point to the same object"
    )


class _FirstRoleCrew:
    @agent
    def researcher(self):
        return Agent(role="first role", goal="goal", backstory="backstory")


class _SecondRoleCrew:
    @agent
    def researcher(self):
        return Agent(role="second role", goal="goal", backstory="backstory")

    @agent
    async def async_researcher(self):
        return Agent(role="second async role", goal="goal", backstory="backstory")


class _FirstAsyncRoleCrew:
    @agent
    async def async_researcher(self):
        return Agent(role="first async role", goal="goal", backstory="backstory")


def test_memoized_agent_is_not_returned_to_a_later_instance():
    # A freed instance's id is usually handed to the next one; the loop makes
    # that reuse near-certain rather than relying on a single allocation.
    for _ in range(20):
        first = _FirstRoleCrew()
        first.researcher()
        del first
        gc.collect()

        assert _SecondRoleCrew().researcher().role == "second role"


def test_memoized_async_agent_is_not_returned_to_a_later_instance():
    for _ in range(20):
        first = _FirstAsyncRoleCrew()
        first.async_researcher()
        del first
        gc.collect()

        assert _SecondRoleCrew().async_researcher().role == "second async role"


def test_memoization_is_per_instance():
    first, second = SimpleCrew(), SimpleCrew()

    assert first.simple_agent() is not second.simple_agent()
    assert first.simple_task() is not second.simple_task()


def test_crew_instance_is_freed_after_building_its_crew():
    instance = InternalCrew()
    instance.crew()
    instance_ref = weakref.ref(instance)

    del instance
    gc.collect()

    assert instance_ref() is None


def test_task_name():
    simple_task = SimpleCrew().simple_task()
    assert simple_task.name == "simple_task", (
        "Task name is not inferred from function name as expected"
    )

    custom_named_task = SimpleCrew().custom_named_task()
    assert custom_named_task.name == "Custom", (
        "Custom task name is not being set as expected"
    )


def test_agent_function_calling_llm():
    crew = InternalCrew()
    llm = crew.local_llm()
    obj_llm_agent = crew.researcher()
    assert obj_llm_agent.function_calling_llm is llm, (
        "agent's function_calling_llm is incorrect"
    )

    str_llm_agent = crew.reporting_analyst()
    assert str_llm_agent.function_calling_llm.model == "online_llm", (
        "agent's function_calling_llm is incorrect"
    )


def test_agent_llm_given_as_a_mapping_in_yaml(tmp_path):
    agents_yaml = tmp_path / "agents.yaml"
    agents_yaml.write_text(
        "researcher:\n"
        "  role: Researcher\n"
        "  goal: Find facts\n"
        "  backstory: Careful\n"
        "  llm:\n"
        "    model: openai/gpt-4o-mini\n"
        "    temperature: 0.2\n"
        "  function_calling_llm:\n"
        "    model: openai/gpt-4o-mini\n"
        "    temperature: 0.1\n",
        encoding="utf-8",
    )
    tasks_yaml = tmp_path / "tasks.yaml"
    tasks_yaml.write_text("", encoding="utf-8")

    @CrewBase
    class MappingLLMCrew:
        agents_config = str(agents_yaml)
        tasks_config = str(tasks_yaml)

        @agent
        def researcher(self):
            return Agent(config=self.agents_config["researcher"])  # type: ignore[index]

    researcher = MappingLLMCrew().researcher()

    assert isinstance(researcher.llm, BaseLLM)
    assert researcher.llm.temperature == 0.2
    assert isinstance(researcher.function_calling_llm, BaseLLM)
    assert researcher.function_calling_llm.temperature == 0.1


def test_task_guardrail():
    crew = InternalCrew()
    research_task = crew.research_task()
    assert research_task.guardrail == "ensure each bullet contains its source"

    reporting_task = crew.reporting_task()
    assert reporting_task.guardrail is None


@pytest.mark.vcr()
def test_before_kickoff_modification():
    crew = InternalCrew()
    inputs = {"topic": "LLMs"}
    result = crew.crew().kickoff(inputs=inputs)
    assert "bicycles" in result.raw, "Before kickoff function did not modify inputs"


@pytest.mark.vcr()
def test_after_kickoff_modification():
    crew = InternalCrew()
    # Assuming the crew execution returns a dict
    result = crew.crew().kickoff({"topic": "LLMs"})

    assert "post processed" in result.raw, (
        "After kickoff function did not modify outputs"
    )


@pytest.mark.vcr()
def test_before_kickoff_with_none_input():
    crew = InternalCrew()
    crew.crew().kickoff(None)


@pytest.mark.vcr()
def test_multiple_before_after_kickoff():
    @CrewBase
    class MultipleHooksCrew:
        agents: list[BaseAgent]
        tasks: list[Task]

        agents_config = "config/agents.yaml"
        tasks_config = "config/tasks.yaml"

        @agent
        def researcher(self):
            return Agent(config=self.agents_config["researcher"])  # type: ignore[index]

        @agent
        def reporting_analyst(self):
            return Agent(config=self.agents_config["reporting_analyst"])  # type: ignore[index]

        @task
        def research_task(self):
            return Task(config=self.tasks_config["research_task"])  # type: ignore[index]

        @task
        def reporting_task(self):
            return Task(config=self.tasks_config["reporting_task"])  # type: ignore[index]

        @before_kickoff
        def first_before(self, inputs):
            inputs["topic"] = "Bicycles"
            return inputs

        @before_kickoff
        def second_before(self, inputs):
            inputs["topic"] = "plants"
            return inputs

        @after_kickoff
        def first_after(self, outputs):
            outputs.raw = outputs.raw + " processed first"
            return outputs

        @after_kickoff
        def second_after(self, outputs):
            outputs.raw = outputs.raw + " processed second"
            return outputs

        @crew
        def crew(self):
            return Crew(agents=self.agents, tasks=self.tasks, verbose=True)

    crew = MultipleHooksCrew()
    result = crew.crew().kickoff({"topic": "LLMs"})

    assert "plants" in result.raw, "First before_kickoff not executed"
    assert "processed first" in result.raw, "First after_kickoff not executed"
    assert "processed second" in result.raw, "Second after_kickoff not executed"


def test_crew_name():
    crew = InternalCrew()
    assert crew._crew_name == "InternalCrew"


def test_crew_decorator_propagates_class_name_to_instance():
    """@crew-decorated factory method should set Crew.name to the decorated class name."""
    sample_agent = Agent(role="r", goal="g", backstory="b")
    sample_task = Task(description="d", expected_output="o", agent=sample_agent)

    @CrewBase
    class ImplicitNameCrewFactory:
        agents_config = None
        tasks_config = None
        agents: list[BaseAgent] = [sample_agent]
        tasks: list[Task] = [sample_task]

        @crew
        def crew(self):
            return Crew(
                agents=[sample_agent],
                tasks=[sample_task],
            )

    factory_cls = cast(type[Any], ImplicitNameCrewFactory)
    crew_instance: Crew = cast(Any, factory_cls()).crew()
    assert crew_instance.name == "ImplicitNameCrewFactory"


def test_crew_decorator_preserves_explicit_name():
    """Explicit Crew(name=...) inside @crew should win over the @CrewBase class name."""
    sample_agent = Agent(role="r", goal="g", backstory="b")
    sample_task = Task(description="d", expected_output="o", agent=sample_agent)

    @CrewBase
    class NamedCrewFactory:
        agents_config = None
        tasks_config = None
        agents: list[BaseAgent] = [sample_agent]
        tasks: list[Task] = [sample_task]

        @crew
        def crew(self):
            return Crew(
                name="My Explicit Name",
                agents=[sample_agent],
                tasks=[sample_task],
            )

    factory_cls = cast(type[Any], NamedCrewFactory)
    crew_instance: Crew = cast(Any, factory_cls()).crew()
    assert crew_instance.name == "My Explicit Name"


@tool
def simple_tool():
    """Return 'Hi!'"""
    return "Hi!"


@tool
def another_simple_tool():
    """Return 'Hi!'"""
    return "Hi!"


class TestAsyncDecoratorSupport:
    """Tests for async method support in @agent, @task decorators."""

    def test_async_agent_memoization(self):
        """Async agent methods should be properly memoized."""

        class AsyncAgentCrew:
            call_count = 0

            @agent
            async def async_agent(self):
                AsyncAgentCrew.call_count += 1
                return Agent(
                    role="Async Agent", goal="Async Goal", backstory="Async Backstory"
                )

        crew = AsyncAgentCrew()
        first_call = crew.async_agent()
        second_call = crew.async_agent()

        assert first_call is second_call, "Async agent memoization failed"
        assert AsyncAgentCrew.call_count == 1, "Async agent called more than once"

    def test_async_task_memoization(self):
        """Async task methods should be properly memoized."""

        class AsyncTaskCrew:
            call_count = 0

            @task
            async def async_task(self):
                AsyncTaskCrew.call_count += 1
                return Task(
                    description="Async Description", expected_output="Async Output"
                )

        crew = AsyncTaskCrew()
        first_call = crew.async_task()
        second_call = crew.async_task()

        assert first_call is second_call, "Async task memoization failed"
        assert AsyncTaskCrew.call_count == 1, "Async task called more than once"

    def test_async_task_name_inference(self):
        """Async task should have name inferred from method name."""

        class AsyncTaskNameCrew:
            @task
            async def my_async_task(self):
                return Task(
                    description="Async Description", expected_output="Async Output"
                )

        crew = AsyncTaskNameCrew()
        task_instance = crew.my_async_task()

        assert task_instance.name == "my_async_task", (
            "Async task name not inferred correctly"
        )

    def test_async_agent_returns_agent_not_coroutine(self):
        """Async agent decorator should return Agent, not coroutine."""

        class AsyncAgentTypeCrew:
            @agent
            async def typed_async_agent(self):
                return Agent(
                    role="Typed Agent", goal="Typed Goal", backstory="Typed Backstory"
                )

        crew = AsyncAgentTypeCrew()
        result = crew.typed_async_agent()

        assert isinstance(result, Agent), (
            f"Expected Agent, got {type(result).__name__}"
        )

    def test_async_task_returns_task_not_coroutine(self):
        """Async task decorator should return Task, not coroutine."""

        class AsyncTaskTypeCrew:
            @task
            async def typed_async_task(self):
                return Task(
                    description="Typed Description", expected_output="Typed Output"
                )

        crew = AsyncTaskTypeCrew()
        result = crew.typed_async_task()

        assert isinstance(result, Task), f"Expected Task, got {type(result).__name__}"


def test_internal_crew_with_mcp():
    from crewai_tools.adapters.tool_collection import ToolCollection

    mock_adapter = Mock()
    mock_adapter.tools = ToolCollection([simple_tool, another_simple_tool])

    class _StubLLM(BaseLLM):
        def call(self, *a: Any, **kw: Any) -> str:
            return ""

    mock_llm = create_autospec(_StubLLM(model="stub"), instance=True)

    with (
        patch("crewai_tools.MCPServerAdapter", return_value=mock_adapter) as adapter_mock,
        patch("crewai.llm.LLM.__new__", return_value=mock_llm),
    ):
        crew = InternalCrewWithMCP()
        assert crew.reporting_analyst().tools == [simple_tool, another_simple_tool]
        assert crew.researcher().tools == [simple_tool]

    adapter_mock.assert_called_once_with(
        {"host": "localhost", "port": 8000}, connect_timeout=120
    )


def test_agents_yaml_from_repository_loads_repository_agent(tmp_path):
    agents_yaml = tmp_path / "agents.yaml"
    agents_yaml.write_text(
        "researcher:\n  from_repository: test_agent\n  goal: Yaml Goal\n"
    )

    @CrewBase
    class RepositoryCrew:
        agents_config = str(agents_yaml)
        tasks_config = None

        @agent
        def researcher(self):
            return Agent(config=self.agents_config["researcher"])  # type: ignore[index]

    response = Mock(status_code=200)
    response.json.return_value = {
        "role": "repo role",
        "goal": "repo goal",
        "backstory": "repo backstory",
    }
    with (
        patch("crewai.auth.token.get_auth_token", return_value="test_token"),
        patch("crewai.plus_api.PlusAPI.get_agent", return_value=response) as get_agent,
    ):
        researcher = cast(Any, RepositoryCrew)().researcher()

    get_agent.assert_called_once_with("test_agent")
    assert researcher.from_repository == "test_agent"
    assert researcher.role == "repo role"
    assert researcher.goal == "Yaml Goal"
    assert researcher.backstory == "repo backstory"
