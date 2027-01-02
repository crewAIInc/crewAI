"""Several models under an agent's ``llm``: one is picked for each run."""

from __future__ import annotations

import asyncio
import json
from concurrent.futures import ThreadPoolExecutor
import threading
from typing import Any
from unittest.mock import patch

from pydantic import BaseModel, ValidationError
import pytest

from crewai import LLM, Agent, Crew, Task
from crewai.agent import llm_routing
from crewai.agent.conversation import agent_flow
from crewai.a2a.config import A2AConfig
from crewai.agent.llm_routing import routed
from crewai.flow.persistence import SQLiteFlowPersistence
from crewai.hooks import (
    HookAborted,
    register_before_llm_call_hook,
    unregister_before_llm_call_hook,
)
from crewai.llm_overlay import llm_overlay
from crewai.llms.base_llm import BaseLLM, MissingAPIKeyError
from crewai.project.crew_definition import CrewAgentDefinition
from crewai.tools import BaseTool


class StubLLM(BaseLLM):
    """Answers with its own name; as the decider, picks what ``pick`` says."""

    def __init__(self, model: str, pick: Any = None, tool: str | None = None):
        super().__init__(model=model)
        self.pick = pick
        self.tool = tool
        self.asked: list[Any] = []
        self.streamed: list[bool | None] = []
        self.ran = 0

    def call(self, messages: Any, *_: Any, **kwargs: Any) -> Any:
        self._track_token_usage_internal(
            {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}
        )
        answer: type[BaseModel] | None = kwargs.get("response_model")
        if answer is not None and answer.__name__ == "ModelForThisRun":
            self.asked.append(messages)
            if isinstance(self.pick, Exception):
                raise self.pick
            picked = self.pick(messages) if callable(self.pick) else self.pick
            return answer(model=picked)
        self.ran += 1
        self.streamed.append(self._effective_stream())
        if self.tool and kwargs.get("tools") and self.ran == 1:
            return [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": self.tool, "arguments": "{}"},
                }
            ]
        return f"from {self.model}"

    async def acall(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        return await asyncio.to_thread(self.call, messages, *args, **kwargs)

    def supports_function_calling(self) -> bool:
        return True


def make_agent(llm: Any, **kwargs: Any) -> Agent:
    return Agent(role="Clerk", goal="Help", backstory="Careful.", llm=llm, **kwargs)


def make_task(agent: Agent, description: str = "Say hello", **kwargs: Any) -> Task:
    return Task(
        description=description, expected_output="A greeting", agent=agent, **kwargs
    )


@pytest.fixture
def light() -> StubLLM:
    return StubLLM("light", pick="heavy")


@pytest.fixture
def heavy() -> StubLLM:
    return StubLLM("heavy")


@pytest.fixture(autouse=True)
def keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")


# What llm accepts


def test_a_dictionary_names_each_model_and_when_to_use_it():
    agent = make_agent(
        {"gpt-6-luna": "Quick questions", "anthropic/claude-sonnet-5-6": "Long work"}
    )

    assert agent.llm.model == "gpt-6-luna"
    assert [(c.llm.model, c.use_when) for c in agent.llm_choices] == [
        ("gpt-6-luna", "Quick questions"),
        ("claude-sonnet-5-6", "Long work"),
    ]


def test_a_model_in_a_dictionary_can_have_its_own_settings():
    llm = {
        "gpt-6-luna": {"when": "Quick questions", "reasoning_effort": "low"},
        "openai/gpt-6.1-sol": {"max_tokens": 9},
        "anthropic/claude-sonnet-5-6": "Long work",
    }

    luna, sol, sonnet = make_agent(llm).llm_choices

    assert (luna.llm.reasoning_effort, luna.use_when) == ("low", "Quick questions")
    assert (sol.llm.model, sol.llm.max_tokens, sol.use_when) == ("gpt-6.1-sol", 9, "")
    assert sonnet.use_when == "Long work"
    assert CrewAgentDefinition(llm=llm).model_dump(exclude_none=True)["llm"] == llm
    # The caller's dictionary is read, not changed.
    assert llm["gpt-6-luna"] == {"when": "Quick questions", "reasoning_effort": "low"}


def test_the_decider_reads_the_note_next_to_a_models_settings(light):
    luna = {"when": "Quick questions", "reasoning_effort": "low"}
    agent = make_agent({"gpt-6-luna": luna, "gpt-6-sol": "Hard work"}, router_llm=light)
    light.pick = "gpt-6-sol"

    assert routed(agent, "hi").llm.model == "gpt-6-sol"
    system = light.asked[0][0]["content"]
    assert "- gpt-6-luna: Quick questions" in system
    assert "- gpt-6-sol: Hard work" in system


def test_a_list_takes_names_settings_and_llm_objects(heavy):
    agent = make_agent(["gpt-6-luna", {"model": "gpt-6-luna", "max_tokens": 9}, heavy])

    assert agent.llm.model == "gpt-6-luna"
    assert agent.llm_choices[1].llm.max_tokens == 9
    assert agent.llm_choices[2].llm is heavy


def test_a_model_in_a_list_can_say_when_to_use_it():
    llm = [
        {"model": "gpt-6-luna", "when": "Quick questions", "reasoning_effort": "low"},
        {"model": "anthropic/claude-sonnet-5-6", "when": "Long work"},
        "openai/gpt-6.1-sol",
    ]

    luna, sonnet, sol = make_agent(llm).llm_choices

    assert (luna.llm.model, luna.llm.reasoning_effort, luna.use_when) == (
        "gpt-6-luna",
        "low",
        "Quick questions",
    )
    assert (sonnet.llm.model, sonnet.use_when) == ("claude-sonnet-5-6", "Long work")
    assert (sol.llm.model, sol.use_when) == ("gpt-6.1-sol", "")
    # The note is the choice's, never a setting sent to the model.
    assert "when" not in luna.llm.model_dump()
    assert llm[0]["when"] == "Quick questions"  # the caller's list is read, not changed


def test_the_decider_reads_the_notes_in_a_list(light):
    agent = make_agent(
        [
            {"model": "gpt-6-luna", "when": "Quick questions"},
            {"model": "gpt-6-sol", "when": "Hard work"},
        ],
        router_llm=light,
    )
    light.pick = "gpt-6-sol"

    assert routed(agent, "hi").llm.model == "gpt-6-sol"
    system = light.asked[0][0]["content"]
    assert "- gpt-6-luna: Quick questions" in system
    assert "- gpt-6-sol: Hard work" in system


def test_an_agent_json_list_of_models_with_notes_loads(tmp_path):
    from crewai.project.json_loader import load_agent

    llm = [
        {"model": "gpt-6-luna", "when": "Everyday requests", "reasoning_effort": "low"},
        {"model": "openai/gpt-6.1-sol", "when": "Hard requests"},
    ]
    path = tmp_path / "agent.json"
    path.write_text(
        json.dumps({"role": "Assistant", "goal": "Help", "backstory": "Kind.", "llm": llm})
    )

    agent = load_agent(path, project_root=tmp_path)

    assert agent.llm.model == "gpt-6-luna"
    assert agent.llm.reasoning_effort == "low"
    assert [(c.llm.model, c.use_when) for c in agent.llm_choices] == [
        ("gpt-6-luna", "Everyday requests"),
        ("gpt-6.1-sol", "Hard requests"),
    ]


@pytest.mark.parametrize(
    "llm",
    [
        "gpt-6-luna",
        ["gpt-6-luna"],
        {"model": "gpt-6-luna", "max_tokens": 9},
        {"model": "gpt-6-luna", "when": "Anything", "max_tokens": 9},
    ],
)
def test_one_model_is_not_a_choice(llm):
    agent = make_agent(llm)

    assert agent.llm.model == "gpt-6-luna"
    assert agent.llm_choices is None
    assert routed(agent, "hi") is agent
    assert "when" not in str(agent.llm.model_dump())  # a note is never a setting


@pytest.mark.parametrize(
    ("llm", "message"),
    [
        ({"gpt-6-luna": "Quick", "gtp-6-sol": "Hard"}, "'gtp-6-sol' is not a model"),
        ({"gpt-6-luna": 9}, "must be text"),
        ({"gpt-6-luna": {"when": 9}}, "must be text"),
        ({"gpt-6-luna": {"model": "gpt-6-sol"}}, "already names the model"),
        ([{"model": "gpt-6-luna", "when": 9}, "gpt-6-sol"], "must be text"),
        ([], "empty list"),
    ],
)
def test_a_mistake_in_llm_says_what_is_wrong(llm, message):
    with pytest.raises(ValidationError, match=message):
        make_agent(llm)


def test_a_json_agent_definition_takes_a_choice_of_models():
    notes = {"gpt-6-luna": "Quick questions", "openai/gpt-6.1-sol": "Hard work"}

    definition = CrewAgentDefinition(llm=notes, router_llm="typesafe-ai/jev-latest")

    assert definition.model_dump(exclude_none=True)["llm"] == notes
    assert CrewAgentDefinition(llm=list(notes)).llm == list(notes)
    assert CrewAgentDefinition(llm={"model": "gpt-6-luna"}).llm.model == "gpt-6-luna"
    listed = [
        {"model": "gpt-6-luna", "when": "Quick questions"},
        {"model": "openai/gpt-6.1-sol", "when": "Hard work"},
    ]
    assert CrewAgentDefinition(llm=listed).model_dump(exclude_none=True)["llm"] == listed


# Which model runs


def test_a_kickoff_runs_on_the_picked_model_and_leaves_the_agent_alone(light, heavy):
    agent = make_agent([light, heavy])

    result = agent.kickoff("Compare these two contracts")

    assert result.raw == "from heavy"
    assert agent.llm is light
    assert (light.ran, heavy.ran) == (0, 1)
    assert "Compare these two contracts" in light.asked[0][-1]["content"]


@pytest.mark.asyncio
async def test_kickoff_async_runs_on_the_picked_model(light, heavy):
    result = await make_agent([light, heavy]).kickoff_async("Compare these")

    assert result.raw == "from heavy"


def test_a_router_can_return_a_structured_choice_as_a_dict(
    light: StubLLM, heavy: StubLLM
) -> None:
    router = StubLLM("router")
    agent = make_agent([light, heavy], router_llm=router)

    with patch.object(router, "call", return_value={"model": "heavy"}):
        result = agent.kickoff("Compare these contracts")

    assert result.raw == "from heavy"
    assert (light.ran, heavy.ran) == (0, 1)


@pytest.mark.parametrize(
    ("wait", "model", "expected_wait"),
    [("yes", "heavy", True), ("no", "heavy", False), ("invalid", "light", False)],
)
def test_a_dictionary_choice_validates_the_wait_decision(
    light: StubLLM, heavy: StubLLM, wait: str, model: str, expected_wait: bool
) -> None:
    """Validate both fields when the router also decides whether to wait."""
    router = StubLLM("router")
    agent = make_agent([light, heavy], router_llm=router)

    with patch.object(router, "call", return_value={"model": "heavy", "wait": wait}):
        run = routed(agent, "Review the lease", ask_wait=True)

    assert run.llm.model == model
    assert run._takes_a_while is expected_wait


def test_an_unknown_choice_in_a_dict_falls_back_to_the_first_model(
    light: StubLLM, heavy: StubLLM
) -> None:
    router = StubLLM("router")
    agent = make_agent([light, heavy], router_llm=router)

    with patch.object(router, "call", return_value={"model": "unlisted"}):
        assert routed(agent, "hi").llm is light


def test_the_decider_reads_the_notes():
    decider = StubLLM("decider", pick="gpt-6-luna")
    agent = make_agent(
        {"gpt-6-luna": "Quick questions", "gpt-6.1-sol": "Legal work"},
        router_llm=decider,
    )

    assert routed(agent, "hi").llm.model == "gpt-6-luna"
    instructions = decider.asked[0][0]["content"]
    assert "- gpt-6-luna: Quick questions" in instructions
    assert "- gpt-6.1-sol: Legal work" in instructions


def test_models_with_the_same_name_can_both_be_picked():
    first, second = StubLLM("same", pick="same (2)"), StubLLM("same")

    assert routed(make_agent([first, second]), "hi").llm is second


@pytest.mark.parametrize("pick", [RuntimeError("down"), "not on the list"])
def test_a_failed_choice_runs_the_first_model(pick, heavy, caplog):
    light = StubLLM("light", pick=pick)

    assert make_agent([light, heavy]).kickoff("hi").raw == "from light"
    assert "Could not choose a model" in caplog.text


def test_a_choice_that_takes_too_long_runs_the_first_model(monkeypatch, heavy, caplog):
    monkeypatch.setattr(llm_routing, "_TIMEOUT_SECONDS", 0.05)
    given_up = threading.Event()

    def stall(_: Any) -> str:
        given_up.wait(10)
        return "heavy"

    light = StubLLM("light", pick=stall)
    try:
        assert make_agent([light, heavy]).kickoff("hi").raw == "from light"
    finally:
        given_up.set()
    assert "no answer within 0.05 seconds" in caplog.text


def test_a_missing_key_fails_the_first_run_whichever_model_is_picked(
    monkeypatch, light
):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    light.pick = "light"
    agent = make_agent([light, "anthropic/claude-sonnet-5-6"])

    with pytest.raises(MissingAPIKeyError, match="ANTHROPIC_API_KEY"):
        agent.kickoff("hi")


def test_a_model_set_on_the_agent_later_is_used_for_every_run(light, heavy):
    agent = make_agent([light, heavy])
    agent.llm = StubLLM("mine")

    assert agent.kickoff("hi").raw == "from mine"
    assert light.asked == []


def test_an_overlay_replaces_the_choice(light, heavy):
    with llm_overlay({"Clerk": "gpt-6-luna"}):
        agent = make_agent([light, heavy])

    assert agent.llm.model == "gpt-6-luna"
    assert routed(agent, "hi") is agent


# Crews


@pytest.mark.parametrize("run_async", [False, True])
def test_a_crew_task_runs_on_the_picked_model(light, heavy, run_async):
    agent = make_agent([light, heavy])
    crew = Crew(agents=[agent], tasks=[make_task(agent, "Review the lease")])

    result = asyncio.run(crew.akickoff()) if run_async else crew.kickoff()

    assert result.raw == "from heavy"
    assert agent.llm is light
    assert "Review the lease" in light.asked[0][-1]["content"]
    assert "Review the lease" in str(result.tasks_output[0].messages)


@pytest.mark.parametrize("run_async", [False, True])
@pytest.mark.parametrize("entry", ["task", "kickoff"])
def test_the_picked_model_streams_when_the_agent_does_and_only_then(
    light, heavy, entry, run_async
):
    light.stream = True
    agent = make_agent([light, heavy])

    if entry == "task":
        run = agent.aexecute_task if run_async else agent.execute_task
        answer = run(make_task(agent))
    else:
        answer = (agent.kickoff_async if run_async else agent.kickoff)("hi")
    if run_async:
        asyncio.run(answer)
    make_agent(heavy).kickoff("hi")

    assert heavy.streamed[0] is True
    assert not heavy.streamed[-1], "another agent's use of the model is unchanged"


@pytest.mark.parametrize("run_async", [False, True])
def test_a_guardrail_retry_keeps_the_model(light, heavy, run_async):
    answers: list[str] = []

    def second_time_lucky(output: Any):
        answers.append(output.raw)
        light.pick = "light"
        return len(answers) > 1, output.raw

    agent = make_agent([light, heavy])
    task = make_task(agent, guardrail=second_time_lucky)

    def run() -> None:
        if run_async:
            asyncio.run(task.aexecute_sync())
        else:
            task.execute_sync()

    run()
    assert answers == ["from heavy", "from heavy"]
    assert len(light.asked) == 1

    run()
    assert answers[2] == "from light", "a new execution chooses again"


def test_crew_usage_counts_every_model_and_the_choice(light, heavy):
    agent = make_agent([light, heavy])

    result = Crew(agents=[agent], tasks=[make_task(agent)]).kickoff()

    assert result.token_usage.successful_requests == 2
    assert result.token_usage.total_tokens == 22


def test_kickoff_usage_counts_the_choice_once_and_only_this_call(light, heavy):
    agent = make_agent([light, heavy])
    agent.kickoff("first")

    usage = agent.kickoff("second").usage_metrics

    assert usage["successful_requests"] == 2
    assert usage["total_tokens"] == 22


def test_tasks_sharing_an_agent_can_run_on_different_models_at_once(heavy):
    both_running = threading.Barrier(2, timeout=10)

    class Waits(StubLLM):
        def call(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
            if kwargs.get("response_model") is None:
                both_running.wait()
            return super().call(messages, *args, **kwargs)

    light = Waits("light", pick=lambda m: "heavy" if "hard" in str(m) else "light")
    agent = make_agent([light, Waits("heavy")])

    with ThreadPoolExecutor(2) as pool:
        runs = [
            pool.submit(agent.execute_task, make_task(agent, d))
            for d in ("easy", "hard")
        ]

    assert [run.result() for run in runs] == ["from light", "from heavy"]


def test_an_llm_shared_by_two_agents_is_counted_once(light, heavy):
    agents = [make_agent([light, heavy]), make_agent([light, heavy])]
    crew = Crew(agents=agents, tasks=[make_task(agent) for agent in agents])

    crew.kickoff()

    # Each task: one request to choose, one to answer.
    assert crew.usage_metrics.successful_requests == 4


@pytest.mark.parametrize("run_async", [False, True])
@pytest.mark.parametrize("entry", ["task", "kickoff"])
def test_an_agent_with_a2a_delegates_once_and_still_chooses(
    light, heavy, entry, run_async
):
    agent = make_agent(
        [light, heavy], a2a=A2AConfig(endpoint="http://remote.invalid/card")
    )
    fetch = "crewai.a2a.wrapper._{}fetch_agent_cards_concurrently"
    with (
        patch(fetch.format(""), return_value=({}, {})) as cards,
        patch(fetch.format("a"), return_value=({}, {})) as async_cards,
    ):
        if entry == "task":
            run = agent.aexecute_task if run_async else agent.execute_task
            answer = run(make_task(agent))
        else:
            answer = (agent.kickoff_async if run_async else agent.kickoff)("hi")
        if run_async:
            answer = asyncio.run(answer)

    assert "from heavy" in str(answer)
    assert (len(light.asked), light.ran) == (1, 0)
    assert cards.call_count + async_cards.call_count == 1


def test_a_copied_agent_still_chooses(light, heavy):
    copied = make_agent([light, heavy], router_llm=StubLLM("r", pick="heavy")).copy()

    assert [c.llm.model for c in copied.llm_choices] == ["light", "heavy"]
    assert copied.kickoff("hi").raw == "from heavy"


def test_an_agent_restored_from_json_still_chooses():
    agent = make_agent(
        {"gpt-6-luna": "Quick", "gpt-6.1-sol": "Hard"}, router_llm="typesafe-ai/jev"
    )

    restored = Agent.model_validate(
        agent.model_dump(mode="json"), context={"from_checkpoint": True}
    )

    assert restored.router_llm == "typesafe-ai/jev"
    restored.router_llm = StubLLM("r", pick="gpt-6.1-sol")
    assert routed(restored, "hi").llm.model == "gpt-6.1-sol"
    assert [c.use_when for c in restored.llm_choices] == ["Quick", "Hard"]


# Conversations


class SendIt(BaseTool):
    name: str = "send_it"
    description: str = "Sends it."

    def _run(self) -> str:
        return "sent"


def test_each_chat_turn_chooses_and_an_approved_one_keeps_its_model(tmp_path):
    light = StubLLM("light", pick="heavy")
    heavy = StubLLM("heavy", tool="send_it")
    agent = make_agent(
        [light, heavy],
        tools=[SendIt()],
        conversational=True,
        tools_requiring_approval=["send_it"],
    )
    db = SQLiteFlowPersistence(str(tmp_path / "flows.db"))
    flow = agent_flow(lambda: agent, approvals=True)(persistence=db)
    flow.handle_turn("Send it", session_id="s1")
    assert (len(light.asked), heavy.ran) == (1, 1)

    light.pick = "light"
    resumed = type(flow).from_pending("s1", db)
    resumed.resume("approve")

    assert (len(light.asked), light.ran, heavy.ran) == (1, 0, 2)


def test_a_continued_run_finds_its_model_by_name(light, heavy, caplog):
    reordered = make_agent([heavy, light])

    assert routed(reordered, "hi", keep="light").llm is light
    assert not caplog.text
    assert routed(reordered, "hi", keep="retired").llm is heavy
    assert "no longer lists retired" in caplog.text
    assert light.asked == []


# Decision models


@pytest.fixture
def before_call():
    """Registers hooks for one test."""
    hooks: list[Any] = []

    def register(hook: Any) -> None:
        register_before_llm_call_hook(hook)
        hooks.append(hook)

    yield register
    for hook in hooks:
        unregister_before_llm_call_hook(hook)


def redact(context: Any) -> None:
    for message in context.messages:
        message["content"] = message["content"].replace("lease", "[redacted]")


class FakeOpenAI:
    def __init__(self, choice: str):
        self.answer: dict[str, Any] = {"name": "model", "choice": choice}
        self.body: dict[str, Any] = {}

    def post(self, path: str, *, body: dict[str, Any], **_: Any) -> dict[str, Any]:
        assert path == "/decisions"
        self.body = body
        return {
            "answers": [self.answer],
            "usage": {"input_tokens": 40, "output_tokens": 0, "total_tokens": 40},
        }


def test_luna_decides_through_openais_decisions_api(monkeypatch):
    client = FakeOpenAI("gpt-6.1-sol")
    agent = make_agent({"gpt-6-luna": "Quick", "gpt-6.1-sol": "Hard"})
    agent.llm._client = client

    run = routed(agent, "Review the lease")

    assert run.llm.model == "gpt-6.1-sol"
    assert "Review the lease" in client.body["input"]
    assert client.body["questions"][0]["choices"] == [
        {"value": "gpt-6-luna", "description": "Quick"},
        {"value": "gpt-6.1-sol", "description": "Hard"},
    ]
    assert run._routing_usage.total_tokens == 40


def test_a_hook_changes_what_luna_is_sent(before_call):
    before_call(redact)
    client = FakeOpenAI("gpt-6.1-sol")
    agent = make_agent(["gpt-6-luna", "gpt-6.1-sol"])
    agent.llm._client = client

    assert routed(agent, "Review the lease").llm.model == "gpt-6.1-sol"
    assert "Review the [redacted]" in client.body["input"]
    assert "lease" not in str(client.body)


def test_a_hook_that_refuses_the_call_stops_the_run(before_call):
    def refuse(_: Any) -> None:
        raise HookAborted("not allowed")

    before_call(refuse)
    client = FakeOpenAI("gpt-6.1-sol")
    agent = make_agent(["gpt-6-luna", "gpt-6.1-sol"])
    agent.llm._client = client

    with pytest.raises(HookAborted):
        routed(agent, "Review the lease")
    assert client.body == {}, "nothing was sent"


def test_luna_on_another_server_is_asked_as_a_regular_model():
    luna = LLM(model="gpt-6-luna", base_url="https://gateway.example/v1")

    assert llm_routing._uses_decisions_api(LLM(model="gpt-6-luna"))
    assert not llm_routing._uses_decisions_api(luna)


def test_luna_declining_to_pick_runs_the_first_model(caplog):
    client = FakeOpenAI("")
    client.answer = {"name": "model", "type": "refusal"}
    agent = make_agent(["gpt-6-luna", "gpt-6.1-sol"])
    agent.llm._client = client

    run = routed(agent, "Review the lease")

    assert run.llm.model == "gpt-6-luna"
    assert "gpt-6-luna declined to answer" in caplog.text
    assert run._routing_usage.total_tokens == 40


@pytest.mark.parametrize(
    ("wait", "takes_a_while", "warned"),
    [
        ({"name": "wait", "type": "choice", "choice": "yes"}, True, False),
        ({"name": "wait", "type": "refusal"}, False, True),
        (None, False, True),
    ],
)
def test_each_answer_is_read_by_its_name_and_the_pick_stands_alone(
    monkeypatch, caplog, wait, takes_a_while, warned
):
    pick = {"name": "model", "type": "choice", "choice": "gpt-6.1-sol"}
    client = FakeOpenAI("")
    # Out of the order they were asked in.
    answers = [wait, pick] if wait else [pick]
    monkeypatch.setattr(client, "post", lambda *_, **__: {"answers": answers})
    agent = make_agent({"gpt-6-luna": "Quick", "gpt-6.1-sol": "Hard"})
    agent.llm._client = client
    monkeypatch.setitem(llm_routing._served_by_decisions, "gpt-6-luna", True)

    run = routed(agent, "Review the lease", ask_wait=True)

    assert (run.llm.model, run._takes_a_while) == ("gpt-6.1-sol", takes_a_while)
    assert ("gpt-6-luna declined to answer: wait" in caplog.text) is warned


class Refused(Exception):
    def __init__(self, status_code: int):
        self.status_code = status_code


@pytest.fixture
def new_model(monkeypatch):
    """An OpenAI model crewAI knows nothing about yet, and what it is sent."""
    monkeypatch.setattr(llm_routing, "_served_by_decisions", {})
    llm = LLM(model="gpt-7-nova")
    sent: list[str] = []

    def respond(error: Exception | None) -> None:
        class Client(FakeOpenAI):
            def post(self, path: str, *, body: dict[str, Any], **_: Any) -> Any:
                sent.append(body["input"])
                if error:
                    raise error
                return super().post(path, body=body)

        llm._client = Client("heavy")

    return llm, sent, respond


def test_a_new_openai_model_uses_the_decisions_api_once_it_is_served(
    new_model, light, heavy
):
    llm, sent, respond = new_model
    respond(None)
    agent = make_agent([light, heavy], router_llm=llm)

    assert [routed(agent, "Review the lease").llm for _ in range(2)] == [heavy, heavy]
    assert sent[0] == "Hello", "the check holds nothing of the user's"
    assert len(sent) == 3, "one check, then one request a run"


@pytest.mark.parametrize("status, checks", [(404, 1), (403, 1), (500, 2)])
def test_a_model_without_the_decisions_api_picks_with_a_regular_call(
    monkeypatch, new_model, light, heavy, status, checks
):
    llm, sent, respond = new_model
    respond(Refused(status))
    asked: list[Any] = []

    def ask_llm(decider: Any, *_: Any) -> dict[str, str]:
        asked.append(decider)
        return {"model": "heavy"}

    monkeypatch.setattr(llm_routing, "_ask_llm", ask_llm)
    agent = make_agent([light, heavy], router_llm=llm)

    assert [routed(agent, "Review the lease").llm for _ in range(2)] == [heavy, heavy]
    assert len(asked) == 2
    assert sent == ["Hello"] * checks, "only a refusal is remembered"


def test_jev_without_its_key_fails_the_run(monkeypatch, light, heavy):
    pytest.importorskip("typesafe_sdk")
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)

    with pytest.raises(Exception, match="TYPESAFE_API_KEY"):
        make_agent([light, heavy], router_llm="typesafe-ai/jev-latest").kickoff("hi")


@pytest.mark.parametrize(
    ("router_llm", "version"),
    [("typesafe-ai/jev", None), ("typesafe-ai/jev-latest", "jev-latest")],
)
def test_jev_decides_through_its_own_client(
    monkeypatch, before_call, light, heavy, router_llm, version
):
    typesafe_sdk = pytest.importorskip("typesafe_sdk")
    seen: dict[str, Any] = {}

    class Answers:
        choices = {"model": type("Choice", (), {"choice": "heavy"})}

    class Client:
        def __enter__(self) -> Client:
            return self

        def __exit__(self, *_: Any) -> None:
            pass

        def system_one(
            self, state: Any, questions: Any, *, model: Any, **_: Any
        ) -> Answers:
            seen.update(state=state, question=questions["model"], model=model)
            return Answers()

    monkeypatch.setattr(typesafe_sdk, "TypeSafeClient", Client)
    before_call(redact)
    agent = make_agent([light, heavy], router_llm=router_llm)

    assert routed(agent, "Review the lease").llm is heavy
    assert seen["model"] == version
    assert set(seen["question"].criteria) == {"light", "heavy"}
    assert "Review the [redacted]" in seen["state"]


@pytest.mark.parametrize(
    ("wait", "takes_a_while"), [("yes", True), ("no", False), (None, False)]
)
def test_jev_is_asked_about_the_wait_and_its_pick_stands_alone(
    monkeypatch, light, heavy, wait, takes_a_while
):
    typesafe_sdk = pytest.importorskip("typesafe_sdk")
    asked: list[Any] = []

    class Answers:
        choices = {
            name: type("Choice", (), {"choice": choice})
            for name, choice in (("wait", wait), ("model", "heavy"))
            if choice
        }

    class Client:
        def __enter__(self) -> Client:
            return self

        def __exit__(self, *_: Any) -> None:
            pass

        def system_one(self, state: Any, questions: Any, **_: Any) -> Answers:
            asked.append({name: set(q.criteria) for name, q in questions.items()})
            return Answers()

    monkeypatch.setattr(typesafe_sdk, "TypeSafeClient", Client)
    agent = make_agent([light, heavy], router_llm="typesafe-ai/jev")

    run = routed(agent, "Review the lease", ask_wait=True)

    assert asked == [{"model": {"light", "heavy"}, "wait": {"yes", "no"}}]
    assert run.llm is heavy
    assert run._takes_a_while is takes_a_while
