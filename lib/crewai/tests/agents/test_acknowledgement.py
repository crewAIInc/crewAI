"""One short line at the start of a streamed chat turn that will take a while."""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import subprocess
import sys
import threading
from typing import Any

import pytest

from crewai import LLM, Agent
from crewai.agent.acknowledgement import _own_copy, acknowledging
from crewai.agent.conversation import agent_flow
from crewai.events.types.llm_events import LLMStreamChunkEvent
from crewai.flow.persistence import SQLiteFlowPersistence
from crewai.hooks.llm_hooks import (
    register_after_llm_call_hook,
    unregister_after_llm_call_hook,
)
from crewai.llms.base_llm import BaseLLM, llm_call_context
from crewai.tools import BaseTool

LINE = "Let me look into the lease."


class ChatLLM(BaseLLM):
    """Decides, writes the line, or answers, and lets a test hold either of the last two."""

    def __init__(self, model: str, wait: str = "yes", tool: str | None = None):
        super().__init__(model=model)
        self.wait = wait
        self.tool = tool
        self.line: Any = LINE
        self.questions: list[set[str]] = []
        self.asked_for_line: list[Any] = []
        self.runs: list[Any] = []
        self.before_answer: Any = lambda: None
        self.before_line: Any = lambda: None

    def call(self, messages: Any, *_: Any, **kwargs: Any) -> Any:
        with llm_call_context():
            self._track_token_usage_internal(
                {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}
            )
            shape = kwargs.get("response_model")
            if shape is not None and "model" in shape.model_fields:
                self.questions.append(set(shape.model_fields))
                picks = {"model": "heavy", "wait": self.wait}
                return shape(**{k: picks[k] for k in shape.model_fields})
            if shape is not None:
                self.asked_for_line.append(messages)
                self.before_line()
                if isinstance(self.line, Exception):
                    raise self.line
                if self._effective_stream():
                    self._emit_stream_chunk_event('{"line": "', from_agent=None)
                if "wait" not in shape.model_fields:
                    return shape(line=self.line)
                # A model may write a line even when it says none is needed.
                return shape(wait=self.wait, line=self.line)
            self.runs.append(messages)
            self.before_answer()
            if self.tool and len(self.runs) == 1:
                call = {"name": self.tool, "arguments": "{}"}
                return [{"id": "call_1", "type": "function", "function": call}]
            answer = f"from {self.model}"
            if self._effective_stream():
                self._emit_stream_chunk_event(
                    answer, from_agent=kwargs.get("from_agent")
                )
            return answer

    async def acall(self, messages: Any, *args: Any, **kwargs: Any) -> Any:
        return await asyncio.to_thread(self.call, messages, *args, **kwargs)

    def supports_function_calling(self) -> bool:
        return True


def make_agent(llm: Any, **kwargs: Any) -> Agent:
    return Agent(
        role="Clerk",
        goal="Help",
        backstory="Careful.",
        llm=llm,
        conversational=True,
        **kwargs,
    )


@pytest.fixture
def heard(monkeypatch):
    """The text each turn's reader is sent, in order; ``wait_for`` waits for some."""
    texts: list[str] = []
    changed = threading.Condition()
    original = BaseLLM._emit_stream_chunk_event

    def record(self: BaseLLM, chunk: str, *args: Any, **kwargs: Any) -> None:
        original(self, chunk, *args, **kwargs)
        with changed:
            texts.append(chunk)
            changed.notify_all()

    monkeypatch.setattr(BaseLLM, "_emit_stream_chunk_event", record)

    def wait_for(text: str) -> None:
        with changed:
            assert changed.wait_for(lambda: any(text in t for t in texts), 10)

    return texts, wait_for


def talk(flow: Any, message: str = "Review the lease", **kwargs: Any) -> tuple[str, Any]:
    with flow.stream_turn(message, session_id="s1", **kwargs) as turn:
        text = "".join(
            event.event.chunk
            if isinstance(getattr(event, "event", None), LLMStreamChunkEvent)
            else event.content or ""
            for event in turn
            if event.type == "llm_stream_chunk"
        )
        return text, turn.result


def join_side_call() -> None:
    for thread in threading.enumerate():
        if thread.name == "crewai-acknowledgement":
            thread.join(10)


def written(light: ChatLLM, heavy: ChatLLM) -> int:
    return len(light.asked_for_line) + len(heavy.asked_for_line)


@pytest.fixture
def models(heard) -> tuple[ChatLLM, ChatLLM]:
    light, heavy = ChatLLM("light"), ChatLLM("heavy")
    # The answer waits for the line, as a run that takes a while does.
    heavy.before_answer = lambda: heard[1](LINE)
    return light, heavy


def test_the_line_comes_before_the_answer_from_the_model_that_runs(models):
    light, heavy = models

    text, result = talk(agent_flow(lambda: make_agent([light, heavy]))())

    assert text == f"{LINE}\n\nfrom heavy"
    assert result.raw == "from heavy"
    assert light.questions == [{"model", "wait"}], "one request decides both"
    assert (len(light.asked_for_line), len(heavy.asked_for_line)) == (0, 1)
    assert "Review the lease" in str(heavy.asked_for_line[0])
    # The decision, the line and the answer.
    assert result.usage_metrics["successful_requests"] == 3


def test_the_run_and_later_turns_never_see_the_line(models):
    light, heavy = models
    flow = agent_flow(lambda: make_agent([light, heavy]))()

    talk(flow)
    talk(flow, "And the annex?")

    assert len(heavy.runs) == 2
    assert LINE not in str(heavy.runs)
    assert LINE not in str(flow.conversation_messages)


def test_a_quick_request_gets_only_its_answer(models):
    light, heavy = models
    light.wait, heavy.before_answer = "no", lambda: None

    text, _ = talk(agent_flow(lambda: make_agent([light, heavy]))())

    assert text == "from heavy"
    assert written(light, heavy) == 0


def test_a_line_written_after_the_answer_began_is_left_out(models, heard):
    light, heavy = models
    texts, wait_for = heard
    started = threading.Event()
    heavy.before_answer = lambda: started.wait(10)
    done = threading.Event()

    def late() -> None:
        started.set()
        wait_for("from heavy")
        done.set()

    heavy.before_line = late

    text, _ = talk(agent_flow(lambda: make_agent([light, heavy]))())

    assert done.wait(10)
    join_side_call()
    assert text == "from heavy"
    assert texts == ["from heavy"]


def test_a_line_that_fails_changes_nothing_for_the_turn(models, caplog):
    light, heavy = models
    failed = threading.Event()
    heavy.before_line = failed.set
    heavy.line = RuntimeError("provider is down")
    heavy.before_answer = lambda: failed.wait(10)

    text, result = talk(agent_flow(lambda: make_agent([light, heavy]))())

    assert (text, result.raw) == ("from heavy", "from heavy")
    join_side_call()
    assert "Could not acknowledge the message: provider is down" in caplog.text


@pytest.mark.parametrize(
    ("hook", "shown"),
    [
        (lambda c: c.response.replace("lease", "[redacted]"), "Let me look into the [redacted].\n\n"),
        (lambda c: "" if c.response == LINE else None, ""),
    ],
)
def test_a_hook_that_checks_what_is_said_checks_the_line(models, hook, shown):
    light, heavy = models
    said = threading.Event()

    def after(context: Any) -> str | None:
        if context.response == LINE:
            assert context.agent.role == "Clerk"
            said.set()
        return hook(context)

    def answer() -> None:
        assert said.wait(10)
        join_side_call()

    heavy.before_answer = answer
    register_after_llm_call_hook(after)
    try:
        text, _ = talk(agent_flow(lambda: make_agent([light, heavy]))())
    finally:
        unregister_after_llm_call_hook(after)

    assert text == f"{shown}from heavy"


def test_a_line_that_runs_on_is_left_out(models, caplog):
    light, heavy = models
    heavy.line = "I'll check your email. " * 20
    heavy.before_answer = join_side_call

    text, _ = talk(agent_flow(lambda: make_agent([light, heavy]))())

    assert text == "from heavy"
    assert "Could not acknowledge the message: the line has" in caplog.text


@pytest.mark.parametrize("how", ["handle_turn", "kickoff", "stream off"])
def test_nothing_is_said_to_a_reader_who_does_not_follow_live(models, how):
    light, heavy = models
    heavy.before_answer = lambda: None
    agent = make_agent([light, heavy])

    if how == "handle_turn":
        agent_flow(lambda: agent)().handle_turn("Review the lease", session_id="s1")
        assert light.questions == [{"model"}]
    elif how == "kickoff":
        agent.kickoff("Review the lease")
        assert light.questions == [{"model"}]
    else:
        talk(agent_flow(lambda: agent)(), stream=False)

    assert len(heavy.runs) == 1
    assert written(light, heavy) == 0


class SendIt(BaseTool):
    name: str = "send_it"
    description: str = "Sends it."

    def _run(self) -> str:
        return "sent"


def test_a_turn_that_goes_on_after_an_approval_is_not_acknowledged_again(
    tmp_path, heard
):
    light, heavy = ChatLLM("light"), ChatLLM("heavy", tool="send_it")
    heavy.before_answer = lambda: heard[1](LINE)
    agent = make_agent(
        [light, heavy], tools=[SendIt()], tools_requiring_approval=["send_it"]
    )
    db = SQLiteFlowPersistence(str(tmp_path / "flows.db"))
    flow = agent_flow(lambda: agent, approvals=True)(persistence=db)
    talk(flow, "Send it")
    assert written(light, heavy) == 1

    type(flow).from_pending("s1", db).resume("approve")

    assert len(heavy.runs) == 2
    assert written(light, heavy) == 1


def test_turns_at_the_same_time_each_get_their_own_line(heard):
    """One conversation's answer does not silence another's line."""
    texts, wait_for = heard
    quick, slow = ChatLLM("heavy", wait="no"), ChatLLM("heavy")
    slow.before_line = lambda: wait_for("from heavy")
    slow.before_answer = lambda: wait_for(LINE)
    flows = [
        agent_flow(lambda llm=llm: make_agent([ChatLLM("light", wait=llm.wait), llm]))()
        for llm in (slow, quick)
    ]

    with ThreadPoolExecutor(2) as pool:
        first, second = pool.map(lambda flow: talk(flow)[0], flows)

    assert first == f"{LINE}\n\nfrom heavy"
    assert second == "from heavy"


@pytest.mark.parametrize("streams", [True, False])
def test_the_terminal_chat_prints_the_line_and_the_answer(
    models, monkeypatch, capsys, streams
):
    light, heavy = models
    if not streams:
        original = BaseLLM._emit_stream_chunk_event
        monkeypatch.setattr(
            BaseLLM,
            "_emit_stream_chunk_event",
            lambda self, chunk, *args, **kwargs: (
                original(self, chunk, *args, **kwargs) if LINE in chunk else None
            ),
        )
    said = iter(["Review the lease", "exit"])

    make_agent([light, heavy]).chat(session_id="s1", input_fn=lambda _: next(said))

    assert f"Assistant: {LINE}\n\nfrom heavy\n" in capsys.readouterr().out


# An agent with one model


@pytest.mark.parametrize("wait", ["yes", "no"])
def test_one_model_decides_and_writes_the_line_in_one_request(heard, wait):
    llm = ChatLLM("only", wait=wait)
    llm.before_answer = (lambda: heard[1](LINE)) if wait == "yes" else join_side_call

    text, result = talk(agent_flow(lambda: make_agent(llm))())

    assert text == (f"{LINE}\n\nfrom only" if wait == "yes" else "from only")
    assert "Review the lease" in str(llm.asked_for_line)
    assert (llm.questions, len(llm.asked_for_line)) == ([], 1)
    # The one that decides and writes, and the answer.
    assert result.usage_metrics["successful_requests"] == 2


def test_one_model_that_says_yes_without_a_line_shows_nothing(heard):
    llm = ChatLLM("only")
    llm.line, llm.before_answer = " ", join_side_call

    text, _ = talk(agent_flow(lambda: make_agent(llm))())

    assert (text, len(llm.asked_for_line)) == ("from only", 1)


@pytest.mark.parametrize("how", ["handle_turn", "kickoff", "stream off"])
def test_one_model_is_not_asked_when_nobody_follows_live(heard, how):
    llm = ChatLLM("only")
    agent = make_agent(llm)

    if how == "handle_turn":
        agent_flow(lambda: agent)().handle_turn("Review the lease", session_id="s1")
    elif how == "kickoff":
        agent.kickoff("Review the lease")
    else:
        talk(agent_flow(lambda: agent)(), stream=False)
    join_side_call()

    assert (len(llm.runs), llm.asked_for_line) == (1, [])


def test_a_model_without_structured_answers_is_not_asked(heard, monkeypatch):
    llm = ChatLLM("only")
    monkeypatch.setattr(ChatLLM, "supports_function_calling", lambda _: False)

    text, _ = talk(agent_flow(lambda: make_agent(llm))())
    join_side_call()

    assert (text, llm.asked_for_line) == ("from only", [])


def test_a_turn_with_another_providers_model_does_not_load_the_openai_sdk():
    program = """
import sys, threading
from crewai import Agent
from crewai.llms.base_llm import BaseLLM

class Other(BaseLLM):
    def call(self, *args, **kwargs):
        return "done"

    def supports_function_calling(self):
        return True

agent = Agent(role="A", goal="G", backstory="B", llm=Other(model="other"), conversational=True)
before = "openai" in sys.modules
with agent.as_flow().stream_turn("hi") as turn:
    list(turn)
for thread in threading.enumerate():
    if thread.name == "crewai-acknowledgement":
        thread.join(20)
print(before, "openai" in sys.modules)
"""
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-c", program], capture_output=True, text=True, timeout=60
    )

    assert done.stdout.splitlines()[-1:] == ["False False"], done.stderr


def test_the_line_does_not_join_the_runs_response_chain(monkeypatch, heard):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    llm = LLM(model="gpt-6-luna", api="responses", auto_chain=True, stream=True)
    llm._last_response_id = "resp_of_the_run"
    agent = make_agent(llm)
    agent._takes_a_while = True
    seen: list[Any] = []

    def call(self: Any, *_: Any, **kwargs: Any) -> Any:
        seen.append((self is llm, self._last_response_id, self._effective_stream()))
        self._last_response_id = "resp_of_the_line"
        return kwargs["response_model"](line=LINE)

    monkeypatch.setattr(type(llm), "call", call)
    with acknowledging(agent, [{"role": "user", "content": "Review the lease"}]):
        heard[1](LINE)

    assert seen == [(False, None, False)]
    assert llm._last_response_id == "resp_of_the_run"


def test_the_line_does_not_join_an_azure_runs_response_chain(monkeypatch, heard):
    pytest.importorskip("azure.ai.inference")
    from crewai.llms.providers.azure.completion import AzureCompletion

    llm = AzureCompletion(
        model="gpt-6-luna",
        api="responses",
        api_key="test",
        endpoint="https://test.openai.azure.com",
        auto_chain=True,
        auto_chain_reasoning=True,
        stream=True,
    )
    inner = llm._responses_delegate
    inner._last_response_id = "resp_of_the_run"
    inner._last_reasoning_items = ["reasoning of the run"]
    agent = make_agent(llm)
    agent._takes_a_while = True
    seen: list[Any] = []

    def call(self: Any, *_: Any, **kwargs: Any) -> Any:
        seen.append((self.last_response_id, self.last_reasoning_items))
        seen.append((self._client.timeout, self._effective_stream()))
        self._last_response_id = "resp_of_the_line"
        self._last_reasoning_items = ["reasoning of the line"]
        return kwargs["response_model"](line=LINE)

    monkeypatch.setattr(type(inner), "call", call)
    with acknowledging(agent, [{"role": "user", "content": "Review the lease"}]):
        heard[1](LINE)

    assert seen == [(None, None), (15, False)]
    assert llm._responses_delegate is inner
    assert llm.last_response_id == "resp_of_the_run"
    assert llm.last_reasoning_items == ["reasoning of the run"]


@pytest.mark.parametrize("provider", ["openai", "azure"])
@pytest.mark.parametrize("location", ["field", "additional_params"])
def test_the_line_does_not_link_to_an_explicit_response_id(
    monkeypatch, heard, provider, location
):
    settings: dict[str, Any] = {
        "api": "responses",
        "api_key": "sk-test",
        "stream": True,
        "additional_params": {"service_tier": "flex"},
    }
    if location == "field":
        settings["previous_response_id"] = "resp_main"
    else:
        settings["additional_params"]["previous_response_id"] = "resp_main"
    if provider == "azure":
        pytest.importorskip("azure.ai.inference")
        settings["endpoint"] = "https://test.openai.azure.com"
    llm = LLM(model=f"{provider}/gpt-6-luna", **settings)
    inner = getattr(llm, "_responses_delegate", None) or llm
    agent = make_agent(llm)
    agent._takes_a_while = True
    request = [{"role": "user", "content": "Review the lease"}]
    seen = []

    def call(self, messages, **kwargs):
        seen.append(self._prepare_responses_params(messages))
        return kwargs["response_model"](line=LINE)

    monkeypatch.setattr(type(inner), "call", call)
    with acknowledging(agent, request):
        heard[1](LINE)

    assert len(seen) == 1
    assert "previous_response_id" not in seen[0]
    assert seen[0]["service_tier"] == "flex"
    assert inner._prepare_responses_params(request)["previous_response_id"] == "resp_main"


@pytest.mark.parametrize("provider", ["openai", "azure"])
@pytest.mark.parametrize(
    "tools",
    [
        {"builtin_tools": ["web_search"]},
        {
            "additional_params": {
                "tools": [{"type": "web_search_preview"}],
                "tool_choice": "required",
                "service_tier": "flex",
            }
        },
    ],
)
def test_the_line_never_runs_the_providers_own_tools(monkeypatch, provider, tools):
    settings: dict[str, Any] = {"api": "responses", "api_key": "sk-test", **tools}
    if provider == "azure":
        pytest.importorskip("azure.ai.inference")
        settings["endpoint"] = "https://test.openai.azure.com"
    llm = LLM(model=f"{provider}/gpt-6-luna", **settings)

    def sent(of: Any) -> dict[str, Any]:
        of = getattr(of, "_responses_delegate", None) or of
        return of._prepare_responses_params([{"role": "user", "content": "hi"}])

    own = sent(_own_copy(llm))

    assert "tools" not in own and "tool_choice" not in own
    assert own.get("service_tier") == sent(llm).get("service_tier")
    # The run's own model keeps them.
    assert [t["type"] for t in sent(llm)["tools"]] == ["web_search_preview"]


@pytest.mark.parametrize("model", ["openai/gpt-6-luna", "anthropic/claude-sonnet-5-6"])
@pytest.mark.parametrize(("limit", "expected"), [(None, 15), (600, 15), (5, 5)])
def test_a_provider_that_never_answers_is_given_up_on(
    monkeypatch, model, limit, expected
):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test")
    llm = LLM(model=model, timeout=limit)
    client = llm._client

    own = _own_copy(llm)

    assert (own._client.timeout, own._client.max_retries) == (expected, 0)
    assert own._client._client is client._client, "its connections are shared"
    # The run's own model keeps its limit.
    assert (llm.timeout, llm._client, client.max_retries) == (limit, client, 2)
