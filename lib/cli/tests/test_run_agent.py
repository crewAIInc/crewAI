import json
import subprocess
from types import SimpleNamespace

import click
import pytest

import crewai_cli.run_agent as runner
import crewai_cli.run_crew as dispatcher


def test_headless_chat_reports_no_terminal(monkeypatch):
    stopped = []
    monkeypatch.setattr(
        dispatcher, "record_run_stopped", lambda reason, error=None: stopped.append(reason)
    )
    monkeypatch.setattr(runner, "is_interactive", lambda: False)
    with pytest.raises(click.UsageError, match="interactive terminal"):
        runner.run_agent_in_project_env(None)
    assert stopped == ["no_terminal"]


@pytest.mark.parametrize("error,reason,exception", [
    (FileNotFoundError("uv unavailable"), "launch_failed", click.ClickException),
    (PermissionError("launch denied"), "launch_failed", click.ClickException),
    (subprocess.CalledProcessError(7, ["uv"]), "script_failed", SystemExit),
    (subprocess.CalledProcessError(130, ["uv"]), None, SystemExit),
])
def test_agent_launch_failures_are_reported(monkeypatch, error, reason, exception):
    stopped = []
    monkeypatch.setattr(runner, "record_run_stopped", stopped.append)
    monkeypatch.setattr(runner, "_install_project_dependencies_if_needed", lambda: None)
    monkeypatch.setattr(runner, "build_env_with_all_tool_credentials", lambda: {})

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setattr(runner.subprocess, "run", fail)
    with pytest.raises(exception) as caught:
        runner.run_agent_in_project_env('{"messages":"hello"}')
    assert stopped == ([reason] if reason else [])
    if isinstance(error, subprocess.CalledProcessError):
        assert caught.value.code == error.returncode


@pytest.mark.parametrize(
    "inputs",
    [
        None,
        "{}",
        '{"messages":" "}',
        '{"messages":[]}',
        '{"messages":42}',
        '{"messages":["hello"]}',
        '{"messages":[{"role":"user"}]}',
        '{"messages":[{"role":[],"content":"hello"}]}',
        '{"messages":[{"role":"user","content":["badpart"]}]}',
        '{"messages":"hello","typo":1}',
    ],
)
def test_agent_inputs_fail_before_launch(inputs, monkeypatch):
    monkeypatch.setattr(
        runner.subprocess, "run", lambda *a, **kw: pytest.fail("launched invalid input")
    )
    with pytest.raises(click.UsageError):
        runner.run_agent_in_project_env(inputs)


def test_local_run_preserves_multimodal_messages_and_loads_dotenv(
    tmp_path, monkeypatch, capsys
):
    import os
    import crewai.project

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MANAGED_AGENT_TEST_CONFIG", raising=False)
    (tmp_path / ".env").write_text("MANAGED_AGENT_TEST_CONFIG=from-project\n")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "hello"},
                {
                    "type": "image_url",
                    "image_url": {"url": "https://example.test/image.png"},
                },
            ],
        }
    ]
    received = []

    async def kickoff(**kwargs):
        received.append(kwargs["messages"])
        assert os.environ["MANAGED_AGENT_TEST_CONFIG"] == "from-project"
        return SimpleNamespace(raw="done")

    monkeypatch.setattr(
        crewai.project,
        "load_agent_project",
        lambda: SimpleNamespace(kickoff_async=kickoff),
    )
    runner.run_agent(json.dumps({"messages": messages}))
    assert received == [messages]
    assert capsys.readouterr().out == "done\n"


@pytest.mark.parametrize("manager", ["uv", "poetry"])
def test_agent_project_launches_current_cli_in_project_environment(
    tmp_path, monkeypatch, manager
):
    monkeypatch.chdir(tmp_path)
    if manager == "poetry":
        (tmp_path / "poetry.lock").write_text("# lock\n")
    monkeypatch.setattr(runner, "_install_project_dependencies_if_needed", lambda: None)
    monkeypatch.setattr(
        runner, "build_env_with_all_tool_credentials", lambda: {"KEEP": "value"}
    )
    calls = []
    monkeypatch.setattr(
        runner.subprocess, "run", lambda *args, **kwargs: calls.append((args, kwargs))
    )
    inputs = '{"messages":"hello"}'
    runner.run_agent_in_project_env(inputs)
    expected = (
        ["uv", "run", "--no-sync", "python", "-c"]
        if manager == "uv"
        else ["poetry", "run", "python", "-c"]
    )
    assert calls[0][0][0][:-1] == expected
    assert calls[0][1]["env"][runner._CREWAI_AGENT_INPUTS_ENV] == inputs
    assert calls[0][1]["env"][runner._CREWAI_CLI_RUNNER_PACKAGE_DIR_ENV].endswith(
        "crewai_cli"
    )
    assert calls[0][1]["env"]["KEEP"] == "value"


def test_agent_project_dispatch_and_crew_only_flag(monkeypatch):
    monkeypatch.setattr(
        dispatcher, "read_toml", lambda: {"tool": {"crewai": {"type": "agent"}}}
    )
    monkeypatch.setattr(dispatcher, "get_or_create_project_id", lambda: None)
    calls = []
    monkeypatch.setattr(runner, "run_agent_in_project_env", calls.append)
    dispatcher.run_crew(inputs='{"messages":"hello"}')
    assert calls == ['{"messages":"hello"}']
    with pytest.raises(click.UsageError, match="only be used when running crews"):
        dispatcher.run_crew(
            trained_agents_file="trained.pkl", inputs='{"messages":"hello"}'
        )


def test_agent_failure_is_nonzero(monkeypatch, tmp_path):
    import crewai.project

    monkeypatch.chdir(tmp_path)

    def fail():
        raise ValueError("invalid export")

    monkeypatch.setattr(crewai.project, "load_agent_project", fail)
    with pytest.raises(click.ClickException, match="Agent run failed: invalid export"):
        runner.run_agent('{"messages":"hello"}')


@pytest.mark.parametrize("failure", [False, True])
def test_project_bootstrap_dispatches_agent_with_unchanged_history(tmp_path, failure):
    import os
    import subprocess
    import sys

    package = tmp_path / "crewai_cli"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "run_agent.py").write_text(
        "import click\n"
        "def run_agent(inputs):\n"
        + (
            "    raise click.ClickException('invalid config')\n"
            if failure
            else "    click.echo(inputs)\n"
        )
        + "def _run_json_crew(**kwargs):\n"
        "    raise AssertionError('wrong runtime')\n"
    )
    inputs = json.dumps(
        {"messages": [{"role": "user", "content": [{"type": "text", "text": "hello"}]}]}
    )
    env = dict(os.environ)
    env[runner._CREWAI_CLI_RUNNER_PACKAGE_DIR_ENV] = str(package)
    env[runner._CREWAI_AGENT_INPUTS_ENV] = inputs
    result = subprocess.run(
        [sys.executable, "-c", runner._AGENT_RUNNER_CODE],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    if failure:
        assert result.returncode == 1
        assert "invalid config" in result.stderr
    else:
        assert result.returncode == 0, result.stderr
        assert json.loads(result.stdout) == json.loads(inputs)


def test_crew_bootstrap_ignores_agent_inputs(tmp_path):
    import os
    import subprocess
    import sys

    package = tmp_path / "crewai_cli"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "run_crew.py").write_text(
        "def _run_json_crew(**kwargs):\n    print('crew runtime')\n"
    )
    env = dict(os.environ)
    env[runner._CREWAI_CLI_RUNNER_PACKAGE_DIR_ENV] = str(package)
    env[runner._CREWAI_AGENT_INPUTS_ENV] = '{"messages":"unrelated inherited value"}'
    result = subprocess.run(
        [sys.executable, "-c", dispatcher._JSON_CREW_RUNNER_CODE],
        check=True,
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.stdout == "crew runtime\n"


def test_bare_run_opens_conversation_tui(tmp_path, monkeypatch):
    import crewai.project

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "is_interactive", lambda: True)
    calls = []
    agent = SimpleNamespace(chat=lambda **kwargs: calls.append(kwargs))
    monkeypatch.setattr(crewai.project, "load_agent_project", lambda: agent)
    runner.run_agent()
    assert calls == [{"tui": True}]


def test_bare_run_needs_terminal_before_loading_project(monkeypatch):
    import crewai.project

    monkeypatch.setattr(runner, "is_interactive", lambda: False)
    monkeypatch.setattr(crewai.project, "load_agent_project", lambda: pytest.fail("loaded without terminal"))
    with pytest.raises(click.UsageError, match="--inputs"):
        runner.run_agent()


def test_bare_run_forwards_absent_inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "is_interactive", lambda: True)
    monkeypatch.setattr(runner, "_install_project_dependencies_if_needed", lambda: None)
    monkeypatch.setattr(runner, "build_env_with_all_tool_credentials", lambda: {})
    calls = []
    monkeypatch.setattr(runner.subprocess, "run", lambda *args, **kwargs: calls.append(kwargs))
    runner.run_agent_in_project_env(None)
    assert calls[0]["env"][runner._CREWAI_AGENT_INPUTS_ENV] == ""


@pytest.mark.asyncio
async def test_agent_chat_tui_runs_two_turns_with_history(monkeypatch):
    from crewai import Agent, BaseLLM
    from crewai_cli.crew_run_tui import CrewRunApp

    class EchoLLM(BaseLLM):
        def __init__(self):
            super().__init__(model="test")
            self.received = []

        def supports_function_calling(self):
            return False

        def call(self, messages, **kwargs):
            self.received.append(str(messages))
            return "Final Answer: Done"

        async def acall(self, messages, **kwargs):
            return self.call(messages, **kwargs)

    monkeypatch.setenv("CREWAI_TRACING_ENABLED", "false")
    llm = EchoLLM()
    agent = Agent(role="Assistant", goal="Help", backstory="Helpful", llm=llm, conversational=True)
    app = CrewRunApp(crew_name="Assistant", conversational=True)
    app._flow = agent.as_flow()
    async with app.run_test() as pilot:
        for index, message in enumerate(["first", "second"]):
            await pilot.click("#conversation-input")
            await pilot.press(*message, "enter")
            for _ in range(80):
                await pilot.pause(0.05)
                if len(app._conversation_messages) == (index + 1) * 2:
                    break
            assert len(app._conversation_messages) == (index + 1) * 2
    assert app._conversation_messages == [("user", "first"), ("assistant", "Done"), ("user", "second"), ("assistant", "Done")]
    assert "first" in llm.received[1]


@pytest.mark.parametrize("blank", [False, True])
@pytest.mark.parametrize("pasted", [True, False])
def test_missing_api_key_is_asked_for_before_chat(tmp_path, monkeypatch, pasted, blank):
    import os

    import crewai.project

    monkeypatch.chdir(tmp_path)
    if blank:
        # A blank key would fail while the model is built, before the prompt.
        monkeypatch.setenv("OPENAI_API_KEY", "")
    else:
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(runner, "is_interactive", lambda: True)
    chats = []
    agent = SimpleNamespace(
        llm=SimpleNamespace(
            provider="openai",
            model="gpt-6.1-sol",
            api_key=None,
            base_url="https://models.example/v1",
        ),
        chat=lambda **kwargs: chats.append(kwargs),
    )

    def load_agent_project():
        assert "OPENAI_API_KEY" not in os.environ
        return agent

    monkeypatch.setattr(crewai.project, "load_agent_project", load_agent_project)
    asked = []

    def ask(name, *_, llm_endpoints):
        asked.append((name, llm_endpoints["base_url"]))
        return pasted

    monkeypatch.setattr(runner, "ask_for_api_key", ask)
    if pasted:
        runner.run_agent()
        assert chats == [{"tui": True}]
    else:
        with pytest.raises(click.ClickException, match="OPENAI_API_KEY is not set"):
            runner.run_agent()
        assert chats == []
    assert asked == [("OPENAI_API_KEY", "https://models.example/v1")]


def test_aborting_the_key_prompt_ends_the_run_as_aborted(tmp_path, monkeypatch):
    import crewai.project

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr(runner, "is_interactive", lambda: True)
    agent = SimpleNamespace(
        llm=SimpleNamespace(provider="openai", model="gpt-6.1-sol", api_key=None),
        chat=lambda **kwargs: pytest.fail("chat started after an abort"),
    )
    monkeypatch.setattr(crewai.project, "load_agent_project", lambda: agent)

    def abort(*args, **kwargs):
        raise click.Abort

    monkeypatch.setattr(runner, "ask_for_api_key", abort)
    with pytest.raises(click.Abort):
        runner.run_agent()


def test_project_bootstrap_ends_an_aborted_agent_run_as_aborted(tmp_path):
    import os
    import subprocess
    import sys

    package = tmp_path / "crewai_cli"
    package.mkdir()
    (package / "__init__.py").write_text("")
    (package / "run_agent.py").write_text(
        "import click\n"
        "_ABORTED_EXIT_CODE = 130\n"
        "def run_agent(inputs):\n"
        "    raise click.Abort\n"
    )
    env = dict(os.environ)
    env[runner._CREWAI_CLI_RUNNER_PACKAGE_DIR_ENV] = str(package)
    env[runner._CREWAI_AGENT_INPUTS_ENV] = ""
    result = subprocess.run(
        [sys.executable, "-c", runner._AGENT_RUNNER_CODE],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert result.returncode == runner._ABORTED_EXIT_CODE
    assert "Aborted!" in result.stderr


def test_configured_api_key_is_not_asked_for(tmp_path, monkeypatch):
    import crewai.project

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setattr(runner, "is_interactive", lambda: True)
    chats = []
    agent = SimpleNamespace(
        llm=SimpleNamespace(provider="openai", model="gpt-6.1-sol", api_key=None),
        chat=lambda **kwargs: chats.append(kwargs),
    )
    monkeypatch.setattr(crewai.project, "load_agent_project", lambda: agent)
    monkeypatch.setattr(
        runner, "ask_for_api_key", lambda *_: pytest.fail("asked for a set key")
    )
    runner.run_agent()
    assert chats == [{"tui": True}]


@pytest.mark.parametrize(
    ("model", "key_name"),
    [
        ("openai/gpt-4o-mini", "OPENAI_API_KEY"),
        ("deepseek/deepseek-chat", "DEEPSEEK_API_KEY"),
        ("openrouter/anthropic/claude-3-opus", "OPENROUTER_API_KEY"),
        ("cerebras/llama3.1-8b", "CEREBRAS_API_KEY"),
        ("dashscope/qwen-turbo", "DASHSCOPE_API_KEY"),
        ("deepinfra/meta-llama/Meta-Llama-3.1-8B-Instruct", "DEEPINFRA_API_KEY"),
    ],
)
def test_a_real_agent_project_is_asked_for_its_models_key(
    tmp_path, monkeypatch, model, key_name
):
    """An OpenAI-compatible model builds without its key, as a native one does,
    so the loaded Agent reaches the prompt instead of failing as it loads."""
    import crewai.agent

    monkeypatch.chdir(tmp_path)
    (tmp_path / "agent.yaml").write_text(
        f"role: Greeter\ngoal: Say hi\nbackstory: You greet people.\nllm: {model}\n"
    )
    monkeypatch.delenv(key_name, raising=False)
    monkeypatch.setattr(runner, "is_interactive", lambda: True)
    monkeypatch.setattr(crewai.agent.Agent, "chat", lambda self, **kwargs: None)
    asked = []
    monkeypatch.setattr(
        runner, "ask_for_api_key", lambda name, *_, **__: asked.append(name) or True
    )

    runner.run_agent()

    assert asked == [key_name]


# ── Quitting the chat while a turn is stalled ───────────────

_STALLED_CHAT_SCRIPT = """
import asyncio, sys, time
import crewai.project
from crewai import Agent
from crewai.llms.base_llm import BaseLLM
from crewai_cli import input_prompt, run_agent
from crewai_cli.crew_run_tui import CrewRunApp

class StalledLLM(BaseLLM):
    def call(self, messages, **kwargs):
        time.sleep(float(sys.argv[2]))  # a provider that does not answer
        return "Final Answer: late"

    async def acall(self, messages, **kwargs):
        return self.call(messages, **kwargs)

agent = Agent(role="A", goal="G", backstory="B", llm=StalledLLM(model="stalled"), conversational=True)

def run_headless(app):
    async def quit_mid_turn(pilot):
        app.query_one("#conversation-input").value = "hi"
        await pilot.press("enter")
        await pilot.pause(0.5)
        await pilot.press("q")
    return asyncio.run(app.run_async(headless=True, auto_pilot=quit_mid_turn))

# Only the terminal and the project's files are replaced.
CrewRunApp.run = run_headless
input_prompt.is_interactive = run_agent.is_interactive = lambda: True
crewai.project.load_agent_project = lambda: agent

sys.stdout.write("chat opened\\n")  # buffered: the pipe is not a terminal
if sys.argv[1] == "crewai-run":
    run_agent.run_agent()
else:
    agent.chat(tui=True)
print("caller resumed")
"""


def _quiet_env() -> dict[str, str]:
    import os

    return dict(
        os.environ,
        CREWAI_TRACING_ENABLED="false",
        CREWAI_DISABLE_TELEMETRY="true",
        CREWAI_DISABLE_VERSION_CHECK="true",
    )


def _stalled_flow(started, release):
    from crewai.flow import ConversationState, Flow, listen

    class StalledFlow(Flow[ConversationState]):
        conversational = True

        @listen("converse")
        def converse_turn(self) -> str:
            started.set()
            release.wait(30)
            return "late"

    return StalledFlow()


async def _quit_mid_turn(app, started) -> None:
    async def pilot(pilot):
        app.query_one("#conversation-input").value = "hi"
        await pilot.press("enter")
        for _ in range(200):
            if started.is_set():
                break
            await pilot.pause(0.02)
        assert started.is_set()
        await pilot.press("q")

    await app.run_async(headless=True, auto_pilot=pilot)


def test_crewai_run_ends_promptly_when_quit_during_a_stalled_turn(tmp_path):
    import sys
    import time

    env = _quiet_env()
    started = time.monotonic()
    result = subprocess.run(
        [sys.executable, "-c", _STALLED_CHAT_SCRIPT, "crewai-run", "120"],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=60,
    )
    # Imports take a few seconds; the stalled turn alone would take 120.
    assert time.monotonic() - started < 30
    # The code the CLI uses for a run the user aborted, not a success.
    assert result.returncode == 130, result.stderr
    # Output written before the exit was flushed, and nothing ran after it.
    assert result.stdout.startswith("chat opened\n")
    assert "caller resumed" not in result.stdout


@pytest.mark.asyncio
async def test_quitting_during_a_stalled_turn_runs_the_handler_after_the_tui_closes(
    monkeypatch,
):
    import threading

    from crewai_cli.crew_run_tui import CrewRunApp

    monkeypatch.setenv("CREWAI_TRACING_ENABLED", "false")
    started, release = threading.Event(), threading.Event()
    app = CrewRunApp(crew_name="Demo", conversational=True)
    app._flow = _stalled_flow(started, release)
    calls = []
    app._on_abandoned_turn = lambda: calls.append(
        (app.is_running, release.is_set(), app._discard_trace_on_exit)
    )
    try:
        await _quit_mid_turn(app, started)
    finally:
        release.set()
    # Called once, with the terminal back and the turn still waiting.
    assert calls == [(False, False, True)]


@pytest.mark.asyncio
async def test_quitting_after_a_turn_returned_does_not_run_the_handler(monkeypatch):
    from crewai_cli.crew_run_tui import CrewRunApp
    from crewai.flow import ConversationState, Flow, listen

    class QuickFlow(Flow[ConversationState]):
        conversational = True

        @listen("converse")
        def converse_turn(self) -> str:
            return "done"

    monkeypatch.setenv("CREWAI_TRACING_ENABLED", "false")
    app = CrewRunApp(crew_name="Demo", conversational=True)
    app._flow = QuickFlow()
    app._on_abandoned_turn = lambda: pytest.fail("no turn was waiting")

    async def pilot(pilot):
        app.query_one("#conversation-input").value = "hi"
        await pilot.press("enter")
        for _ in range(200):
            if app._conversation_messages[-1:] == [("assistant", "done")]:
                break
            await pilot.pause(0.02)
        app.query_one("#conversation-input").value = "exit"
        await pilot.press("enter")

    await app.run_async(headless=True, auto_pilot=pilot)
    assert app._conversation_messages[-1] == ("assistant", "done")


def test_bare_run_lets_the_chat_end_its_process_on_a_stalled_turn(tmp_path, monkeypatch):
    import crewai.project

    from crewai_cli import kickoff_flow

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(runner, "is_interactive", lambda: True)
    handlers = []
    agent = SimpleNamespace(
        chat=lambda **kwargs: handlers.append(kickoff_flow.on_abandoned_turn.get())
    )
    monkeypatch.setattr(crewai.project, "load_agent_project", lambda: agent)
    runner.run_agent()
    assert handlers == [runner._exit_abandoning_turn]
    assert kickoff_flow.on_abandoned_turn.get() is None


def test_chat_called_from_a_program_never_ends_its_process(monkeypatch):
    from crewai_cli import kickoff_flow

    handlers = []

    class FakeCrewRunApp:
        def __init__(self, **kwargs) -> None:
            self._status = "completed"
            self._crew_result = None

        def run(self) -> None:
            handlers.append(self._on_abandoned_turn)

    monkeypatch.setattr("crewai_cli.crew_run_tui.CrewRunApp", FakeCrewRunApp)
    monkeypatch.setattr("crewai.events.event_listener.EventListener", lambda: None)
    kickoff_flow._run_conversational_flow_tui(SimpleNamespace(name="Chat"))
    assert handlers == [None]


def test_a_program_quitting_during_a_stalled_turn_waits_for_it(tmp_path):
    """The same quit from a user's own program keeps its process: it resumes
    once the turn returns instead of being ended."""
    import sys

    env = _quiet_env()
    result = subprocess.run(
        [sys.executable, "-c", _STALLED_CHAT_SCRIPT, "program", "1"],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.endswith("caller resumed\n")
