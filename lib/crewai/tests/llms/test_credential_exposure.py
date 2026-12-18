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


def _write_checkpoint(tmp_path):  # type: ignore[no-untyped-def]
    from pathlib import Path

    from crewai.state.runtime import RuntimeState

    _, _, crew = _crew_with_keyed_llms()
    return Path(RuntimeState(root=[crew]).checkpoint(str(tmp_path)))


def test_checkpoint_does_not_store_api_key(tmp_path) -> None:  # type: ignore[no-untyped-def]
    assert SECRET not in _write_checkpoint(tmp_path).read_text()


def test_checkpoint_restore_reads_key_from_environment(
    tmp_path, monkeypatch: pytest.MonkeyPatch  # type: ignore[no-untyped-def]
) -> None:
    from crewai import Crew
    from crewai.state.checkpoint_config import CheckpointConfig

    saved = _write_checkpoint(tmp_path)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-environment")

    restored = Crew.from_checkpoint(CheckpointConfig(restore_from=str(saved)))

    assert restored.agents[0].llm.api_key == "sk-from-environment"


def test_legacy_checkpoint_with_stored_key_still_loads(
    tmp_path, monkeypatch: pytest.MonkeyPatch  # type: ignore[no-untyped-def]
) -> None:
    import json
    from typing import Any

    from crewai import Crew
    from crewai.state.checkpoint_config import CheckpointConfig

    def inject(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("model") == "gpt-4o-mini":
                node["api_key"] = SECRET
            for value in node.values():
                inject(value)
        elif isinstance(node, list):
            for value in node:
                inject(value)

    saved = _write_checkpoint(tmp_path)
    document = json.loads(saved.read_text())
    inject(document)
    saved.write_text(json.dumps(document))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    restored = Crew.from_checkpoint(CheckpointConfig(restore_from=str(saved)))

    assert restored.agents[0].llm.api_key == SECRET


def test_restored_llm_without_any_key_fails_with_missing_key_error(
    tmp_path, monkeypatch: pytest.MonkeyPatch  # type: ignore[no-untyped-def]
) -> None:
    """Credentials aren't stored in checkpoints, so a restored LLM with no
    environment variable fails with the actionable missing-key error."""
    from crewai import Crew
    from crewai.llms.base_llm import MissingAPIKeyError
    from crewai.state.checkpoint_config import CheckpointConfig

    saved = _write_checkpoint(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    restored = Crew.from_checkpoint(CheckpointConfig(restore_from=str(saved)))

    with pytest.raises(MissingAPIKeyError, match="OPENAI_API_KEY"):
        restored.agents[0].llm._get_client_params()


def test_events_from_a_failed_run_do_not_expose_api_key() -> None:
    """Task, agent and crew events hold their entities; none may leak the key."""
    from unittest.mock import patch

    from crewai import Agent, Crew, Task
    from crewai.events.base_events import BaseEvent
    from crewai.events.event_bus import crewai_event_bus
    from crewai.events.types import agent_events, crew_events, llm_events, task_events

    captured: list[BaseEvent] = []
    for module in (llm_events, agent_events, task_events, crew_events):
        for name in dir(module):
            event_cls = getattr(module, name)
            if (
                isinstance(event_cls, type)
                and issubclass(event_cls, BaseEvent)
                and event_cls is not BaseEvent
            ):
                crewai_event_bus.on(event_cls)(lambda _src, event: captured.append(event))

    agent = Agent(
        role="r", goal="g", backstory="b", llm=LLM(model="gpt-4o-mini", api_key=SECRET)
    )
    task = Task(description="d", expected_output="e", agent=agent)
    crew = Crew(agents=[agent], tasks=[task])

    with patch(
        "openai.resources.chat.completions.Completions.create",
        side_effect=RuntimeError("boom"),
    ), pytest.raises(RuntimeError):
        crew.kickoff()
    crewai_event_bus.flush()

    failures = {event.type for event in captured}
    assert {"task_failed", "agent_execution_error", "llm_call_failed"} <= failures
    for event in captured:
        assert SECRET not in event.model_dump_json()
        assert SECRET not in str(event.model_dump())
        assert SECRET not in repr(event)


def test_missing_key_on_restored_llm_points_to_environment_variables(
    tmp_path, monkeypatch: pytest.MonkeyPatch  # type: ignore[no-untyped-def]
) -> None:
    from crewai import Crew
    from crewai.llms.base_llm import MissingAPIKeyError
    from crewai.state.checkpoint_config import CheckpointConfig

    saved = _write_checkpoint(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    restored = Crew.from_checkpoint(CheckpointConfig(restore_from=str(saved)))

    for restored_llm in (restored.agents[0].llm, restored.manager_llm):
        with pytest.raises(MissingAPIKeyError) as caught:
            restored_llm.call("hi")
        assert "checkpoints do not store API keys" in str(caught.value)
        assert "OPENAI_API_KEY" in str(caught.value)


def test_missing_key_on_a_fresh_llm_has_no_checkpoint_hint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from crewai.llms.base_llm import MissingAPIKeyError

    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(MissingAPIKeyError) as caught:
        LLM(model="gpt-4o-mini").call("hi")

    assert "checkpoint" not in str(caught.value)


def _failed_event_errors_for(llm: LLM, failure: Exception) -> list[str]:
    """Run a call whose provider request raises ``failure``; return the error text
    of every ``LLMCallFailedEvent`` emitted."""
    from unittest.mock import patch

    from crewai.events.event_bus import crewai_event_bus
    from crewai.events.types.llm_events import LLMCallFailedEvent

    errors: list[str] = []
    crewai_event_bus.on(LLMCallFailedEvent)(lambda _src, event: errors.append(event.error))
    with patch(
        "openai.resources.chat.completions.Completions.create", side_effect=failure
    ), pytest.raises(Exception):  # noqa: B017, PT011
        llm.call("hi")
    crewai_event_bus.flush()
    return errors


def test_failed_event_error_redacts_a_key_echoed_by_the_provider() -> None:
    """A gateway can echo the key it received back in its error message."""
    llm = LLM(model="gpt-4o-mini", api_key=SECRET)
    failure = RuntimeError(f"Invalid proxy server token. Received API Key = {SECRET}")

    errors = _failed_event_errors_for(llm, failure)

    assert errors
    assert all(SECRET not in error for error in errors)
    assert any("Received API Key = [REDACTED]" in error for error in errors)


def test_failed_event_error_redacts_a_key_on_the_litellm_path() -> None:
    from unittest.mock import patch

    from crewai.events.event_bus import crewai_event_bus
    from crewai.events.types.llm_events import LLMCallFailedEvent

    errors: list[str] = []
    crewai_event_bus.on(LLMCallFailedEvent)(lambda _src, event: errors.append(event.error))
    llm = LLM(model="gpt-4o-mini", api_key=SECRET, is_litellm=True)

    with patch(
        "litellm.completion",
        side_effect=RuntimeError(f"Authentication Error. Received API Key = {SECRET}"),
    ), pytest.raises(Exception):  # noqa: B017, PT011
        llm.call("hi")
    crewai_event_bus.flush()

    assert errors
    assert all(SECRET not in error for error in errors)


def test_failed_event_error_redacts_bedrock_credentials() -> None:
    from crewai.events.event_bus import crewai_event_bus
    from crewai.events.types.llm_events import LLMCallFailedEvent
    from crewai.llms.providers.bedrock.completion import BedrockCompletion

    errors: list[str] = []
    crewai_event_bus.on(LLMCallFailedEvent)(lambda _src, event: errors.append(event.error))
    llm = BedrockCompletion(
        model="anthropic.claude-3-5-sonnet-20241022-v2:0",
        aws_access_key_id="AKIA-test-id-value",
        aws_secret_access_key="aws-test-secret-value",
        aws_session_token="aws-test-token-value",
    )

    llm._emit_call_failed_event(
        error="denied for AKIA-test-id-value / aws-test-secret-value / aws-test-token-value"
    )
    crewai_event_bus.flush()

    assert errors == ["denied for [REDACTED] / [REDACTED] / [REDACTED]"]


def test_redaction_ignores_unset_and_short_values() -> None:
    llm = LLM(model="gpt-4o-mini", api_key="short")

    assert llm._redact_credentials("a short message") == "a short message"
    assert LLM(model="gpt-4o-mini")._redact_credentials("nothing set") == "nothing set"
