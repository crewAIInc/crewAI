"""The former experimental conversational imports remain compatible."""

from importlib import import_module
import os
from pydoc import locate
import subprocess
import sys
import textwrap

from crewai.flow import (
    AgentMessage,
    ConversationConfig,
    ConversationEvent,
    ConversationMessage,
    ConversationState,
    RouterConfig,
)
from crewai.utilities.declarative_refs import resolve_ref


def test_experimental_conversational_module_aliases_stable_module() -> None:
    experimental = import_module("crewai.experimental.conversational")
    stable = import_module("crewai.flow.conversational")

    assert experimental is stable


def test_experimental_namespace_reexports_stable_types() -> None:
    from crewai.experimental import (
        AgentMessage as ExperimentalAgentMessage,
        ConversationConfig as ExperimentalConversationConfig,
        ConversationEvent as ExperimentalConversationEvent,
        ConversationMessage as ExperimentalConversationMessage,
        ConversationState as ExperimentalConversationState,
        RouterConfig as ExperimentalRouterConfig,
    )

    assert ExperimentalAgentMessage is AgentMessage
    assert ExperimentalConversationConfig is ConversationConfig
    assert ExperimentalConversationEvent is ConversationEvent
    assert ExperimentalConversationMessage is ConversationMessage
    assert ExperimentalConversationState is ConversationState
    assert ExperimentalRouterConfig is RouterConfig


def test_experimental_conversational_mixin_aliases_stable_module() -> None:
    experimental = import_module("crewai.experimental.conversational_mixin")
    stable = import_module("crewai.flow.conversational_mixin")

    assert experimental is stable
    assert experimental._ConversationalMixin is stable._ConversationalMixin


def test_legacy_declarative_references_still_resolve() -> None:
    assert (
        resolve_ref(
            "crewai.experimental.conversational:ConversationState",
            field="state",
        )
        is ConversationState
    )
    assert (
        locate("crewai.experimental.conversational.ConversationState")
        is ConversationState
    )


def test_conversational_agent_runs_without_experimental_modules() -> None:
    # A fresh interpreter: other tests in this process import the shims.
    script = textwrap.dedent(
        """
        import sys

        from crewai import Agent

        agent = Agent(
            role="Assistant",
            goal="Help.",
            backstory="Helpful.",
            llm="openai/gpt-4o-mini",
            conversational=True,
        )
        agent.as_flow()
        print(sorted(m for m in sys.modules if m.startswith("crewai.experimental")))
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        env={
            **os.environ,
            "OPENAI_API_KEY": "sk-test",
            "CREWAI_DISABLE_TELEMETRY": "true",
            "CREWAI_TRACING_ENABLED": "false",
        },
    )

    assert result.stdout.strip().splitlines()[-1] == "[]"
