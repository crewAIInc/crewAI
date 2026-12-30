"""A2A kickoff keeps what a conversation must know of the run it wraps."""

import asyncio

from pydantic import BaseModel
import pytest

from crewai import Agent
from crewai.a2a import wrapper
from crewai.a2a.extensions.base import ExtensionRegistry
from crewai.lite_agent_output import LiteAgentOutput


class AgentResponse(BaseModel):
    a2a_ids: tuple[str, ...] = ()
    message: str
    is_a2a: bool = False


def kickoff_output() -> LiteAgentOutput:
    output = LiteAgentOutput(
        raw=AgentResponse(message="Done.").model_dump_json(),
        agent_role="Assistant",
        messages=[{"role": "user", "content": "Look it up"}],
    )
    output._withheld_call_ids = frozenset({"call_secret"})
    output._context_compacted = True
    return output


@pytest.mark.parametrize("mode", ["sync", "async"])
def test_answer_without_delegation_keeps_what_a_conversation_needs(monkeypatch, mode):
    monkeypatch.setattr(
        wrapper, "_fetch_agent_cards_concurrently", lambda agents: ({"remote": object()}, {})
    )

    async def afetch(agents):
        return {"remote": object()}, {}

    monkeypatch.setattr(wrapper, "_afetch_agent_cards_concurrently", afetch)
    monkeypatch.setattr(
        wrapper,
        "_augment_prompt_with_a2a",
        lambda **kwargs: (kwargs["task_description"], None, {}),
    )
    agent = Agent(role="Assistant", goal="Help", backstory="Helpful", llm="gpt-4o-mini")
    args = (agent, [], None, "Look it up", None, None, AgentResponse, ExtensionRegistry())

    if mode == "sync":
        output = wrapper._kickoff_with_a2a(
            args[0], args[1], lambda *a: kickoff_output(), *args[3:]
        )
    else:

        async def original(*a):
            return kickoff_output()

        output = asyncio.run(wrapper._akickoff_with_a2a(args[0], args[1], original, *args[3:]))

    assert output.raw == "Done."
    assert output._withheld_call_ids == frozenset({"call_secret"})
    assert output._context_compacted is True
