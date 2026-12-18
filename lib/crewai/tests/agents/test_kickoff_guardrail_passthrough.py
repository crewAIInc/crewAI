"""#8788: a pass-through guardrail keeps the response_format result."""

from unittest.mock import Mock

from pydantic import BaseModel

from crewai.agent.core import Agent
from crewai.lite_agent_output import LiteAgentOutput


class Verdict(BaseModel):
    approved: bool
    reason: str


def _pass_through_guardrail(output):
    """Approves by returning the output it was given."""
    return True, output


def _replacement_guardrail(output):
    """Approves with a rewritten output."""
    return True, LiteAgentOutput(raw="rewritten", agent_role="Reviewer")


def test_pass_through_guardrail_keeps_the_response_format_result() -> None:
    output = LiteAgentOutput(raw="reviewed NDA", agent_role="Reviewer")
    output.pydantic = Verdict(approved=True, reason="ok")

    agent = Agent.model_construct(
        role="Reviewer", goal="Review", backstory="Reviewer", guardrail=_pass_through_guardrail
    )
    result = agent._process_kickoff_guardrail(output, Mock(), {})

    assert result is output
    assert isinstance(result.pydantic, Verdict)
    assert result.pydantic.approved is True


def test_replacement_guardrail_replaces_the_result() -> None:
    output = LiteAgentOutput(raw="reviewed NDA", agent_role="Reviewer")
    agent = Agent.model_construct(
        role="Reviewer", goal="Review", backstory="Reviewer", guardrail=_replacement_guardrail
    )
    result = agent._process_kickoff_guardrail(output, Mock(), {})

    assert result.raw == "rewritten"
    assert result.pydantic is None
