"""Non-positive Flow.max_method_calls must be rejected at construction."""

import pytest
from pydantic import ValidationError

from crewai.flow.flow import Flow, listen, start
from crewai.flow.flow_definition import FlowConfigDefinition


class _TwoStepFlow(Flow):
    @start()
    def go(self) -> str:
        return "ok"

    @listen(go)
    def finish(self, value: str) -> str:
        return value + "2"


@pytest.mark.parametrize("value", [0, -5])
def test_flow_rejects_non_positive_max_method_calls(value: int) -> None:
    with pytest.raises(ValidationError):
        _TwoStepFlow(max_method_calls=value)


@pytest.mark.parametrize("value", [0, -5])
def test_flow_config_definition_rejects_non_positive(value: int) -> None:
    with pytest.raises(ValidationError):
        FlowConfigDefinition(max_method_calls=value)


def test_flow_accepts_positive_max_method_calls() -> None:
    flow = _TwoStepFlow(max_method_calls=1, suppress_flow_events=True)
    assert flow.kickoff() == "ok2"
