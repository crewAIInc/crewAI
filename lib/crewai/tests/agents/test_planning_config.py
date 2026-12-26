"""Tests for PlanningConfig limit validation."""

import pytest
from pydantic import ValidationError

from crewai.agent.planning_config import PlanningConfig


@pytest.mark.parametrize("value", [0, -1])
def test_max_attempts_must_be_positive(value: int) -> None:
    with pytest.raises(ValidationError):
        PlanningConfig(max_attempts=value)


@pytest.mark.parametrize("value", [0, -5])
def test_step_timeout_must_be_positive(value: int) -> None:
    with pytest.raises(ValidationError):
        PlanningConfig(step_timeout=value)


def test_none_and_positive_limits_are_accepted() -> None:
    config = PlanningConfig(max_attempts=1, step_timeout=30)
    assert config.max_attempts == 1
    assert config.step_timeout == 30

    defaults = PlanningConfig()
    assert defaults.max_attempts is None
    assert defaults.step_timeout is None
