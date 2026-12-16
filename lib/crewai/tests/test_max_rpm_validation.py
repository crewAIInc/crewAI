"""A negative max_rpm is rejected at construction instead of stalling every request."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from crewai import Agent, Crew, Task
from crewai.utilities.rpm_controller import RPMController


def _agent(**kwargs) -> Agent:
    return Agent(role="r", goal="g", backstory="b", **kwargs)


def test_agent_rejects_negative_max_rpm():
    with pytest.raises(ValidationError):
        _agent(max_rpm=-5)


def test_agent_accepts_zero_and_positive_max_rpm():
    assert _agent(max_rpm=0).max_rpm == 0
    assert _agent(max_rpm=12).max_rpm == 12


def test_crew_rejects_negative_max_rpm():
    agent = _agent()
    task = Task(description="Do it.", expected_output="Done.", agent=agent)

    with pytest.raises(ValidationError):
        Crew(agents=[agent], tasks=[task], max_rpm=-5)


def test_rpm_controller_rejects_negative_max_rpm():
    with pytest.raises(ValidationError):
        RPMController(max_rpm=-5)


def test_rpm_controller_without_a_limit_never_waits():
    assert RPMController().check_or_wait() is True
