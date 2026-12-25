from unittest.mock import patch

from pydantic import ValidationError
import pytest

from crewai import Agent, Crew, Task
from crewai.utilities.rpm_controller import RPMController


@pytest.mark.parametrize("invalid_max_rpm", [-1, -5, -100])
def test_rpm_controller_rejects_negative_max_rpm(invalid_max_rpm: int) -> None:
    with pytest.raises(ValidationError):
        RPMController(max_rpm=invalid_max_rpm)


@pytest.mark.parametrize("valid_max_rpm", [None, 0, 1, 10])
def test_rpm_controller_accepts_non_negative_max_rpm(
    valid_max_rpm: int | None,
) -> None:
    controller = RPMController(max_rpm=valid_max_rpm)
    try:
        assert controller.max_rpm == valid_max_rpm
    finally:
        controller.stop_rpm_counter()


@pytest.mark.parametrize("unlimited_max_rpm", [None, 0])
def test_rpm_controller_unlimited_does_not_sleep_or_start_timer(
    unlimited_max_rpm: int | None,
) -> None:
    controller = RPMController(max_rpm=unlimited_max_rpm)
    try:
        assert controller._timer is None
        with patch("crewai.utilities.rpm_controller.time.sleep") as mock_sleep:
            assert controller.check_or_wait() is True
            assert controller.check_or_wait() is True
            mock_sleep.assert_not_called()
    finally:
        controller.stop_rpm_counter()


def test_rpm_controller_positive_limit_enforced() -> None:
    controller = RPMController(max_rpm=2)
    try:
        assert controller._timer is not None
        with patch("crewai.utilities.rpm_controller.time.sleep") as mock_sleep:
            assert controller.check_or_wait() is True
            assert controller.check_or_wait() is True
            mock_sleep.assert_not_called()
            assert controller.check_or_wait() is True
            mock_sleep.assert_called_once_with(60)
    finally:
        controller.stop_rpm_counter()


@pytest.mark.parametrize("invalid_max_rpm", [-1, -5])
def test_agent_rejects_negative_max_rpm(invalid_max_rpm: int) -> None:
    with pytest.raises(ValidationError):
        Agent(
            role="researcher",
            goal="test validation",
            backstory="test",
            max_rpm=invalid_max_rpm,
        )


@pytest.mark.parametrize("valid_max_rpm", [None, 0, 1, 10])
def test_agent_accepts_non_negative_max_rpm(valid_max_rpm: int | None) -> None:
    agent = Agent(
        role="researcher",
        goal="test validation",
        backstory="test",
        max_rpm=valid_max_rpm,
    )
    try:
        assert agent.max_rpm == valid_max_rpm
        if valid_max_rpm:
            assert agent._rpm_controller is not None
        else:
            assert agent._rpm_controller is None
    finally:
        if agent._rpm_controller is not None:
            agent._rpm_controller.stop_rpm_counter()


@pytest.mark.parametrize("invalid_max_rpm", [-1, -5])
def test_crew_rejects_negative_max_rpm(invalid_max_rpm: int) -> None:
    agent = Agent(role="researcher", goal="test validation", backstory="test")
    task = Task(description="do work", expected_output="done", agent=agent)
    with pytest.raises(ValidationError):
        Crew(agents=[agent], tasks=[task], max_rpm=invalid_max_rpm)


@pytest.mark.parametrize("valid_max_rpm", [None, 0, 1, 10])
def test_crew_accepts_non_negative_max_rpm(valid_max_rpm: int | None) -> None:
    agent = Agent(role="researcher", goal="test validation", backstory="test")
    task = Task(description="do work", expected_output="done", agent=agent)
    crew = Crew(agents=[agent], tasks=[task], max_rpm=valid_max_rpm)
    try:
        assert crew.max_rpm == valid_max_rpm
        if valid_max_rpm:
            assert crew._rpm_controller._timer is not None
        else:
            assert crew._rpm_controller._timer is None
    finally:
        crew._rpm_controller.stop_rpm_counter()


def test_rpm_controller_post_construction_negative_mutation_does_not_sleep() -> None:
    controller = RPMController(max_rpm=10)
    try:
        controller.max_rpm = -1
        with patch("crewai.utilities.rpm_controller.time.sleep") as mock_sleep:
            assert controller.check_or_wait() is True
            mock_sleep.assert_not_called()
    finally:
        controller.stop_rpm_counter()
