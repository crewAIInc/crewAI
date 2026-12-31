"""RPMController waits only for the rest of the current minute window."""

from unittest.mock import patch

from crewai.utilities import rpm_controller
from crewai.utilities.rpm_controller import RPMController


def test_wait_is_remaining_window_not_full_minute():
    clock = [1000.0]
    sleeps: list[float] = []

    def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        clock[0] += seconds

    with (
        patch.object(rpm_controller.time, "monotonic", lambda: clock[0]),
        patch.object(rpm_controller.time, "sleep", fake_sleep),
    ):
        controller = RPMController(max_rpm=1)
        try:
            assert controller.check_or_wait()
            clock[0] += 59.0  # limit hit 59s into the window
            assert controller.check_or_wait()
            assert sleeps == [1.0]
            # The waiter starts a fresh window with itself counted.
            clock[0] += 59.0
            assert controller.check_or_wait()
            assert sleeps == [1.0, 1.0]
        finally:
            controller.stop_rpm_counter()


def test_elapsed_window_rolls_over_without_waiting():
    clock = [1000.0]
    with (
        patch.object(rpm_controller.time, "monotonic", lambda: clock[0]),
        patch.object(
            rpm_controller.time,
            "sleep",
            side_effect=AssertionError("must not sleep"),
        ),
    ):
        controller = RPMController(max_rpm=1)
        try:
            assert controller.check_or_wait()
            clock[0] += 61.0
            assert controller.check_or_wait()
        finally:
            controller.stop_rpm_counter()
