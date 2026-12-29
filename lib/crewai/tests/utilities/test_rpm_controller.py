from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import crewai.utilities.rpm_controller as rpm_controller
import pytest
from crewai.utilities.rpm_controller import RPMController


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def monotonic(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeTimer:
    instances: list[FakeTimer] = []

    def __init__(self, interval: float, function: Callable[[], None]) -> None:
        self.interval = interval
        self.function = function
        self.daemon = False
        self.started = False
        self.cancelled = False
        self.__class__.instances.append(self)

    def start(self) -> None:
        self.started = True

    def cancel(self) -> None:
        self.cancelled = True

    def fire(self) -> None:
        if self.started and not self.cancelled:
            self.cancelled = True
            self.function()

    @classmethod
    def active_count(cls) -> int:
        return sum(timer.started and not timer.cancelled for timer in cls.instances)


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    FakeTimer.instances = []
    fake_clock = FakeClock()
    monkeypatch.setattr(rpm_controller.time, "monotonic", fake_clock.monotonic)
    monkeypatch.setattr(rpm_controller.threading, "Timer", FakeTimer)
    return fake_clock


def test_periodic_reset_preserves_normal_rpm_behavior(clock: FakeClock) -> None:
    controller = RPMController(max_rpm=2)

    assert controller.check_or_wait()
    assert controller.check_or_wait()
    assert controller._current_rpm == 2

    timer = FakeTimer.instances[-1]
    clock.advance(60)
    timer.fire()

    assert controller._current_rpm == 0
    assert controller._window_started_at == clock.now
    assert FakeTimer.active_count() == 1


def test_immediate_resume_preserves_remaining_window(clock: FakeClock) -> None:
    controller = RPMController(max_rpm=1)
    controller.check_or_wait()
    controller.stop_rpm_counter()
    clock.advance(10)

    with patch.object(RPMController, "_wait_for_next_minute", autospec=True) as wait:
        assert controller.check_or_wait()

    assert wait.call_count == 1
    assert controller._current_rpm == 1
    assert controller._timer is not None
    assert controller._timer.interval == 50
    assert not controller._shutdown_flag


def test_resume_after_window_expires_does_not_wait(clock: FakeClock) -> None:
    controller = RPMController(max_rpm=1)
    controller.check_or_wait()
    controller.stop_rpm_counter()
    clock.advance(61)

    with patch.object(RPMController, "_wait_for_next_minute", autospec=True) as wait:
        assert controller.check_or_wait()

    assert wait.call_count == 0
    assert controller._current_rpm == 1
    assert controller._timer is not None
    assert controller._timer.interval == 60
    assert not controller._shutdown_flag


def test_concurrent_resume_creates_only_one_timer(clock: FakeClock) -> None:
    controller = RPMController(max_rpm=8)
    controller.stop_rpm_counter()
    barrier = threading.Barrier(8)

    def check() -> bool:
        barrier.wait()
        return controller.check_or_wait()

    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(lambda _: check(), range(8)))

    assert all(results)
    assert controller._current_rpm == 8
    assert FakeTimer.active_count() == 1


def test_repeated_stop_is_idempotent(clock: FakeClock) -> None:
    controller = RPMController(max_rpm=1)

    controller.stop_rpm_counter()
    controller.stop_rpm_counter()

    assert controller._timer is None
    assert controller._shutdown_flag
    assert FakeTimer.active_count() == 0


def test_unlimited_controller_keeps_existing_behavior(clock: FakeClock) -> None:
    controller = RPMController(max_rpm=None)
    controller.stop_rpm_counter()

    assert all(controller.check_or_wait() for _ in range(3))
    assert controller._current_rpm == 0
    assert controller._timer is None
    assert FakeTimer.active_count() == 0
