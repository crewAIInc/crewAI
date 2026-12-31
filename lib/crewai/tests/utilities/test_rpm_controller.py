"""Tests for RPMController waiting behavior."""

import threading
import time

from crewai.utilities.rpm_controller import RPMController


def test_waiters_do_not_hold_the_lock_while_waiting(monkeypatch) -> None:
    """Concurrent callers at the limit wait together, not a minute each."""
    controller = RPMController(max_rpm=1)
    assert controller.check_or_wait() is True

    lock_held_during_wait: list[bool] = []
    waiters_inside = threading.Barrier(3, timeout=5)
    calls = 0
    calls_lock = threading.Lock()

    def fake_wait() -> None:
        nonlocal calls
        assert controller._lock is not None
        lock_held_during_wait.append(controller._lock.locked())
        with calls_lock:
            calls += 1
            first_round = calls <= 3
        if first_round:
            # All three waiters must be able to be inside the wait at once;
            # if the lock were held while waiting this barrier would time out.
            waiters_inside.wait()
        time.sleep(0.01)

    monkeypatch.setattr(controller, "_wait_for_next_minute", fake_wait)

    threads = [
        threading.Thread(target=controller.check_or_wait) for _ in range(3)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert all(not thread.is_alive() for thread in threads)
    assert lock_held_during_wait
    assert not any(lock_held_during_wait)
    controller.stop_rpm_counter()


def test_stop_releases_current_waiters() -> None:
    controller = RPMController(max_rpm=1)
    assert controller.check_or_wait() is True

    result: list[bool] = []
    waiter = threading.Thread(
        target=lambda: result.append(controller.check_or_wait())
    )
    waiter.start()
    time.sleep(0.1)  # let the waiter reach the rate-limit wait
    controller.stop_rpm_counter()
    waiter.join(timeout=5)

    assert not waiter.is_alive()
    assert result == [True]


def test_expired_window_resets_count_without_waiting() -> None:
    controller = RPMController(max_rpm=1)
    assert controller.check_or_wait() is True
    controller._window_end = time.monotonic() - 1  # window already over
    assert controller.check_or_wait() is True
    controller.stop_rpm_counter()


def test_no_limit_never_waits() -> None:
    controller = RPMController(max_rpm=None)
    assert controller.check_or_wait() is True
