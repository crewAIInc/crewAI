"""Controls request rate limiting for API calls."""

import threading
import time

from pydantic import BaseModel, Field, PrivateAttr, model_validator
from typing_extensions import Self

from crewai.utilities.logger import Logger


class RPMController(BaseModel):
    """Manages requests per minute limiting."""

    max_rpm: int | None = Field(
        default=None,
        description="Maximum requests per minute. If None, no limit is applied.",
    )
    logger: Logger = Field(default_factory=lambda: Logger(verbose=False))
    _current_rpm: int = PrivateAttr(default=0)
    _timer: "threading.Timer | None" = PrivateAttr(default=None)
    _lock: "threading.Lock | None" = PrivateAttr(default=None)
    _shutdown_flag: bool = PrivateAttr(default=False)
    _window_started_at: float = PrivateAttr(default=0.0)

    @model_validator(mode="after")
    def reset_counter(self) -> Self:
        """Resets the RPM counter and starts the timer if max_rpm is set.

        Returns:
            The instance of the RPMController.
        """
        if self.max_rpm is not None:
            if not self._shutdown_flag:
                self._lock = threading.Lock()
                self._reset_request_count()
        return self

    def _ensure_timer_running(self) -> None:
        """Ensure the reset timer is running while preserving the current window."""
        if not self._shutdown_flag:
            return

        now = time.monotonic()
        elapsed = now - self._window_started_at
        if elapsed >= 60.0:
            self._current_rpm = 0
            self._window_started_at = now
            delay = 60.0
        else:
            delay = 60.0 - elapsed

        self._shutdown_flag = False
        self._timer = threading.Timer(delay, self._reset_request_count)
        self._timer.daemon = True
        self._timer.start()

    def check_or_wait(self) -> bool:
        """Checks if a new request can be made based on the RPM limit.

        Returns:
            True if a new request can be made, False otherwise.
        """
        if self.max_rpm is None:
            return True

        def _check_and_increment() -> bool:
            if self.max_rpm is not None and self._current_rpm < self.max_rpm:
                self._current_rpm += 1
                return True
            if self.max_rpm is not None:
                self.logger.log(
                    "info", "Max RPM reached, waiting for next minute to start."
                )
                self._wait_for_next_minute()
                self._current_rpm = 1
                return True
            return True

        if self._lock:
            with self._lock:
                self._ensure_timer_running()
                return _check_and_increment()
        else:
            return _check_and_increment()

    def stop_rpm_counter(self) -> None:
        """Stops the RPM counter and cancels any active timers."""

        def _stop() -> None:
            self._shutdown_flag = True
            if self._timer:
                self._timer.cancel()
                self._timer = None

        if self._lock:
            with self._lock:
                _stop()
        else:
            _stop()

    def _wait_for_next_minute(self) -> None:
        time.sleep(60)
        self._current_rpm = 0
        self._window_started_at = time.monotonic()

    def _reset_request_count(self) -> None:
        def _reset() -> None:
            self._current_rpm = 0
            self._window_started_at = time.monotonic()
            if not self._shutdown_flag:
                self._timer = threading.Timer(60.0, self._reset_request_count)
                self._timer.daemon = True
                self._timer.start()

        if self._lock:
            with self._lock:
                _reset()
        else:
            _reset()
