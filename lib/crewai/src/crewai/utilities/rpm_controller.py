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
    _window_start: float = PrivateAttr(default=0.0)
    _timer: "threading.Timer | None" = PrivateAttr(default=None)
    _lock: "threading.Lock | None" = PrivateAttr(default=None)
    _shutdown_flag: bool = PrivateAttr(default=False)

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

    def check_or_wait(self) -> bool:
        """Checks if a new request can be made based on the RPM limit.

        Returns:
            True if a new request can be made, False otherwise.
        """
        if self.max_rpm is None:
            return True

        def _check_and_increment() -> bool:
            if self.max_rpm is None:
                return True
            elapsed = time.monotonic() - self._window_start
            if elapsed >= 60.0:
                # The window already rolled over (the timer may lag).
                self._start_window()
                elapsed = 0.0
            if self._current_rpm < self.max_rpm:
                self._current_rpm += 1
                return True
            self.logger.log(
                "info", "Max RPM reached, waiting for next minute to start."
            )
            # Sleep only what is left of this window, not a full minute.
            self._wait_for_next_minute(max(0.0, 60.0 - elapsed))
            self._start_window()
            self._current_rpm = 1
            return True

        if self._lock:
            with self._lock:
                return _check_and_increment()
        else:
            return _check_and_increment()

    def stop_rpm_counter(self) -> None:
        """Stops the RPM counter and cancels any active timers."""
        self._shutdown_flag = True
        if self._timer:
            self._timer.cancel()
            self._timer = None

    def _wait_for_next_minute(self, seconds: float = 60.0) -> None:
        time.sleep(seconds)
        self._current_rpm = 0

    def _start_window(self) -> None:
        """Begin a fresh minute window. Caller holds the lock (or is init)."""
        self._current_rpm = 0
        self._window_start = time.monotonic()
        if self._timer:
            self._timer.cancel()
        if not self._shutdown_flag:
            # The timer carries its window's start so a stale timer (from a
            # window a waiter already rolled over) cannot zero the new one.
            self._timer = threading.Timer(
                60.0, self._reset_request_count, args=(self._window_start,)
            )
            self._timer.daemon = True
            self._timer.start()

    def _reset_request_count(self, window_start: float | None = None) -> None:
        def _reset() -> None:
            if window_start is not None and window_start != self._window_start:
                return
            self._start_window()

        if self._lock:
            with self._lock:
                _reset()
        else:
            _reset()
