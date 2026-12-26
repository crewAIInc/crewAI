"""Controls request rate limiting for API calls."""

import threading
import time

from pydantic import BaseModel, Field, PrivateAttr, model_validator
from typing_extensions import Self

from crewai.utilities.logger import Logger


_WINDOW_SECONDS = 60.0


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
    _shutdown_event: "threading.Event | None" = PrivateAttr(default=None)
    _generation: int = PrivateAttr(default=0)
    _window_end: float = PrivateAttr(default=0.0)

    @model_validator(mode="after")
    def reset_counter(self) -> Self:
        """Resets the RPM counter and starts the window if max_rpm is set.

        Returns:
            The instance of the RPMController.
        """
        if self.max_rpm is not None and not self._shutdown_flag:
            self._lock = threading.Lock()
            self._shutdown_event = threading.Event()
            self._reset_request_count()
        return self

    def check_or_wait(self) -> bool:
        """Checks if a new request can be made based on the RPM limit.

        When the limit is reached, waits (without holding the lock) for the
        current window to end, then re-checks. Concurrent waiters therefore
        share one window rollover instead of queueing a full minute each.

        Returns:
            True if a new request can be made, False otherwise.
        """
        if self.max_rpm is None or self._lock is None:
            return True
        limit = max(self.max_rpm, 1)

        while True:
            with self._lock:
                if self._shutdown_flag:
                    return True
                self._roll_window_if_expired()
                if self._current_rpm < limit:
                    self._current_rpm += 1
                    return True
                generation = self._generation

            self.logger.log(
                "info", "Max RPM reached, waiting for next minute to start."
            )
            self._wait_for_next_minute()

            with self._lock:
                if self._shutdown_flag:
                    return True
                if generation == self._generation:
                    # Nobody rolled the window while we waited (the wait
                    # itself marks the minute as over), so do it here.
                    # Waiters from the same window that lose this race see
                    # a newer generation and re-check instead of resetting
                    # the count out from under the waiter that won.
                    self._current_rpm = 0
                    self._generation += 1
                    self._window_end = time.monotonic() + _WINDOW_SECONDS
                if self._current_rpm < limit:
                    self._current_rpm += 1
                    return True
            # Another waiter took the new window's slots; wait again.

    def stop_rpm_counter(self) -> None:
        """Stops the RPM counter, cancels timers and releases any waiters."""
        self._shutdown_flag = True
        if self._shutdown_event is not None:
            self._shutdown_event.set()
        if self._timer:
            self._timer.cancel()
            self._timer = None

    def _roll_window_if_expired(self) -> None:
        """Reset the count if the current window has ended. Lock must be held."""
        now = time.monotonic()
        if now >= self._window_end:
            self._current_rpm = 0
            self._generation += 1
            self._window_end = now + _WINDOW_SECONDS

    def _wait_for_next_minute(self) -> None:
        remaining = max(self._window_end - time.monotonic(), 0.0)
        if self._shutdown_event is not None:
            self._shutdown_event.wait(timeout=remaining)
        else:
            time.sleep(remaining)

    def _reset_request_count(self) -> None:
        if self._lock:
            with self._lock:
                self._current_rpm = 0
                self._generation += 1
                self._window_end = time.monotonic() + _WINDOW_SECONDS
        else:
            self._current_rpm = 0
            self._generation += 1
            self._window_end = time.monotonic() + _WINDOW_SECONDS
