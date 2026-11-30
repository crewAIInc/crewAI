"""The reported memory retrieval duration must not follow the wall clock."""

from __future__ import annotations

import time as real_time
from unittest.mock import MagicMock, patch

from crewai import Agent, Task
from crewai.events import crewai_event_bus
from crewai.events.types.memory_events import MemoryRetrievalCompletedEvent


class JumpedBackClock:
    """Wall clock stepping back a second per read, monotonic time left alone."""

    def __init__(self) -> None:
        self._wall = 1_000.0

    def time(self) -> float:
        self._wall -= 1.0
        return self._wall

    def perf_counter(self) -> float:
        return real_time.perf_counter()

    def __getattr__(self, name: str):
        return getattr(real_time, name)


def test_retrieval_time_is_not_measured_with_the_wall_clock() -> None:
    """A backwards clock correction must not produce a negative duration.

    The duration is elapsed time, so it has to come from a clock that cannot be
    stepped. With ``time.time()`` an NTP correction or a resume from sleep between
    the two reads makes ``retrieval_time_ms`` negative, and every consumer of the
    completed event then reports a negative memory retrieval latency.
    """
    emitted: list[object] = []
    agent = Agent(role="researcher", goal="research", backstory="experienced")
    agent.memory = MagicMock()
    agent.memory.recall.return_value = []
    task = Task(description="look it up", expected_output="an answer")

    # Spy on the bus instead of subscribing: delivery is asynchronous, and a
    # scoped subscription would have to flush (and flush reaches for telemetry).
    with patch.object(crewai_event_bus, "emit", side_effect=lambda *_, **kwargs: emitted.append(kwargs.get("event"))):
        with patch("crewai.agent.core.time", JumpedBackClock()):
            agent._retrieve_memory_context(task, "prompt")  # pylint: disable=protected-access

    completed = [event for event in emitted if isinstance(event, MemoryRetrievalCompletedEvent)]
    assert completed, f"expected a completed event, got {[type(event).__name__ for event in emitted]}"
    assert completed[-1].retrieval_time_ms >= 0
