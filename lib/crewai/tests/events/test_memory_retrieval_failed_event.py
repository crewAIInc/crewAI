"""A failed memory recall must be visible on the console, not just in telemetry."""

from __future__ import annotations

import pytest

from crewai.events import MemoryRetrievalFailedEvent


@pytest.fixture
def console_listener(monkeypatch):
    from crewai.events.event_bus import crewai_event_bus
    from crewai.events.event_listener import EventListener
    from crewai.events.utils.console_formatter import ConsoleFormatter

    crewai_event_bus.flush()
    with crewai_event_bus.scoped_handlers():
        listener = EventListener()
        monkeypatch.setattr(listener, "formatter", ConsoleFormatter(verbose=True))
        listener.setup_listeners(crewai_event_bus)
        try:
            yield listener
        finally:
            crewai_event_bus.flush()


def test_memory_retrieval_failed_event_prints_a_console_panel(
    monkeypatch, capsys, console_listener
):
    from crewai.events.event_bus import crewai_event_bus

    monkeypatch.setenv("CREWAI_TRACING_ENABLED", "false")
    monkeypatch.setenv("CI", "false")
    capsys.readouterr()
    crewai_event_bus.emit(
        console_listener,
        event=MemoryRetrievalFailedEvent(
            task_id="task-1",
            agent_role="Narrator",
            error="embedding provider unreachable",
        ),
    )
    crewai_event_bus.flush()

    output = capsys.readouterr().out
    assert "Memory Retrieval Failed" in output
    assert "Narrator" in output
    assert "embedding provider unreachable" in output
    assert "Continuing without memory" in output
