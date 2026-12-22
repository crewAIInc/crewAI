"""Tests that flush() waits for every handler emit() dispatched."""

import threading

from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.memory_events import MemorySaveFailedEvent


def test_flush_waits_for_sync_handlers_when_async_handlers_exist() -> None:
    started = threading.Event()
    release = threading.Event()
    done: list[str] = []

    def sync_handler(source: object, event: MemorySaveFailedEvent) -> None:
        started.set()
        release.wait(5)
        done.append("sync")

    async def async_handler(source: object, event: MemorySaveFailedEvent) -> None:
        done.append("async")

    with crewai_event_bus.scoped_handlers():
        crewai_event_bus.register_handler(MemorySaveFailedEvent, sync_handler)
        crewai_event_bus.register_handler(MemorySaveFailedEvent, async_handler)
        crewai_event_bus.emit(
            object(),
            MemorySaveFailedEvent(value="x", error="e", source_type="t"),
        )
        assert started.wait(5)
        # Let the sync handler finish shortly after flush() starts waiting.
        threading.Timer(0.3, release.set).start()
        try:
            assert crewai_event_bus.flush(timeout=5) is True
            assert "sync" in done
            assert "async" in done
        finally:
            release.set()
            crewai_event_bus.flush(timeout=5)
