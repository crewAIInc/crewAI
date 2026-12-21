"""Tests that scoped_handlers isolates inline handlers too."""

from crewai.events import crewai_event_bus
from crewai.events.base_events import BaseEvent


class ScopedInlineTestEvent(BaseEvent):
    type: str = "scoped_inline_test_event"


def test_scoped_handlers_isolates_inline_handlers():
    calls: list[str] = []

    def inline_handler(source, event):
        calls.append("inline")

    def temp_inline_handler(source, event):
        calls.append("temp")

    crewai_event_bus._register_inline_handler(ScopedInlineTestEvent, inline_handler)
    try:
        with crewai_event_bus.scoped_handlers():
            crewai_event_bus.emit("test", ScopedInlineTestEvent())
            assert calls == []

            crewai_event_bus._register_inline_handler(
                ScopedInlineTestEvent, temp_inline_handler
            )
            crewai_event_bus.emit("test", ScopedInlineTestEvent())
            assert calls == ["temp"]

        # Original inline handler restored, temp one gone.
        crewai_event_bus.emit("test", ScopedInlineTestEvent())
        assert calls == ["temp", "inline"]
    finally:
        crewai_event_bus.off(ScopedInlineTestEvent, inline_handler)
        crewai_event_bus.off(ScopedInlineTestEvent, temp_inline_handler)
