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


def test_checkpoint_config_inside_scope_reregisters_checkpoint_handlers():
    # Automatic checkpoints ride on a lazily registered inline handler.
    # Scoping removes it, so resolving a CheckpointConfig inside the
    # scope must bring it back or checkpoints silently stop firing.
    from crewai.events.types.flow_events import MethodExecutionFinishedEvent
    from crewai.state.checkpoint_config import CheckpointConfig
    from crewai.state.checkpoint_listener import _on_any_event

    def checkpoint_handler_registered() -> bool:
        handlers = crewai_event_bus._inline_handlers.get(
            MethodExecutionFinishedEvent, frozenset()
        )
        return _on_any_event in handlers

    CheckpointConfig()
    assert checkpoint_handler_registered()

    with crewai_event_bus.scoped_handlers():
        assert not checkpoint_handler_registered()
        CheckpointConfig()
        assert checkpoint_handler_registered()

    assert checkpoint_handler_registered()
