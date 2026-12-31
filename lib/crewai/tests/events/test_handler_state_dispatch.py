"""Handlers that accept the runtime state only as a keyword still run.

Counting parameters made the bus pass ``state`` positionally to
``(source, event, *, state)`` and ``(source, event, **kwargs)`` handlers,
so they raised ``TypeError`` and never ran.
"""

from typing import Any

import pytest

from crewai.events.base_events import BaseEvent
from crewai.events.event_bus import crewai_event_bus
from crewai.events.utils.handlers import is_call_handler_safe


class DispatchEvent(BaseEvent):
    pass


def test_keyword_only_state_handler_receives_state() -> None:
    seen: list[Any] = []

    def handler(source: object, event: BaseEvent, *, state: Any = None) -> None:
        seen.append(state)

    error = is_call_handler_safe(handler, "src", DispatchEvent(type="x"), "STATE")

    assert error is None
    assert seen == ["STATE"]


def test_kwargs_handler_receives_state_as_keyword() -> None:
    seen: list[dict[str, Any]] = []

    def handler(source: object, event: BaseEvent, **kwargs: Any) -> None:
        seen.append(kwargs)

    error = is_call_handler_safe(handler, "src", DispatchEvent(type="x"), "STATE")

    assert error is None
    assert seen == [{"state": "STATE"}]


def test_positional_and_two_arg_handlers_unchanged() -> None:
    seen: list[Any] = []

    def positional(source: object, event: BaseEvent, state: Any = None) -> None:
        seen.append(("positional", state))

    def two_arg(source: object, event: BaseEvent) -> None:
        seen.append(("two_arg", None))

    event = DispatchEvent(type="x")
    assert is_call_handler_safe(positional, "src", event, "STATE") is None
    assert is_call_handler_safe(two_arg, "src", event, "STATE") is None
    assert seen == [("positional", "STATE"), ("two_arg", None)]


@pytest.mark.asyncio
async def test_async_keyword_only_state_handler_runs() -> None:
    seen: list[Any] = []

    with crewai_event_bus.scoped_handlers():

        @crewai_event_bus.on(DispatchEvent)
        async def handler(
            source: object, event: BaseEvent, *, state: Any = None
        ) -> None:
            seen.append(state)

        await crewai_event_bus.aemit("src", DispatchEvent(type="x"))

    assert len(seen) == 1
