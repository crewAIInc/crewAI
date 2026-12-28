"""Handler utility functions for event processing."""

import functools
import inspect
from typing import Any

from typing_extensions import TypeIs

from crewai.events.base_events import BaseEvent
from crewai.events.types.event_bus_types import AsyncHandler, SyncHandler


@functools.lru_cache(maxsize=256)
def _get_param_count_cached(handler: Any) -> int:
    return len(inspect.signature(handler).parameters)


def _get_param_count(handler: Any) -> int:
    """Return the number of parameters a handler accepts, with caching.

    Falls back to uncached introspection for unhashable handlers
    like functools.partial.
    """
    try:
        return _get_param_count_cached(handler)
    except TypeError:
        return len(inspect.signature(handler).parameters)


@functools.lru_cache(maxsize=256)
def _get_state_passing_cached(handler: Any) -> str:
    parameters = list(inspect.signature(handler).parameters.values())
    positional = [
        parameter
        for parameter in parameters
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) >= 3:
        return "positional"
    if len(positional) < 2:
        return "none"
    # ``(source, event, *, state)`` and ``(source, event, **kwargs)`` accept
    # the state, but only as a keyword: counting parameters alone made the
    # bus pass it positionally, so such handlers raised TypeError and never
    # ran. A keyword-only ``state`` wins over ``*args`` for the same reason.
    if any(
        parameter.kind is inspect.Parameter.KEYWORD_ONLY and parameter.name == "state"
        for parameter in parameters
    ):
        return "keyword"
    if (
        any(
            parameter.kind is inspect.Parameter.VAR_POSITIONAL
            for parameter in parameters
        )
        and len(parameters) >= 3
    ):
        return "positional"
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters):
        return "keyword"
    return "none"


def _call_handler(handler: Any, source: Any, event: BaseEvent, state: Any) -> Any:
    """Call a handler with the state in the form its signature accepts."""
    try:
        passing = _get_state_passing_cached(handler)
    except TypeError:
        # Unhashable handler, like functools.partial: introspect uncached.
        passing = _get_state_passing_cached.__wrapped__(handler)
    if passing == "positional":
        return handler(source, event, state)
    if passing == "keyword":
        return handler(source, event, state=state)
    return handler(source, event)


def is_async_handler(
    handler: Any,
) -> TypeIs[AsyncHandler]:
    """Type guard to check if handler is an async handler.

    Args:
        handler: The handler to check

    Returns:
        True if handler is an async coroutine function
    """
    try:
        if inspect.iscoroutinefunction(handler) or (
            callable(handler) and inspect.iscoroutinefunction(handler.__call__)
        ):
            return True
    except AttributeError:
        return False

    if isinstance(handler, functools.partial) and inspect.iscoroutinefunction(
        handler.func
    ):
        return True

    return False


def is_call_handler_safe(
    handler: SyncHandler,
    source: Any,
    event: BaseEvent,
    state: Any = None,
) -> Exception | None:
    """Safely call a single handler and return any exception.

    Args:
        handler: The handler function to call
        source: The object that emitted the event
        event: The event instance
        state: Optional RuntimeState passed as third arg if handler accepts it

    Returns:
        Exception if handler raised one, None otherwise
    """
    try:
        _call_handler(handler, source, event, state)
        return None
    except Exception as e:
        return e
