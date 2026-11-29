from collections.abc import Callable
from contextvars import ContextVar

from pydantic import BaseModel


# Copied into tool threads with the rest of the context, so tools run in parallel
# or through MCP see the turn's state too.
_state_reader: ContextVar[Callable[[], BaseModel] | None] = ContextVar(
    "crewai_agent_state_reader", default=None
)


def current_state() -> BaseModel:
    """Return a copy of the state of the conversation a tool is running in.

    The copy is read when called, so it includes changes the agent made earlier
    in the turn, and fields hidden from the agent. Changing it changes nothing.

    Raises:
        RuntimeError: If called outside a turn of a conversational Agent that
            declares a ``state``.
    """
    read = _state_reader.get()
    if read is None:
        raise RuntimeError(
            "current_state() is only available to tools during a turn of a "
            "conversational Agent that declares a state"
        )
    return read()
