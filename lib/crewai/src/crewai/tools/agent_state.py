from collections.abc import Callable
from contextvars import ContextVar
import json
import re
from typing import Any

from pydantic import BaseModel
from pydantic_core import to_jsonable_python

from crewai.tools.base_tool import BaseTool, _never_cache_function
from crewai.utilities.string_utils import sanitize_tool_name
from crewai.utilities.types import LLMMessage


# Copied into tool threads with the rest of the context, so tools run in parallel
# or through MCP see the turn's state too.
_state_reader: ContextVar[Callable[[], BaseModel] | None] = ContextVar(
    "crewai_agent_state_reader", default=None
)
# Set by the conversational agent flow for one run of its agent: where a tool
# that needs approval records the call it was asked for, and the call a person
# answered (with what to tell the agent for a decline), which the run starts with.
_requested_calls: ContextVar[list[dict[str, Any]] | None] = ContextVar(
    "crewai_requested_tool_calls", default=None
)
_answered_call: ContextVar[tuple[dict[str, Any], str | None] | None] = ContextVar(
    "crewai_answered_tool_call", default=None
)
# Under the 20,000 characters of a review that AMP's chat shows, so the person
# approving a call always sees all of it.
_MAX_REVIEWED_CALL_CHARS = 16_000
_DATA_TAG = "application_data"


def _data_message(text: str) -> LLMMessage:
    """A user message holding ``text`` in the block the agent reads as data."""
    # Content can't close the block early.
    text = re.sub(f"</({_DATA_TAG})", r"<\\/\1", text, flags=re.IGNORECASE)
    return {"role": "user", "content": f"<{_DATA_TAG}>\n{text}\n</{_DATA_TAG}>"}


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


class _ApprovalStandIn(BaseTool):
    """Takes the calls of a tool that needs approval: records them, runs nothing."""

    tool: BaseTool

    def _run(self, **arguments: Any) -> str:
        requested = _requested_calls.get()
        if requested is None:
            return (
                f"{self.name} needs a person's approval, which this run can't "
                "ask for, so it did not run."
            )
        # Saved with the review as JSON, so record what JSON gives back.
        call = {"tool": self.name, "arguments": to_jsonable_python(arguments)}
        if len(json.dumps(call, ensure_ascii=False)) > _MAX_REVIEWED_CALL_CHARS:
            # A failed call doesn't end the run, so the model can shorten it.
            raise ValueError(
                f"This call is too long for a person to review. Keep it under "
                f"{_MAX_REVIEWED_CALL_CHARS} characters and call {self.name} again."
            )
        requested.append(call)
        return f"Waiting for the user to approve this call to {self.name}."


def _with_approval_stand_ins(tools: list[BaseTool], names: list[str]) -> list[BaseTool]:
    """The tools, with a stand-in for each one named, with or without its MCP server prefix."""
    listed = {sanitize_tool_name(name) for name in names}
    return [
        _ApprovalStandIn(
            name=tool.name,
            description=tool.description,
            args_schema=tool.args_schema,
            tool=tool,
            # Ends the run so the flow can ask; outside a turn the agent is told instead.
            result_as_answer=_requested_calls.get() is not None,
            # The loop answers a cached call without running the tool.
            cache_function=_never_cache_function,
        )
        if listed
        & {
            sanitize_tool_name(tool.name),
            sanitize_tool_name(getattr(tool, "original_tool_name", tool.name)),
        }
        else tool
        for tool in tools
    ]
