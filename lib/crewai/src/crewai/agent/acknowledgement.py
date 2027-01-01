"""One short line to the person at the start of a chat turn that will take a while.

It is written beside the run, by a call of its own to the model the run uses, and the
run never sees it: asked to write it itself, a model does more work than it would have.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar, copy_context
from copy import copy
import logging
from threading import Event, Thread
from typing import TYPE_CHECKING, Any, Final, Literal, cast

from pydantic import BaseModel, Field

from crewai.agent.llm_routing import (
    _TIMEOUT_SECONDS,
    _WAIT_OPTIONS,
    _WAIT_QUESTION,
    _view,
)
from crewai.events.base_events import BaseEvent
from crewai.events.event_bus import crewai_event_bus
from crewai.events.types.llm_events import LLMStreamChunkEvent
from crewai.llms.base_llm import (
    BaseLLM,
    call_stream_override,
    count_run_usage,
    llm_call_context,
)
from crewai.types.usage_metrics import UsageMetrics


if TYPE_CHECKING:
    from crewai.agent.core import Agent
    from crewai.utilities.types import LLMMessage


_logger = logging.getLogger(__name__)

# The ``response_id`` of the line's stream chunk, for a reader that tells it from the answer.
ACKNOWLEDGEMENT: Final = "acknowledgement"

_VOICE: Final = (
    "You are the voice of the agent described below. It has just started on the last "
    "message"
)
_HOW: Final = (
    "so they know it was understood and is being looked at. You don't know "
    "yet how the agent will go about it, so keep it light and don't commit to steps, "
    'places or results: "Let me look into where the Acme deal stands." rather than '
    "\"I'll check your calendar, then your email.\" Under 15 words, in the person's "
    "language, no greeting. The agent has what it needs and answers the message itself, "
    "so don't answer it or ask anything."
)
_PROMPT: Final = (
    f"{_VOICE}, which will take it a while. Write the one short line the person sees "
    f"meanwhile, {_HOW}"
)
_DECIDE_PROMPT: Final = (
    f"{_VOICE}. First decide: {_WAIT_QUESTION} If not, answer no and leave the line "
    f"empty. If so, answer yes and write that line: {_HOW}"
)

# Characters: about twice what 15 words take. A longer line is left out.
_MAX_LINE: Final = 200

# Set to the turn's own event in the turn's context, which its model calls run in.
_answering: ContextVar[Event | None] = ContextVar("crewai_turn_answering", default=None)


class _Acknowledgement(BaseModel):
    line: str = Field(
        description="The one short line the person sees while the agent works."
    )


class _DecidedAcknowledgement(BaseModel):
    wait: Literal["yes", "no"] = Field(
        description=" ".join(f"{name}: {note}" for name, note in _WAIT_OPTIONS.items())
    )
    line: str = Field(
        description="When wait is yes, the one short line the person sees while the "
        "agent works. Empty when wait is no."
    )


@contextmanager
def acknowledging(agent: Agent, request: list[LLMMessage]) -> Iterator[UsageMetrics]:
    """Streams the line while the turn inside runs, when the turn takes a while.

    The line is left out once the turn has started to answer or is over, and a turn
    never waits for it or fails because of it. Yields what writing it has cost so far.
    """
    spent = UsageMetrics()
    llm = agent.llm
    if (
        agent._takes_a_while is False
        or not isinstance(llm, BaseLLM)
        or not llm._effective_stream()
        # It could not give the structured answer that is asked for here.
        or not getattr(llm, "supports_function_calling", lambda: False)()
    ):
        yield spent
        return

    answering = Event()

    def on_chunk(_: Any, event: BaseEvent) -> None:
        if (
            isinstance(event, LLMStreamChunkEvent)
            and event.chunk
            and not event.tool_call
            and _answering.get() is answering
        ):
            answering.set()

    def acknowledge() -> None:
        try:
            own = _own_copy(llm)
            with count_run_usage(own) as used:
                try:
                    line = _write(agent, own, request)
                finally:
                    spent.add_usage_metrics(used)
        except Exception as e:
            _logger.warning("Could not acknowledge the message: %s", e)
            return
        if line and not answering.is_set():
            with llm_call_context():
                # A blank line after it, for a reader that joins all the text.
                llm._emit_stream_chunk_event(
                    f"{line}\n\n", from_agent=agent, response_id=ACKNOWLEDGEMENT
                )

    token = _answering.set(answering)
    crewai_event_bus.register_handler(LLMStreamChunkEvent, on_chunk)
    try:
        Thread(
            target=copy_context().run,
            args=(acknowledge,),
            name="crewai-acknowledgement",
            daemon=True,
        ).start()
        yield spent
    finally:
        answering.set()
        crewai_event_bus.off(LLMStreamChunkEvent, on_chunk)
        _answering.reset(token)


def _own_copy(llm: BaseLLM) -> BaseLLM:
    """``llm`` for the line alone: outside its response chain, without the tools its
    provider runs by itself, and giving up early.

    A model's own limit is minutes, with retries, for a line that is of no use by then.
    """
    own: Any = copy(llm)
    # Azure's Responses API runs on a model inside this one, which holds the chain.
    if inner := getattr(own, "_responses_delegate", None):
        own._responses_delegate = _own_copy(inner)
    for reset in ("reset_chain", "reset_reasoning_chain"):
        getattr(own, reset, lambda: None)()
    # reset_chain clears automatic chaining, not an explicitly supplied ID.
    if hasattr(own, "previous_response_id"):
        own.previous_response_id = None
    if getattr(own, "builtin_tools", None):
        own.builtin_tools = None
    own.additional_params = {
        name: value
        for name, value in own.additional_params.items()
        if name not in ("tools", "tool_choice", "previous_response_id")
    }
    if hasattr(own, "timeout"):
        own.timeout = min(own.timeout or _TIMEOUT_SECONDS, _TIMEOUT_SECONDS)
        client: Any = getattr(own, "_client", None)
        # Built with the model's own limit; this keeps its connections.
        if hasattr(client, "with_options"):
            own._client = client.with_options(timeout=own.timeout, max_retries=0)
    return cast(BaseLLM, own)


def _write(agent: Agent, llm: BaseLLM, request: list[LLMMessage]) -> str:
    """The line, or nothing when the model finds that the turn won't take a while."""
    # Several models: the call that picked this one has already said it takes a while.
    decided = agent._takes_a_while is not None
    shape = _Acknowledgement if decided else _DecidedAcknowledgement
    messages: list[LLMMessage] = [
        {"role": "system", "content": _PROMPT if decided else _DECIDE_PROMPT},
        {"role": "user", "content": _view(agent, request)},
    ]
    # Streamed, its JSON would reach the person.
    with call_stream_override(llm, False):
        response = llm.call(messages, response_model=shape, from_agent=agent)
    if isinstance(response, str):
        response = shape.model_validate_json(response)
    if isinstance(response, _DecidedAcknowledgement) and response.wait == "no":
        return ""
    # A structured answer doesn't reach the hooks that check and redact what is said.
    line = llm._invoke_after_llm_call_hooks(messages, response.line, agent)
    line = " ".join(line.split())
    if len(line) > _MAX_LINE:
        raise ValueError(f"the line has {len(line)} characters")
    return line
