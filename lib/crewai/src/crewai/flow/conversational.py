"""Conversational types and helpers shared by ``Flow``.

This module hosts the **data shapes** — ``ConversationConfig``,
``RouterConfig``, ``ConversationState`` and its message types — plus the
``_conversational_only`` decorator used to gate built-in conversational
methods on the base ``Flow`` class. The methods themselves live on ``Flow``
directly.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeVar, cast
from uuid import uuid4
import warnings

from pydantic import BaseModel, ConfigDict, Field

from crewai.utilities.types import LLMMessage


ConversationMessageRole = Literal["user", "assistant", "system", "tool"]
ConversationEventVisibility = Literal["private", "public"]

F = TypeVar("F", bound=Callable[..., Any])

ANSWER_FROM_HISTORY_DEPRECATION_MESSAGE = (
    "`answer_from_history_prompt` and `answer_from_history_llm` are deprecated "
    "and will be removed in a future release. Use `ConversationConfig.llm` "
    "with the built-in `converse` route, or override `converse_turn()` for "
    "custom history behavior."
)


def _conversational_only(func: F) -> F:
    """Mark a method as part of the conversational built-in graph.

    Methods carrying this marker only register on a ``Flow`` subclass when
    ``conversational = True``. Subclasses that don't opt in see them as
    inert attributes — they don't fire and don't pollute the listener graph.
    """
    func.__conversational_only__ = True  # type: ignore[attr-defined]
    return func


@dataclass
class RouterConfig:
    """LLM router configuration for conversational ``Flow``.

    ``route_descriptions`` overrides the per-route descriptions used to build
    the router LLM's "available routes" catalog. Routes without an entry fall
    back to the handler's docstring first line (or, for built-in routes, the
    framework's canned description). ``prompt`` is reserved for domain
    policy/voice, not the route catalog — that's auto-built.
    """

    prompt: str | None = None
    response_format: type[BaseModel] | None = None
    llm: Any | None = None
    routes: Sequence[str] | None = None
    route_descriptions: dict[str, str] | None = None
    default_intent: str | None = "converse"
    fallback_intent: str | None = "converse"
    intent_field: str = "intent"

    def __post_init__(self) -> None:
        """Treat a single route name as one label during dispatch and export."""
        if isinstance(self.routes, str):
            self.routes = (self.routes,) if self.routes else ()


@dataclass
class ConversationConfig:
    """Class-level configuration for conversational ``Flow``.

    ``system_prompt`` defaults to the ``slices.conversational_system_prompt``
    translation when left as ``None``. Pass an empty string to opt out of any
    system prompt for ``converse_turn``.

    ``answer_from_history_prompt`` and ``answer_from_history_llm`` are
    deprecated. The built-in ``converse`` route already answers from canonical
    message history without tools; override ``converse_turn`` when a separate
    history policy is required.

    ``respect_context_window=True`` compacts built-in chat and router LLM
    requests using the model's shared summarizer, without changing the public
    transcript. A provider context-limit error gets one compact-and-retry
    attempt. Set it to ``False`` to send requests without this handling.

    Set ``trace_scope="turn"`` to finish each turn's trace automatically and
    correlate turns by session id. The conversation remains resumable with a
    persistence backend. When omitted, tracing keeps the existing deferred
    session lifecycle, including ``finalize_session_traces()``. An explicit
    ``trace_scope`` takes precedence over the legacy deferral flag.

    ``external_editable_state`` names the state fields a caller of a chat turn
    may set with ``handle_turn(..., state=...)`` or ``stream_turn``. The
    caller's value is applied at the start of each turn; everything else the
    caller sends is ignored. Fields of ``ConversationState`` cannot be listed.
    """

    system_prompt: str | None = None
    llm: Any | None = None
    router: RouterConfig | None = None
    answer_from_history_prompt: str | None = None
    default_intents: Sequence[str] | None = None
    intent_llm: Any | None = None
    answer_from_history_llm: Any | None = None
    visible_agent_outputs: Sequence[str] | Literal["all"] | None = None
    defer_trace_finalization: bool = True
    trace_scope: Literal["turn", "session"] | None = None
    respect_context_window: bool = True
    external_editable_state: Sequence[str] = ()

    def __post_init__(self) -> None:
        """Validate the config and warn about deprecated history routing."""
        if self.trace_scope not in (None, "turn", "session"):
            raise ValueError("trace_scope must be 'turn', 'session', or None")
        _reject_conversation_fields(self.external_editable_state)
        if (
            self.answer_from_history_prompt is not None
            or self.answer_from_history_llm is not None
        ):
            warnings.warn(
                ANSWER_FROM_HISTORY_DEPRECATION_MESSAGE,
                DeprecationWarning,
                stacklevel=3,
            )

    def __call__(self, flow_cls: type[Any]) -> type[Any]:
        """Use this config as a class decorator.

        Decorating a Flow also opts it into conversational mode. Every field
        here is consumed only by the conversational runtime, so a decorated Flow
        that was not conversational would silently discard its whole config:
        ``handle_turn()`` would return ``None`` without appending or raising.
        Setting ``conversational = True`` explicitly is still supported and is
        the way to opt in without a config.
        """
        flow_cls.conversational_config = self
        flow_cls.conversational = True
        return flow_cls


class ConversationMessage(BaseModel):
    """Canonical user-facing message shared across conversational turns."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    role: ConversationMessageRole
    content: str | list[dict[str, Any]] | None
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    files: dict[str, Any] | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentMessage(BaseModel):
    """Private per-agent message or scratch result."""

    role: ConversationMessageRole | str = "assistant"
    content: Any
    metadata: dict[str, Any] = Field(default_factory=dict)
    message_count: int | None = Field(
        default=None,
        description=(
            "How many conversation messages existed when this was recorded; "
            "build_agent_context places it after them. None places it last."
        ),
    )


class ConversationEvent(BaseModel):
    """Structured trace/event that is separate from user-visible messages."""

    type: str
    payload: dict[str, Any] = Field(default_factory=dict)
    agent_name: str | None = None
    visibility: ConversationEventVisibility = "private"


class ConversationState(BaseModel):
    """Structured state for conversational ``Flow``.

    ``messages`` is the canonical user-facing history. Agent/tool scratch work
    belongs in ``events`` or ``agent_threads`` unless explicitly made public.
    """

    id: str = Field(default_factory=lambda: str(uuid4()))
    messages: list[ConversationMessage] = Field(default_factory=list)
    current_user_message: str | None = None
    last_user_message: str | None = None
    last_intent: str | None = None
    ended: bool = False
    events: list[ConversationEvent] = Field(default_factory=list)
    agent_threads: dict[str, list[AgentMessage]] = Field(default_factory=dict)
    session_ready: bool = False


def _reject_conversation_fields(names: Sequence[str]) -> Sequence[str]:
    reserved = sorted(set(names).intersection(ConversationState.model_fields))
    if reserved:
        raise ValueError(
            "external_editable_state cannot list the conversation's own "
            f"fields: {', '.join(reserved)}"
        )
    return names


def message_to_llm_dict(message: Any) -> LLMMessage:
    """Coerce a stored ``ConversationMessage`` (or dict) into an ``LLMMessage``."""
    if isinstance(message, BaseModel):
        data = message.model_dump(exclude_none=True)
    elif isinstance(message, dict):
        data = dict(message)
    else:
        data = {"role": "user", "content": str(message)}

    return cast(
        LLMMessage,
        {key: value for key, value in data.items() if key != "metadata"},
    )


# A reply keeps the tool calls and results that led to it, so a later turn can
# reuse an ID or a figure a tool returned. They sit in the reply's metadata,
# out of the public transcript, and only the latest replies keep them.
_TOOL_MESSAGES = "tool_messages"
_KEPT_TOOL_REPLIES = 10
_WITHHELD_RESULT = "[Result withheld: this tool's output is not kept across turns.]"


def _tool_call_ids(message: LLMMessage) -> list[str]:
    if message.get("role") == "tool":
        call_id = message.get("tool_call_id")
        return [call_id] if call_id else []
    return [call["id"] for call in message.get("tool_calls") or [] if call.get("id")]


def _turn_tool_messages(
    output: Sequence[LLMMessage],
    history: Sequence[LLMMessage],
    withheld: Collection[str],
) -> list[LLMMessage]:
    """The tool calls and results a kickoff added, ready to store on its reply.

    ``withheld`` holds the ids of tool calls whose results are replaced with a
    placeholder.
    Only native tool calls are kept: their ids pair each call with its result,
    which providers require. A call message is kept with the results right
    after it only when each of its calls has exactly one result and no other
    call, in this kickoff or the history, has the same id.
    """
    from crewai.llms.cache import CACHE_BREAKPOINT_KEY

    exchanges: list[list[LLMMessage]] = []
    for message in output:
        if message.get("tool_calls"):
            exchanges.append([message])
        elif message.get("role") == "tool" and exchanges and exchanges[-1]:
            exchanges[-1].append(message)
        else:
            # A result that doesn't follow its call message answers nothing.
            exchanges.append([])
    known = {call_id for message in history for call_id in _tool_call_ids(message)}
    calls = Counter(
        call_id
        for exchange in exchanges
        if exchange
        for call_id in _tool_call_ids(exchange[0])
    )
    kept: list[LLMMessage] = []
    for exchange in exchanges:
        if not exchange:
            continue
        call, *results = exchange
        ids = _tool_call_ids(call)
        if (
            len(ids) != len(call.get("tool_calls") or [])
            or Counter(ids) != Counter(m.get("tool_call_id") for m in results)
            or any(calls[call_id] > 1 or call_id in known for call_id in ids)
        ):
            continue
        for message in exchange:
            stored = cast(
                LLMMessage,
                {
                    key: value
                    for key, value in message.items()
                    if key not in ("raw_tool_call_parts", CACHE_BREAKPOINT_KEY)
                },
            )
            if (
                message.get("role") == "tool"
                and message.get("tool_call_id") in withheld
            ):
                stored["content"] = _WITHHELD_RESULT
            kept.append(stored)
    return kept


def _forget_old_tool_messages(
    messages: Sequence[ConversationMessage | AgentMessage],
) -> None:
    """Drop the tool messages of all but the latest replies that keep them."""
    replies = [message for message in messages if _TOOL_MESSAGES in message.metadata]
    for message in replies[:-_KEPT_TOOL_REPLIES]:
        del message.metadata[_TOOL_MESSAGES]


__all__ = [
    "AgentMessage",
    "ConversationConfig",
    "ConversationEvent",
    "ConversationEventVisibility",
    "ConversationMessage",
    "ConversationMessageRole",
    "ConversationState",
    "RouterConfig",
    "_conversational_only",
    "message_to_llm_dict",
]
