"""Static conversational Flow definition models.

This module is part of the serializable Flow Definition contract. It should
only contain static data shapes. Conversational runtime behavior lives in
``crewai.flow.conversational_mixin``.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, Field

from crewai.flow.conversational import _reject_conversation_fields
from crewai.project.crew_definition import PythonReferenceDefinition


class FlowConversationalRouterDefinition(BaseModel):
    """Static conversational router configuration."""

    prompt: str | None = None
    response_format: PythonReferenceDefinition | None = Field(
        default=None,
        description=(
            "Optional Python reference to a Pydantic model for the routing "
            "decision. Omit it and the framework synthesizes one from the "
            "route labels."
        ),
        examples=[{"python": "my_project.schemas.ConversationRoute"}],
    )
    llm: Any = Field(
        default=None,
        description=(
            "Model used for the routing decision. Falls back to the "
            "conversational intent_llm, then llm. A model-id string, a config mapping such as {model, max_tokens}, an LLMDefinition, or a live LLM instance when built in Python."
        ),
        examples=["gpt-4o-mini", {"model": "openai/gpt-4o-mini", "max_tokens": 4096}],
    )
    routes: list[str] | None = None
    route_descriptions: dict[str, str] | None = None
    default_intent: str | None = "converse"
    fallback_intent: str | None = "converse"
    intent_field: str = "intent"


class FlowConversationalDefinition(BaseModel):
    """Static conversational Flow configuration.

    The block is absent (``FlowDefinition.conversational is None``) on flows
    that are not conversational, so declaring it at all is the opt-in.
    """

    enabled: bool = Field(
        default=True,
        description=(
            "Whether conversational mode is active. Declaring the conversational "
            "block is the opt-in, so this defaults to true; set it to false to "
            "keep the configuration while turning chat off."
        ),
        examples=[True],
    )
    system_prompt: str | None = None
    respect_context_window: bool = Field(
        default=True,
        description=(
            "Compact built-in chat and router LLM requests before the context "
            "window fills, and retry once after a provider context-limit error. "
            "The public conversation transcript is preserved."
        ),
    )
    llm: Any = Field(
        default=None,
        description=(
            "Model for the built-in converse handler, and the last router "
            "fallback: the router uses router.llm, then intent_llm, then this. "
            "A model-id string, a config mapping such as {model, max_tokens}, an LLMDefinition, or a live LLM instance when built in Python."
        ),
        examples=["gpt-4o-mini", {"model": "openai/gpt-4o-mini", "max_tokens": 4096}],
    )
    router: FlowConversationalRouterDefinition | None = None
    answer_from_history_prompt: str | None = Field(
        default=None,
        description=(
            "Deprecated. Use system_prompt with the built-in converse route, "
            "or override converse_turn in Python."
        ),
        json_schema_extra={"deprecated": True},
    )
    default_intents: list[str] | None = None
    intent_llm: Any = Field(
        default=None,
        description=(
            "Model used to pre-classify default_intents. A model-id string, a config mapping such as {model, max_tokens}, an LLMDefinition, or a live LLM instance when built in Python."
        ),
        examples=["gpt-4o-mini"],
    )
    answer_from_history_llm: Any = Field(
        default=None,
        description=(
            "Deprecated. Use llm with the built-in converse route. "
            "A model-id string, a config mapping such as {model, max_tokens}, an LLMDefinition, or a live LLM instance when built in Python."
        ),
        examples=["gpt-4o-mini"],
        json_schema_extra={"deprecated": True},
    )
    visible_agent_outputs: list[str] | Literal["all"] | None = None
    defer_trace_finalization: bool = True
    trace_scope: Literal["turn", "session"] | None = Field(
        default=None,
        description=(
            "Trace lifetime for conversational turns. 'turn' finalizes each "
            "turn automatically; 'session' keeps one trace until finalized. "
            "When omitted, preserve the legacy defer_trace_finalization behavior. "
            "An explicit scope takes precedence over the legacy flag."
        ),
        examples=["turn", "session"],
    )
    external_editable_state: Annotated[
        list[str], AfterValidator(_reject_conversation_fields)
    ] = Field(
        default_factory=list,
        description=(
            "State fields a caller of a chat turn may set. The caller's value "
            "is applied at the start of each turn; anything else it sends is "
            "ignored."
        ),
        examples=[["cart"]],
    )
    builtin_routes: list[str] = Field(default_factory=lambda: ["converse", "end"])
    internal_routes: list[str] = Field(default_factory=lambda: ["answer_from_history"])


__all__ = [
    "FlowConversationalDefinition",
    "FlowConversationalRouterDefinition",
]
