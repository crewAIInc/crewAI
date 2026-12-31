"""Checkpoint configuration for automatic state persistence."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, ValidationInfo, model_validator

from crewai.state.provider.json_provider import JsonProvider
from crewai.state.provider.sqlite_provider import SqliteProvider


CheckpointEventType = Literal[
    "task_started",
    "task_completed",
    "task_failed",
    "task_evaluation",
    "crew_kickoff_started",
    "crew_kickoff_completed",
    "crew_kickoff_failed",
    "crew_train_started",
    "crew_train_completed",
    "crew_train_failed",
    "crew_test_started",
    "crew_test_completed",
    "crew_test_failed",
    "crew_test_result",
    "agent_execution_started",
    "agent_execution_completed",
    "agent_execution_error",
    "lite_agent_execution_started",
    "lite_agent_execution_completed",
    "lite_agent_execution_error",
    "agent_evaluation_started",
    "agent_evaluation_completed",
    "agent_evaluation_failed",
    "flow_created",
    "flow_started",
    "flow_finished",
    "flow_failed",
    "flow_paused",
    "method_execution_started",
    "method_execution_finished",
    "method_execution_failed",
    "method_execution_paused",
    "human_feedback_requested",
    "human_feedback_received",
    "flow_input_requested",
    "flow_input_received",
    "conversation_turn_started",
    "conversation_turn_completed",
    "conversation_turn_failed",
    "conversation_message_added",
    "conversation_route_selected",
    "llm_call_started",
    "llm_call_completed",
    "llm_call_failed",
    "llm_stream_chunk",
    "llm_thinking_chunk",
    "llm_guardrail_started",
    "llm_guardrail_completed",
    "llm_guardrail_failed",
    "tool_usage_started",
    "tool_usage_finished",
    "tool_usage_error",
    "tool_validate_input_error",
    "tool_selection_error",
    "tool_execution_error",
    "memory_save_started",
    "memory_save_completed",
    "memory_save_failed",
    "memory_query_started",
    "memory_query_completed",
    "memory_query_failed",
    "memory_retrieval_started",
    "memory_retrieval_completed",
    "memory_retrieval_failed",
    "knowledge_search_query_started",
    "knowledge_search_query_completed",
    "knowledge_query_started",
    "knowledge_query_completed",
    "knowledge_query_failed",
    "knowledge_search_query_failed",
    "agent_reasoning_started",
    "agent_reasoning_completed",
    "agent_reasoning_failed",
    "mcp_connection_started",
    "mcp_connection_completed",
    "mcp_connection_failed",
    "mcp_tool_execution_started",
    "mcp_tool_execution_completed",
    "mcp_tool_execution_failed",
    "mcp_config_fetch_failed",
    "step_observation_started",
    "step_observation_completed",
    "step_observation_failed",
    "plan_refinement",
    "plan_replan_triggered",
    "goal_achieved_early",
    "skill_discovery_started",
    "skill_discovery_completed",
    "skill_loaded",
    "skill_activated",
    "skill_load_failed",
    "agent_logs_started",
    "agent_logs_execution",
    "a2a_delegation_started",
    "a2a_delegation_completed",
    "a2a_conversation_started",
    "a2a_conversation_completed",
    "a2a_message_sent",
    "a2a_response_received",
    "a2a_polling_started",
    "a2a_polling_status",
    "a2a_push_notification_registered",
    "a2a_push_notification_received",
    "a2a_push_notification_sent",
    "a2a_push_notification_timeout",
    "a2a_streaming_started",
    "a2a_streaming_chunk",
    "a2a_agent_card_fetched",
    "a2a_authentication_failed",
    "a2a_artifact_received",
    "a2a_connection_error",
    "a2a_server_task_started",
    "a2a_server_task_completed",
    "a2a_server_task_canceled",
    "a2a_server_task_failed",
    "a2a_parallel_delegation_started",
    "a2a_parallel_delegation_completed",
    "a2a_transport_negotiated",
    "a2a_content_type_negotiated",
    "a2a_context_created",
    "a2a_context_expired",
    "a2a_context_idle",
    "a2a_context_completed",
    "a2a_context_pruned",
    "SIGTERM",
    "SIGINT",
    "SIGHUP",
    "SIGTSTP",
    "SIGCONT",
    "cc_env",
    "codex_env",
    "cursor_env",
    "default_env",
]


DEFAULT_CHECKPOINT_EVENTS: tuple[CheckpointEventType | Literal["*"], ...] = (
    "task_completed",
    "method_execution_finished",
    "conversation_turn_completed",
)


RESTORED_CONFIGS_CONTEXT_KEY = "restored_checkpoint_configs"


def _coerce_checkpoint(v: Any) -> Any:
    """BeforeValidator for checkpoint fields on Crew/Flow/Agent.

    Converts True to CheckpointConfig and triggers handler registration.
    """
    if v is True:
        v = CheckpointConfig()
    if isinstance(v, CheckpointConfig):
        from crewai.state.checkpoint_listener import _ensure_handlers_registered

        _ensure_handlers_registered()
    return v


class CheckpointConfig(BaseModel):
    """Configuration for automatic checkpointing.

    When set on a Crew, Flow, or Agent, checkpoints are written
    automatically whenever the specified event(s) fire.
    """

    location: str = Field(
        default="./.checkpoints",
        description="Storage destination. For JsonProvider this is a directory "
        "path; for SqliteProvider it is a database file path.",
    )
    on_events: list[CheckpointEventType | Literal["*"]] = Field(
        default_factory=lambda: list(DEFAULT_CHECKPOINT_EVENTS),
        # Older releases reject event types they don't know, so a saved
        # default would make every checkpoint unreadable after a downgrade.
        # Leaving it out lets each release apply its own default.
        exclude_if=lambda events: list(events) == list(DEFAULT_CHECKPOINT_EVENTS),
        description="Event types that trigger a checkpoint write. The default "
        "writes one per finished crew task, flow method and conversation turn. "
        'Use ["*"] to checkpoint on every event except streamed LLM chunks.',
    )
    provider: Annotated[
        JsonProvider | SqliteProvider,
        Field(discriminator="provider_type"),
    ] = Field(
        default_factory=JsonProvider,
        description="Storage backend. Defaults to JsonProvider.",
    )
    max_checkpoints: int | None = Field(
        default=None,
        ge=0,
        description="Maximum checkpoints to keep. Oldest are pruned after "
        "each write. None means keep all.",
    )
    restore_from: Path | str | None = Field(
        default=None,
        description="Path or location of a checkpoint to restore from. "
        "When passed via a kickoff method's from_checkpoint parameter, "
        "the crew or flow resumes from this checkpoint.",
    )

    @model_validator(mode="after")
    def _register_handlers(self, info: ValidationInfo) -> CheckpointConfig:
        from crewai.state.checkpoint_listener import _ensure_handlers_registered

        if isinstance(self.provider, SqliteProvider) and not Path(self.location).suffix:
            self.location = f"{self.location}.db"

        # A config read from a checkpoint is collected so the restore can
        # replace its storage. See ``RuntimeState.from_checkpoint``.
        restored = (info.context or {}).get(RESTORED_CONFIGS_CONTEXT_KEY)
        if restored is not None:
            restored.append(self)

        _ensure_handlers_registered()
        return self

    @property
    def trigger_all(self) -> bool:
        return "*" in self.on_events

    @property
    def trigger_events(self) -> set[str]:
        return set(self.on_events)


def apply_checkpoint(instance: Any, from_checkpoint: CheckpointConfig | None) -> Any:
    """Handle checkpoint config for a kickoff method.

    If *from_checkpoint* carries a ``restore_from`` path, builds and returns a
    restored instance. It keeps checkpointing with its saved config unless
    *from_checkpoint* sets other fields, which then replace it.  The caller should
    dispatch into its own kickoff variant on that restored instance.

    If *from_checkpoint* is present but has no ``restore_from``, sets
    ``instance.checkpoint`` and returns ``None`` (proceed normally).

    If *from_checkpoint* is ``None``, returns ``None`` immediately.
    """
    if from_checkpoint is None:
        return None
    if from_checkpoint.restore_from is not None:
        restored = type(instance).from_checkpoint(from_checkpoint)
        restored.checkpoint = _continuing_config(
            getattr(restored, "checkpoint", None), from_checkpoint
        )
        return restored
    instance.checkpoint = from_checkpoint
    return None


def _continuing_config(saved: Any, restore: CheckpointConfig) -> CheckpointConfig:
    """Return the config a restored run writes its next checkpoints with.

    Fields set on the restore config replace the saved ones, and the rest
    are kept, so a run resumed with only ``restore_from`` keeps writing where
    it did instead of to the default location.

    Args:
        saved: The restored entity's own ``checkpoint`` value.
        restore: The config passed as ``from_checkpoint``.

    Returns:
        The config for the resumed run.
    """
    overrides = restore.model_fields_set - {"restore_from"}
    if not isinstance(saved, CheckpointConfig):
        return restore.model_copy(update={"restore_from": None})
    if not overrides:
        return saved
    fields = {name: getattr(saved, name) for name in type(saved).model_fields}
    fields.update({name: getattr(restore, name) for name in overrides})
    fields["restore_from"] = None
    return CheckpointConfig(**fields)
